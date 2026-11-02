/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_cfg.h"
#include "lco_debug.h"
#include "lco_flags.h"
#include "lco_liveness.h"
#include "lco_ra_convex.h"
#include "lco_ra_intervals.h"
#include "lco_ra_internal.h"
#include "util/u_math.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "lco_alloc_override.h"




struct lco_assignment {
   bool valid;
   enum lco_reg_class reg_class;
   uint32_t reg;
};


struct lco_reg_pool {
   bool *used;
   size_t capacity;
   size_t limit;
   unsigned high_water;
   uint32_t base;
   const char *name;
   /* Register file this pool allocates from; it names the structured failure
    * reason when the pool is exhausted. */
   enum lco_reg_class reg_class;
   /* Slots claimed by a fixed operand (or by a driver-provided ABI window)
    * rather than by an allocation.  A file exhausted mostly by these cannot
    * be helped by spilling: the selector already pinned them.  Measured on
    * the layered geometry shaders (dEQP-VK.geometry.layered.*) whose emit
    * slots reach v255 and leave the allocator nothing for the 85 live
    * temporaries, reported as a bare "VGPR register file exhausted". */
   unsigned pinned;
};


static bool
lco_is_special_fixed_register(struct lco_index index)
{
   return index.kind == LCO_INDEX_FIXED &&
          index.reg_class == LCO_REG_LANE_MASK &&
          index.value >= LCO_PREDICATE_BASE &&
          index.value < LCO_PREDICATE_END;
}


/* Register allocation runs once per shader and Vulkan pipeline creation can
 * run on several threads, so the per-program state lives in one thread-local
 * context rather than in a handful of loose globals: the walk's location for
 * diagnostics, the program itself for diagnostics that search definitions,
 * and the temporaries whose register was chosen at a read before their
 * definition was reached (see lco_assign_phi_source and lco_assign_flow_source). */
struct lco_ra_pre_span {
   uint32_t start;
   uint32_t end;
   uint32_t reg;
   uint32_t size;
   enum lco_reg_class reg_class;
};

struct lco_ra_context {
   size_t cur_block;
   size_t cur_index;
   unsigned cur_opcode;
   bool *phi_preassigned;
   struct lco_program *program;
   /* Which allocation strategy produced the last assignment: a single slot or a
    * group, with its count and alignment.  Diagnostics only, but these used to
    * be three file-level thread-locals (F-ROB-4). */
   bool last_consecutive;
   unsigned last_count;
   unsigned last_align;
   /* The diagnostic channels are resolved once per allocation.  They used to
    * call lco_debug_enabled() from the per-instruction walk, which reads two
    * environment variables per call and made RA 3.8x slower under a normal
    * environment (review R2-PERF-1). */
   bool debug_lm;
   bool debug_ra;
   bool debug_mask;
   bool debug_slots;
   bool debug_pins;
   /* P2-2 pin intervalization.  pin_end[t] is the last block (inclusive) whose
    * end must still hold a loop-carried temporary, UINT32_MAX for "no interval"
    * (a non-carried value, or a graph the analysis could not resolve, which
    * keeps the old whole-program pin).  pin_head/pin_next bucket the pinned
    * temporaries by that block so the walk releases them in O(1) per block
    * instead of scanning every temporary.  released marks a value whose pool
    * slot was already handed back, so the bucket cannot free it twice. */
   uint32_t *pin_end;
   uint32_t *pin_head;
   uint32_t *pin_next;
   bool *released;
   /* P2-1 hybrid: simple single-block values whose physical register came from
    * the interval allocator.  Their slot is reserved for the whole walk, so
    * the ordinary release path must not hand it back. */
   bool *preassigned;
   uint32_t *pre_reg;
   /* Layout position of each temporary's last definition, UINT32_MAX when the
    * temporary is never defined.  A value with more than one definition is one
    * de-SSA register, so its slot must survive every definition, but the final
    * definition's last use may hand it back.  The previous flag ("redefined
    * values never release") leaked one slot per redefined value that began
    * and ended in the same block: measured as 7 slots with no remaining uses
    * at the P2-5① pressure failure, which is the whole difference between the
    * spill model's 248 and the allocator's 253. */
   uint32_t *last_def_block;
   uint32_t *last_def_instr;
   /* A source group (store_sm_b64's value pair, ...) has to occupy consecutive
    * aligned registers.  group_lead[t] is the temp id of the group's first
    * member, UINT32_MAX when t is not in one; group_size/group_align are
    * indexed by that leader.  Without this the members were allocated one by
    * one and the group check at the use rejected the allocation ("source group
    * is not aligned"), which cost a fallback to the unspilled program. */
   uint32_t *group_lead;
   uint8_t *group_size;
   uint8_t *group_align;
   bool allow_mixed;
   /* Interval-preassigned slots are time-varying: dynamic allocations skip a
    * register only where it would overlap one of these spans. */
   struct lco_ra_pre_span *pre_spans;
   size_t pre_span_count;
   uint32_t *pre_span_block_base;
   uint32_t *pre_span_temp_end;
   uint32_t cur_temp_end;
};

/* True when the ordinary release sites may free \p temp: an unpinned value may
 * always go at its last use; a pinned one only once its loop-ended interval has
 * been reached.  Before this, "pinned" meant "never release" and a run of
 * sequential loops accumulated one register per loop until the file was
 * exhausted (P2-2). */
static bool
lco_ra_release_allowed(const struct lco_ra_context *ctx, const bool *pinned,
                       uint32_t temp)
{
   if (ctx->last_def_block && ctx->last_def_block[temp] != UINT32_MAX) {
      /* A later definition still has to write this register, so the slot is
       * not free yet even when the uses seen so far are exhausted. */
      const size_t last_block = ctx->last_def_block[temp];
      const size_t last_instr = ctx->last_def_instr[temp];
      if (ctx->cur_block < last_block ||
          (ctx->cur_block == last_block && ctx->cur_index < last_instr))
         return false;
   }
   if (!pinned[temp])
      return true;
   const uint32_t end = ctx->pin_end ? ctx->pin_end[temp] : UINT32_MAX;
   /* pin_end is "the last block whose *end* must still hold the value", so the
    * walk may hand the slot back only after it has left that block.  Releasing
    * inside it kept the value alive to its textual last use only, and a
    * loop-body temporary defined later in the same block then took the
    * register: on the next iteration the value was re-read from that register.
    * Measured on dEQP-GLES2.functional.shaders.indexing.vector_subscript.
    * *_dynamic_loop_subscript_read_*, where the loop-body select chain reads
    * the four interpolated components and then overwrites them with its own
    * results: element i == 1 read tmp[0] (the previous iteration's result).
    * The deferred bucket at pin_head[end] performs the release once the block
    * has been walked, which is the point this interval actually ends. */
   return end != UINT32_MAX && end < (uint32_t)ctx->cur_block;
}

static bool
lco_ra_error(const struct lco_ra_context *ctx, char *error,
             size_t error_size, const char *format, ...)
{
   if (error && error_size) {
      va_list args;
      va_start(args, format);
      const int written = vsnprintf(error, error_size, format, args);
      va_end(args);
      /* Name the instruction the walk stopped on: the message alone does not
       * say whether the value is a phi, a spill reload or an ordinary
       * operand. */
      if (written > 0 && (size_t)written + 64 < error_size &&
          ctx->cur_opcode < LCO_OPCODE_COUNT) {
         snprintf(error + written, error_size - (size_t)written,
                  " (at block %zu instr %zu, %s)", ctx->cur_block, ctx->cur_index,
                  lco_opcode_infos[ctx->cur_opcode].name);
      }
   }
   return false;
}


static struct lco_reg_pool *
lco_pool_for_class(struct lco_reg_pool pools[3], enum lco_reg_class reg_class)
{
   switch (reg_class) {
   case LCO_REG_SGPR:
      return &pools[0];
   case LCO_REG_VGPR:
      return &pools[1];
   case LCO_REG_LANE_MASK:
      return &pools[2];
   default:
      return NULL;
   }
}


/* Structured reason an exhausted pool reports.  The register-pressure retry
 * in lco_compile_shader_nir keys on LCO_FAILURE_VGPR_EXHAUSTED, so the class
 * has to survive into lco_binary.failure rather than only the message. */
static enum lco_failure_reason
lco_pool_failure_reason(const struct lco_reg_pool *pool)
{
   switch (pool->reg_class) {
   case LCO_REG_SGPR:
      return LCO_FAILURE_SGPR_EXHAUSTED;
   case LCO_REG_VGPR:
      return LCO_FAILURE_VGPR_EXHAUSTED;
   case LCO_REG_LANE_MASK:
      return LCO_FAILURE_LANE_MASK_EXHAUSTED;
   default:
      return LCO_FAILURE_INVALID_IR;
   }
}


static bool
lco_pool_ensure(struct lco_reg_pool *pool, size_t required)
{
   if (required <= pool->capacity)
      return true;
   if (required > pool->limit)
      return false;

   size_t capacity = pool->capacity ? pool->capacity : 16;
   while (capacity < required) {
      if (capacity > pool->limit / 2) {
         capacity = pool->limit;
         break;
      }
      capacity *= 2;
   }
   if (capacity > pool->limit)
      capacity = pool->limit;

   bool *used = realloc(pool->used, capacity * sizeof(*used));
   if (!used)
      return false;

   memset(used + pool->capacity, 0,
          (capacity - pool->capacity) * sizeof(*used));
   pool->used = used;
   pool->capacity = capacity;
   return true;
}


static bool
lco_pool_reserve(struct lco_ra_context *ctx, struct lco_reg_pool *pool, uint32_t reg, char *error,
                 size_t error_size)
{
   if (reg >= pool->limit)
      return lco_ra_error(ctx, error, error_size,
                          "fixed %s register %u exceeds the LG200 register file",
                          pool->name, reg);
   if (!lco_pool_ensure(pool, (size_t)reg + 1)) {
      ctx->program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return lco_ra_error(ctx, error, error_size, "out of memory");
   }

   if (!pool->used[reg]) {
      pool->used[reg] = true;
      ++pool->pinned;
   }
   if (pool->high_water <= reg)
      pool->high_water = reg + 1;
   return true;
}


static bool
lco_pool_reserve_low(struct lco_ra_context *ctx, struct lco_reg_pool *pool, uint32_t reg, char *error,
                     size_t error_size)
{
   /* Reserve a register without advancing the pool high-water: the graphics
    * ABI roots and the lane-mask window are provided by the driver, so they
    * are not counted in the shader's own SGPR footprint (num_sgprs). */
   if (reg >= pool->limit)
      return lco_ra_error(ctx, error, error_size,
                          "fixed %s register %u exceeds the LG200 register file",
                          pool->name, reg);
   if (!lco_pool_ensure(pool, (size_t)reg + 1)) {
      ctx->program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return lco_ra_error(ctx, error, error_size, "out of memory");
   }

   if (!pool->used[reg]) {
      pool->used[reg] = true;
      ++pool->pinned;
   }
   return true;
}


/* Record the first allocation failure for the scratch-spill retry.  The
 * deficit (required - available) is what the retry sizes its first budget
 * from; a later failure in the same run adds no information. */
static void
lco_ra_note_demand(struct lco_ra_context *ctx, const struct lco_reg_pool *pool,
                   unsigned count)
{
   struct lco_ra_demand *demand = &ctx->program->ra_demand;
   if (demand->valid)
      return;
   demand->valid = true;
   demand->reg_class = pool->reg_class;
   demand->required = (uint32_t)pool->limit + count;
   demand->available = (uint32_t)pool->limit;
   /* Slots actually in use at the failure, not the file's size: the previous
    * formula returned capacity - pinned, a constant that looked like a live
    * count and misled several rounds of spill work (P2-5①). */
   unsigned used = 0;
   for (size_t i = 0; i < pool->capacity; ++i)
      if (pool->used[i])
         ++used;
   demand->live = used > pool->pinned ? used - pool->pinned : 0;
   demand->pressure_block = (uint32_t)ctx->cur_block;
   demand->pressure_instr = (uint32_t)ctx->cur_index;
}

static uint32_t
lco_ra_current_pos(const struct lco_ra_context *ctx)
{
   if (!ctx->pre_span_block_base || !ctx->program ||
       ctx->cur_block >= ctx->program->block_count)
      return 0;
   return ctx->pre_span_block_base[ctx->cur_block] +
          (uint32_t)ctx->cur_index;
}

static void
lco_ra_set_temp_end(struct lco_ra_context *ctx, uint32_t temp)
{
   const uint32_t pos = lco_ra_current_pos(ctx);
   ctx->cur_temp_end =
      ctx->pre_span_temp_end && ctx->program && temp < ctx->program->next_temp
         ? ctx->pre_span_temp_end[temp]
         : pos;
   if (ctx->cur_temp_end < pos)
      ctx->cur_temp_end = pos;
}

static void
lco_ra_set_group_end(struct lco_ra_context *ctx,
                     const struct lco_index *values, unsigned count)
{
   const uint32_t pos = lco_ra_current_pos(ctx);
   uint32_t end = pos;
   for (unsigned i = 0; i < count; ++i) {
      if (values[i].kind != LCO_INDEX_TEMP || !ctx->program ||
          values[i].value >= ctx->program->next_temp ||
          !ctx->pre_span_temp_end)
         continue;
      const uint32_t e = ctx->pre_span_temp_end[values[i].value];
      if (e > end)
         end = e;
   }
   ctx->cur_temp_end = end;
}

static bool
lco_ra_pre_span_conflict(const struct lco_ra_context *ctx,
                         enum lco_reg_class reg_class, uint32_t reg,
                         uint32_t size, uint32_t start, uint32_t end)
{
   if (!ctx->pre_spans)
      return false;
   for (size_t i = 0; i < ctx->pre_span_count; ++i) {
      const struct lco_ra_pre_span *span = &ctx->pre_spans[i];
      if (span->reg_class != reg_class || start > span->end ||
          end < span->start)
         continue;
      if (reg + size <= span->reg || span->reg + span->size <= reg)
         continue;
      return true;
   }
   return false;
}
static bool
lco_pool_allocate(struct lco_ra_context *ctx, struct lco_reg_pool *pool, uint32_t *reg, char *error,
                  size_t error_size)
{
   ctx->last_consecutive = false;
   ctx->last_count = 1;
   ctx->last_align = 1;
   const uint32_t pos = lco_ra_current_pos(ctx);
   const uint32_t end = ctx->cur_temp_end < pos ? pos : ctx->cur_temp_end;
   for (uint32_t abs = pool->base; abs < pool->limit; ++abs) {
      const size_t index = abs - pool->base;
      if (index >= pool->capacity && !lco_pool_ensure(pool, index + 1)) {
         /* Growing the used[] table failed; that is memory pressure, not a
          * full register file, and the driver retries the two differently. */
         ctx->program->failure = LCO_FAILURE_OUT_OF_MEMORY;
         return lco_ra_error(ctx, error, error_size,
                             "out of memory growing the %s pool", pool->name);
      }
      if (pool->used[index])
         continue;
      if (lco_ra_pre_span_conflict(ctx, pool->reg_class, abs, 1, pos, end))
         continue;
      pool->used[index] = true;
      *reg = abs;
      if (pool->high_water < index + 1)
         pool->high_water = index + 1;
      return true;
   }

   unsigned allocated = 0;
   for (size_t i = 0; i < pool->capacity; ++i)
      if (pool->used[i])
         ++allocated;
   allocated = allocated > pool->pinned ? allocated - pool->pinned : 0;
   lco_ra_note_demand(ctx, pool, 1);
   ctx->program->failure = lco_pool_failure_reason(pool);
   /* Report what is actually known: the pool is full.  "allocated" is the
    * number of slots *in use*, not the shader's live demand - it saturates at
    * capacity minus pinned, so it looks identical for a shader that needs one
    * more register and for one that needs a hundred (P2-5① was tuned against
    * that number for several rounds before this was noticed).  The accurate
    * demand lives in ra_demand.required and is reported there. */
   return lco_ra_error(ctx, error, error_size,
                       "%s register file exhausted (%u of %u slots are "
                       "fixed/pinned, all %u remaining slots are in use; %u "
                       "temporaries; a spill or retry is required)",
                       pool->name, pool->pinned, (unsigned)pool->limit,
                       allocated, ctx->program ? ctx->program->next_temp : 0);
}


static bool
lco_pool_allocate_consecutive(struct lco_ra_context *ctx, struct lco_reg_pool *pool, unsigned count,
                              unsigned alignment, uint32_t *base, char *error,
                              size_t error_size)
{
   ctx->last_consecutive = true;
   ctx->last_count = count;
   ctx->last_align = alignment;
   if (!count)
      return lco_ra_error(ctx, error, error_size, "empty register group");
   if (!alignment || (alignment & (alignment - 1)))
      return lco_ra_error(ctx, error, error_size,
                          "invalid register group alignment");
   const uint32_t pos = lco_ra_current_pos(ctx);
   const uint32_t end = ctx->cur_temp_end < pos ? pos : ctx->cur_temp_end;

   /* A group request scans upwards from the bottom first (the original
    * allocation order) and only falls back to a descending scan from the top
    * of the file.  Carving downwards *first* keeps groups and single slots
    * apart, but it also pushes the high-water mark to the top of the file for
    * every kernel: the SS (streamout) kernel's SGPR budget grew from <=16 to
    * 32 and the grouped-copy unit-test pins moved from the low aligned
    * windows to the top ones.  The case the descending scan was introduced
    * for - the DXSDK Instancing vertex shader, whose 25 free SGPRs were all
    * shorter than the next four-register group - still needs real
    * defragmentation, so keeping the descending scan as a pure fallback costs
    * nothing and restores both budgets. */
   for (;;) {
      for (unsigned pass = 0; pass < 2; ++pass) {
         if (pool->capacity < count)
            break;
         size_t candidate =
            pass == 0
               ? 0
               : ((pool->capacity - count) / alignment) * alignment;
         for (;;) {
            bool available = true;
            for (unsigned i = 0; i < count; ++i)
               available &=
                  !pool->used[candidate + i] &&
                  !lco_ra_pre_span_conflict(ctx, pool->reg_class,
                                            pool->base + candidate + i, 1, pos,
                                            end);
            if (available) {
               for (unsigned i = 0; i < count; ++i)
                  pool->used[candidate + i] = true;
               *base = pool->base + candidate;
               if (pool->high_water < candidate + count)
                  pool->high_water = candidate + count;
               return true;
            }
            if (pass == 0) {
               candidate += alignment;
               if (candidate + count > pool->capacity)
                  break;
            } else {
               if (candidate == 0)
                  break;
               candidate -= alignment;
            }
         }
      }

      if (count > pool->limit || pool->capacity > pool->limit - count) {
         lco_ra_note_demand(ctx, pool, count);
         ctx->program->failure = lco_pool_failure_reason(pool);
         return lco_ra_error(ctx, error, error_size, "%s register file exhausted",
                             pool->name);
      }
      if (!lco_pool_ensure(pool, pool->capacity + count)) {
         ctx->program->failure = LCO_FAILURE_OUT_OF_MEMORY;
         return lco_ra_error(ctx, error, error_size,
                             "out of memory growing the %s pool", pool->name);
      }
   }
}


static bool
lco_is_parallel_copy_opcode(enum lco_opcode opcode)
{
   return lco_opcode_infos[opcode].is_parallel_copy;
}


static bool
lco_program_uses_lane_masks(const struct lco_program *program)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            if (instr->defs[d].kind == LCO_INDEX_TEMP &&
                instr->defs[d].reg_class == LCO_REG_LANE_MASK)
               return true;
         }
         /* A fixed lane-mask operand names the same physical s0-s3 window as
          * the ordinary SGPR file, so the window must stay reserved even when
          * no instruction defines a lane-mask temporary. */
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            if (instr->srcs[s].kind == LCO_INDEX_FIXED &&
                instr->srcs[s].reg_class == LCO_REG_LANE_MASK)
               return true;
         }
      }
   }
   return false;
}


static unsigned
lco_texture_descriptor_width(const struct lco_instr *instr, unsigned source)
{
   const enum lco_format format = lco_opcode_infos[instr->opcode].format;
   if (format == LCO_FORMAT_LOAD_V_TEX_MIP)
      return source + 1 == instr->num_srcs ? 8 : 0;

   switch (format) {
   case LCO_FORMAT_SAMP:
   case LCO_FORMAT_SAMP_B:
   case LCO_FORMAT_SAMP_C:
   case LCO_FORMAT_SAMP_D:
   case LCO_FORMAT_SAMP_L:
   case LCO_FORMAT_GATHER:
      if (source + 2 == instr->num_srcs)
         return 8;
      if (source + 1 == instr->num_srcs)
         return 4;
      return 0;
   default:
      return 0;
   }
}


/* Buffer ops encode only the base SGPR of the four-SGPR descriptor window
 * (RJ8x4); hardware reads base+1..base+3 too.  The descriptor tuple comes
 * from one multi-def scalar load, so its tail temporaries are the adjacent
 * temp indices. */
static unsigned
lco_buffer_descriptor_source(const struct lco_instr *instr, unsigned source)
{
   const enum lco_format format = lco_opcode_infos[instr->opcode].format;

   switch (format) {
   case LCO_FORMAT_LOAD_V_BUFF:
   case LCO_FORMAT_LOAD_V_BUFF_FMTDESC:
      return source == 1;
   /* The 8-bit load has no index operand, so its descriptor is the first
    * source (u-l-i-g family-memory "Sub-word access"). */
   case LCO_FORMAT_LOAD_V_BUFF_SUBWORD:
      return source == 0;
   /* The scalar buffer load encodes only the base of the same four-SGPR
    * descriptor window the vector forms use. */
   case LCO_FORMAT_LOAD_S_BUFF:
      return source == 0;
   case LCO_FORMAT_STORE_V_BUFF:
   case LCO_FORMAT_STORE_V_BUFF_BL:
   case LCO_FORMAT_STORE_V_BUFF_SUBWORD:
      return source + 2 == instr->num_srcs;
   default:
      return 0;
   }
}


/* Width of the descriptor tuple a source names, texture or buffer: both forms
 * are encoded by their base SGPR while the hardware reads the whole window. */
unsigned
lco_descriptor_width(const struct lco_instr *instr, unsigned source)
{
   const unsigned texture = lco_texture_descriptor_width(instr, source);
   if (texture > 1)
      return texture;
   return lco_buffer_descriptor_source(instr, source) ? 4 : 0;
}


/* Fixed scalar operands also occupy the lane-mask file, and conversely.
 * Only the allocatable overlap belongs to both pools; p124-p127 are separate
 * predicate selectors and are excluded by the caller.
 */
static bool
lco_reserve_fixed_operand(struct lco_ra_context *ctx,
                          struct lco_reg_pool pools[3], struct lco_index index,
                          char *error, size_t error_size)
{
   struct lco_reg_pool *pool = lco_pool_for_class(pools, index.reg_class);
   if (pool && !lco_pool_reserve(ctx, pool, index.value, error, error_size))
      return false;
   if (index.reg_class == LCO_REG_SGPR && index.value < pools[2].limit)
      return lco_pool_reserve_low(ctx, &pools[2], index.value, error, error_size);
   if (index.reg_class == LCO_REG_LANE_MASK && index.value < pools[0].limit)
      return lco_pool_reserve_low(ctx, &pools[0], index.value, error, error_size);
   return true;
}

static bool
lco_collect_ra_requirements(struct lco_ra_context *ctx, const struct lco_program *program,
                            size_t *remaining_uses,
                            struct lco_reg_pool pools[3], char *error,
                            size_t error_size)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];

         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            const struct lco_index index = instr->srcs[s];
            if (index.kind == LCO_INDEX_TEMP) {
               if (index.value >= program->next_temp)
                  return lco_ra_error(ctx, error, error_size,
                                      "invalid temporary t%u", index.value);
               if (remaining_uses[index.value] == SIZE_MAX)
                  return lco_ra_error(ctx, error, error_size,
                                      "temporary use count overflow");
               ++remaining_uses[index.value];
            } else if (index.kind == LCO_INDEX_FIXED &&
                       !lco_is_special_fixed_register(index)) {
               if (!lco_reserve_fixed_operand(ctx, pools, index, error,
                                               error_size))
                  return false;
            }

            /* Buffer instructions read the full four-SGPR descriptor window
             * (RJ8x4) even though the IR carries only the base register.
             * Account for the implicit tail temporaries so the descriptor
             * words defined by the scalar group load survive until this
             * instruction instead of being reallocated to unrelated
             * values.  This must run before the texture-tail block below,
             * whose width<=1 continue skips every buffer instruction. */
            if (index.kind == LCO_INDEX_TEMP &&
                lco_buffer_descriptor_source(instr, s)) {
               if (index.reg_class != LCO_REG_SGPR ||
                   program->next_temp < 4 ||
                   index.value > program->next_temp - 4)
                  return lco_ra_error(ctx, error, error_size,
                                      "invalid buffer descriptor tuple");
               for (unsigned tail = 1; tail < 4; ++tail) {
                  const uint32_t temp = index.value + tail;
                  if (remaining_uses[temp] == SIZE_MAX)
                     return lco_ra_error(ctx, error, error_size,
                                         "temporary use count overflow");
                  ++remaining_uses[temp];
               }
            }

            /* Texture instructions encode only the base SGPR of their
             * descriptor tuples, but hardware reads all eight image words
             * and all four sampler words.  Account for those implicit tail
             * sources so their registers stay live through the operation. */
            const unsigned width = index.kind == LCO_INDEX_FIXED
               ? lco_descriptor_width(instr, s)
               : lco_texture_descriptor_width(instr, s);
            if (width <= 1)
               continue;
            if (index.kind == LCO_INDEX_TEMP) {
               if (index.reg_class != LCO_REG_SGPR ||
                   program->next_temp < width ||
                   index.value > program->next_temp - width)
                  return lco_ra_error(ctx, error, error_size,
                                      "invalid texture descriptor tuple");
               for (unsigned tail = 1; tail < width; ++tail) {
                  const uint32_t temp = index.value + tail;
                  if (remaining_uses[temp] == SIZE_MAX)
                     return lco_ra_error(ctx, error, error_size,
                                         "temporary use count overflow");
                  ++remaining_uses[temp];
               }
            } else if (index.kind == LCO_INDEX_FIXED) {
               for (unsigned tail = 1; tail < width; ++tail) {
                  struct lco_index tail_index = index;
                  tail_index.value += tail;
                  if (!lco_reserve_fixed_operand(ctx, pools, tail_index, error,
                                                 error_size))
                     return false;
               }
            }
         }

         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index index = instr->defs[d];
            if (index.kind == LCO_INDEX_TEMP &&
                index.value >= program->next_temp)
               return lco_ra_error(ctx, error, error_size,
                                   "invalid temporary t%u", index.value);
            if (index.kind == LCO_INDEX_FIXED &&
                !lco_is_special_fixed_register(index)) {
               if (!lco_reserve_fixed_operand(ctx, pools, index, error,
                                               error_size))
                  return false;
            }
            /* A wait-class operation (memory load, atomic, descriptor read)
             * writes its destinations when it completes, not when it is issued;
             * the following check is what makes the write ordered.  Hold one
             * extra use on every destination until that check so the allocator
             * cannot hand the register to an unrelated value whose write the
             * late load writeback would then overwrite.  Measured: a GLES2
             * vertex shader computing baseColor.r * 0.5 read baseColor.g,
             * because the 0.5 constant was allocated to a baseColor
             * component's register and written before the check. */
            if (index.kind == LCO_INDEX_TEMP &&
                lco_opcode_infos[instr->opcode].wait_class != 0) {
               if (remaining_uses[index.value] == SIZE_MAX)
                  return lco_ra_error(ctx, error, error_size,
                                      "temporary use count overflow");
               ++remaining_uses[index.value];
            }
         }
      }
   }

   return true;
}


/* A loop header's phi copy reads values that the body defines further down
 * the layout, so the linear walk reaches the read first.  The phi temporary
 * is a de-SSA register that the body writes directly, so assigning it at the
 * read is correct: the definition below reuses the assignment instead of
 * allocating a second register.  Measured need: the DXSDK HDRCubeMap shaders
 * (with the lane-mask spill budget raised) failed with 'temporary t5802 has
 * no compatible assignment (at block 16 instr 1, p_parallelcopy8)', whose
 * sources are defined later in the loop body. */
static bool
lco_is_phi_copy(enum lco_opcode opcode)
{
   return lco_opcode_infos[opcode].is_value_copy;
}

static bool
lco_assign_phi_source(struct lco_ra_context *ctx, struct lco_index *index, enum lco_opcode opcode,
                      struct lco_assignment *assignments,
                      struct lco_reg_pool pools[3], char *error,
                      size_t error_size)
{
   if (index->kind != LCO_INDEX_TEMP || !lco_is_phi_copy(opcode))
      return true;
   const uint32_t temp = index->value;
   if (assignments[temp].valid)
      return true;
   if (index->reg_class >= LCO_REG_CLASS_COUNT)
      return lco_ra_error(ctx, error, error_size,
                          "temporary t%u has invalid register class", temp);

   struct lco_assignment *assignment = &assignments[temp];
   assignment->valid = true;
   assignment->reg_class = index->reg_class;
   struct lco_reg_pool *pool = lco_pool_for_class(pools, index->reg_class);
   if (pool) {
      lco_ra_set_temp_end(ctx, temp);
      if (!lco_pool_allocate(ctx, pool, &assignment->reg, error, error_size))
         return false;
   } else {
      return lco_ra_error(ctx, error, error_size,
                          "temporary t%u has no register pool", temp);
   }
   if (ctx->phi_preassigned)
      ctx->phi_preassigned[temp] = true;
   return true;
}


/* Assign an incoming value whose predecessors have not been visited in layout
 * order.  Every path into the block must define it.  The later predecessor
 * definitions reuse this register, so it must be reserved at block entry. */
static bool
lco_assign_flow_source(struct lco_ra_context *ctx, struct lco_index *index,
                       struct lco_assignment *assignments,
                       struct lco_reg_pool pools[3], char *error,
                       size_t error_size)
{
   if (index->kind != LCO_INDEX_TEMP)
      return true;
   const uint32_t temp = index->value;
   if (assignments[temp].valid ||
       index->reg_class >= LCO_REG_CLASS_COUNT)
      return true;
   /* Leave the not-defined-at-all diagnostic to lco_assign_source. */
   if (!ctx->program ||
       !lco_program_temp_defined_on_entry(ctx->program, temp, ctx->cur_block))
      return true;

   struct lco_assignment *assignment = &assignments[temp];
   assignment->valid = true;
   assignment->reg_class = index->reg_class;
   struct lco_reg_pool *pool = lco_pool_for_class(pools, index->reg_class);
   if (!pool)
      return lco_ra_error(ctx, error, error_size,
                          "temporary t%u has no register pool", temp);
   lco_ra_set_temp_end(ctx, temp);
   if (!lco_pool_allocate(ctx, pool, &assignment->reg, error, error_size))
      return false;
   if (ctx->phi_preassigned)
      ctx->phi_preassigned[temp] = true;
   return true;
}


static bool
lco_assign_source(struct lco_ra_context *ctx, struct lco_index *index,
                  struct lco_assignment *assignments,
                  size_t *remaining_uses, const bool *pinned,
                  uint32_t *release,
                  unsigned *release_count, char *error, size_t error_size)
{
   if (index->kind != LCO_INDEX_TEMP)
      return true;

   const uint32_t temp = index->value;
   struct lco_assignment *assignment = &assignments[temp];
   if (!assignment->valid || assignment->reg_class != index->reg_class) {
      /* Name the definition sites so a forward reference or a missing
       * definition is visible instead of only the symptom. */
      char sites[192] = {0};
      size_t used = 0;
      for (size_t b = 0; ctx->program && b < ctx->program->block_count &&
                         used < sizeof(sites) - 24;
           ++b) {
         struct lco_block *blk = ctx->program->blocks[b];
         for (size_t i = 0; i < blk->instruction_count; ++i) {
            const struct lco_instr *ins = blk->instructions[i];
            for (unsigned d = 0; d < ins->num_defs; ++d) {
               if (ins->defs[d].kind == LCO_INDEX_TEMP &&
                   ins->defs[d].value == temp)
                  used += (size_t)snprintf(sites + used, sizeof(sites) - used,
                                           " bb%zu/%zu=%s", b, i,
                                           lco_opcode_infos[ins->opcode].name);
            }
         }
      }
      return lco_ra_error(ctx, error, error_size,
                          "temporary t%u has no compatible assignment "
                          "(reg_class %u, defined at%s)", temp, index->reg_class,
                          used ? sites : " nowhere");
   }
   if (!remaining_uses[temp])
      return lco_ra_error(ctx, error, error_size,
                          "temporary t%u has inconsistent liveness", temp);

   index->kind = LCO_INDEX_FIXED;
   index->value = assignment->reg;
   if (!--remaining_uses[temp] &&
       lco_ra_release_allowed(ctx, pinned, temp))
      release[(*release_count)++] = temp;
   if (ctx->debug_lm && assignment->reg_class == LCO_REG_LANE_MASK)
      fprintf(stderr, "LCO_LM use    t%u (s%u) at bb%zu/%zu remaining=%zu%s\n",
              temp, assignment->reg, ctx->cur_block, ctx->cur_index,
              remaining_uses[temp],
              remaining_uses[temp] ? "" : " ->RELEASE");
   return true;
}


static bool
lco_assign_source_group(struct lco_ra_context *ctx, struct lco_index *sources, unsigned count,
                        unsigned alignment,
                        struct lco_assignment *assignments,
                        size_t *remaining_uses, const bool *pinned,
                        struct lco_reg_pool pools[3], uint32_t *release,
                        unsigned *release_count, char *error,
                        size_t error_size)
{
   if (!count)
      return lco_ra_error(ctx, error, error_size, "empty source group");
   if (!alignment || (alignment & (alignment - 1)))
      return lco_ra_error(ctx, error, error_size,
                          "invalid source group alignment");

   const enum lco_index_kind kind = sources[0].kind;
   const enum lco_reg_class reg_class = sources[0].reg_class;
   if (kind == LCO_INDEX_FIXED) {
      for (unsigned i = 0; i < count; ++i) {
         if (sources[i].kind != LCO_INDEX_FIXED ||
             sources[i].reg_class != reg_class ||
             sources[i].value != sources[0].value + i)
            return lco_ra_error(ctx, error, error_size,
                                "fixed source group is not consecutive");
      }
      if (sources[0].value % alignment)
         return lco_ra_error(ctx, error, error_size,
                             "fixed source group is not aligned");
      return true;
   }
   if (kind != LCO_INDEX_TEMP)
      return lco_ra_error(ctx, error, error_size,
                          "source group must use temporaries or fixed registers");

   for (unsigned i = 0; i < count; ++i) {
      if (sources[i].kind != LCO_INDEX_TEMP ||
          sources[i].reg_class != reg_class)
         return lco_ra_error(ctx, error, error_size,
                             "invalid temporary source group");
   }

   struct lco_reg_pool *pool = lco_pool_for_class(pools, reg_class);
   if (assignments[sources[0].value].valid) {
      /* The group was materialized by an earlier consecutive definition
       * group; verify the assignment satisfies the packed layout. */
      const uint32_t base = assignments[sources[0].value].reg;
      if (base % alignment)
         return lco_ra_error(ctx, error, error_size,
                             "source group is not aligned");
      for (unsigned i = 0; i < count; ++i) {
         if (!assignments[sources[i].value].valid ||
             assignments[sources[i].value].reg_class != reg_class ||
             assignments[sources[i].value].reg != base + i ||
             !remaining_uses[sources[i].value])
            return lco_ra_error(ctx, error, error_size,
                                "source group temporaries are not consecutive");
      }
      for (unsigned i = 0; i < count; ++i) {
         const uint32_t temp = sources[i].value;
         sources[i].kind = LCO_INDEX_FIXED;
         sources[i].value = base + i;
         if (!--remaining_uses[temp] &&
             lco_ra_release_allowed(ctx, pinned, temp))
            release[(*release_count)++] = temp;
      }
      return true;
   }

   uint32_t base;
   lco_ra_set_group_end(ctx, sources, count);
   if (!pool ||
       !lco_pool_allocate_consecutive(ctx, pool, count, alignment, &base, error,
                                      error_size))
      return false;

   for (unsigned i = 0; i < count; ++i) {
      const uint32_t temp = sources[i].value;
      assignments[temp] = (struct lco_assignment){
         .valid = true,
         .reg_class = reg_class,
         .reg = base + i,
      };
      sources[i].kind = LCO_INDEX_FIXED;
      sources[i].value = base + i;
      if (!--remaining_uses[temp] &&
          lco_ra_release_allowed(ctx, pinned, temp))
         release[(*release_count)++] = temp;
   }
   return true;
}


static bool
lco_release_temporary(struct lco_ra_context *ctx, uint32_t temp,
                      struct lco_assignment *assignments,
                      struct lco_reg_pool pools[3], char *error,
                      size_t error_size);

static bool
lco_assign_definition(struct lco_ra_context *ctx, struct lco_index *index,
                      struct lco_assignment *assignments,
                      size_t *remaining_uses, const bool *pinned,
                      struct lco_reg_pool pools[3], uint32_t *release,
                      unsigned *release_count, char *error, size_t error_size)
{
   if (index->kind != LCO_INDEX_TEMP)
      return true;

   const uint32_t temp = index->value;
   struct lco_assignment *assignment = &assignments[temp];
   /* A group member is allocated as part of its group.  The first definition
    * among the members claims the whole run, so the use site finds a
    * consecutive aligned window; later definitions of the other members see a
    * valid assignment and write their own register (the path below).  Without
    * this the members were assigned independently and the group check at the
    * use rejected the allocation. */
   const uint32_t ntemps = ctx->program ? ctx->program->next_temp : 0;
   /* A two-address or copy definition has its own placement rule - the value
    * must land where the instruction can read it - so a group window would be
    * wrong there (measured: "allocate a two-address atomic pair"). */
   const struct lco_opcode_info *cur =
      ctx->cur_opcode < LCO_OPCODE_COUNT ? &lco_opcode_infos[ctx->cur_opcode]
                                         : NULL;
   const bool own_placement =
      !cur || cur->two_address_src >= 0 || cur->is_value_copy ||
      cur->is_parallel_copy || cur->is_ssa_parallel_copy;
   if (ctx->group_lead && ntemps && temp < ntemps && !own_placement &&
       ctx->group_lead[temp] != UINT32_MAX) {
      const uint32_t lead = ctx->group_lead[temp];
      const unsigned size = ctx->group_size[lead];
      const unsigned align = ctx->group_align[lead];
      const bool any_assigned = lead < ntemps && assignments[lead].valid;
      if (!any_assigned) {
         struct lco_reg_pool *pool = lco_pool_for_class(pools, LCO_REG_VGPR);
         if (pool && size >= 2 && size <= LCO_MAX_SRCS) {
            uint32_t group_base = 0;
            if (lco_pool_allocate_consecutive(ctx, pool, size, align,
                                              &group_base, error, error_size)) {
               for (unsigned s = 0; s < size; ++s) {
                  const uint32_t member = lead + s;
                  if (member >= ntemps)
                     break;
                  assignments[member] = (struct lco_assignment){
                     .valid = true,
                     .reg_class = LCO_REG_VGPR,
                     .reg = group_base + s,
                  };
               }
               assignment->valid = true;
               index->kind = LCO_INDEX_FIXED;
               index->value = group_base;
               if (!remaining_uses[temp] &&
                   lco_ra_release_allowed(ctx, pinned, temp))
                  release[(*release_count)++] = temp;
               return true;
            }
         }
      }
   }
   if (ctx->preassigned && ctx->preassigned[temp]) {
      if (assignment->valid)
         return lco_ra_error(ctx, error, error_size,
                             "preassigned temporary t%u defined twice", temp);
      assignment->valid = true;
      assignment->reg_class = index->reg_class;
      assignment->reg = ctx->pre_reg[temp];
      index->kind = LCO_INDEX_FIXED;
      index->value = assignment->reg;
      return true;
   }
   if (assignment->valid) {
      /* A read assigned ahead of its definition (see lco_assign_phi_source
       * and lco_assign_flow_source): this definition writes that register. */
      if (ctx->phi_preassigned && ctx->phi_preassigned[temp]) {
         /* The preassigned slot came from a use of this temporary; a
          * definition in another register class would write the wrong file
          * under that slot's name. */
         if (assignment->reg_class != index->reg_class)
            return lco_ra_error(ctx, error, error_size,
                                "temporary t%u is preassigned in a different "
                                "register class", temp);
         index->kind = LCO_INDEX_FIXED;
         index->value = assignment->reg;
         return true;
      }
      const struct lco_opcode_info *info =
         ctx->cur_opcode < LCO_OPCODE_COUNT ? &lco_opcode_infos[ctx->cur_opcode]
                                            : NULL;
      if (!info || info->two_address_src >= 0 ||
          (!ctx->allow_mixed &&
           (info->is_value_copy || info->is_parallel_copy ||
            info->is_ssa_parallel_copy)))
         return lco_ra_error(ctx, error, error_size,
                             "temporary t%u assigned twice", temp);
      /* P1-2: a redefined value keeps one physical register so a use at the
       * merge reads whichever definition reached it.  Only reuse while the
       * slot has not been released and possibly handed to another value. */
      const bool held = !ctx->released || !ctx->released[temp];
      if (ctx->allow_mixed &&
          (info->is_value_copy || info->is_parallel_copy ||
           info->is_ssa_parallel_copy)) {
         if (!held)
            return lco_ra_error(ctx, error, error_size,
                                "copy redefinition of t%u after release",
                                temp);
         if (assignment->reg_class != index->reg_class)
            return lco_ra_error(ctx, error, error_size,
                                "copy redefinition of t%u changes class", temp);
         index->kind = LCO_INDEX_FIXED;
         index->value = assignment->reg;
         return true;
      }
      if (assignment->valid && held) {
         if (assignment->reg_class != index->reg_class)
            return lco_ra_error(ctx, error, error_size,
                                "redefinition of t%u changes register class",
                                temp);
         index->kind = LCO_INDEX_FIXED;
         index->value = assignment->reg;
         return true;
      }
      if (remaining_uses[temp])
         return lco_ra_error(ctx, error, error_size,
                             "redefinition of t%u after its lifetime ended",
                             temp);
      /* The old slot is already free and the new definition has no later
       * use; allocate a fresh (possibly dead) register below. */
      assignment->valid = false;
   }
   if (index->reg_class >= LCO_REG_CLASS_COUNT)
      return lco_ra_error(ctx, error, error_size,
                          "temporary t%u has invalid register class", temp);

   assignment->valid = true;
   assignment->reg_class = index->reg_class;
   if (index->reg_class == LCO_REG_SCC) {
      /* SCC is a single fixed system register at selector 0x80; it needs no
       * pool slot and is not part of either ordinary register file. */
      assignment->reg = 0x80;
   } else {
      struct lco_reg_pool *pool =
         lco_pool_for_class(pools, assignment->reg_class);
      lco_ra_set_temp_end(ctx, temp);
      if (pool &&
          !lco_pool_allocate(ctx, pool, &assignment->reg, error, error_size))
         return false;
   }

   if (ctx->debug_lm && assignment->reg_class == LCO_REG_LANE_MASK)
      fprintf(stderr, "LCO_LM DEF    t%u -> s%u  at bb%zu/%zu remaining=%zu\n",
              temp, assignment->reg, ctx->cur_block, ctx->cur_index,
              remaining_uses[temp]);
   index->kind = LCO_INDEX_FIXED;
   index->value = assignment->reg;
   if (!remaining_uses[temp] &&
       lco_ra_release_allowed(ctx, pinned, temp))
      release[(*release_count)++] = temp;
   return true;
}


static bool
lco_assign_definition_group(struct lco_ra_context *ctx, struct lco_index *defs, unsigned count,
                            unsigned alignment,
                            struct lco_assignment *assignments,
                            size_t *remaining_uses, const bool *pinned,
                            struct lco_reg_pool pools[3], uint32_t *release,
                            unsigned *release_count, char *error,
                            size_t error_size)
{
   if (!count)
      return lco_ra_error(ctx, error, error_size, "empty definition group");
   if (!alignment || (alignment & (alignment - 1)))
      return lco_ra_error(ctx, error, error_size,
                          "invalid definition group alignment");

   const enum lco_index_kind kind = defs[0].kind;
   const enum lco_reg_class reg_class = defs[0].reg_class;
   if (kind == LCO_INDEX_FIXED) {
      for (unsigned i = 0; i < count; ++i) {
         if (defs[i].kind != LCO_INDEX_FIXED ||
             defs[i].reg_class != reg_class ||
             defs[i].value != defs[0].value + i)
            return lco_ra_error(ctx, error, error_size,
                                "fixed definition group is not consecutive");
      }
      if (defs[0].value % alignment)
         return lco_ra_error(ctx, error, error_size,
                             "fixed definition group is not aligned");
      return true;
   }
   if (kind != LCO_INDEX_TEMP)
      return lco_ra_error(ctx, error, error_size,
                          "definition group must use temporaries or fixed registers");

   for (unsigned i = 0; i < count; ++i) {
      if (defs[i].kind != LCO_INDEX_TEMP ||
          defs[i].reg_class != reg_class ||
          assignments[defs[i].value].valid)
         return lco_ra_error(ctx, error, error_size,
                             "invalid temporary definition group");
   }

   struct lco_reg_pool *pool = lco_pool_for_class(pools, reg_class);
   uint32_t base;
   lco_ra_set_group_end(ctx, defs, count);
   if (!pool ||
       !lco_pool_allocate_consecutive(ctx, pool, count, alignment, &base, error,
                                      error_size))
      return false;

   for (unsigned i = 0; i < count; ++i) {
      const uint32_t temp = defs[i].value;
      assignments[temp] = (struct lco_assignment){
         .valid = true,
         .reg_class = reg_class,
         .reg = base + i,
      };
      defs[i].kind = LCO_INDEX_FIXED;
      defs[i].value = base + i;
      if (!remaining_uses[temp] &&
          lco_ra_release_allowed(ctx, pinned, temp))
         release[(*release_count)++] = temp;
   }
   return true;
}


static bool
lco_release_temporary(struct lco_ra_context *ctx, uint32_t temp, struct lco_assignment *assignments,
                      struct lco_reg_pool pools[3], char *error,
                      size_t error_size)
{
   const struct lco_assignment assignment = assignments[temp];
   if (ctx->preassigned && ctx->preassigned[temp]) {
      /* The slot was reserved before the walk and may be shared with another
       * preassigned value at a disjoint interval; the dynamic pool must never
       * get it back. */
      if (ctx->released && ctx->program && temp < ctx->program->next_temp)
         ctx->released[temp] = true;
      return true;
   }
   struct lco_reg_pool *pool =
      lco_pool_for_class(pools, assignment.reg_class);
   if (!pool)
      return true;
   if (assignment.reg < pool->base ||
       assignment.reg - pool->base >= pool->capacity ||
       !pool->used[assignment.reg - pool->base])
      return lco_ra_error(ctx, error, error_size,
                          "temporary t%u has invalid register lifetime", temp);

   if (ctx->debug_lm && assignment.reg_class == LCO_REG_LANE_MASK)
      fprintf(stderr, "LCO_LM release t%u (s%u) at bb%zu/%zu\n", temp,
              assignment.reg, ctx->cur_block, ctx->cur_index);
   pool->used[assignment.reg - pool->base] = false;
   /* P2-2: the deferred-release bucket must not hand the same slot back twice
    * when the last use and the end of the pin interval fall in one block. */
   if (ctx->released && ctx->program && temp < ctx->program->next_temp)
      ctx->released[temp] = true;
   return true;
}


bool
lco_block_insert_at(struct lco_block *block, size_t at,
                    struct lco_instr *instr)
{
   if (at > block->instruction_count)
      return false;
   if (block->instruction_count == block->instruction_capacity) {
      const size_t capacity =
         block->instruction_capacity ? block->instruction_capacity * 2 : 8;
      struct lco_instr **instructions =
         lco_realloc(block->instructions, capacity * sizeof(*instructions));
      if (!instructions)
         return false;
      block->instructions = instructions;
      block->instruction_capacity = capacity;
   }
   memmove(&block->instructions[at + 1], &block->instructions[at],
           (block->instruction_count - at) * sizeof(*block->instructions));
   block->instructions[at] = instr;
   ++block->instruction_count;
   return true;
}


/* Compare/lane-mask results are ordinary scalar registers, so their
 * allocation window must stay clear of the slots the stage writes with fixed
 * indices.  The geometry emit path writes its per-emit SIO1 stream-window
 * selector into s0/s1 immediately before every EmitVertex, uses s2 as scratch
 * and s11 as a save slot, and the graphics ABI roots occupy s4-s7.  Geometry
 * therefore gets a wider window so its lane masks still have slots left after
 * those are blocked; the other stages have no fixed low-SGPR writes and keep
 * the original four-slot s0-s3 window. */
static uint32_t
lco_lane_mask_window(const struct lco_program *program)
{
   if (program->stage == MESA_SHADER_GEOMETRY)
      return LCO_ABI_LANE_MASK_WINDOW;
   /* The compute ABI pins the kernarg pointer in s6/s7 and the workgroup id
    * in s11/s12/s13 but leaves s0-s5 and s8-s10 free.  Those registers are
    * hardware-provided: the vendor's kernel descriptor reports the ordinary
    * next_free_sgpr (8 in the measured capture) even though group ids live at
    * s11, so num_sgprs deliberately stays the ordinary high-water and the
    * launch carrier does not add this window (loongvk_kd.c).  The pool must
    * still never hand the window out; the reserves above do that.  A
    * four-slot window is an LCO convention, not a hardware limit:
    * subgroupor_bvec3 needs seven live at once, and the vendor backend writes
    * compare results across the ordinary scalar file (s1-s23). */
   if (program->stage == MESA_SHADER_COMPUTE)
      return LCO_ABI_CS_GROUP_ID_SGPR;
   return 4;
}


/* Slots the pool can really hand out: geometry pins the emit path's eight
 * fixed scalars inside its twelve-slot window, compute only the kernarg pair.
 * The spill pass must agree with the allocator on this number. */
uint32_t
lco_lane_mask_capacity(const struct lco_program *program)
{
   uint32_t capacity;
   if (program->stage == MESA_SHADER_COMPUTE)
      capacity = LCO_ABI_CS_GROUP_ID_SGPR - 2;
   else
      capacity = 4;
   /* Debug probe (P0-R10): the shrink arrives through the compile options so
    * it can be limited to one shader; reading the environment here made the
    * driver's own internal shaders shrink too and broke device creation.  It
    * only ever lowers the window, so it cannot hide pressure. */
   if (program->mask_window_shrink) {
      const uint32_t shrink = program->mask_window_shrink;
      capacity = shrink < capacity ? capacity - shrink : 1;
   }
   return capacity;
}


/* A1 fallback: the original block-index approximation of a back edge (a
 * branch that targets an earlier block).  Used only when the control-flow
 * graph cannot be resolved. */
static void
lco_ra_pin_loop_carried_by_index(const struct lco_program *program,
                                 const uint32_t *definition_block,
                                 bool *pinned)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      if (!block->instruction_count)
         continue;
      const struct lco_instr *tail =
         block->instructions[block->instruction_count - 1];
      uint32_t target = UINT32_MAX;
      if (tail->opcode == LCO_OPCODE_B && tail->num_srcs)
         target = tail->srcs[0].value;
      else if ((tail->opcode == LCO_OPCODE_CB ||
                tail->opcode == LCO_OPCODE_CZB) &&
               tail->num_srcs >= 2)
         target = tail->srcs[1].value;
      if (target == UINT32_MAX || target > b ||
          target >= program->block_count)
         continue;
      for (size_t u = target; u <= b; ++u) {
         const struct lco_block *use_block = program->blocks[u];
         for (size_t i = 0; i < use_block->instruction_count; ++i) {
            const struct lco_instr *instr = use_block->instructions[i];
            for (unsigned s = 0; s < instr->num_srcs; ++s) {
               const struct lco_index src = instr->srcs[s];
               if (src.kind != LCO_INDEX_TEMP ||
                   src.value >= program->next_temp)
                  continue;
               if (definition_block[src.value] < target)
                  pinned[src.value] = true;
            }
         }
      }
   }
}



/* Two-address instructions (v_mac_f32 and friends) require their tied source
 * to be a single-use temporary: the allocator reuses that temporary's own
 * register as the destination, because the hardware's addend *is* the
 * destination register.  A value with another consumer, or one whose lifetime
 * spans a block (the loop-carried pinning in lco_ra_pin_loop_carried_by_index
 * marks exactly those), cannot be clobbered in place, and the allocator can
 * only report that as a hard error:
 *
 *    dEQP-VK.geometry.basic.output_vary_by_{attribute,texture,uniform}_instancing
 *    failed with VK_ERROR_UNKNOWN, "two-address operands require compatible
 *    single-use temporaries (src-pinned src=74 uses=1 def=106)".
 *
 * Give the allocator a temporary it may reuse instead: copy the tied source
 * into a fresh temporary immediately before the instruction and tie that.  The
 * pass is idempotent, because the copy it inserts is defined in the same block
 * and read exactly once, so a later run (the spill rounds re-run allocation)
 * leaves it alone. */
/* The copy in front of a two-address instruction exists only to give the
 * allocator a temporary it may tie to the destination.  A source that dies at
 * this instruction can keep its own register: the tie check only needs the
 * remaining use count to be one here.  The old test copied any multi-use
 * source, so an addend read earlier in the block left a v_mov in front of
 * every accumulation.  A source referenced twice in this instruction still
 * needs the copy (the tie needs a single reference). */
static bool
lco_ra_tied_source_dies_here(const struct lco_live_intervals *intervals,
                             const struct lco_instr *instr,
                             struct lco_index alias, size_t b, size_t i)
{
   if (intervals->use_count[alias.value] <= 1)
      return true;
   if (lco_flag_enabled(LCO_FLAG_RA_KILL_TIE_DISABLE))
      return false;
   if (intervals->last_use_block[alias.value] != (uint32_t)b ||
       intervals->last_use_instr[alias.value] != (uint32_t)i)
      return false;
   unsigned refs = 0;
   for (unsigned s = 0; s < instr->num_srcs; ++s)
      if (instr->srcs[s].kind == LCO_INDEX_TEMP &&
          instr->srcs[s].value == alias.value)
         ++refs;
   return refs == 1;
}

static bool
lco_ra_materialize_tied_sources(struct lco_program *program,
                                const struct lco_live_intervals *intervals,
                                char *error, size_t error_size)
{
   const size_t ntemps = program->next_temp;
   if (!ntemps || !program->block_count)
      return true;

   bool ok = true;
   for (size_t b = 0; ok && b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      const size_t count = block->instruction_count;
      /* Count the copies this block needs.  Inserting each one with
       * lco_block_insert_at() shifted the rest of the block, so an unrolled
       * block with hundreds of tied sources was quadratic (measured: 1.5 /
       * 4.2 / 13.6 ms for 1000 / 2000 / 4000 v_mac sharing one addend).  The
       * new array is built in one pass instead. */
      size_t extra = 0;
      for (size_t i = 0; i < count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         if (info->two_address_src < 0)
            continue;
         const unsigned tied_count =
            info->def_group_size ? info->def_group_size : 1;
         for (unsigned tied = 0; tied < tied_count; ++tied) {
            const struct lco_index alias =
               instr->srcs[info->two_address_src + tied];
            if (alias.kind != LCO_INDEX_TEMP || alias.value >= ntemps)
               continue;
            const bool spans_blocks =
               intervals->multi_block_def[alias.value] ||
               intervals->def_block[alias.value] != (uint32_t)b;
            if (lco_ra_tied_source_dies_here(intervals, instr, alias, b, i) &&
                !spans_blocks)
               continue;
            ++extra;
         }
      }
      if (!extra)
         continue;
      struct lco_instr **out = malloc((count + extra) * sizeof(*out));
      if (!out) {
         ok = false;
         break;
      }
      size_t w = 0;
      for (size_t i = 0; ok && i < count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         if (info->two_address_src < 0) {
            out[w++] = instr;
            continue;
         }
         const unsigned tied_count =
            info->def_group_size ? info->def_group_size : 1;
         struct lco_instr *made[LCO_MAX_DEF_GROUP_SIZE];
         struct lco_index carriers[LCO_MAX_DEF_GROUP_SIZE];
         unsigned made_tied[LCO_MAX_DEF_GROUP_SIZE];
         unsigned made_count = 0;
         for (unsigned tied = 0; tied < tied_count; ++tied) {
            const struct lco_index alias =
               instr->srcs[info->two_address_src + tied];
            if (alias.kind != LCO_INDEX_TEMP || alias.value >= ntemps)
               continue;
            const bool spans_blocks =
               intervals->multi_block_def[alias.value] ||
               intervals->def_block[alias.value] != (uint32_t)b;
            if (lco_ra_tied_source_dies_here(intervals, instr, alias, b, i) &&
                !spans_blocks)
               continue;
            const struct lco_index carrier =
               lco_temp(program, alias.reg_class);
            /* The two scalar two-address opcodes (S_BITSET0/1_B32) tie an SGPR
             * source, so their copy has to be a scalar move: an unconditional
             * V_MOV_B32 would build a VGPR-form instruction with a scalar
             * source and only fail after RA. */
            const enum lco_opcode move_op =
               alias.reg_class == LCO_REG_SGPR ? LCO_OPCODE_S_MOV_B32
                                               : LCO_OPCODE_V_MOV_B32;
            struct lco_instr *copy = lco_instr_create(move_op);
            if (carrier.kind != LCO_INDEX_TEMP || !copy ||
                !lco_instr_set_def(copy, 0, carrier) ||
                !lco_instr_set_src(copy, 0, alias)) {
               free(copy);
               ok = false;
               break;
            }
            made[made_count] = copy;
            carriers[made_count] = carrier;
            made_tied[made_count] = tied;
            ++made_count;
         }
         if (!ok) {
            for (unsigned k = 0; k < made_count; ++k)
               free(made[k]);
            break;
         }
         /* Each copy used to be inserted at the instruction's own position,
          * so the last tied source's copy ended up first; keep that order so
          * the emitted code words do not move. */
         for (unsigned k = made_count; k-- > 0;)
            out[w++] = made[k];
         out[w++] = instr;
         for (unsigned k = 0; k < made_count; ++k)
            instr->srcs[info->two_address_src + made_tied[k]] = carriers[k];
      }
      if (!ok) {
         free(out);
         break;
      }
      free(block->instructions);
      block->instructions = out;
      block->instruction_count = w;
      block->instruction_capacity = count + extra;
   }
   return ok;
}



/* The allocation, pinning, pool setup, per-instruction diagnostics and failure
 * report of lco_assign_registers were split into these functions so the walk
 * itself stays under 400 lines; the code is moved verbatim (P1-CLN-05). */


/* Allocate the per-temporary tables the walk needs. */
static bool
lco_ra_allocate_state(struct lco_ra_context *ctx, struct lco_program *program,
                      unsigned **ra_def_opcode, unsigned **ra_def_instr,
                      struct lco_assignment **assignments,
                      size_t **remaining_uses, bool **pinned, char *error,
                      size_t error_size)
{
   *ra_def_opcode = calloc(program->next_temp, sizeof(**ra_def_opcode));
   ctx->phi_preassigned = calloc(program->next_temp,
                                 sizeof(*ctx->phi_preassigned));
   *ra_def_instr = calloc(program->next_temp, sizeof(**ra_def_instr));
   *assignments = calloc(program->next_temp, sizeof(**assignments));
   *remaining_uses = calloc(program->next_temp, sizeof(**remaining_uses));
   *pinned = calloc(program->next_temp, sizeof(**pinned));
   /* Every table is dereferenced by the walk; a partial allocation must fail
    * here rather than leave a NULL to crash on the first temporary.  The
    * pin-interval state is allocated by the pin pass only when the program
    * actually carries a value (P2-2), so a shader without loops pays nothing
    * and keeps the historical allocation pattern byte for byte. */
   if (program->next_temp &&
       (!*ra_def_opcode || !ctx->phi_preassigned || !*ra_def_instr ||
        !*assignments || !*remaining_uses || !*pinned)) {
      free(*assignments);
      free(*remaining_uses);
      free(*pinned);
      free(*ra_def_opcode);
      free(*ra_def_instr);
      free(ctx->phi_preassigned);
      *assignments = NULL;
      *remaining_uses = NULL;
      *pinned = NULL;
      *ra_def_opcode = NULL;
      *ra_def_instr = NULL;
      ctx->phi_preassigned = NULL;
      ctx->program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return lco_ra_error(ctx, error, error_size, "out of memory");
   }
   return true;
}


/* Pin the temporaries whose value has to survive a loop back edge, and the
 * implicit tail words of a pinned descriptor tuple. */
static bool
lco_ra_pin_registers(struct lco_ra_context *ctx, struct lco_program *program,
                     const struct lco_live_intervals *intervals,
                     const struct lco_liveness *live, bool *pinned,
                     char *error, size_t error_size)
{
   /* Two kinds of temporaries need their physical register pinned for the
    * whole program:
    * 1. Loop-carried phi values are copied once per predecessor, so they
    *    are defined by p_copy/p_parallelcopy in more than one block, and
    *    their ordinary linear remaining-use counts bottom out on the first
    *    pass through the loop.
    * 2. A value defined before a loop back-edge target and used inside the
    *    loop is read again on every iteration without being redefined.  The
    *    inner-loop shift_count load (def BB4, use BB5, back edge BB8->BB5)
    *    is the canonical case: linear RA released its SGPR after the first
    *    comparison and reused it for the loop counter, truncating the loop.
    *    Back-edges branch to an earlier (or same) block index in the
    *    original NIR order. */
   /* History: this pass used to also count p_copy definitions per temporary
    * (parallel_defs) and pin any temporary with more than one, on the theory
    * that a loop-carried phi is copied once per predecessor.  It pinned far too
    * much: pinning means "never release the slot for the whole program" (every
    * release site tests !pinned[temp]) and the lane-mask file has only four
    * registers - p0..p3, u-l-i-g docs/gpu/isa/operands.md - so one extra pin is
    * fatal.  Measured:
    * dEQP-VK.compute.pipeline.workgroup_memory_explicit_layout
    * .zero.u8vec4_array_to_uint16_t_float_array_1 gives masks %2..%8 two p_copy
    * definitions each on a shader with no back edge at all (32 forward-only
    * blocks), and all seven were pinned forever against that four-slot file; the
    * spill pass reported "peak 3" while the allocator still failed because the
    * two used different release rules.  The counter is gone; loop-carried
    * values are decided only by the back-edge rule below. */
   for (uint32_t temp = 0; temp < program->next_temp; ++temp)
      pinned[temp] = false;

   /* A1: a back edge is an edge into a block that dominates its source, and
    * the loop body is what the header dominates.  A value defined outside the
    * body and used inside is re-read every iteration, so it must be pinned.
    * The dominator tree replaces the "branch to an earlier index" guess; a
    * graph that cannot be resolved is a compile failure, not a fallback.
    *
    * The rule itself lives in lco_cfg_use_is_loop_carried() and is summarized
    * for every temporary by lco_program_mark_loop_carried(), so the lane-mask
    * spiller, which has to predict this answer, cannot drift from it
    * (F-ARCH-9). */
   /* Ask the all-temporaries analysis once.  It answers the same question as
    * the per-use query for every temporary, in O(B+E+I); the per-use form
    * scans every block and edge for every use and was 82.9 ms of the 84.2 ms
    * RA on the review's 591-block shader.  The per-use query stays as the
    * specification and the test oracle, but it is not a runtime fallback: it
    * cannot reproduce the interval table below, so using it after a failed
    * summary allocation would silently allocate with whole-program lifetimes.
    * Measured on the streamout kernel: the injected failure of the summary's
    * own array still compiled, with different bytes.  The summary refuses only
    * on allocation or on a CFG the validator already rejects, so a refusal is
    * a hard failure here. */
   bool *carried = NULL;
   if (program->next_temp) {
      carried = calloc(program->next_temp, sizeof(*carried));
      if (!carried) {
         ctx->program->failure = LCO_FAILURE_OUT_OF_MEMORY;
         return lco_ra_error(ctx, error, error_size, "out of memory");
      }
      if (!lco_program_mark_loop_carried(program, intervals->def_block,
                                         carried, NULL)) {
         free(carried);
         if (error && error_size)
            snprintf(error, error_size,
                     "out of memory building the loop-carried pin graph");
         program->failure = LCO_FAILURE_OUT_OF_MEMORY;
         return false;
      }
   }

   bool any_carried = false;
   for (uint32_t t = 0; t < program->next_temp; ++t)
      if (carried[t]) {
         any_carried = true;
         break;
      }
   /* P2-2: only a program that actually carries a value needs the interval
    * tables, and only then is a second pass worth running.  A shader with no
    * carried value keeps the historical allocation pattern exactly (no extra
    * heap blocks), which also keeps its generated code byte-identical. */
   if (any_carried) {
      ctx->pin_end = malloc(program->next_temp * sizeof(*ctx->pin_end));
      ctx->released = calloc(program->next_temp, sizeof(*ctx->released));
      if (!ctx->pin_end || !ctx->released) {
         free(carried);
         ctx->program->failure = LCO_FAILURE_OUT_OF_MEMORY;
         return lco_ra_error(ctx, error, error_size, "out of memory");
      }
      for (uint32_t t = 0; t < program->next_temp; ++t)
         ctx->pin_end[t] = UINT32_MAX;
      if (!lco_program_mark_loop_carried(program, intervals->def_block,
                                         carried, ctx->pin_end)) {
         /* Dropping to whole-program lifetimes here would be the same silent
          * difference as the fallback above, only later in the pass. */
         free(carried);
         if (error && error_size)
            snprintf(error, error_size,
                     "out of memory building the loop-carried pin intervals");
         program->failure = LCO_FAILURE_OUT_OF_MEMORY;
         return false;
      }
   }

   if (carried) {
      for (size_t u = 0; u < program->block_count; ++u) {
         const struct lco_block *use_block = program->blocks[u];
         for (size_t i = 0; i < use_block->instruction_count; ++i) {
            const struct lco_instr *instr = use_block->instructions[i];
            for (unsigned si = 0; si < instr->num_srcs; ++si) {
               const struct lco_index src = instr->srcs[si];
               if (src.kind != LCO_INDEX_TEMP ||
                   src.value >= program->next_temp ||
                   !carried[src.value])
                  continue;
               if (ctx->debug_mask && !pinned[src.value] &&
                   src.reg_class == LCO_REG_LANE_MASK)
                  fprintf(stderr,
                          "loongvk: ra pin t%u use b%zu/%zu def b%u program=%p\n",
                          src.value, u, i, intervals->def_block[src.value],
                          (void *)program);
               pinned[src.value] = true;
            }
         }
      }
   }
   free(carried);

   /* Layout order need not follow execution order, even outside loops.  A
    * value's last textual read may precede a block that passes it to that
    * reader.  Keep its register through every such live-out block. */
   for (size_t b = 0; b < live->block_count; ++b) {
      for (size_t w = 0; w < live->words; ++w) {
         uint64_t bits = live->live_out[b * live->words + w];
         while (bits) {
            const uint32_t t = 64 * w + u_bit_scan64(&bits);
            if (intervals->last_use_block[t] == UINT32_MAX ||
                intervals->last_use_block[t] > b)
               continue;
            if (!ctx->pin_end) {
               ctx->pin_end = malloc(program->next_temp * sizeof(*ctx->pin_end));
               ctx->released = calloc(program->next_temp, sizeof(*ctx->released));
               if (!ctx->pin_end || !ctx->released) {
                  program->failure = LCO_FAILURE_OUT_OF_MEMORY;
                  return lco_ra_error(ctx, error, error_size, "out of memory");
               }
               for (uint32_t i = 0; i < program->next_temp; ++i)
                  ctx->pin_end[i] = UINT32_MAX;
            }
            pinned[t] = true;
            if (ctx->pin_end[t] == UINT32_MAX || ctx->pin_end[t] < b)
               ctx->pin_end[t] = b;
         }
      }
   }

   bool success = true;

   /* A descriptor base pinned across a loop represents the complete tuple;
    * its implicit tail words must follow the same lifetime. */
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            const struct lco_index base = instr->srcs[s];
            const unsigned width = lco_descriptor_width(instr, s);
            if (width <= 1 || base.kind != LCO_INDEX_TEMP ||
                base.value >= program->next_temp || !pinned[base.value])
               continue;
            if (program->next_temp < width ||
                base.value > program->next_temp - width) {
               success = lco_ra_error(ctx, error, error_size,
                                      "invalid pinned descriptor tuple");
               break;
            }
            for (unsigned tail = 1; tail < width; ++tail) {
               pinned[base.value + tail] = true;
               /* The tuple lives exactly as long as its base. */
               if (ctx->pin_end && ctx->pin_end[base.value] != UINT32_MAX &&
                   (ctx->pin_end[base.value + tail] == UINT32_MAX ||
                    ctx->pin_end[base.value] >
                       ctx->pin_end[base.value + tail]))
                  ctx->pin_end[base.value + tail] = ctx->pin_end[base.value];
            }
         }
         if (!success)
            break;
      }
      if (!success)
         break;
   }

   /* P2-2: bucket the pinned temporaries by the block whose end releases them,
    * so the walk frees a whole interval in O(1) per block.  A pinned value
    * with no interval is not bucketed and keeps the old whole-program
    * lifetime; that shape comes from the CFG, not from memory pressure. */
   if (success && ctx->pin_end && program->block_count && program->next_temp) {
      ctx->pin_head = malloc(program->block_count * sizeof(*ctx->pin_head));
      ctx->pin_next = malloc(program->next_temp * sizeof(*ctx->pin_next));
      if (!ctx->pin_head || !ctx->pin_next) {
         ctx->program->failure = LCO_FAILURE_OUT_OF_MEMORY;
         success = lco_ra_error(ctx, error, error_size, "out of memory");
      } else {
         for (size_t b = 0; b < program->block_count; ++b)
            ctx->pin_head[b] = UINT32_MAX;
         for (uint32_t t = 0; t < program->next_temp; ++t) {
            ctx->pin_next[t] = UINT32_MAX;
            const uint32_t end = ctx->pin_end[t];
            if (!pinned[t] || end == UINT32_MAX || end >= program->block_count)
               continue;
            ctx->pin_next[t] = ctx->pin_head[end];
            ctx->pin_head[end] = t;
         }
      }
   }
   return success;
}


/* Build the three register pools and reserve the driver-provided / fixed
 * windows they must not hand out. */
static bool
lco_ra_init_pools(struct lco_ra_context *ctx, struct lco_program *program,
                  size_t *remaining_uses, struct lco_reg_pool pools[3],
                  bool success, char *error, size_t error_size)
{
   struct lco_reg_pool init[3] = {
      {
         .limit = LCO_ABI_ORDINARY_SGPR_COUNT,
         .name = "SGPR",
         .reg_class = LCO_REG_SGPR,
      },
      {
         .limit = LCO_ABI_VISIBLE_VGPR_COUNT,
         .name = "VGPR",
         .reg_class = LCO_REG_VGPR,
      },
      {
         /* The compare/lane-mask results live in the ordinary SGPR window,
          * NOT the 0x7c-0x7f predicate/exec-mask space.  A v_cmp writing to
          * the 0x7c space overwrites the hardware active-mask register: on
          * the vertex stage a compare that produces 0 (all-false) then
          * deactivates the wave and the draw silently drops.  The closed
          * LGC writes compare results to ordinary scalar registers (s1-s23)
          * and the S5 probes read them back from s8, so the lane-mask pool
          * allocates from s0-s3.  The SGPR pool reserves s0-s3 below so the
          * two pools cannot alias the same physical register. */
         .limit = lco_lane_mask_window(program),
         .base = 0,
         .name = "lane mask",
         .reg_class = LCO_REG_LANE_MASK,
      },
   };
   pools[0] = init[0];
   pools[1] = init[1];
   pools[2] = init[2];
   /* The lane-mask pool hands out ordinary scalar registers, so it must not
    * give out a slot that the geometry stage writes with a fixed index: the
    * emit path writes its per-emit SIO1 stream-window selector into s0/s1
    * before every EmitVertex and keeps a save slot in s11, and the graphics
    * ABI roots occupy s4-s7.  A compare result allocated over one of those is
    * clobbered by that write, the emit lands in the wrong SIO1 window, and
    * only the first emitted vertices rasterize (the transform-feedback
    * records stay correct because they use another address path).
    * reserve_low keeps the slots out of num_sgprs, matching how the
    * driver-provided ABI window is already accounted. */
   if (success && lco_program_uses_lane_masks(program) &&
       program->stage == MESA_SHADER_GEOMETRY) {
      static const uint32_t gs_fixed[] = {0, 1, 2, 4, 5, 6, 7, 11};
      for (unsigned i = 0; i < ARRAY_SIZE(gs_fixed); ++i) {
         if (!lco_pool_reserve(ctx, &pools[2], gs_fixed[i], error, error_size) ||
             !lco_pool_reserve_low(ctx, &pools[0], gs_fixed[i], error,
                                   error_size)) {
            success = false;
            break;
         }
      }
   }
   if (success && program->stage == MESA_SHADER_COMPUTE) {
      /* Hardware-provided compute registers, NOT allocatable:
       *   - the kernarg pointer arrives in s[6:7] (the .kd flags enable
       *     en_sgpr_kernarg_ptr); the implicit-argument block is addressed
       *     relative to it,
       *   - workgroup id x/y/z arrive in the SGPRs immediately after the
       *     kernel's own scalar registers (measured s11/s12/s13; see
       *     LCO_ABI_CS_GROUP_ID_SGPR and
       *     analysis/lacm/lggpu-abi/README.md section 13),
       *   - local invocation id x/y/z arrive per-lane in v0/v1/v2.
       * reserve_low keeps them out of num_sgprs/num_vgprs, matching how the
       * driver-provided graphics ABI window is already accounted.  Without
       * this an ordinary temporary could be handed one of these and be
       * clobbered by the hardware. */
      for (uint32_t reg = 0; reg < 2 && success; ++reg) {
         success = lco_pool_reserve_low(ctx, 
            &pools[0], LCO_ABI_CS_KERNARG_SGPR_LO + reg, error, error_size);
         /* The widened compute lane-mask window spans s0-s10, so pin the
          * kernarg pair there too or a compare result could land on it. */
         if (success)
            success = lco_pool_reserve_low(ctx, &pools[2],
               LCO_ABI_CS_KERNARG_SGPR_LO + reg, error, error_size);
      }
      for (uint32_t reg = 0; reg < 3 && success; ++reg) {
         success = lco_pool_reserve_low(ctx, 
            &pools[0], LCO_ABI_CS_GROUP_ID_SGPR + reg, error, error_size);
         if (success)
            success = lco_pool_reserve_low(ctx, &pools[1], reg, error, error_size);
      }
   }
   if (success && program->stage == MESA_SHADER_COMPUTE &&
       lco_program_uses_dp4a(program)) {
      /* The packed dot product carries an extra scalar selector in
       * LO[23:16] that the hardware adds to its result, and template 0 names
       * s0 (u-l-i-g docs/gpu/isa/operands.md).  The entry sets s0 to zero
       * (lco_emit_entry_setup), so neither pool may hand the slot out: the
       * ordinary pool would overwrite it with a temporary, and the lane-mask
       * pool - which allocates ordinary scalar registers from s0 - would put
       * a compare result there, which is exactly how the compute prelude used
       * to add 0x000b0000 to every dot product (review N11).  Counting s0 in
       * num_sgprs is deliberate: the shader does write it. */
      success = lco_pool_reserve(ctx, &pools[0], 0, error, error_size) &&
                lco_pool_reserve_low(ctx, &pools[2], 0, error, error_size);
   }
   if (success)
      success = lco_collect_ra_requirements(ctx, 
         program, remaining_uses, pools, error, error_size);
   if (success) {
      /* Keep s0-s3 for the lane-mask pool (when the program has any
       * compare/lane-mask result) and keep the graphics ABI root window
       * (VS const s4-s7 + attribute s8-s11, FS const s4-s5 + resource
       * s6-s7) out of ordinary SGPR allocation.  These are driver
       * provided, so they do not count toward num_sgprs. */
      const bool lane_masks = lco_program_uses_lane_masks(program);
      const uint32_t lm_window = lco_lane_mask_window(program);
      const uint32_t reserved_top = lm_window > 12 ? lm_window : 12;
      for (uint32_t reg = 0; reg < reserved_top; ++reg) {
         /* SSBO descriptors are addressed through the same constant root
          * (s4/s5) as UBOs: lco_load_ssbo_descriptor_dynamic() adds
          * LCO_ABI_CONST_ROOT_LO to the table offset.  A shader that uses only
          * SSBOs (no UBO, no texture, a vertex shader with no vertex inputs)
          * therefore still has to keep s4-s7 out of ordinary allocation, or a
          * temporary can overwrite the descriptor base it is about to read. */
         if ((lane_masks && reg < lm_window) ||
             (program->stage == MESA_SHADER_VERTEX &&
              (program->uses_ubo || program->uses_ssbo ||
               program->uses_vertex_inputs)) ||
             ((program->stage == MESA_SHADER_FRAGMENT ||
               program->stage == MESA_SHADER_GEOMETRY) &&
              (program->uses_ubo || program->uses_ssbo ||
               program->uses_texture) && reg < 8)) {
            success = lco_pool_reserve_low(ctx, &pools[0], reg, error, error_size);
            if (!success)
               break;
         }
      }
   }
   return success;
}


/* LCO_DUMP_RA_MASK: which lane-mask temporaries still hold a slot here. */
static void
lco_ra_debug_live(struct lco_ra_context *ctx, const struct lco_program *program,
                  const struct lco_assignment *assignments,
                  const size_t *remaining_uses, const bool *pinned,
                  struct lco_reg_pool pools[3], const unsigned *ra_def_opcode)
{
   /* Diagnostic (LCO_DUMP_RA_MASK=1): the lane-mask temporaries that
    * still hold a slot at this instruction.  The spill pass sizes its
    * target from its own model, so printing the allocator's actual
    * live set shows where the two disagree. */
   if (ctx->debug_mask) {
      fprintf(stderr, "loongvk: ra mask live blk=%u instr=%u:",
              (unsigned)ctx->cur_block, (unsigned)ctx->cur_index);
      const struct lco_reg_pool *lm_pool =
         lco_pool_for_class(pools, LCO_REG_LANE_MASK);
      for (uint32_t t = 0; t < program->next_temp; ++t)
         if (assignments[t].valid &&
             assignments[t].reg_class == LCO_REG_LANE_MASK) {
            /* Only a slot the pool still marks used is held; a released
             * temporary keeps its assignment record. */
            bool held = false;
            if (lm_pool && assignments[t].reg >= lm_pool->base &&
                    assignments[t].reg - lm_pool->base < lm_pool->capacity)
               held = lm_pool->used[assignments[t].reg - lm_pool->base];
            fprintf(stderr, " t%u(%s,rem=%u,pin=%d,held=%d)", t,
                    ra_def_opcode && ra_def_opcode[t]
                       ? lco_opcode_infos[ra_def_opcode[t] - 1].name
                       : "?",
                    (unsigned)(remaining_uses ? remaining_uses[t] : 0),
                    pinned ? (int)pinned[t] : 0, (int)held);
         }
      for (unsigned p = 0; p < 3; ++p) {
         unsigned used = 0;
         for (size_t s = 0; s < pools[p].capacity; ++s)
            used += pools[p].used[s];
         if (used)
            fprintf(stderr, " [%s u=%u cap=%zu]", pools[p].name, used,
                    pools[p].capacity);
      }
      fprintf(stderr, "\n");
   }
}


/* After the releases: the LCO_DUMP_RA_MASK leak check, the LCO_DUMP_RA live
 * SGPR histogram and the per-class peak-live update. */
static void
lco_ra_debug_after_release(struct lco_ra_context *ctx,
                           const struct lco_program *program,
                           const struct lco_assignment *assignments,
                           const size_t *remaining_uses, const bool *pinned,
                           struct lco_reg_pool pools[3],
                           const unsigned *ra_def_opcode,
                           const unsigned *ra_def_instr,
                           unsigned ra_peak_live[LCO_REG_CLASS_COUNT],
                           bool success)
{
   /* Diagnostic (LCO_DUMP_RA_MASK=1): after the releases, a lane-mask
    * slot still marked used with no live holder is a slot the allocator
    * never freed. */
   if (ctx->debug_mask && success) {
      const struct lco_reg_pool *lm_pool =
         lco_pool_for_class(pools, LCO_REG_LANE_MASK);
      if (lm_pool) {
         for (size_t sl = 0; sl < lm_pool->capacity; ++sl) {
            if (!lm_pool->used[sl])
               continue;
            unsigned holders = 0, live_holders = 0;
            for (uint32_t t = 0; t < program->next_temp; ++t) {
               if (!assignments[t].valid ||
                   assignments[t].reg_class != LCO_REG_LANE_MASK ||
                   assignments[t].reg != lm_pool->base + sl)
                  continue;
               ++holders;
               if (remaining_uses[t] || pinned[t])
                  ++live_holders;
            }
            if (!live_holders)
               fprintf(stderr,
                       "loongvk: ra mask LEAK s%zu(holders=%u) at blk=%u"
                       " instr=%u\n",
                       lm_pool->base + sl, holders,
                       (unsigned)ctx->cur_block,
                       (unsigned)ctx->cur_index);
         }
      }
   }

   /* Attribution of the live scalar registers to their defining
    * opcodes; recorded at assignment time so register reuse cannot
    * misattribute it. */
   if (ctx->debug_ra && ra_def_opcode) {
      struct { const char *name; unsigned count; } hist[64];
      unsigned hist_count = 0, live_total = 0;
      for (uint32_t t = 0; t < program->next_temp; ++t) {
         if (!assignments[t].valid || !remaining_uses[t] ||
             assignments[t].reg_class != LCO_REG_SGPR)
            continue;
         live_total++;
         const char *name = ra_def_opcode[t]
                               ? lco_opcode_infos[ra_def_opcode[t] - 1].name
                               : "unknown";
         unsigned found = hist_count;
         for (unsigned h = 0; h < hist_count; ++h)
            if (!strcmp(hist[h].name, name)) {
               found = h;
               break;
            }
         if (found == hist_count && hist_count < 64) {
            hist[hist_count].name = name;
            hist[hist_count].count = 0;
            hist_count++;
         }
         if (found < 64)
            hist[found].count++;
      }
      if (ra_def_instr) {
         /* Four earliest definitions among the live scalars: a large
          * distance means the value is long-lived, a small one means a
          * burst of loads is what fills the file. */
         uint32_t top_t[4] = {UINT32_MAX, UINT32_MAX, UINT32_MAX,
                              UINT32_MAX};
         unsigned top_def[4] = {UINT32_MAX, UINT32_MAX, UINT32_MAX,
                                UINT32_MAX};
         for (uint32_t t = 0; t < program->next_temp; ++t) {
            if (!assignments[t].valid || !remaining_uses[t] ||
                assignments[t].reg_class != LCO_REG_SGPR)
               continue;
            const unsigned def = ra_def_instr[t] ? ra_def_instr[t] : 0;
            for (unsigned slot = 0; slot < 4; ++slot) {
               if (def >= top_def[slot])
                  continue;
               for (unsigned move = 3; move > slot; --move) {
                  top_def[move] = top_def[move - 1];
                  top_t[move] = top_t[move - 1];
               }
               top_def[slot] = def;
               top_t[slot] = t;
               break;
            }
         }
         for (unsigned slot = 0; slot < 4; ++slot) {
            if (top_t[slot] == UINT32_MAX)
               continue;
            fprintf(stderr,
                    "loongvk:   live t%u defined at instr %u (%zu instrs"
                    " before the failure), remaining=%zu\n",
                    top_t[slot], top_def[slot],
                    ctx->cur_index > top_def[slot]
                       ? ctx->cur_index - top_def[slot]
                       : 0,
                    remaining_uses[top_t[slot]]);
         }
      }
      fprintf(stderr, "loongvk: live SGPR %u (instr %zu) by opcode:",
              live_total, ctx->cur_index);
      for (unsigned h = 0; h < hist_count; ++h)
         if (hist[h].count)
            fprintf(stderr, " %s=%u", hist[h].name, hist[h].count);
      fprintf(stderr, "\n");
   }

   if (ctx->debug_ra) {
      unsigned live[LCO_REG_CLASS_COUNT] = {0};
      for (uint32_t t = 0; t < program->next_temp; ++t) {
         if (assignments[t].valid && remaining_uses[t] &&
             assignments[t].reg_class < LCO_REG_CLASS_COUNT)
            live[assignments[t].reg_class]++;
      }
      for (unsigned c = 0; c < LCO_REG_CLASS_COUNT; ++c) {
         if (live[c] > ra_peak_live[c])
            ra_peak_live[c] = live[c];
      }
   }
}


/* LCO_DUMP_RA=1 on failure: which values hold the exhausted file.  The walk
 * has already recorded the structured reason. */
static void
lco_ra_dump_failure(struct lco_ra_context *ctx, const struct lco_program *program,
                    const struct lco_assignment *assignments,
                    const size_t *remaining_uses, const bool *pinned,
                    struct lco_reg_pool pools[3],
                    const unsigned *ra_def_opcode,
                    const unsigned *ra_def_instr,
                    const unsigned ra_peak_live[LCO_REG_CLASS_COUNT],
                    const char *error)
{
      /* Which live values hold the exhausted file: report the peak live
       * count per class plus a histogram of the live SGPR/VGPR definitions
       * by opcode, so the pressure can be attributed to real data or to
       * values that could be rematerialised. */
      unsigned live[LCO_REG_CLASS_COUNT] = {0};
      unsigned hist[LCO_REG_CLASS_COUNT][8] = {{0}};
      for (uint32_t t = 0; t < program->next_temp; ++t) {
         if (!assignments[t].valid || !remaining_uses[t] ||
             assignments[t].reg_class >= LCO_REG_CLASS_COUNT)
            continue;
         unsigned c = assignments[t].reg_class;
         live[c]++;
         const char *name = "none";
         for (size_t b = 0; b < program->block_count; ++b) {
            const struct lco_block *blk = program->blocks[b];
            for (size_t i = 0; i < blk->instruction_count; ++i) {
               const struct lco_instr *ins = blk->instructions[i];
               for (unsigned d = 0; d < ins->num_defs; ++d) {
                  if (ins->defs[d].kind == LCO_INDEX_TEMP &&
                      ins->defs[d].value == t)
                     name = lco_opcode_infos[ins->opcode].name;
               }
            }
         }
         unsigned bucket = 0;
         if (!strncmp(name, "load_s_", 7) || !strcmp(name, "s_mov_b32"))
            bucket = 1;
         else if (!strncmp(name, "load_v_", 7))
            bucket = 2;
         else if (name[0] == 's')
            bucket = 3;
         else if (name[0] == 'v')
            bucket = 4;
         else
            bucket = 5;
         if (hist[c][bucket] < UINT32_MAX)
            hist[c][bucket]++;
      }
      if (ctx->debug_slots) {
         /* Both classes: a slot that still holds a value with no remaining
          * uses is a missed release, and it is invisible in the live list. */
         for (unsigned c = 0; c < 2; ++c) {
            const enum lco_reg_class cls =
               c == 0 ? LCO_REG_SGPR : LCO_REG_VGPR;
            for (size_t i = 0; i < pools[c].capacity; ++i) {
               const char *owner = "free";
               uint32_t owner_temp = UINT32_MAX;
               if (pools[c].used[i]) {
                  owner = "reserved";
                  for (uint32_t t = 0; t < program->next_temp; ++t) {
                     if (assignments[t].valid &&
                         assignments[t].reg_class == cls &&
                         assignments[t].reg == pools[c].base + i) {
                        owner_temp = t;
                        owner = remaining_uses[t] ? "live" : "dead";
                        break;
                     }
                  }
               }
               if (strcmp(owner, "dead")) {
                  fprintf(stderr, "loongvk:   %c slot %zu (%u) %s\n",
                          c == 0 ? 's' : 'v', i,
                          pools[c].base + (unsigned)i, owner);
                  continue;
               }
               /* A dead slot names its holder and why it was not released: a
                * later definition, a pin, or (shared > 1) a register another
                * value already took over. */
               unsigned shared = 0;
               for (uint32_t t = 0; t < program->next_temp; ++t)
                  if (assignments[t].valid &&
                      assignments[t].reg_class == cls &&
                      assignments[t].reg == pools[c].base + i)
                     ++shared;
               fprintf(stderr,
                       "loongvk:   %c slot %zu dead t%u op=%s def@%u "
                       "pin=%d pin_end=%u lastdef=%u released=%d shared=%u\n",
                       c == 0 ? 's' : 'v', i, owner_temp,
                       ra_def_opcode && owner_temp < program->next_temp &&
                             ra_def_opcode[owner_temp]
                          ? lco_opcode_infos[ra_def_opcode[owner_temp] - 1].name
                          : "?",
                       ra_def_instr ? ra_def_instr[owner_temp] : 0,
                       pinned ? (int)pinned[owner_temp] : 0,
                       ctx->pin_end ? ctx->pin_end[owner_temp] : UINT32_MAX,
                       ctx->last_def_instr ? ctx->last_def_instr[owner_temp] : 0,
                       ctx->released ? (int)ctx->released[owner_temp] : -1,
                       shared);
            }
         }
      }
      unsigned used_slots = 0, largest_free = 0, run = 0;
      for (size_t i = 0; i < pools[0].capacity; ++i) {
         if (pools[0].used[i]) {
            used_slots++;
            run = 0;
         } else {
            run++;
            if (run > largest_free)
               largest_free = run;
         }
      }
      /* A released value keeps its assignment record, so "valid with no
       * remaining uses" counts releases as well as the slots this report is
       * about; the per-slot table above is the authoritative leak view. */
      unsigned stuck = 0, stale = 0, pinned_used = 0;
      for (uint32_t t = 0; t < program->next_temp; ++t) {
         if (assignments[t].valid && remaining_uses[t] > 1)
            stuck++;
         if (assignments[t].valid && remaining_uses[t] == 0 && pinned[t])
            pinned_used++;
         if (assignments[t].valid && remaining_uses[t] == 0 && !pinned[t])
            stale++;
      }
      fprintf(stderr,
              "loongvk: RA failed (%s); peak live SGPR=%u VGPR=%u; live SGPR=%u"
              " used_slots=%u capacity=%zu limit=%zu high_water=%u"
              " s_uses_gt1=%u stale_slots=%u pinned_slots=%u live VGPR=%u"
              " largest_free_run=%u last_request_%s count=%u align=%u"
              " next_temp=%u at block %zu instr %zu (%s)\n",
              error, ra_peak_live[LCO_REG_SGPR], ra_peak_live[LCO_REG_VGPR],
              live[LCO_REG_SGPR], used_slots, pools[0].capacity,
              pools[0].limit, pools[0].high_water, stuck, stale, pinned_used,
              live[LCO_REG_VGPR], largest_free,
              ctx->last_consecutive ? "group" : "single", ctx->last_count,
              ctx->last_align, program->next_temp, ctx->cur_block, ctx->cur_index,
              lco_opcode_infos[ctx->cur_opcode].name);
      /* Longest-lived SGPRs: remaining_uses counts the uses not yet
       * consumed, so a large value on a temp defined long ago is the
       * candidate for a missed release. */
      unsigned printed = 0;
      for (uint32_t t = 0; t < program->next_temp && printed < 12; ++t) {
         if (!assignments[t].valid || remaining_uses[t] == 0 ||
             assignments[t].reg_class != LCO_REG_SGPR)
            continue;
         const char *name = "?";
         for (size_t b = 0; b < program->block_count; ++b) {
            const struct lco_block *blk = program->blocks[b];
            for (size_t i = 0; i < blk->instruction_count; ++i) {
               const struct lco_instr *ins = blk->instructions[i];
               for (unsigned d = 0; d < ins->num_defs; ++d) {
                  if (ins->defs[d].kind == LCO_INDEX_TEMP &&
                      ins->defs[d].value == t) {
                     name = lco_opcode_infos[ins->opcode].name;
                     goto found;
                  }
               }
            }
         }
found:
         fprintf(stderr,
                 "loongvk:   live s t%u def=%s uses_left=%zu reg=%u pinned=%d\n",
                 t, name, remaining_uses[t], assignments[t].reg, pinned[t]);
         printed++;
      }
      /* How many vectors are held and by which defining opcode: the answer
       * decides between rematerialization (a cheap definition) and a spiller
       * (a real value). */
      {
         struct { const char *name; unsigned count; } vhist[64];
         unsigned vhist_count = 0, held_total = 0, held_pinned = 0;
         for (uint32_t t = 0; t < program->next_temp; ++t) {
            if (!assignments[t].valid ||
                assignments[t].reg_class != LCO_REG_VGPR)
               continue;
            if (!remaining_uses[t] && !pinned[t])
               continue;
            held_total++;
            if (pinned[t])
               held_pinned++;
            const char *name = ra_def_opcode && ra_def_opcode[t]
                                  ? lco_opcode_infos[ra_def_opcode[t] - 1].name
                                  : "unknown";
            unsigned found = vhist_count;
            for (unsigned h = 0; h < vhist_count; ++h)
               if (!strcmp(vhist[h].name, name)) {
                  found = h;
                  break;
               }
            if (found == vhist_count && vhist_count < 64) {
               vhist[vhist_count].name = name;
               vhist[vhist_count].count = 0;
               vhist_count++;
            }
            if (found < 64)
               vhist[found].count++;
         }
         fprintf(stderr, "loongvk:   held VGPR total=%u pinned=%u:",
                 held_total, held_pinned);
         for (unsigned h = 0; h < vhist_count; ++h)
            fprintf(stderr, " %s=%u", vhist[h].name, vhist[h].count);
         fprintf(stderr, "\n");
      }
      /* The vector file's longest-lived values, pinned first: a register kept
       * by a loop back edge has remaining_uses == 0 (every textual use was
       * consumed) and is skipped by the scalar list above, yet it holds a slot
       * until the end of the walk.  The defining opcode says whether the value
       * is rematerializable without a spiller (a move from a scalar) or really
       * has to live in the file. */
      for (unsigned pass = 0; pass < 2 && printed < 24; ++pass) {
         for (uint32_t t = 0; t < program->next_temp && printed < 24; ++t) {
            if (!assignments[t].valid ||
                assignments[t].reg_class != LCO_REG_VGPR)
               continue;
            const bool held = remaining_uses[t] != 0 || pinned[t];
            if (!held || (pass == 0) != (pinned[t] != 0))
               continue;
            /* The definition was rewritten to a fixed index as the walk
             * assigned it, so the search above cannot find it any more; the
             * opcode recorded at assignment time can. */
            const char *name = ra_def_opcode && ra_def_opcode[t]
                                  ? lco_opcode_infos[ra_def_opcode[t] - 1].name
                                  : "?";
            const unsigned def_instr = ra_def_instr ? ra_def_instr[t] : 0;
            fprintf(stderr,
                    "loongvk:   held v t%u def=%s(%u) uses_left=%zu reg=%u"
                    " pinned=%d\n",
                    t, name, def_instr, remaining_uses[t], assignments[t].reg,
                    pinned[t]);
            printed++;
         }
      }
}


/* LCO_DUMP_RA_PINS=1: one line per shader naming the pinned vectors. */
static void
lco_ra_dump_pins(const struct lco_program *program,
                 const struct lco_assignment *assignments,
                 const bool *pinned, const unsigned *ra_def_opcode)
{
      unsigned pinned_vgpr = 0, moves = 0;
      struct { const char *name; unsigned count; } hist[16];
      unsigned hist_count = 0;
      for (uint32_t t = 0; t < program->next_temp; ++t) {
         if (!pinned[t] || assignments[t].reg_class != LCO_REG_VGPR)
            continue;
         ++pinned_vgpr;
         const char *name = ra_def_opcode && ra_def_opcode[t]
                               ? lco_opcode_infos[ra_def_opcode[t] - 1].name
                               : "unknown";
         if (!strcmp(name, "v_mov_imm_b32") || !strcmp(name, "v_mov_b32"))
            ++moves;
         unsigned found = hist_count;
         for (unsigned h = 0; h < hist_count; ++h)
            if (!strcmp(hist[h].name, name)) {
               found = h;
               break;
            }
         if (found == hist_count && hist_count < 16) {
            hist[hist_count].name = name;
            hist[hist_count].count = 0;
            hist_count++;
         }
         if (found < 16)
            hist[found].count++;
      }
      fprintf(stderr, "loongvk: RA pins: vgpr=%u moves=%u:", pinned_vgpr, moves);
      for (unsigned h = 0; h < hist_count; ++h)
         fprintf(stderr, " %s=%u", hist[h].name, hist[h].count);
      fprintf(stderr, "\n");
}


/* Opt-in phase timing (LCO_RA_TIME=1).  Register allocation is about half of
 * the compile time and the stage summary reports it as a single bucket, so
 * this splits its stages without a profiler. */
static double
lco_ra_now_ms(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}


/* P2-1 dry run: build the per-definition interval view and see how many
 * registers a pure interval allocation of the simple (VGPR/SGPR, non-tuple)
 * values would need.  Diagnostic only: it does not change the allocation. */
static void
lco_ra_report_intervals(const struct lco_program *program,
                        const struct lco_live_intervals *intervals)
{
   struct lco_live_ranges ranges;
   if (!lco_live_ranges_build(program, &ranges)) {
      fprintf(stderr, "RA intervals: range build failed\n");
      return;
   }
   const uint32_t ntemps = program->next_temp;
   uint32_t *def_block = ntemps ? malloc(ntemps * sizeof(*def_block)) : NULL;
   bool *carried = ntemps ? calloc(ntemps, sizeof(*carried)) : NULL;
   uint32_t *pin_end = ntemps ? malloc(ntemps * sizeof(*pin_end)) : NULL;
   const uint32_t *pins = NULL;
   if (def_block && carried && pin_end &&
       lco_first_defs(program, NULL, def_block, NULL) &&
       lco_program_mark_loop_carried(program, def_block, carried, pin_end))
      pins = pin_end;
   unsigned pinned = 0;
   if (pins)
      for (uint32_t t = 0; t < ntemps; ++t)
         if (pin_end[t] != UINT32_MAX)
            ++pinned;

   struct lco_ra_interval *list = NULL;
   size_t count = 0;
   if (!lco_ra_intervals_from_ranges(program, intervals->reg_class, &ranges,
                                     pins, &list, &count)) {
      fprintf(stderr, "RA intervals: range bridge failed\n");
      free(def_block);
      free(carried);
      free(pin_end);
      lco_live_ranges_finish(&ranges);
      return;
   }
   unsigned fixed = 0, tuple_instr = 0, tuple_groups = 0;
   for (size_t i = 0; i < count; ++i) {
      if (list[i].fixed)
         ++fixed;
      if (list[i].size > 1)
         ++tuple_groups;
   }
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         if (info->src_group_size > 1 || info->def_group_size > 1)
            ++tuple_instr;
      }
   }
   struct lco_ra_pool pools[LCO_REG_CLASS_COUNT] = {0};
   pools[LCO_REG_VGPR] = (struct lco_ra_pool){.base = 0, .limit = 256};
   pools[LCO_REG_SGPR] = (struct lco_ra_pool){.base = 0, .limit = 102};
   pools[LCO_REG_LANE_MASK] = (struct lco_ra_pool){
      .base = 0,
      .limit = lco_lane_mask_capacity(program),
   };
   struct lco_ra_interval_assignment *assigned =
      calloc(count ? count : 1, sizeof(*assigned));
   struct lco_ra_interval_failure failure = {0};
   const bool ok =
      assigned && lco_ra_allocate_intervals(list, count, pools, assigned,
                                            &failure);
   unsigned vgpr = 0, sgpr = 0, lm = 0, vhigh = 0, shigh = 0, lmhigh = 0;
   unsigned fixed_vhigh = 0, fixed_shigh = 0;
   for (size_t i = 0; ok && i < count; ++i) {
      if (!assigned[i].assigned)
         continue;
      const unsigned end = assigned[i].reg + list[i].size;
      if (list[i].fixed) {
         if (list[i].reg_class == LCO_REG_VGPR) {
            if (end > fixed_vhigh)
               fixed_vhigh = end;
         } else if (list[i].reg_class == LCO_REG_SGPR) {
            if (end > fixed_shigh)
               fixed_shigh = end;
         }
         continue;
      }
      if (list[i].reg_class == LCO_REG_VGPR) {
         ++vgpr;
         if (end > vhigh)
            vhigh = end;
      } else if (list[i].reg_class == LCO_REG_SGPR) {
         ++sgpr;
         if (end > shigh)
            shigh = end;
      } else if (list[i].reg_class == LCO_REG_LANE_MASK) {
         ++lm;
         if (end > lmhigh)
            lmhigh = end;
      }
   }
   if (fixed_vhigh > vhigh)
      vhigh = fixed_vhigh;
   if (fixed_shigh > shigh)
      shigh = fixed_shigh;
   fprintf(stderr,
           "RA intervals: ranges=%zu vgpr=%u high=%u sgpr=%u high=%u"
           " lm=%u high=%u fixed=%u tuple_instr=%u tuple_groups=%u"
           " pinned=%u %s",
           count, vgpr, vhigh, sgpr, shigh, lm, lmhigh, fixed, tuple_instr,
           tuple_groups, pinned, ok ? "fit" : "NO-FIT");
   if (!ok)
      fprintf(stderr, " required=%u available=%u largest_run=%u interval=%u",
              failure.required, failure.available, failure.largest_run,
              failure.interval);
   fprintf(stderr, "\n");
   free(assigned);
   free(list);
   free(def_block);
   free(carried);
   free(pin_end);
   lco_live_ranges_finish(&ranges);
}
/* P2-1 hybrid step: allocate the simple, single-block values from the
 * interval view and reserve their slots before the linear walk.  The walk
 * still owns every value that needs phi/flow handling, tuples, fixed
 * operands, wait holds or lane-mask spilling, so this is a strict subset.
 * Any failure here simply leaves the old path in charge. */
static bool
lco_ra_try_preassign(struct lco_ra_context *ctx, struct lco_program *program,
                     const struct lco_live_intervals *intervals,
                     const bool *pinned, struct lco_reg_pool pools[3],
                     char *error, size_t error_size)
{
   const uint32_t ntemps = program->next_temp;
   if (!ntemps)
      return true;
   struct lco_live_ranges ranges;
   if (!lco_live_ranges_build(program, &ranges))
      return true;
   int32_t *reg_by_temp = NULL;
   bool *complex = NULL;
   bool *candidate = NULL;

   const size_t blocks = program->block_count;
   uint32_t *block_base = calloc(blocks + 1, sizeof(*block_base));
   uint32_t *temp_end = malloc(ntemps * sizeof(*temp_end));
   struct lco_ra_pre_span *spans = calloc(ntemps, sizeof(*spans));
   int32_t *span_start = malloc(ntemps * sizeof(*span_start));
   int32_t *span_stop = malloc(ntemps * sizeof(*span_stop));
   if (!block_base || !temp_end || !spans || !span_start || !span_stop) {
      free(block_base);
      free(temp_end);
      free(spans);
      free(span_start);
      free(span_stop);
      lco_live_ranges_finish(&ranges);
      return true;
   }
   ctx->pre_span_block_base = block_base;
   ctx->pre_span_temp_end = temp_end;
   ctx->pre_spans = spans;
   for (size_t b = 0; b < blocks; ++b)
      block_base[b + 1] = block_base[b] + program->blocks[b]->instruction_count;
   for (uint32_t t = 0; t < ntemps; ++t) {
      temp_end[t] = 0;
      span_start[t] = -1;
      span_stop[t] = -1;
      if (intervals->use_count[t] &&
          intervals->last_use_block[t] < blocks)
         temp_end[t] = block_base[intervals->last_use_block[t]] +
                       intervals->last_use_instr[t];
   }

   bool *reserved[LCO_REG_CLASS_COUNT] = {0};
   struct lco_ra_pool ipools[LCO_REG_CLASS_COUNT] = {0};
   struct lco_ra_interval *list = NULL;
   for (unsigned c = 0; c < 3; ++c) {
      const uint32_t limit = pools[c].limit;
      if (!limit)
         continue;
      reserved[c] = calloc(limit, sizeof(*reserved[c]));
      if (!reserved[c])
         goto skip;
      for (uint32_t i = 0; i < limit && i < pools[c].capacity; ++i)
         reserved[c][i] = pools[c].used[i];
      ipools[c] = (struct lco_ra_pool){.base = 0, .limit = limit,
                                       .reserved = reserved[c]};
   }

   size_t count = 0;
   if (!lco_ra_intervals_from_ranges(program, intervals->reg_class, &ranges,
                                     ctx->pin_end, &list, &count))
      goto skip;
   struct lco_ra_interval_assignment *assigned =
      calloc(count ? count : 1, sizeof(*assigned));
   struct lco_ra_interval_failure failure = {0};
   if (!assigned ||
       !lco_ra_allocate_intervals(list, count, ipools, assigned, &failure)) {
      free(assigned);
      goto skip;
   }

   reg_by_temp = malloc(ntemps * sizeof(*reg_by_temp));
   complex = calloc(ntemps, sizeof(*complex));
   candidate = calloc(ntemps, sizeof(*candidate));
   if (!reg_by_temp || !complex || !candidate) {
      free(assigned);
      goto skip;
   }
   for (uint32_t t = 0; t < ntemps; ++t)
      reg_by_temp[t] = -1;
   for (size_t i = 0; i < count; ++i) {
      if (list[i].fixed || list[i].id >= ntemps || !assigned[i].assigned)
         continue;
      const uint32_t id = list[i].id;
      if (reg_by_temp[id] < 0)
         reg_by_temp[id] = (int32_t)assigned[i].reg;
      if (span_start[id] < 0) {
         span_start[id] = (int32_t)list[i].start;
         span_stop[id] = (int32_t)list[i].end;
      }
   }

   /* Mark every value whose allocation is constrained by a group, a
    * descriptor window or a two-address tie: those stay on the old path. */
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         if (info->two_address_src >= 0) {
            const unsigned tied = info->def_group_size ? info->def_group_size : 1;
            for (unsigned k = 0; k < tied; ++k) {
               const unsigned s = info->two_address_src + k;
               if (s < instr->num_srcs && instr->srcs[s].kind == LCO_INDEX_TEMP &&
                   instr->srcs[s].value < ntemps)
                  complex[instr->srcs[s].value] = true;
            }
         }
         for (unsigned s = 0; s < info->src_group_size && s < instr->num_srcs;
              ++s)
            if (instr->srcs[s].kind == LCO_INDEX_TEMP &&
                instr->srcs[s].value < ntemps)
               complex[instr->srcs[s].value] = true;
         for (unsigned d = 0; d < info->def_group_size && d < instr->num_defs;
              ++d)
            if (instr->defs[d].kind == LCO_INDEX_TEMP &&
                instr->defs[d].value < ntemps)
               complex[instr->defs[d].value] = true;
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            const unsigned width = lco_descriptor_width(instr, s);
            const struct lco_index base = instr->srcs[s];
            if (width <= 1 || base.kind != LCO_INDEX_TEMP ||
                base.value >= ntemps || base.value + width > ntemps)
               continue;
            for (unsigned tail = 0; tail < width; ++tail)
               complex[base.value + tail] = true;
         }
      }
   }

   bool any = false;
   unsigned pre_count = 0;
   for (uint32_t t = 0; t < ntemps; ++t) {
      if (ranges.count[t] != 1)
         continue;
      const struct lco_live_range *range = &ranges.ranges[ranges.start[t]];
      if (!range->has_use || range->wraps ||
          range->def_block != range->end_block)
         continue;
      const enum lco_reg_class cls = intervals->reg_class[t];
      if (cls != LCO_REG_VGPR && cls != LCO_REG_SGPR)
         continue;
      if (ctx->pin_end && ctx->pin_end[t] != UINT32_MAX)
         continue;
      if ((pinned && pinned[t]) || complex[t] || reg_by_temp[t] < 0)
         continue;
      if (ctx->phi_preassigned && ctx->phi_preassigned[t])
         continue;
      if (range->def_block >= program->block_count)
         continue;
      const struct lco_block *def_block = program->blocks[range->def_block];
      if (range->def_instr >= def_block->instruction_count)
         continue;
      const struct lco_instr *def = def_block->instructions[range->def_instr];
      const struct lco_opcode_info *info = &lco_opcode_infos[def->opcode];
      if (info->wait_class || info->two_address_src >= 0 ||
          info->def_group_size > 1 || info->is_parallel_copy ||
          def->opcode == LCO_OPCODE_P_COPY)
         continue;
      if (span_start[t] < 0)
         continue;
      candidate[t] = true;
   }

   /* Do not preassign a value whose lifetime overlaps a value that stays on
    * the dynamic path: those slots are exactly where the walk needs its
    * freedom, and reserving them there would recreate the global-reservation
    * inflation. */
   for (uint32_t t = 0; t < ntemps; ++t) {
      if (!candidate[t])
         continue;
      const uint32_t tstart = (uint32_t)span_start[t];
      const uint32_t tend = temp_end[t] < tstart ? tstart : temp_end[t];
      for (uint32_t c = 0; c < ntemps && candidate[t]; ++c) {
         if (c == t || candidate[c] || !intervals->use_count[c] ||
             intervals->reg_class[c] != intervals->reg_class[t] ||
             intervals->def_block[c] >= blocks)
            continue;
         const uint32_t cstart = block_base[intervals->def_block[c]] +
                                 intervals->def_instr[c];
         const uint32_t cend =
            temp_end[c] < cstart ? cstart : temp_end[c];
         if (tstart <= cend && cstart <= tend)
            candidate[t] = false;
      }
   }

   for (uint32_t t = 0; t < ntemps; ++t) {
      if (!candidate[t])
         continue;
      const enum lco_reg_class cls = intervals->reg_class[t];
      ctx->preassigned[t] = true;
      ctx->pre_reg[t] = (uint32_t)reg_by_temp[t];
      ctx->pre_spans[ctx->pre_span_count++] = (struct lco_ra_pre_span){
         .start = (uint32_t)span_start[t],
         .end = (uint32_t)span_stop[t],
         .reg = (uint32_t)reg_by_temp[t],
         .size = 1,
         .reg_class = cls,
      };
      any = true;
      ++pre_count;
   }

   /* The slots are not marked used: dynamic allocations avoid them only where
    * their live range overlaps a pre_span.  The high-water still includes
    * them, so num_vgprs/num_sgprs report the physical footprint. */
   if (any) {
      for (uint32_t t = 0; t < ntemps; ++t) {
         if (!ctx->preassigned[t])
            continue;
         const enum lco_reg_class cls = intervals->reg_class[t];
         struct lco_reg_pool *pool =
            cls == LCO_REG_VGPR ? &pools[1] : &pools[0];
         if (pool->high_water < ctx->pre_reg[t] + 1)
            pool->high_water = ctx->pre_reg[t] + 1;
      }
   }
   if (lco_flag_value(LCO_FLAG_TIME_STAGES))
      fprintf(stderr, "RA preassigned %u simple values\n", pre_count);
   free(reg_by_temp);
   free(complex);
   free(candidate);
   free(assigned);
   free(span_start);
   free(span_stop);
   free(list);
   lco_live_ranges_finish(&ranges);
   for (unsigned c = 0; c < 3; ++c)
      free(reserved[c]);
   return true;

skip:
   free(reg_by_temp);
   free(complex);
   free(candidate);
   free(span_start);
   free(span_stop);
   free(list);
   for (unsigned c = 0; c < 3; ++c)
      free(reserved[c]);
   lco_live_ranges_finish(&ranges);
   free(ctx->preassigned);
   free(ctx->pre_reg);
   ctx->preassigned = NULL;
   ctx->pre_reg = NULL;
   free(ctx->pre_spans);
   free(ctx->pre_span_block_base);
   free(ctx->pre_span_temp_end);
   ctx->pre_spans = NULL;
   ctx->pre_span_block_base = NULL;
   ctx->pre_span_temp_end = NULL;
   ctx->pre_span_count = 0;
   return true;
}
bool
lco_assign_registers(struct lco_program *program, unsigned *num_sgprs,
                     unsigned *num_vgprs, char *error, size_t error_size)
{
   /* P2-1 opt-in: the restricted convex allocator runs instead of the walk.
    * "1" fails closed on shapes it cannot model yet, so a real shader either
    * compiles through the new path or reports why not.
    * LCO_RA_CONVEX_STAGE=<vertex|geometry|fragment|compute> narrows the
    * opt-in to one stage for bisecting a bad rendering to its producer. */
   /* LCO_RA_CONVEX=fallback tries the convex allocator and then runs the walk
    * when it refuses.  The plain "1" keeps failing closed on purpose: that is
    * how a shape the convex model cannot represent is discovered instead of
    * being silently served by the old allocator.  The fallback exists so the
    * new allocator can be measured on real workloads without turning every
    * unmodelled shape into a compile failure. */
   const char *convex_mode = getenv("LCO_RA_CONVEX");
   const bool walk_requested =
      convex_mode && *convex_mode &&
      (strcmp(convex_mode, "0") == 0 || strcmp(convex_mode, "walk") == 0);
   if (!walk_requested)
      {
         const bool convex_fallback =
         !convex_mode || !*convex_mode || !strcmp(convex_mode, "fallback");
         const char *stage_filter = lco_flag_value(LCO_FLAG_RA_CONVEX_STAGE);
         bool selected = true;
         if (stage_filter && *stage_filter) {
            const char *name = "other";
            switch (program->stage) {
            case MESA_SHADER_VERTEX: name = "vertex"; break;
            case MESA_SHADER_GEOMETRY: name = "geometry"; break;
            case MESA_SHADER_FRAGMENT: name = "fragment"; break;
            case MESA_SHADER_COMPUTE: name = "compute"; break;
            default: break;
            }
            selected = strcmp(stage_filter, name) == 0;
         }
         if (selected && !convex_fallback)
            return lco_assign_registers_convex(program, num_sgprs, num_vgprs,
                                               error, error_size);
         if (selected) {
            /* The convex pass assigns in place, so a refusal leaves the
             * program unusable for the walk: keep a snapshot and restore it.
             * A clone failure is out of memory, which the walk would hit as
             * well, so it is reported rather than ignored. */
            struct lco_program pristine;
            if (!lco_program_clone(program, &pristine)) {
               program->failure = LCO_FAILURE_OUT_OF_MEMORY;
               if (error && error_size)
                  snprintf(error, error_size, "out of memory");
               return false;
            }
            char convex_error[160] = {0};
            if (lco_assign_registers_convex(program, num_sgprs, num_vgprs,
                                            convex_error,
                                            sizeof(convex_error))) {
               lco_program_finish(&pristine);
               return true;
            }
            /* Falling back is for *shapes* the convex model cannot represent,
             * not for a failed allocation: the walk allocates from the same
             * memory, so swallowing an out-of-memory here would turn a real
             * failure into a slower success and hide it from the caller
             * (test_streamout_oom_cleanup exists for exactly that). */
            if (program->failure == LCO_FAILURE_OUT_OF_MEMORY) {
               struct lco_program failed = *program;
               *program = pristine;
               lco_program_finish(&failed);
               program->failure = LCO_FAILURE_OUT_OF_MEMORY;
               if (error && error_size)
                  snprintf(error, error_size, "%s",
                           convex_error[0] ? convex_error : "out of memory");
               return false;
            }
            if (lco_flag_value(LCO_FLAG_RA_CONVEX_STATS))
               fprintf(stderr, "ra convex: fell back to the walk: %s\n",
                       convex_error[0] ? convex_error : "refused");
            struct lco_program failed = *program;
            *program = pristine;
            lco_program_finish(&failed);
            /* The refusal's structured reason must not leak into a compile
             * the walk then completes. */
            program->failure = LCO_FAILURE_NONE;
            program->ra_demand.valid = false;
         }
      }

   /* The walk's location, its program and the phi-preassignment set used to be
    * a thread-local.  They are an explicit context now, so two threads
    * compiling different shaders cannot share them by accident and the
    * diagnostics that read them can be exercised from a test. */
   struct lco_ra_context ctx_storage = {0};
   struct lco_ra_context *ctx = &ctx_storage;
   ctx->debug_lm = lco_debug_enabled(LCO_DEBUG_LM);
   ctx->debug_ra = lco_debug_enabled(LCO_DEBUG_RA);
   ctx->debug_mask = lco_debug_enabled(LCO_DEBUG_RA_MASK);
   ctx->debug_slots = lco_debug_enabled(LCO_DEBUG_RA_SLOTS);
   ctx->debug_pins = lco_debug_enabled(LCO_DEBUG_RA_PINS);

   if (!program || !num_sgprs || !num_vgprs)
      return lco_ra_error(ctx, error, error_size, "invalid RA arguments");

   const bool ra_time = lco_flag_value(LCO_FLAG_RA_TIME) != NULL;
   double ra_phase = ra_time ? lco_ra_now_ms() : 0.0;
   double ra_t_intervals = 0.0, ra_t_state = 0.0, ra_t_pin = 0.0;
   double ra_t_pools = 0.0;

   /* One live-interval summary per RA invocation, shared by the two-address
    * materialization and the pin pass; both used to walk the program for the
    * same per-temporary facts (P2-02 groundwork, F-ARCH-9). */
   struct lco_live_intervals intervals;
   if (!lco_live_intervals_build(program, &intervals)) {
      /* The builder itself only fails on allocation; reporting the structured
       * reason keeps the driver's OOM-retry path alive. */
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return lco_ra_error(ctx, error, error_size, "out of memory");
   }
   if (lco_flag_value(LCO_FLAG_RA_INTERVAL_REPORT))
      lco_ra_report_intervals(program, &intervals);
   if (!lco_ra_materialize_tied_sources(program, &intervals, error,
                                        error_size)) {
      lco_live_intervals_finish(&intervals);
      return false;
   }
   if (ra_time) {
      ra_t_intervals = lco_ra_now_ms() - ra_phase;
      ra_phase = lco_ra_now_ms();
   }

   *num_sgprs = 0;
   *num_vgprs = 0;
   unsigned ra_peak_live[LCO_REG_CLASS_COUNT] = {0};
   ctx->cur_block = 0;
   ctx->cur_index = 0;
   ctx->cur_opcode = 0;
   ctx->program = program;
   ctx->allow_mixed = lco_flag_enabled(LCO_FLAG_ALLOW_MIXED_DEFS);
   /* Defining opcode per temporary, recorded when the definition is
    * assigned.  Recovering it by scanning the instruction list afterwards
    * misattributes: registers are reused, so an earlier dead instruction can
    * define the same register number. */
   unsigned *ra_def_opcode = NULL, *ra_def_instr = NULL;
   struct lco_assignment *assignments = NULL;
   size_t *remaining_uses = NULL;
   bool *pinned = NULL;
   if (!lco_ra_allocate_state(ctx, program, &ra_def_opcode,
                              &ra_def_instr, &assignments,
                              &remaining_uses, &pinned, error, error_size)) {
      lco_live_intervals_finish(&intervals);
      return false;
   }

   if (ra_time) {
      ra_t_state = lco_ra_now_ms() - ra_phase;
      ra_phase = lco_ra_now_ms();
   }

   struct lco_liveness live = {0};
   bool success = lco_liveness_build(program, &live);
   if (!success) {
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      lco_ra_error(ctx, error, error_size, "out of memory");
   } else if (!live.resolvable) {
      success = lco_ra_error(ctx, error, error_size,
                            "cannot resolve register allocation CFG");
   }
   if (success)
      success = lco_ra_pin_registers(ctx, program, &intervals, &live, pinned,
                                     error, error_size);
   if (ra_time) {
      ra_t_pin = lco_ra_now_ms() - ra_phase;
      ra_phase = lco_ra_now_ms();
   }

   /* A value with several definitions is one de-SSA register: the slot has to
    * survive every definition, so record where the last one is.  Release then
    * happens at the final definition's last use instead of never. */
   const size_t ntemps = program->next_temp ? program->next_temp : 1;
   ctx->last_def_block = malloc(ntemps * sizeof(*ctx->last_def_block));
   ctx->last_def_instr = malloc(ntemps * sizeof(*ctx->last_def_instr));
   ctx->group_lead = malloc(ntemps * sizeof(*ctx->group_lead));
   ctx->group_size = calloc(ntemps, sizeof(*ctx->group_size));
   ctx->group_align = calloc(ntemps, sizeof(*ctx->group_align));
   if (!ctx->last_def_block || !ctx->last_def_instr || !ctx->group_lead ||
       !ctx->group_size || !ctx->group_align) {
      ctx->program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      success = lco_ra_error(ctx, error, error_size, "out of memory");
   } else {
      for (size_t t = 0; t < ntemps; ++t) {
         ctx->last_def_block[t] = UINT32_MAX;
         ctx->last_def_instr[t] = 0;
         ctx->group_lead[t] = UINT32_MAX;
      }
      for (size_t b = 0; success && b < program->block_count; ++b) {
         const struct lco_block *block = program->blocks[b];
         for (size_t i = 0; success && i < block->instruction_count; ++i) {
            const struct lco_instr *instr = block->instructions[i];
            const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
            if (info->src_group_size < 2 ||
                info->src_group_size > instr->num_srcs)
               continue;
            const uint32_t lead = instr->srcs[0].kind == LCO_INDEX_TEMP
                                     ? instr->srcs[0].value
                                     : UINT32_MAX;
            if (lead == UINT32_MAX || lead >= ntemps)
               continue;
            bool all_vgpr = true;
            for (unsigned s = 0; s < info->src_group_size; ++s)
               if (instr->srcs[s].kind != LCO_INDEX_TEMP ||
                   instr->srcs[s].reg_class != LCO_REG_VGPR)
                  all_vgpr = false;
            if (!all_vgpr)
               continue;
            ctx->group_size[lead] = info->src_group_size;
            ctx->group_align[lead] = info->src_group_alignment
                                        ? info->src_group_alignment
                                        : 1;
            for (unsigned s = 0; s < info->src_group_size; ++s)
               if (instr->srcs[s].value < ntemps)
                  ctx->group_lead[instr->srcs[s].value] = lead;
         }
         for (size_t i = 0; success && i < block->instruction_count; ++i) {
            const struct lco_instr *instr = block->instructions[i];
            const struct lco_opcode_info *info =
               &lco_opcode_infos[instr->opcode];
         /* The wide formats read a 64-bit source as an aligned VGPR pair but
          * declare no source group: the two halves are ordinary source slots
          * (v_cmp_eq_i64 sources 0/1 are one value, 2/3 the other).  Register
          * each consecutive pair as a two-register window so the allocator
          * keeps it consecutive and even-based; without it the pair landed on
          * an odd base and the packer refused the instruction ("v_cmp_eq_i64
          * requires a lane-mask result and aligned VGPR pair sources",
          * dEQP-VK.subgroups.arithmetic.compute.subgroupor_u64vec2). */
         unsigned wide_pairs = 0;
         switch (info->format) {
         case LCO_FORMAT_VOP1_WIDE:
         case LCO_FORMAT_VOP1_WIDE_SRC:
         case LCO_FORMAT_VOP2_WIDE_MIXED:
            wide_pairs = 1;
            break;
         case LCO_FORMAT_VOP2_WIDE:
         case LCO_FORMAT_VOP2_WIDE_COMPARE:
            wide_pairs = 2;
            break;
         case LCO_FORMAT_VOP3_WIDE:
            wide_pairs = 3;
            break;
         default:
            break;
         }
         for (unsigned pair = 0; pair < wide_pairs; ++pair) {
            const unsigned s = pair * 2;
            if (s + 1 >= instr->num_srcs)
               break;
            const struct lco_index lo = instr->srcs[s];
            const struct lco_index hi = instr->srcs[s + 1];
            if (lo.kind != LCO_INDEX_TEMP || hi.kind != LCO_INDEX_TEMP ||
                lo.reg_class != LCO_REG_VGPR || hi.reg_class != LCO_REG_VGPR ||
                hi.value != lo.value + 1)
               continue;
            if (lo.value >= ntemps ||
                ctx->group_lead[lo.value] != UINT32_MAX)
               continue;
            ctx->group_size[lo.value] = 2;
            ctx->group_align[lo.value] = 2;
            ctx->group_lead[lo.value] = lo.value;
            ctx->group_lead[hi.value] = lo.value;
         }
         }
      }
      for (size_t b = 0; success && b < program->block_count; ++b) {
         const struct lco_block *block = program->blocks[b];
         for (size_t i = 0; success && i < block->instruction_count; ++i) {
            const struct lco_instr *instr = block->instructions[i];
            for (unsigned d = 0; d < instr->num_defs; ++d) {
               const struct lco_index def = instr->defs[d];
               if (def.kind != LCO_INDEX_TEMP || def.value >= ntemps)
                  continue;
               ctx->last_def_block[def.value] = (uint32_t)b;
               ctx->last_def_instr[def.value] = (uint32_t)i;
            }
         }
      }
   }

   struct lco_reg_pool pools[3];
   success = lco_ra_init_pools(ctx, program, remaining_uses, pools,
                               success, error, error_size);
   if (ra_time) {
      ra_t_pools = lco_ra_now_ms() - ra_phase;
      ra_phase = lco_ra_now_ms();
   }

   if (success && lco_flag_enabled(LCO_FLAG_RA_PREASSIGN)) {
      ctx->preassigned =
         calloc(program->next_temp ? program->next_temp : 1,
                sizeof(*ctx->preassigned));
      ctx->pre_reg =
         malloc((program->next_temp ? program->next_temp : 1) *
                sizeof(*ctx->pre_reg));
      if (ctx->preassigned && ctx->pre_reg)
         success = lco_ra_try_preassign(ctx, program, &intervals, pinned, pools,
                                        error, error_size);
      else {
         free(ctx->preassigned);
         free(ctx->pre_reg);
         ctx->preassigned = NULL;
         ctx->pre_reg = NULL;
      }
   }

   /* Register allocation runs more than once per shader (the spill rounds
    * re-run it), so a bare dump of DEF/use/release lines interleaves passes and
    * reads as if a temporary were defined twice or freed early when it is
    * neither.  That misreading cost several rounds of C29 work, so every pass is
    * now delimited and numbered. */
   if (ctx->debug_lm)
      fprintf(stderr, "LCO_LM ===== pass %u =====\n", ++program->ra_dump_pass);

   /* Destinations of wait-class operations whose check has not run yet; kept
    * busy by the extra use counted in lco_collect_ra_requirements(). */
   uint32_t *wait_hold = calloc(program->next_temp ? program->next_temp : 1,
                                sizeof(*wait_hold));
   unsigned wait_hold_count = 0;
   if (!wait_hold) {
      /* Fall through to the common cleanup: state, pools and the live
       * intervals are already allocated by this point. */
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      success = lco_ra_error(ctx, error, error_size, "out of memory");
   } else {
   for (size_t b = 0; success && b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      /* A predecessor may follow this block in layout order.  Reserve its
       * incoming values before allocating any local definitions, including
       * values only consumed in a successor.  Allocating at the first read
       * lets an earlier scratch value overwrite the incoming register. */
      ctx->cur_block = b;
      ctx->cur_index = 0;
      for (size_t w = 0; success && w < live.words; ++w) {
         uint64_t incoming_bits = live.live_in[b * live.words + w];
         while (success && incoming_bits) {
            const uint32_t t = 64 * w + u_bit_scan64(&incoming_bits);
            if (assignments[t].valid)
               continue;
            struct lco_index incoming = {
               .kind = LCO_INDEX_TEMP,
               .reg_class = live.temp_class[t],
               .value = t,
            };
            success = lco_assign_flow_source(ctx, &incoming, assignments, pools,
                                             error, error_size);
         }
      }
      for (size_t i = 0; success && i < block->instruction_count; ++i) {
         ctx->cur_block = b;
         ctx->cur_index = i;
         ctx->cur_opcode = block->instructions[i]->opcode;
         struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info =
            &lco_opcode_infos[instr->opcode];
         uint32_t release[LCO_MAX_SRCS + LCO_MAX_DEFS + 10];
         unsigned release_count = 0;

         /* The check drains the outstanding wait-class operations, so their
          * destinations may be reused from here on. */
         if (instr->opcode == LCO_OPCODE_CHECK) {
            for (unsigned h = 0; success && h < wait_hold_count; ++h) {
               const uint32_t held = wait_hold[h];
               /* A pinned destination keeps the old whole-program hold: its
                * interval ends after a loop, and the artificial use is only
                * dropped by the check. */
               if (!remaining_uses[held] || pinned[held])
                  continue;
               if (!--remaining_uses[held])
                  success = lco_release_temporary(ctx, held, assignments, pools,
                                                  error, error_size);
            }
            wait_hold_count = 0;
         }
         uint32_t alias_temps[LCO_MAX_DEFS];
         unsigned alias_count = 0;

         if (info->two_address_src >= 0) {
            /* The tied source already contains the incoming RMW value.  Reuse
             * its physical register for the destination instead of allocating
             * a new register and retroactively changing the source mapping:
             * the latter leaves the source's producer in the old register. */
            const unsigned tied_count =
               info->def_group_size ? info->def_group_size : 1;
            const unsigned alignment = info->def_group_alignment
                                          ? info->def_group_alignment
                                          : 1;
            uint32_t tied_base = 0;
            for (unsigned tied = 0; success && tied < tied_count; ++tied) {
               const struct lco_index *alias =
                  &instr->srcs[info->two_address_src + tied];
               struct lco_index *def = &instr->defs[tied];
               if (alias->kind != LCO_INDEX_TEMP ||
                   alias->value >= program->next_temp ||
                   !assignments[alias->value].valid ||
                   remaining_uses[alias->value] != 1 || pinned[alias->value] ||
                   def->kind != LCO_INDEX_TEMP ||
                   def->value >= program->next_temp ||
                   assignments[def->value].valid ||
                   def->reg_class != assignments[alias->value].reg_class) {
                  const char *why =
                     alias->kind != LCO_INDEX_TEMP ? "src-not-temp"
                     : alias->value >= program->next_temp ? "src-temp-range"
                     : !assignments[alias->value].valid ? "src-unassigned"
                     : remaining_uses[alias->value] != 1 ? "src-multi-use"
                     : pinned[alias->value] ? "src-pinned"
                     : def->kind != LCO_INDEX_TEMP ? "def-not-temp"
                     : def->value >= program->next_temp ? "def-temp-range"
                     : assignments[def->value].valid ? "def-assigned"
                     : "class-mismatch";
                  success = lco_ra_error(ctx,
                     error, error_size,
                     "two-address operands require compatible single-use temporaries"
                     " (%s src=%d uses=%u def=%d)",
                     why, (int)alias->value,
                     alias->value < program->next_temp
                        ? remaining_uses[alias->value] : 0u,
                     (int)def->value);
                  break;
               }

               const struct lco_assignment source_assignment =
                  assignments[alias->value];
               const uint32_t def_temp = def->value;
               if (tied == 0) {
                  tied_base = source_assignment.reg;
                  if (tied_base % alignment) {
                     success = lco_ra_error(ctx, 
                        error, error_size,
                        "two-address source group is not aligned");
                     break;
                  }
               } else if (source_assignment.reg != tied_base + tied) {
                  success = lco_ra_error(ctx, 
                     error, error_size,
                     "two-address source group is not consecutive");
                  break;
               }

               alias_temps[alias_count++] = alias->value;
               assignments[def_temp] = source_assignment;
               def->kind = LCO_INDEX_FIXED;
               def->value = source_assignment.reg;
               if (!remaining_uses[def_temp] &&
                   lco_ra_release_allowed(ctx, pinned, def_temp))
                  release[release_count++] = def_temp;
            }
         }

         /* A parallel copy is the phi lowering's simultaneous move, and the
          * lanes used to pad a group up to a wider opcode name the same
          * temporary as their source and their destination.  Allocate the
          * destination group first: the whole group then stays consecutive
          * and an identity lane finds its register already assigned instead
          * of failing as an undefined read (DXSDK CustomUI / BasicHLSL x86
          * loop headers, DeferredParticles). */
         if (success && lco_is_parallel_copy_opcode(instr->opcode) &&
             info->def_group_size > 1) {
            bool all_free = true;
            for (unsigned d = 0; d < instr->num_defs; ++d) {
               const struct lco_index def = instr->defs[d];
               if (def.kind != LCO_INDEX_TEMP ||
                   assignments[def.value].valid) {
                  all_free = false;
                  break;
               }
            }
            if (all_free) {
               success = lco_assign_definition_group(ctx, 
                  instr->defs, instr->num_defs,
                  info->def_group_alignment ? info->def_group_alignment : 1,
                  assignments, remaining_uses, pinned, pools, release,
                  &release_count, error, error_size);
            }
         }

         uint32_t def_temps[LCO_MAX_DEFS];
         unsigned def_temp_count = 0;
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            if (instr->defs[d].kind == LCO_INDEX_TEMP)
               def_temps[def_temp_count++] = instr->defs[d].value;
         }
         if (info->wait_class != 0) {
            for (unsigned d = 0;
                 d < def_temp_count && wait_hold_count < program->next_temp; ++d)
               wait_hold[wait_hold_count++] = def_temps[d];
         }

         for (unsigned s = 0; success && s < instr->num_srcs; ++s) {
            if (info->src_group_size && s < info->src_group_size) {
               if (s == 0) {
                  success = lco_assign_source_group(ctx, 
                     &instr->srcs[0], info->src_group_size,
                     info->src_group_alignment ? info->src_group_alignment : 1,
                     assignments, remaining_uses, pinned, pools, release,
                     &release_count, error, error_size);
               }
               continue;
            }

            const struct lco_index descriptor_base = instr->srcs[s];
            const unsigned descriptor_width =
               lco_texture_descriptor_width(instr, s);
            if (descriptor_width > 1 &&
                descriptor_base.kind == LCO_INDEX_TEMP) {
               if (program->next_temp < descriptor_width ||
                   descriptor_base.value >
                      program->next_temp - descriptor_width ||
                   !assignments[descriptor_base.value].valid) {
                  success = lco_ra_error(ctx, error, error_size,
                                         "texture descriptor tuple is undefined");
                  break;
               }
               const uint32_t descriptor_reg =
                  assignments[descriptor_base.value].reg;
               for (unsigned tail = 1;
                    success && tail < descriptor_width; ++tail) {
                  struct lco_index implicit = descriptor_base;
                  implicit.value += tail;
                  if (!assignments[implicit.value].valid ||
                      assignments[implicit.value].reg_class !=
                         LCO_REG_SGPR ||
                      assignments[implicit.value].reg !=
                         descriptor_reg + tail) {
                     success = lco_ra_error(ctx, 
                        error, error_size,
                        "texture descriptor tuple is not consecutive");
                     break;
                  }
                  success = lco_assign_source(ctx, 
                     &implicit, assignments, remaining_uses, pinned, release,
                     &release_count, error, error_size);
               }
               if (!success)
                  break;
            }

            /* Buffer instructions encode only the base SGPR of their
             * four-SGPR descriptor window, but the collection pass counts the
             * implicit base+1..base+3 words as uses.  Consume them here like
             * the texture path does, or the descriptor registers are never
             * released. */
            if (descriptor_base.kind == LCO_INDEX_TEMP &&
                lco_buffer_descriptor_source(instr, s)) {
               if (program->next_temp < 4 ||
                   descriptor_base.value > program->next_temp - 4) {
                  success = lco_ra_error(ctx, error, error_size,
                                         "invalid buffer descriptor tuple");
                  break;
               }
               for (unsigned tail = 1; tail < 4; ++tail) {
                  struct lco_index implicit = descriptor_base;
                  implicit.value += tail;
                  success = lco_assign_source(ctx, 
                     &implicit, assignments, remaining_uses, pinned, release,
                     &release_count, error, error_size);
                  if (!success)
                     break;
               }
               if (!success)
                  break;
            }
            success = lco_assign_phi_source(ctx, &instr->srcs[s], instr->opcode,
                                            assignments, pools, error,
                                            error_size) &&
                      lco_assign_flow_source(ctx, &instr->srcs[s], assignments,
                                             pools, error, error_size) &&
                      lco_assign_source(ctx, 
                         &instr->srcs[s], assignments, remaining_uses, pinned,
                         release, &release_count, error, error_size);
         }
         if (success && alias_count) {
            /* Aliased sources consumed destination registers; their normal
             * release entries must not free live destination values. */
            for (unsigned alias = 0; alias < alias_count; ++alias) {
               for (unsigned r = 0; r < release_count; ++r) {
                  if (release[r] == alias_temps[alias]) {
                     release[r] = release[--release_count];
                     break;
                  }
               }
            }
         }
         if (success && info->def_group_size && info->two_address_src < 0) {
            const bool phi_parallel =
               lco_opcode_infos[instr->opcode].is_parallel_copy;
            bool reuse_phi_group = phi_parallel;
            for (unsigned d = 0; reuse_phi_group && d < instr->num_defs;
                 ++d) {
               const struct lco_index *def = &instr->defs[d];
               reuse_phi_group =
                  def->kind == LCO_INDEX_TEMP &&
                  def->value < program->next_temp &&
                  assignments[def->value].valid &&
                  def->reg_class == assignments[def->value].reg_class;
            }
            if (reuse_phi_group) {
               /* A later phi predecessor parallel copy reuses the registers
                * the first predecessor group was assigned. */
               for (unsigned d = 0; success && d < instr->num_defs; ++d) {
                  struct lco_index *def = &instr->defs[d];
                  def->kind = LCO_INDEX_FIXED;
                  def->value = assignments[def->value].reg;
               }
            } else {
               success = lco_assign_definition_group(ctx, 
                  instr->defs, info->def_group_size,
                  info->def_group_alignment ? info->def_group_alignment : 1,
                  assignments, remaining_uses, pinned, pools, release,
                  &release_count, error, error_size);
            }
         } else if (!(info->two_address_src >= 0)) {
            for (unsigned d = 0; success && d < instr->num_defs; ++d) {
               struct lco_index *def = &instr->defs[d];
               if (instr->opcode == LCO_OPCODE_P_COPY &&
                   def->kind == LCO_INDEX_TEMP &&
                   assignments[def->value].valid) {
                  /* A later phi predecessor copy reuses the register the
                   * first copy was assigned. */
                  const struct lco_assignment *assignment =
                     &assignments[def->value];
                  if (def->reg_class != assignment->reg_class) {
                     success = lco_ra_error(ctx, 
                        error, error_size,
                        "temporary t%u has conflicting classes", def->value);
                     break;
                  }
                  def->kind = LCO_INDEX_FIXED;
                  def->value = assignment->reg;
                  continue;
               }
               success = lco_assign_definition(ctx, 
                  def, assignments, remaining_uses, pinned, pools, release,
                  &release_count, error, error_size);
            }
         }
         for (unsigned t = 0; ra_def_opcode && t < def_temp_count; ++t) {
            const uint32_t temp = def_temps[t];
            if (ra_def_opcode[temp] == 0 && assignments[temp].valid) {
               ra_def_opcode[temp] = instr->opcode + 1;
               if (ra_def_instr)
                  ra_def_instr[temp] = (unsigned)ctx->cur_index + 1;
            }
         }

         lco_ra_debug_live(ctx, program, assignments, remaining_uses,
                            pinned, pools, ra_def_opcode);
         for (unsigned r = 0; success && r < release_count; ++r) {
            success = lco_release_temporary(ctx, release[r], assignments, pools,
                                            error, error_size);
         }
         lco_ra_debug_after_release(ctx, program, assignments,
                                   remaining_uses, pinned, pools,
                                   ra_def_opcode, ra_def_instr,
                                   ra_peak_live, success);
      }
      /* A block with no check keeps its wait-class destinations busy only for
       * as long as the allocator walks this block; the cross-block case is
       * left to the check the deferral pass places in a successor.  Releasing
       * here bounds the pinning, and a destination with real uses left keeps
       * its count. */
      for (unsigned h = 0; success && h < wait_hold_count; ++h) {
         const uint32_t held = wait_hold[h];
         if (!remaining_uses[held] || pinned[held])
            continue;
         if (!--remaining_uses[held])
            success = lco_release_temporary(ctx, held, assignments, pools,
                                            error, error_size);
      }
      wait_hold_count = 0;

      /* P2-2: the pin interval of a loop-carried value ends at the exit of its
       * loop, after every block of the loop has been walked.  Values that
       * reached their last use earlier were held back by
       * lco_ra_release_allowed() until this point. */
      for (uint32_t t = ctx->pin_head ? ctx->pin_head[b] : UINT32_MAX;
           success && t != UINT32_MAX; t = ctx->pin_next[t]) {
         if (ctx->released[t] || !assignments[t].valid || remaining_uses[t] ||
             (ctx->last_def_block[t] != UINT32_MAX && ctx->last_def_block[t] > b))
            continue;
         success = lco_release_temporary(ctx, t, assignments, pools, error,
                                         error_size);
      }
   }
   }

   if (!success && ctx->debug_ra)
      lco_ra_dump_failure(ctx, program, assignments, remaining_uses,
                          pinned, pools, ra_def_opcode, ra_def_instr,
                          ra_peak_live, error);

   if (success) {
      *num_sgprs = pools[0].high_water;
      *num_vgprs = pools[1].high_water;
      program->sgpr_count = (uint16_t)*num_sgprs;
      program->vgpr_count = (uint16_t)*num_vgprs;
      if (error && error_size)
         error[0] = '\0';
   }

   if (success && ctx->debug_pins)
      lco_ra_dump_pins(program, assignments, pinned, ra_def_opcode);

   free(wait_hold);
   lco_liveness_finish(&live);
   free(pools[0].used);
   free(pools[1].used);
   free(pools[2].used);
   free(assignments);
   free(remaining_uses);
   free(pinned);
   free(ctx->pin_end);
   free(ctx->pin_head);
   free(ctx->pin_next);
   free(ctx->released);
   ctx->pin_end = NULL;
   ctx->pin_head = NULL;
   ctx->pin_next = NULL;
   ctx->released = NULL;
   free(ra_def_opcode);
   free(ra_def_instr);
   free(ctx->phi_preassigned);
   ctx->phi_preassigned = NULL;
   free(ctx->preassigned);
   free(ctx->pre_reg);
   free(ctx->last_def_block);
   free(ctx->last_def_instr);
   ctx->last_def_block = NULL;
   ctx->last_def_instr = NULL;
   free(ctx->group_lead);
   free(ctx->group_size);
   free(ctx->group_align);
   ctx->group_lead = NULL;
   ctx->group_size = NULL;
   ctx->group_align = NULL;
   free(ctx->pre_spans);
   free(ctx->pre_span_block_base);
   free(ctx->pre_span_temp_end);
   ctx->preassigned = NULL;
   ctx->pre_reg = NULL;
   ctx->pre_spans = NULL;
   ctx->pre_span_block_base = NULL;
   ctx->pre_span_temp_end = NULL;
   ctx->pre_span_count = 0;
   if (ra_time)
      fprintf(stderr,
              "LCO_RA_TIME intervals+mat %.2f state %.2f pin %.2f pools %.2f "
              "walk %.2f ms (%s)\n",
              ra_t_intervals, ra_t_state, ra_t_pin, ra_t_pools,
              lco_ra_now_ms() - ra_phase, success ? "ok" : "fail");
   lco_live_intervals_finish(&intervals);
   return success;
}
