/* Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_alloc.h"
#include "lco_cfg.h"
#include "lco_effects.h"
#include "lco_passes.h"
#include "lco_ra_internal.h"
#include "lco_wait_class.h"

#include <string.h>

/* A row a check can move across: ALU with no memory access, no side effect
 * and no control flow.  lco_format_is_lane_alu() covers the vector ALU rows;
 * the scalar ALU rows are just as transparent to a wait, so they join it.
 * The scheduler needs the same predicate ("may a load pass this instruction?"),
 * so it is exported rather than duplicated. */
bool
lco_format_is_wait_transparent(enum lco_format format)
{
   switch (format) {
   case LCO_FORMAT_SOP1:
   case LCO_FORMAT_SOP2:
   case LCO_FORMAT_SOP3:
   case LCO_FORMAT_SOP_IMM_B32:
   case LCO_FORMAT_SOP_IMM_BINARY:
   case LCO_FORMAT_SOP_IMM_COMPARE:
      return true;
   default:
      return lco_format_is_lane_alu(format);
   }
}

/* The check domain class a wait producer belongs to: bit 0 k = scalar/kernel
 * memory, bit 1 vm = vector memory, bit 2 vs = vector store, bit 3 sm =
 * shared memory.  0 means the class is not established, so the check keeps
 * the full-domain default instead of guessing. */
uint8_t
lco_check_class_for_format(enum lco_format format)
{
   switch (format) {
   case LCO_FORMAT_LOAD_S_FLAT_W4:
   case LCO_FORMAT_LOAD_S_FLAT_W8:
   case LCO_FORMAT_LOAD_S_BUFF:
      return 1u << 0;
   case LCO_FORMAT_LOAD_V_BUFF:
   case LCO_FORMAT_LOAD_V_BUFF_SUBWORD:
   case LCO_FORMAT_LOAD_V_BUFF_FMTDESC:
   case LCO_FORMAT_LOAD_V_FLAT:
   case LCO_FORMAT_ATOMIC_V_BUFF:
   case LCO_FORMAT_ATOMIC_V_BUFF_CMPSWAP:
   case LCO_FORMAT_ATOMIC_V_BUFF_WIDE:
   case LCO_FORMAT_ATOMIC_V_BUFF_CMPSWAP_WIDE:
   case LCO_FORMAT_ATOMIC_V_FLAT:
   case LCO_FORMAT_ATOMIC_V_FLAT_CMPSWAP:
   case LCO_FORMAT_ATOMIC_V_FLAT_WIDE:
   case LCO_FORMAT_ATOMIC_V_FLAT_CMPSWAP_WIDE:
   /* Samplers and texture reads are the vector-memory class: a texture load
    * is drained by check vm(2). */
   case LCO_FORMAT_SAMP:
   case LCO_FORMAT_SAMP_B:
   case LCO_FORMAT_SAMP_C:
   case LCO_FORMAT_SAMP_D:
   case LCO_FORMAT_SAMP_L:
   case LCO_FORMAT_GATHER:
   case LCO_FORMAT_LOAD_V_TEX_MIP:
      return 1u << 1;
   case LCO_FORMAT_STORE_V_FLAT:
   case LCO_FORMAT_STORE_V_BUFF:
   case LCO_FORMAT_STORE_V_BUFF_BL:
   case LCO_FORMAT_STORE_V_BUFF_SUBWORD:
      return 1u << 2;
   case LCO_FORMAT_LOAD_SM_INTERP:
   case LCO_FORMAT_SM_PERM:
   case LCO_FORMAT_SM_MEM:
   case LCO_FORMAT_SM_ATOMIC:
   case LCO_FORMAT_SM_ATOMIC_CMPSWAP:
      return 1u << 3;
   default:
      return 0;
   }
}

static unsigned
producer_domains(const struct lco_opcode_info *info)
{
   if (!info->wait_class)
      return 0;
   unsigned domains = lco_check_class_for_format(info->format);
   return domains ? domains : 0xf;
}

/* The scalar file includes the predicate and SCC operand numbers. Descriptor
 * windows, PJ2 and carry operands must alias their explicit register spelling. */
enum {
   VGPR_BASE = 256,
   GLOBAL_MEMORY = VGPR_BASE + LCO_ABI_VISIBLE_VGPR_COUNT,
   STAGE_IO,
   LDS_WORD = STAGE_IO / 64 + 1,
   LDS_BYTES = LDS_WORD + 1,
   RESOURCE_WORDS = LDS_BYTES + 1,
};

struct footprint {
   uint64_t reads[RESOURCE_WORDS], writes[RESOURCE_WORDS];
};

struct wait_state {
   struct footprint domain[4];
   uint8_t pending;
};

static void
touch(uint64_t *set, unsigned slot)
{
   set[slot / 64] |= UINT64_C(1) << (slot % 64);
}

static void
touch_register(uint64_t *set, struct lco_index reg)
{
   if (reg.kind == LCO_INDEX_FIXED && reg.value < 256)
      touch(set, reg.value + (reg.reg_class == LCO_REG_VGPR ? VGPR_BASE : 0));
}

static void
touch_memory(struct footprint *access, unsigned slot, unsigned kind)
{
   if (kind & LCO_MEM_READ)
      touch(access->reads, slot);
   if (kind & LCO_MEM_WRITE)
      touch(access->writes, slot);
}

static struct footprint
instruction_access(const struct lco_instr *instr, const struct lco_opcode_info *info,
                   unsigned lds_shift)
{
   struct footprint access = {0};
   for (unsigned s = 0; s < instr->num_srcs; ++s) {
      struct lco_index reg = lco_instr_read_operand(instr, s);
      const unsigned width = MAX2(1, lco_descriptor_width(instr, s));
      for (unsigned w = 0; w < width; ++w, ++reg.value)
         touch_register(access.reads, reg);
   }
   if (lco_instr_accepts_gate(instr))
      touch_register(access.reads, lco_predicate(lco_gate_selector(instr)));
   if (lco_instr_reads_carry_implicitly(instr))
      touch_register(access.reads, lco_scc());
   for (unsigned d = 0; d < lco_instr_write_count(instr); ++d)
      touch_register(access.writes, lco_instr_write_operand(instr, d));
   if (info->scc_clobber)
      touch_register(access.writes, lco_scc());

   if (info->mem_kind && !lco_instr_reads_private_record(instr)) {
      if (info->mem_space != LCO_MEM_SPACE_LDS)
         touch_memory(&access, GLOBAL_MEMORY, info->mem_kind);
      if (info->mem_space == LCO_MEM_SPACE_LDS || info->aliases_shared) {
         uint64_t regions = info->aliases_shared ? UINT64_MAX : lco_lds_regions(instr, lds_shift);
         const uint16_t bytes = !info->aliases_shared && instr->lds_byte_mask
                                   ? instr->lds_byte_mask : UINT16_MAX;
         if (info->mem_kind & LCO_MEM_READ) {
            access.reads[LDS_WORD] = regions;
            access.reads[LDS_BYTES] = bytes;
         }
         if (info->mem_kind & LCO_MEM_WRITE) {
            access.writes[LDS_WORD] = regions;
            access.writes[LDS_BYTES] = bytes;
         }
      }
   }
   if (info->wait_class == LCO_WAIT_SIO_EMIT)
      touch(access.writes, STAGE_IO);
   return access;
}

static bool
conflicts(const struct footprint *pending, const struct footprint *next)
{
   for (unsigned i = 0; i < LDS_WORD; ++i) {
      if ((pending->writes[i] & (next->reads[i] | next->writes[i])) ||
          (pending->reads[i] & next->writes[i]))
         return true;
   }

   /* An LDS hazard needs overlapping regions and possible byte positions.
    * Check read/write directions separately so a neighboring read cannot
    * make the pending writes appear to cover those byte positions too. */
   return ((pending->writes[LDS_WORD] & next->reads[LDS_WORD]) &&
           (pending->writes[LDS_BYTES] & next->reads[LDS_BYTES])) ||
          ((pending->writes[LDS_WORD] & next->writes[LDS_WORD]) &&
           (pending->writes[LDS_BYTES] & next->writes[LDS_BYTES])) ||
          ((pending->reads[LDS_WORD] & next->writes[LDS_WORD]) &&
           (pending->reads[LDS_BYTES] & next->writes[LDS_BYTES]));
}

static void
merge_access(struct footprint *dst, const struct footprint *src)
{
   for (unsigned i = 0; i < RESOURCE_WORDS; ++i) {
      dst->reads[i] |= src->reads[i];
      dst->writes[i] |= src->writes[i];
   }
}

static void
drain(struct wait_state *state, unsigned domains)
{
   domains &= state->pending;
   state->pending &= ~domains;
   while (domains)
      memset(&state->domain[u_bit_scan(&domains)], 0, sizeof(struct footprint));
}

/* Return the domains to drain immediately before this instruction and
 * simulate that same drain during both analysis and insertion. A gated
 * instruction can leave older lanes in flight, so only CHECK kills work. */
static unsigned
step(struct wait_state *state, const struct lco_instr *instr, unsigned lds_shift)
{
   if (instr->opcode == LCO_OPCODE_CHECK) {
      drain(state, lco_effective_check_domain(instr->check_domain));
      return 0;
   }
   if (instr->is_memory_fence) {
      /* A source fence is an ordering marker.  Return the pending classes so
       * the caller inserts an encoded CHECK before the marker, then drain the
       * same classes in the data-flow state. */
      const unsigned wait = state->pending;
      drain(state, wait);
      return wait;
   }

   const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
   if (!state->pending && !info->wait_class)
      return 0;

   const struct footprint access = instruction_access(instr, info, lds_shift);
   unsigned wait = 0;
   if (instr->opcode == LCO_OPCODE_BARRIER || instr->opcode == LCO_OPCODE_EXIT) {
      wait = state->pending;
   } else {
      unsigned domains = state->pending;
      while (domains) {
         const unsigned d = u_bit_scan(&domains);
         if (conflicts(&state->domain[d], &access))
            wait |= 1u << d;
      }
   }
   drain(state, wait);

   if (info->wait_class) {
      unsigned domains = producer_domains(info);
      state->pending |= domains;
      while (domains)
         merge_access(&state->domain[u_bit_scan(&domains)], &access);
   }
   return wait;
}

/* Entries only grow. A newly required drain can shrink a block's output.
 * Keeping the previous contribution at the successor costs at most an extra
 * wait. Once entries stabilize, each final transfer is contained in every
 * successor entry, including at a loop header. */
static bool
join(struct wait_state *entry, const struct wait_state *out)
{
   const struct wait_state before = *entry;
   unsigned domains = out->pending;
   entry->pending |= domains;
   while (domains) {
      const unsigned d = u_bit_scan(&domains);
      merge_access(&entry->domain[d], &out->domain[d]);
   }
   return before.pending != entry->pending ||
          memcmp(before.domain, entry->domain, sizeof(before.domain)) != 0;
}

bool
lco_place_physical_waits(struct lco_program *program, char *error, size_t size)
{
   if (!program->block_count)
      return true;
   struct lco_cfg cfg;
   bool oom = false;
   if (!lco_cfg_build_checked(program, &cfg, &oom, error, size)) {
      program->failure = oom ? LCO_FAILURE_OUT_OF_MEMORY : LCO_FAILURE_INVALID_IR;
      return false;
   }

   const unsigned lds_shift = lco_lds_region_shift(program->shared_size);
   const size_t blocks = cfg.block_count;
   struct wait_state *entry = lco_calloc(blocks, sizeof(*entry));
   bool *dirty = lco_malloc(blocks * sizeof(*dirty));
   bool ok = false;
   if (!entry || !dirty)
      goto finish;
   for (size_t b = 0; b < blocks; ++b)
      dirty[b] = true;

   /* Iterate until no successor entry changes.  Block indices describe the
    * current layout, not a topological order.  A forward edge may therefore
    * point to a lower index after CFG shaping or block insertion, and a loop
    * edge may point either direction.  Driving the worklist to quiescence
    * keeps the data-flow result independent of that incidental numbering. */
   bool changed;
   do {
      changed = false;
      for (size_t b = 0; b < blocks; ++b) {
         if (!dirty[b])
            continue;
         dirty[b] = false;
         const struct lco_block *block = program->blocks[b];
         struct wait_state state = entry[b];
         for (size_t i = 0; i < block->instruction_count; ++i)
            step(&state, block->instructions[i], lds_shift);
         for (unsigned edge = 0; cfg.reachable[b] && edge < 2; ++edge) {
            const unsigned succ = cfg.succ[edge][b];
            if (succ != UINT32_MAX && join(&entry[succ], &state)) {
               dirty[succ] = true;
               changed = true;
            }
         }
      }
   } while (changed);

   for (size_t b = 0; b < blocks; ++b) {
      struct lco_block *block = program->blocks[b];
      struct wait_state state = entry[b];
      struct lco_instr *previous_check = NULL;
      unsigned foldable = 0;
      unsigned since_check = 0;
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const unsigned pending_before = state.pending;
         const unsigned produced =
            producer_domains(&lco_opcode_infos[instr->opcode]);
         const unsigned wait = step(&state, instr, lds_shift);
         /* Fold a demand back into the previous CHECK when every domain it
          * names was already in flight at that CHECK and nothing has issued
          * work in those domains since.  The second half matters: a CHECK
          * only waits for work issued before it, so widening it to cover a
          * domain that something produced afterwards would leave that work
          * unguarded.  Measured on the corpus: two demands fold, and both
          * pass this test. */
         if (wait && previous_check && !(wait & ~foldable) &&
             !(wait & since_check)) {
            previous_check->check_domain |= wait;
            previous_check = NULL;
            continue;
         }
         previous_check = NULL;
         since_check |= produced;
         if (!wait)
            continue;
         /* A raw prefix decorates the next word. P_QUAD_PERM is still one
          * instruction here and its later expansion is already indivisible. */
         struct lco_block *prefix = lco_tp4_prefix_block(program, block, i);
         struct lco_block *owner = prefix ? prefix : block;
         size_t at = prefix ? (i ? i - 1 : owner->instruction_count - 1) : i;
         struct lco_instr *check = lco_instr_create(LCO_OPCODE_CHECK);
         if (!check || !lco_block_insert_instr_at(owner, at, check)) {
            lco_free(check);
            goto finish;
         }
         check->check_domain = wait;
         if (owner == block) {
            ++i;
            const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
            if (!prefix && !instr->is_memory_fence && !info->is_terminator &&
                info->stream_effect == LCO_STREAM_NONE && !instr->phi_swap_bundle) {
               previous_check = check;
               /* In flight at this CHECK and not drained by it. */
               foldable = pending_before & ~wait;
               /* Everything issued from here on is too late for this CHECK
                * to cover, so it closes the fold window for its domains. */
               since_check = produced;
            }
         }
      }
   }
   ok = true;
finish:
   lco_free(dirty);
   lco_free(entry);
   lco_cfg_finish(&cfg);
   if (!ok) {
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      if (error && size)
         snprintf(error, size, "out of memory placing physical waits");
   }
   return ok;
}
