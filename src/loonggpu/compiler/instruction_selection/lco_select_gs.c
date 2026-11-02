/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include "lco_flags.h"
#include "lco_debug.h"
#include "lco_gs_plan.h"
#include "lco_instruction_selection.h"

/* Wide-window payload slot registers (defined with the dynamic-route
 * knobs; used by the synthesized wide per-emit recipe). */
static unsigned lco_gs_dyn_channel(unsigned group, unsigned component);
static unsigned lco_gs_layer_guard_level(void);
static enum lco_status
lco_emit_gs_xfb_stores(struct lco_isel_context *ctx, unsigned emit_index,
                       const struct lco_index *runtime_ordinal, char *error,
                       size_t error_size);

/* Trace output stores, emits and cuts in block order across NIR passes. */
void lco_gs_trace_emit_order(nir_shader *nir, const char *tag);

void
lco_gs_trace_emit_order(nir_shader *nir, const char *tag)
{
   if (!nir || nir->info.stage != MESA_SHADER_GEOMETRY ||
       !lco_flag_enabled(LCO_FLAG_GS_TRACE_ORDER))
      return;

   fprintf(stderr, "ORDER %-24s ", tag);
   nir_foreach_function_impl(impl, nir)
   {
      nir_foreach_block(block, impl)
      {
         nir_foreach_instr(instr, block)
         {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intrinsic = nir_instr_as_intrinsic(instr);
            switch (intrinsic->intrinsic) {
            case nir_intrinsic_emit_vertex:
            case nir_intrinsic_emit_vertex_with_counter:
               fputc('E', stderr);
               break;
            case nir_intrinsic_end_primitive:
            case nir_intrinsic_end_primitive_with_counter:
               fputc('X', stderr);
               break;
            case nir_intrinsic_store_output:
               /* P marks a gl_Position store: the layered shapes lose their
                * position when the store order moves it past the emits, and
                * the emit trace cannot show that without it. */
               if (nir_intrinsic_io_semantics(intrinsic).location ==
                   VARYING_SLOT_LAYER)
                  fputc('L', stderr);
               else if (nir_intrinsic_io_semantics(intrinsic).location ==
                        VARYING_SLOT_POS)
                  fputc('P', stderr);
               break;
            default:
               break;
            }
         }
      }
   }
   fputc('\n', stderr);
}

static bool
lco_gs_cf_ordinals(struct exec_list *cf_list, unsigned *ordinal,
                   struct lco_isel_context *ctx, unsigned *site,
                   bool count_only)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list)
   {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block)
         {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intrinsic = nir_instr_as_intrinsic(instr);
            const bool is_emit =
                intrinsic->intrinsic == nir_intrinsic_emit_vertex ||
                intrinsic->intrinsic == nir_intrinsic_emit_vertex_with_counter;
            const bool is_end =
                intrinsic->intrinsic == nir_intrinsic_end_primitive ||
                intrinsic->intrinsic ==
                    nir_intrinsic_end_primitive_with_counter;
            if (!is_emit && !is_end)
               continue;
            if (is_emit) {
               if (!count_only) {
                  if (*site >= ctx->gs_site_ordinal_count)
                     return false;
                  ctx->gs_site_ordinal[(*site)++] = (uint16_t)*ordinal;
               }
               (*ordinal)++;
            } else {
               /* Cuts terminate a strip without restarting the invocation
                * ordinal. */
            }
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         unsigned then_ordinal = *ordinal;
         unsigned else_ordinal = *ordinal;
         if (!lco_gs_cf_ordinals(&nif->then_list, &then_ordinal, ctx, site,
                                 count_only) ||
             !lco_gs_cf_ordinals(&nif->else_list, &else_ordinal, ctx, site,
                                 count_only))
            return false;
         if (then_ordinal != else_ordinal)
            return false;
         *ordinal = then_ordinal;
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         /* An emit inside a loop has a runtime-dependent ordinal.  Walk the
          * body only to count sites; the result is discarded either way. */
         unsigned loop_ordinal = *ordinal;
         if (!lco_gs_cf_ordinals(&loop->body, &loop_ordinal, ctx, site, true) ||
             !lco_gs_cf_ordinals(&loop->continue_list, &loop_ordinal, ctx, site,
                                 true))
            return false;
         return false;
      }
      default:
         break;
      }
   }
   return true;
}

/* Fill ctx->gs_site_ordinal for the whole shader, or leave it NULL when the
 * ordinals are not compile-time constants. */
void
lco_select_gs_prepare_emit_ordinals(struct lco_isel_context *ctx)
{
   lco_gs_trace_emit_order(ctx->nir, "selection");
   if (ctx->gs_site_ordinal || !ctx->gs_emit_sites || !ctx->impl)
      return;
   const unsigned sites = ctx->gs_emit_sites;
   ctx->gs_site_ordinal = calloc(sites, sizeof(*ctx->gs_site_ordinal));
   if (!ctx->gs_site_ordinal)
      return;
   ctx->gs_site_ordinal_count = sites;
   unsigned ordinal = 0;
   unsigned site = 0;
   nir_foreach_function_impl(impl, ctx->nir)
   {
      if (!lco_gs_cf_ordinals(&impl->body, &ordinal, ctx, &site, false)) {
         free(ctx->gs_site_ordinal);
         ctx->gs_site_ordinal = NULL;
         ctx->gs_site_ordinal_count = 0;
         return;
      }
   }
   if (site != sites) {
      free(ctx->gs_site_ordinal);
      ctx->gs_site_ordinal = NULL;
      ctx->gs_site_ordinal_count = 0;
   }
   if (lco_debug_enabled(LCO_DEBUG_GSEMIT2)) {
      fprintf(stderr, "loongc: gs ordinals sites=%u built=%d:", sites,
              ctx->gs_site_ordinal != NULL);
      for (unsigned i = 0; ctx->gs_site_ordinal && i < sites; ++i)
         fprintf(stderr, " %u", ctx->gs_site_ordinal[i]);
      fprintf(stderr, "\n");
   }
}

#define LCO_GS_PLAN_SCRATCH_BASE 96

#define LCO_GS_PLAN_GK_VGPR 45

/* Window state shared by every static strip. The final separator is copied
 * out before masking so that its window-advance bits survive the last emit.
 */
#define LCO_GS_COUNTER_VGPR 33u
#define LCO_GS_SEP_SCRATCH_VGPR 19u

static unsigned
lco_gs_sep_dest_value(unsigned layout, unsigned site)
{
   return site + 1 == layout ? LCO_GS_SEP_SCRATCH_VGPR : LCO_GS_DYN_SEP_VGPR;
}

#define LCO_GS_SIO1_OFFSET 0x80

/* Probe knob: move the strip window's state registers (the separator chain and
 * the vertex counter) by a constant, keeping their relative layout.  The ring
 * channels the window writes are not moved, only the registers that hold the
 * state.  LOONG_GS_WINDOW_SHIFT=0 is the production arrangement; a shift that
 * still renders means the window state registers are the plan's to choose,
 * which is what "the plan owns VJ8" needs - VJ8 names one of them. */
static unsigned
lco_gs_window_register_shift(void)
{
   return debug_get_num_option("LOONG_GS_WINDOW_SHIFT", 0) & 0xff;
}

unsigned
lco_gs_varying_count(const struct lco_isel_context *ctx)
{
   return util_bitcount64(ctx->program->varying_outputs.slots);
}

static bool
lco_gs_varying_slot(const struct lco_isel_context *ctx, unsigned attribute,
                    unsigned *slot)
{

   unsigned ordinal = 0;
   for (unsigned candidate = 0; candidate < VARYING_SLOT_MAX; ++candidate) {
      if (!(ctx->program->varying_outputs.slots & BITFIELD64_BIT(candidate)))
         continue;
      if (ordinal == attribute) {
         *slot = candidate;
         return true;
      }
      ++ordinal;
   }
   return false;
}

/* Whether the varying attribute with this dense ordinal is a merged
 * clip/cull distance slot. */
static bool
lco_gs_varying_is_distance(const struct lco_isel_context *ctx,
                           unsigned attribute)
{
   unsigned slot = 0;
   if (!lco_gs_varying_slot(ctx, attribute, &slot))
      return false;
   return slot >= VARYING_SLOT_CLIP_DIST0 && slot <= VARYING_SLOT_CULL_DIST1;
}

/* Distance payload ordinals exclude ordinary varying slots. */
static unsigned
lco_gs_distance_component(const struct lco_isel_context *ctx,
                           unsigned attribute, unsigned component)
{
   unsigned slot = 0;
   const bool found = lco_gs_varying_slot(ctx, attribute, &slot);
   assert(found && lco_gs_varying_is_distance(ctx, attribute));
   const uint64_t distances = VARYING_BIT_CLIP_DIST0 | VARYING_BIT_CLIP_DIST1 |
                              VARYING_BIT_CULL_DIST0 | VARYING_BIT_CULL_DIST1;
   return 4 * util_bitcount64(ctx->program->varying_outputs.slots & distances &
                              BITFIELD64_MASK(slot)) + component;
}

static struct lco_index
lco_gs_multi_payload(unsigned attribute, unsigned component)
{
   const unsigned base = debug_get_num_option("LOONG_GS_MULTI_PAYLOAD_BASE",
                                              LCO_GS_MULTI_PAYLOAD_BASE);
   return lco_fixed(LCO_REG_VGPR, base + attribute * 4 + component);
}

/* Distance payloads follow the position quad unless explicitly overridden. */
static bool
lco_gs_position_adjacent_distances(const struct lco_isel_context *ctx)
{

   (void)ctx;

   if (lco_flag_enabled(LCO_FLAG_GS_DIST_VARYING_PLANE))
      return false;
   return true;
}

/* GA names the final varying component consumed by an emit. */

static unsigned
lco_gs_emit_descriptor(const struct lco_isel_context *ctx,
                       unsigned varying_count, unsigned emit_index)
{
   struct lco_gs_record record;
   lco_gs_record_decide(varying_count, ctx->program->geometry_output_vertices,
                        ctx->gs_record_special, ctx->gs_position_quads,
                        &record);
   if (record.cls == LCO_GS_RECORD_WIDE) {
      const unsigned attributes = MAX2(varying_count, 1u);
      return ctx->gs_varying_descriptor_base + record.varying_row * emit_index +
             4 * (attributes - 1) + 3;
   }
   return ctx->gs_varying_descriptor_base + 4 * emit_index + 3;
}

static unsigned
lco_gs_emit_vj_register(void)
{
   return LCO_GS_DYN_SEP_VGPR + lco_gs_window_register_shift();
}

static bool
lco_gs_emit2_stream(const struct lco_isel_context *ctx, bool point_stream)
{
   return point_stream ||
          ctx->nir->info.gs.output_primitive != MESA_PRIM_TRIANGLE_STRIP;
}

bool
lco_gs_layer_disabled(void)
{
   const char *value = lco_flag_value(LCO_FLAG_GS_LAYER_MODE);
   return value && !strcmp(value, "none");
}

bool
lco_gs_layer_base_imm(void)
{
   const char *value = lco_flag_value(LCO_FLAG_GS_LAYER_MODE);
   return value && !strcmp(value, "baseimm");
}

#define LCO_GS_DYN_PID_SLOT 32u

/* Post-emit stream window maintenance: the trailing separator, the branchy
 * exec-mask rotation after the first emit, and the stream header counter.
 * Split out of lco_gs_emit_strip_output_slot() so the emit path stays
 * readable; the window constants are derived from the closed layout here. */
/* Advance the strip window after emitting a vertex. Preserve the execution
 * mask across separator writes; s0 is the emit descriptor and s1 the mask.
 * The first site initializes the counter, subsequent sites advance it. */
static enum lco_status
lco_gs_emit_strip_window(struct lco_isel_context *ctx,
                         const struct lco_gs_plan *plan, unsigned layout,
                         unsigned varying_count, unsigned slot_index,
                         unsigned emit_index, char *error, size_t error_size)
{
   const unsigned window_shift = lco_gs_window_register_shift();
   const unsigned window_sep_init = LCO_GS_DYN_SEP_VGPR + window_shift;
   const unsigned window_counter = LCO_GS_COUNTER_VGPR + window_shift;
   const unsigned window_sep_slot = LCO_GS_COUNTER_VGPR;
   const unsigned window_sep_slot_probe =
       (unsigned)debug_get_num_option("LOONG_GS_SEP_SLOT", window_sep_slot) &
       0xfff;

   if (emit_index == 0 && !lco_flag_value(LCO_FLAG_GS_SKIP_FIRST_DANCE)) {
      struct lco_block *window_check = lco_program_create_block(ctx->program);
      struct lco_block *window_fall = lco_program_create_block(ctx->program);
      struct lco_block *window_mask = lco_program_create_block(ctx->program);
      struct lco_block *window_reset = lco_program_create_block(ctx->program);
      struct lco_block *window_restore = lco_program_create_block(ctx->program);
      struct lco_block *window_join = lco_program_create_block(ctx->program);
      if (!window_check || !window_fall || !window_mask || !window_reset ||
          !window_restore || !window_join)
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to allocate the strip window");
      if (!lco_build_b(&ctx->builder, lco_constant(window_check->index)))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to enter the strip window");
      ctx->builder = lco_builder_init(ctx->program, window_check);
      /* Closed GS stores the strip mask immediate as 0xfcffffff in
       * the instruction word (hardware big-endian immediate lane). */
      if (!lco_build_s_mov_imm_b32(&ctx->builder, lco_fixed(LCO_REG_SGPR, 1),
                                   lco_constant(0xfcffffff)) ||
          !lco_build_v_and_b32(&ctx->builder,
                               lco_fixed(LCO_REG_VGPR, window_sep_init),
                               lco_fixed(LCO_REG_VGPR, window_sep_init),
                               lco_fixed(LCO_REG_SGPR, 1)) ||
          !lco_build_s_mov_b32(&ctx->builder, lco_fixed(LCO_REG_SGPR, 2),
                               lco_fixed(LCO_REG_LANE_MASK, 0x7c)) ||
          !(varying_count > 1
                ? lco_build_s_mov_b32(&ctx->builder,
                                      lco_fixed(LCO_REG_LANE_MASK, 0x7c),
                                      lco_fixed(LCO_REG_SGPR, 2))
                : lco_build_s_and_b32(&ctx->builder,
                                      lco_fixed(LCO_REG_LANE_MASK, 0x7c),
                                      lco_fixed(LCO_REG_SGPR, 0),
                                      lco_fixed(LCO_REG_LANE_MASK, 0x7c))) ||
          !lco_build_czb(&ctx->builder, lco_fixed(LCO_REG_LANE_MASK, 0x7c),
                         lco_constant(window_mask->index)))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to build the strip window mask");
      ctx->builder = lco_builder_init(ctx->program, window_fall);
      if (!lco_build_v_mov_b32(&ctx->builder,
                               lco_fixed(LCO_REG_VGPR, window_counter),
                               lco_constant(0)) ||
          !lco_build_siowrrot(
              &ctx->builder, lco_fixed(LCO_REG_VGPR, window_sep_init),
              lco_constant(1), lco_constant(ctx->gs_sio1_size - 1),
              lco_constant(LCO_GS_SIO1_OFFSET),
              lco_constant(window_sep_slot_probe)) ||
          !lco_build_check(&ctx->builder) ||
          !lco_build_v_mov_b32(&ctx->builder,
                               lco_fixed(LCO_REG_VGPR, window_counter),
                               lco_constant(1)))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to build the strip window");
      ctx->builder = lco_builder_init(ctx->program, window_mask);
      if (!lco_build_s_andn2_b32(
              &ctx->builder, lco_fixed(LCO_REG_LANE_MASK, 0x7c),
              lco_fixed(LCO_REG_SGPR, 2), lco_fixed(LCO_REG_LANE_MASK, 0x7c)) ||
          !lco_build_czb(&ctx->builder, lco_fixed(LCO_REG_LANE_MASK, 0x7c),
                         lco_constant(window_restore->index)))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to build the strip window rotate");
      ctx->builder = lco_builder_init(ctx->program, window_reset);
      if (!lco_build_v_mov_b32(&ctx->builder,
                               lco_fixed(LCO_REG_VGPR, window_counter),
                               lco_constant(debug_get_num_option(
                                   "LOONG_GS_RESET_COUNTER",
                                   /* The LG200 three-emit window starts
                                    * with a live separator counter.  Leaving
                                    * it at zero makes the static layout-0
                                    * recipe depend on stale SIO state across
                                    * submissions (intermittent partial
                                    * coverage); the closed producer and the
                                    * dynamic route both begin at one. */
                                   0))))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to reset the strip counter");
      ctx->builder = lco_builder_init(ctx->program, window_restore);
      if (!lco_build_s_mov_b32(&ctx->builder,
                               lco_fixed(LCO_REG_LANE_MASK, 0x7c),
                               lco_fixed(LCO_REG_SGPR, 2)))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to restore the strip mask");
      ctx->builder = lco_builder_init(ctx->program, window_join);
   } else {
      if (emit_index == 0 && lco_flag_value(LCO_FLAG_GS_SKIP_FIRST_DANCE)) {

         if (!lco_build_s_mov_imm_b32(&ctx->builder, lco_fixed(LCO_REG_SGPR, 1),
                                      lco_constant(0xfcffffff)) ||
             !lco_build_v_mov_b32(&ctx->builder,
                                  lco_fixed(LCO_REG_VGPR, window_counter),
                                  lco_constant(0)))
            return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to seed the strip window");
      }
      const unsigned window_shift = lco_gs_window_register_shift();

      struct lco_index sep =
          lco_fixed(LCO_REG_VGPR,
                    lco_gs_sep_dest_value(layout, slot_index) + window_shift);
      struct lco_index sep_source =
          lco_fixed(LCO_REG_VGPR, LCO_GS_DYN_SEP_VGPR + window_shift);
      struct lco_index save = lco_temp(ctx->program, LCO_REG_SGPR);

      struct lco_block *window_gate = lco_program_create_block(ctx->program);
      struct lco_block *window_sep = lco_program_create_block(ctx->program);
      struct lco_block *window_vadd = lco_program_create_block(ctx->program);
      if (!window_gate || !window_sep || !window_vadd)
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to allocate the strip window gate");
      /* The gate gets a block of its own because this emit can sit in an
       * early block whose physical successor is the next NIR block: a
       * gate appended in place would leave window_sep unreachable and
       * send the non-zero mask path straight into the NIR successor,
       * skipping the separator write, the emit-counter advance and the
       * mask restore (measured as a use before definition of the
       * emit-ordinal temporary and as a masked export).  The three
       * blocks below are allocated back to back, so the gate's
       * fallthrough lands on window_sep exactly like the first-window
       * dance's check/fallthrough pair. */
      if (!lco_build_b(&ctx->builder, lco_constant(window_gate->index)))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to enter the strip window gate");
      ctx->builder = lco_builder_init(ctx->program, window_gate);
      if (!lco_build_v_and_b32(&ctx->builder, sep, sep_source,
                               lco_fixed(LCO_REG_SGPR, 1)) ||
          !lco_build_s_mov_b32(&ctx->builder, save,
                               lco_fixed(LCO_REG_LANE_MASK, 0x7c)) ||
          !lco_build_s_and_b32(
              &ctx->builder, lco_fixed(LCO_REG_LANE_MASK, 0x7c),
              lco_fixed(LCO_REG_SGPR, 0), lco_fixed(LCO_REG_LANE_MASK, 0x7c)) ||
          !lco_build_czb(&ctx->builder, lco_fixed(LCO_REG_LANE_MASK, 0x7c),
                         lco_constant(window_vadd->index)))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to build the strip window gate");
      ctx->builder = lco_builder_init(ctx->program, window_sep);
      if (!lco_build_siowrrot(&ctx->builder, sep, lco_constant(1),
                              lco_constant(ctx->gs_sio1_size - 1),
                              lco_constant(LCO_GS_SIO1_OFFSET),
                              lco_constant(window_sep_slot_probe)) ||
          !lco_build_check(&ctx->builder) ||
          !lco_build_b(&ctx->builder, lco_constant(window_vadd->index)))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to build the strip window writes");
      ctx->builder = lco_builder_init(ctx->program, window_vadd);
      if (!lco_build_v_add_u32(
              &ctx->builder, lco_fixed(LCO_REG_VGPR, window_counter),
              lco_temp(ctx->program, LCO_REG_LANE_MASK), lco_constant(1),
              lco_fixed(LCO_REG_VGPR, window_counter)) ||
          !lco_build_s_andn2_b32(&ctx->builder,
                                 lco_fixed(LCO_REG_LANE_MASK, 0x7c), save,
                                 lco_fixed(LCO_REG_LANE_MASK, 0x7c)) ||
          !lco_build_s_mov_b32(&ctx->builder,
                               lco_fixed(LCO_REG_LANE_MASK, 0x7c), save)) {
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to build the strip window");
      }
   }
   return LCO_SUCCESS;
}

/* The per-emit step loop of the reviewed closed strip recipe: each step
 * selects the slot payload, writes the closed scratch copy and advances the
 * emit index.  payload is in/out because the post-loop slot writes read it. */
static bool
lco_gs_stage_slot_descriptor(struct lco_builder *builder, unsigned slot,
                             unsigned descriptor)
{
   if (descriptor <= 64) {
      struct lco_index src = lco_constant(descriptor);
      struct lco_index dst = lco_fixed(LCO_REG_VGPR, slot);
      struct lco_instr *mov =
          lco_builder_insert(builder, LCO_OPCODE_V_MOV_B32, 1, &dst, 1, &src);
      return mov != NULL;
   }
   /* Point streams keep their separator mask in s0 across emit sites. */
   struct lco_index scratch = lco_temp(builder->program, LCO_REG_SGPR);
   struct lco_index dst = lco_fixed(LCO_REG_VGPR, slot);
   if (!lco_build_s_mov_imm_b32(builder, scratch, lco_constant(descriptor)) ||
       !lco_build_v_mov_b32(builder, dst, scratch))
      return false;
   return true;
}

/* Stage each descriptor before its SIO write. Distance payloads use the
 * position block; ordinary attributes use the varying plane. */
static enum lco_status
lco_gs_emit_record_payload(struct lco_isel_context *ctx,
                        const struct lco_gs_plan *plan,
                        struct lco_index *payload,
                        unsigned varying_count, unsigned count,
                        unsigned slot_index, unsigned emit_index,
                        bool reverse_writes, char *error,
                        size_t error_size)
{
   for (unsigned step = 0; step < count; ++step) {
      const unsigned component = reverse_writes ? count - 1 - step : step;
      const unsigned varying_component = component - 4;
      const bool position_adjacent_distances =
          lco_gs_position_adjacent_distances(ctx);
      const bool distance_attribute =
          component >= 4 &&
          lco_gs_varying_is_distance(ctx, varying_component / 4);
      /* A distance-carrying record keeps its payload in the emitted vertex's
       * position block, so those components take the distance channels; the
       * ordinary ones keep the varying plane. */
      const bool plan_distance_component = plan->position_block > 4 &&
                                           position_adjacent_distances &&
                                           distance_attribute;
      const unsigned distance_component = plan_distance_component
         ? lco_gs_distance_component(ctx, varying_component / 4,
                                      varying_component % 4) : 0;
      const unsigned slot =
          component < 4
              ? lco_gs_plan_position_channel(plan, slot_index, component)
          : plan_distance_component
              ? lco_gs_plan_distance_channel(plan, slot_index,
                                             distance_component)
              : lco_gs_plan_varying_channel(plan, varying_component / 4,
                                            varying_component % 4, slot_index);
      const unsigned descriptor =
          component < 4
              ? lco_gs_plan_position_descriptor(plan, slot_index, component)
          : plan_distance_component
              ? lco_gs_plan_distance_descriptor(plan, slot_index,
                                                distance_component)
              : lco_gs_plan_varying_descriptor(plan, varying_component / 4,
                                               varying_component % 4,
                                               slot_index);
      /* Emit trace (observation, not inference): LOONG_GS_TRACE_EMIT=1
       * prints every emitted component's ordinal, the resolved distance
       * classification and the descriptor it lands on. */
      unsigned trace_slot = 0;
      const bool trace_ok =
          component < 4
              ? false
              : lco_gs_varying_slot(ctx, varying_component / 4, &trace_slot);
      if (lco_debug_enabled(LCO_DEBUG_GSEMIT_TRACE)) {
         fprintf(stderr,
                 "loongc: gs emit=%u comp=%u vcomp=%u attr=%u posadj=%d "
                 "dist=%d desc=%u hwslot=%u slots=0x%llx vslot=%u vok=%d"
                 " slotidx=%u varycnt=%u\n",
                 emit_index, component, varying_component,
                 varying_component / 4, (int)position_adjacent_distances,
                 (int)distance_attribute, descriptor, (unsigned)slot,
                 (unsigned long long)ctx->program->varying_outputs.slots,
                 (unsigned)trace_slot, (int)trace_ok, slot_index,
                 varying_count);
      }
      if (lco_debug_enabled(LCO_DEBUG_GSEMIT))
         fprintf(stderr,
                 "GSEMIT emit=%u comp=%u desc=%u slot=%u attr=%u "
                 "vcount=%u\n",
                 emit_index, component, descriptor, slot, varying_component / 4,
                 varying_count);
      if (!lco_gs_stage_slot_descriptor(&ctx->builder, slot, descriptor))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to build the geometry slot descriptor");
      /* The window size is the host's, and the plan already computed it:
       * plan.channels is exactly the channum GEOMETRY_STAGE_CONFIG declares. */

      const unsigned channum = plan->channels;
      ctx->program->export_channels = plan->export_channels;
      ctx->gs_export_channels = plan->export_channels;
      if (!lco_build_siowrrot(&ctx->builder, payload[component],
                              lco_constant(1), lco_constant(channum),
                              lco_constant(LCO_GS_SIO1_OFFSET),
                              lco_constant(slot)) ||
          !lco_build_check(&ctx->builder))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to build a geometry output slot");
      /* Clip distances are also interpolated fragment inputs. Keep their
       * varying records in addition to the fixed-function position payload.
       */
      if (plan_distance_component) {
         const unsigned varying_slot = lco_gs_plan_varying_channel(
            plan, varying_component / 4, varying_component % 4, slot_index);
         const unsigned varying_descriptor = lco_gs_plan_varying_descriptor(
            plan, varying_component / 4, varying_component % 4, slot_index);
         if (!lco_gs_stage_slot_descriptor(&ctx->builder, varying_slot,
                                            varying_descriptor) ||
             !lco_build_siowrrot(&ctx->builder, payload[component],
                                 lco_constant(1), lco_constant(channum),
                                 lco_constant(LCO_GS_SIO1_OFFSET),
                                 lco_constant(varying_slot)) ||
             !lco_build_check(&ctx->builder))
            return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to export interpolated distances");
      }
   }
   return LCO_SUCCESS;
}

static enum lco_status
lco_gs_strip_emit_argument(struct lco_isel_context *ctx, unsigned slot_index,
                           struct lco_index *emit_argument, char *error,
                           size_t error_size)
{
   *emit_argument = lco_fixed(LCO_REG_SGPR, 0);
   const char *ga_mode = lco_flag_value(LCO_FLAG_GS_LAYER_GA);
   if (ga_mode && ctx->gs_output_valid[VARYING_SLOT_LAYER][0]) {
      /* Default-stream diagnostic: carry the layer value in the
       * v_emit3 GA argument instead of (or in addition to) the SIO1
       * side-band write. */
      const bool layer_ga = !strcmp(ga_mode, "all") ||
                            (!strcmp(ga_mode, "first") && slot_index == 0) ||
                            (!strcmp(ga_mode, "last") && slot_index == 2);
      if (layer_ga) {
         const struct lco_index layer_value =
             ctx->gs_layer_scalar.kind != LCO_INDEX_UNDEF
                 ? ctx->gs_layer_scalar
                 : ctx->gs_outputs[VARYING_SLOT_LAYER][0];
         if (layer_value.kind == LCO_INDEX_TEMP ||
             layer_value.kind == LCO_INDEX_FIXED) {
            if (layer_value.reg_class == LCO_REG_SGPR) {
               (*emit_argument) = lco_temp(ctx->program, LCO_REG_SGPR);
               if (!lco_build_s_mov_b32(&ctx->builder, (*emit_argument),
                                        layer_value))
                  return lco_isel_error(error, error_size,
                                        LCO_ERROR_OUT_OF_MEMORY,
                                        "failed to build the default layer GA");
            }
         }
      }
   }
   return LCO_SUCCESS;
}

/* Reject outputs outside the record plan before selecting static emission. */
static bool
lco_gs_stage_is_planned(struct lco_isel_context *ctx, unsigned varying_count,
                        bool *out_other, unsigned *out_distance_groups,
                        bool *out_position_adjacent)
{
   const uint64_t plan_output_mask = ({
      uint64_t mask = BITFIELD64_BIT(VARYING_SLOT_POS);
      for (unsigned slot = VARYING_SLOT_VAR0; slot <= VARYING_SLOT_VAR31;
           ++slot)
         mask |= BITFIELD64_BIT(slot);
      mask |= BITFIELD64_BIT(VARYING_SLOT_PRIMITIVE_ID);
      mask |= BITFIELD64_BIT(VARYING_SLOT_PSIZ);
      mask |= BITFIELD64_BIT(VARYING_SLOT_LAYER);
      mask |= BITFIELD64_BIT(VARYING_SLOT_VIEWPORT);
      mask |= BITFIELD64_BIT(VARYING_SLOT_CLIP_DIST0);
      mask |= BITFIELD64_BIT(VARYING_SLOT_CLIP_DIST1);
      mask |= BITFIELD64_BIT(VARYING_SLOT_CULL_DIST0);
      mask |= BITFIELD64_BIT(VARYING_SLOT_CULL_DIST1);
      mask;
   });
   const bool writes_other_outputs =
       (ctx->nir->info.outputs_written & ~plan_output_mask) != 0;
   const unsigned distance_groups = ctx->gs_distance_groups;
   const bool position_adjacent = ctx->gs_position_quads > 1;
   const unsigned plan_emits =
       ctx->gs_emit_sites ? ctx->gs_emit_sites
                          : MAX2(ctx->program->geometry_output_vertices, 1);
   if (out_other)
      *out_other = writes_other_outputs;
   if (out_distance_groups)
      *out_distance_groups = distance_groups;
   if (out_position_adjacent)
      *out_position_adjacent = position_adjacent;
   return !writes_other_outputs &&
          lco_gs_plan_shape(
              varying_count, plan_emits, ctx->nir->info.gs.vertices_in,
              ctx->program->geometry_output_vertices, ctx->gs_record_special,
              (ctx->nir->info.outputs_written &
               BITFIELD64_BIT(VARYING_SLOT_PSIZ)) != 0,
              4 * ctx->gs_position_quads);
}

static const struct lco_gs_plan *
lco_gs_plan_for_stage(struct lco_isel_context *ctx, unsigned varying_count,
                      struct lco_gs_plan *storage, bool *out_shape,
                      bool *out_other)
{
   /* Share the shape gate with routing; publish whether static planning
    * succeeded. */
   bool writes_other_outputs = false;
   unsigned distance_groups = 0;
   bool position_adjacent = false;

   const bool shape =
       lco_gs_stage_is_planned(ctx, varying_count, &writes_other_outputs,
                               &distance_groups, &position_adjacent);
   if (out_shape)
      *out_shape = shape;
   if (out_other)
      *out_other = writes_other_outputs;
   if (shape) {
      lco_gs_plan_init(
          storage, varying_count, ctx->gs_emit_sites ? ctx->gs_emit_sites : 1,
          ctx->program->geometry_output_vertices, ctx->gs_record_special,
          4 * ctx->gs_position_quads, distance_groups);
      ctx->program->gs_record_plan = true;
      return storage;
   }
   ctx->program->gs_record_plan = false;
   return NULL;
}

/* Emit one statically numbered strip vertex using the stage record plan.
 * Payload scratch rotates over three sets to preserve in-flight records. */
static enum lco_status
lco_gs_emit_strip_output_body(struct lco_isel_context *ctx, unsigned layout,
                              unsigned varying_count, unsigned slot_index,
                              const struct lco_index *values, unsigned count,
                              unsigned emit_index, bool point_stream,
                              char *error, size_t error_size)
{
   /* Reviewed closed strip recipe: payload copies land in the closed
    * scratch registers, every slot write is preceded by the
    * slot-descriptor constant in the VGPR matching the slot number,
    * and the emit index rides the closed GK registers. */
   /* VJ8 names this site's separator register (lco_gs_emit_vj_register). */
   unsigned vj_register = lco_gs_emit_vj_register();

   /* The probe's copy sits here, before the payload is staged: from this point
    * to the emit the recipe writes the payload, the slot descriptors and the
    * emit index, so a name that survives that gap is not a write-to-read
    * hazard. */

   const struct lco_index *emit_values = values;

   /* The decision lives in one helper so the point-stream recipe takes the
    * same route as the strip body (lco_gs_plan_for_stage). */
   struct lco_gs_plan plan_storage;
   bool plan_shape_reason = false;
   bool plan_other_reason = false;
   const struct lco_gs_plan *plan =
       lco_gs_plan_for_stage(ctx, varying_count, &plan_storage,
                             &plan_shape_reason, &plan_other_reason);
   /* Trace the selected record and route for shader diagnostics. */
   if (debug_get_bool_option("LOONG_GS_TRACE_ROUTE", false))
      fprintf(stderr, "gsroute=%s varying=%u sites=%u declared=%u%c",
              plan != NULL ? "plan" : "strip", varying_count,
              ctx->gs_emit_sites, ctx->program->geometry_output_vertices, 10);
   /* Every geometry shape the compiler accepts is the plan's since the
    * ceiling reached five attributes (a864e261920), so a stage without one is
    * a bug in the shape gate rather than a second emitter to fall back to. */
   if (plan == NULL)
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "no geometry record plan for this shape");
   const bool plan_position_adjacent = plan != NULL && plan->position_block > 4;
   /* Trace the selected record and route for shader diagnostics. */
   if (debug_get_bool_option("LOONG_GS_TRACE_ROUTE", false)) {
      fprintf(stderr,
              "loongc: gs route=%s varying=%u sites=%u declared=%u multi=%d "
              "special=%d posadj=%d shape=%d other=%d vin=%u written=0x%llx\n",
              plan != NULL ? "plan" : "captured", varying_count,
              ctx->gs_emit_sites, ctx->program->geometry_output_vertices,
              (int)(plan == NULL && varying_count > 1),
              (int)((ctx->nir->info.outputs_written &
                     (BITFIELD64_BIT(VARYING_SLOT_LAYER) |
                      BITFIELD64_BIT(VARYING_SLOT_VIEWPORT))) != 0),
              (int)plan_position_adjacent, (int)plan_shape_reason,
              (int)plan_other_reason, ctx->nir->info.gs.vertices_in,
              (unsigned long long)ctx->nir->info.outputs_written);
   }
   struct lco_index payload[4 + 4 * LCO_GS_MAX_VARYINGS];

   const unsigned payload_emit = slot_index;
   for (unsigned component = 0; component < 3; ++component)
      payload[component] =
          lco_fixed(LCO_REG_VGPR, LCO_GS_PLAN_SCRATCH_BASE +
                                      4 * (payload_emit % 3) + component);
   payload[3] = emit_values[3];

   const bool adjacent_pairs =
       (layout >= 5 && varying_count == 1) || plan->adjacent;
   if (adjacent_pairs) {
      /* Reuse descriptor channels across emits to bound physical register
       * usage. */
      for (unsigned component = 0; component < 3; ++component)
         payload[component] = lco_fixed(LCO_REG_VGPR, 2 * component + 1);
      payload[3] = lco_fixed(LCO_REG_VGPR, 7);
      for (unsigned attribute = 0; attribute < varying_count; ++attribute)
         for (unsigned component = 0; component < 4; ++component)
            payload[4 + attribute * 4 + component] =
                lco_fixed(LCO_REG_VGPR, 9 + attribute * 8 + component);
   }
   for (unsigned attribute = 0; attribute < varying_count; ++attribute) {
      for (unsigned component = 0; component < 4; ++component) {
         const unsigned index = 4 + attribute * 4 + component;

         const bool plan_varying_scratch =
             varying_count == 1 && !adjacent_pairs;
         payload[index] =
             plan_varying_scratch
                 ? lco_fixed(LCO_REG_VGPR, LCO_GS_PLAN_SCRATCH_BASE + 12 +
                                               4 * (payload_emit % 3) +
                                               component)
             : varying_count == 1 ? emit_values[index]
                                  : lco_gs_multi_payload(attribute, component);
      }
   }
   for (unsigned component = 0; component < count; ++component) {
      if (payload[component].kind == emit_values[component].kind &&
          payload[component].value == emit_values[component].value &&
          payload[component].reg_class == emit_values[component].reg_class &&
          payload[component].modifiers == emit_values[component].modifiers)
         continue;
      if (!lco_build_v_mov_b32(&ctx->builder, payload[component],
                               emit_values[component]))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to copy the geometry emit payload");
   }

   const bool reverse_writes =
       lco_flag_value(LCO_FLAG_GS_WRITE_ORDER) &&
       !strcmp(lco_flag_value(LCO_FLAG_GS_WRITE_ORDER), "reverse");
   enum lco_status steps_status = lco_gs_emit_record_payload(
       ctx, plan, payload, varying_count, count, slot_index, emit_index,
       reverse_writes, error, error_size);
   if (steps_status != LCO_SUCCESS)
      return steps_status;
   enum lco_status psize_status =
       lco_gs_emit_point_size_slot(ctx, plan, emit_index, error, error_size);
   if (psize_status != LCO_SUCCESS)
      return psize_status;

   if (!lco_build_s_mov_imm_b32(&ctx->builder, lco_fixed(LCO_REG_SGPR, 0),
                                lco_constant(lco_gs_emit_descriptor(
                                    ctx, varying_count, emit_index))))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to restore the strip emit argument");
   if (emit_index == 0) {
      if (!lco_build_v_mov_b32(
              &ctx->builder,
              lco_fixed(LCO_REG_VGPR,
                        LCO_GS_DYN_SEP_VGPR + lco_gs_window_register_shift()),
              lco_constant(0)))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to initialize the strip separator");
   }

   const unsigned gk_register =
       (unsigned)debug_get_num_option("LOONG_GS_PLAN_GK", LCO_GS_PLAN_GK_VGPR);
   struct lco_index emit_index_vgpr = lco_fixed(LCO_REG_VGPR, gk_register);

   /* The written ordinal is the emit index: the site-index form was measured
    * to leave the image unchanged, so the probe that restored it is gone. */
   const unsigned gk_value = emit_index;
   if (!lco_build_v_mov_b32(&ctx->builder, emit_index_vgpr,
                            lco_constant(gk_value)))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to build the strip emit index");
   struct lco_index emit_argument;
   enum lco_status ga_status = lco_gs_strip_emit_argument(
       ctx, slot_index, &emit_argument, error, error_size);
   if (ga_status != LCO_SUCCESS)
      return ga_status;
   const struct lco_index vj_operand = lco_fixed(LCO_REG_VGPR, vj_register);
   struct lco_instr *emit =
       lco_gs_emit2_stream(ctx, point_stream)
           ? lco_build_v_emit2(&ctx->builder, emit_index_vgpr, emit_argument,
                               vj_operand)
           : lco_build_v_emit3(&ctx->builder, emit_index_vgpr, emit_argument,
                               vj_operand);
   if (!emit)
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to build the geometry emit");
   ctx->gs_last_emit = emit;

   if (varying_count > 1 && !lco_build_check(&ctx->builder))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to serialize the geometry emit");

   return lco_gs_emit_strip_window(ctx, plan, layout, varying_count, slot_index,
                                   emit_index, error, error_size);
}

static enum lco_status
lco_gs_emit_strip_output_slot(struct lco_isel_context *ctx,
                              const struct lco_index *values, unsigned count,
                              unsigned emit_index, bool point_stream,
                              char *error, size_t error_size)
{
   const unsigned layout = ctx->gs_emit_sites;
   const unsigned varying_count = lco_gs_varying_count(ctx);
   const unsigned slot_index = emit_index;
   return lco_gs_emit_strip_output_body(ctx, layout, varying_count, slot_index,
                                        values, count, emit_index, point_stream,
                                        error, error_size);
}

/* The dynamic route has no compile-time emit ordinal: it passes this
 * sentinel so the descriptor is computed from the runtime counter. */
#define LCO_GS_RUNTIME_EMIT_INDEX UINT32_MAX

/* The slot the emit names.  48 is outside the record's own channels; the
 * descriptor side band overwrites the VGPR whose number equals the slot, so
 * the trace value must be a register the recipe does not otherwise keep. */
#define LCO_GS_POINT_SIZE_SLOT 48

enum lco_status
lco_gs_emit_point_size_slot(struct lco_isel_context *ctx,
                            const struct lco_gs_plan *plan, unsigned emit_index,
                            char *error, size_t error_size)
{
   if (!ctx->gs_output_valid[VARYING_SLOT_PSIZ][0])
      return LCO_SUCCESS;

   /* Point size occupies the miscellaneous quad at position offset four.
    * Distance payloads must start after it, including in runtime records.
    */
   if (ctx->program->geometry_output_vertices > 1 && ctx->gs_position_quads < 2)
      return LCO_SUCCESS;

   const unsigned slot = LCO_GS_POINT_SIZE_SLOT;
   if (slot >= LCO_ABI_VISIBLE_VGPR_COUNT)
      return lco_isel_error(
          error, error_size, LCO_ERROR_UNSUPPORTED,
          "geometry point-size slot exceeds the register file");

   /* The value is copied out of the way first: the descriptor side-band
    * overwrites the VGPR whose number equals the physical slot, which may be
    * the register holding the point size itself. */
   struct lco_index point_size = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_mov_b32(&ctx->builder, point_size,
                            ctx->gs_outputs[VARYING_SLOT_PSIZ][0]) ||
       !lco_build_check(&ctx->builder))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to copy the geometry point size");

   /* The dynamic route re-executes one recipe per emit ordinal, so the
    * descriptor is computed from the runtime counter (the same shape the
    * position and varying descriptors use there). */
   const unsigned psiz_block =
       plan ? plan->position_block : 4 * ctx->gs_position_quads;
   /* Point size occupies the miscellaneous quad before distance payloads. */
   const unsigned psiz_payload = 4;
   if (emit_index == LCO_GS_RUNTIME_EMIT_INDEX) {
      const unsigned base =
          plan ? plan->position_descriptor_base + psiz_payload
               : (ctx->gs_position_descriptor_base + psiz_payload);
      struct lco_index offset = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_mul_u32(&ctx->builder, offset, ctx->gs_emit_index,
                               lco_constant(psiz_block)) ||
          !lco_build_v_add_imm_u32(&ctx->builder, offset, offset,
                                   lco_constant(base)) ||
          !lco_build_v_mov_b32(&ctx->builder, lco_fixed(LCO_REG_VGPR, slot),
                               offset) ||
          !lco_build_check(&ctx->builder) ||
          !lco_build_siowrrot(&ctx->builder, point_size, lco_constant(1),
                              lco_constant(ctx->gs_sio1_size - 1),
                              lco_constant(LCO_GS_SIO1_OFFSET),
                              lco_constant(slot)) ||
          !lco_build_check(&ctx->builder))
         return lco_isel_error(
             error, error_size, LCO_ERROR_OUT_OF_MEMORY,
             "failed to build the runtime geometry point-size slot");
      return LCO_SUCCESS;
   }

   const unsigned descriptor =
       plan ? plan->position_descriptor_base +
                  plan->position_block * emit_index + psiz_payload
            : ctx->gs_position_descriptor_base + psiz_block * emit_index +
                  psiz_payload;
   if (descriptor >= ctx->gs_sio1_size)
      return lco_isel_error(
          error, error_size, LCO_ERROR_UNSUPPORTED,
          "geometry point-size descriptor exceeds the SIO1 window");
   if (!lco_build_v_mov_imm_b32(&ctx->builder, lco_fixed(LCO_REG_VGPR, slot),
                                lco_constant(descriptor)) ||
       !lco_build_check(&ctx->builder) ||
       !lco_build_siowrrot(&ctx->builder, point_size, lco_constant(1),
                           lco_constant(ctx->gs_sio1_size - 1),
                           lco_constant(LCO_GS_SIO1_OFFSET),
                           lco_constant(slot)) ||
       !lco_build_check(&ctx->builder))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to build the geometry point-size slot");
   return LCO_SUCCESS;
}

static enum lco_status
lco_gs_emit_point_output_slot(struct lco_isel_context *ctx,
                              const struct lco_index *values, unsigned count,
                              unsigned emit_index, char *error,
                              size_t error_size)
{
   const unsigned layout = ctx->gs_emit_sites;
   const unsigned varying_count = lco_gs_varying_count(ctx);

   if (debug_get_bool_option("LOONG_GS_TRACE_ROUTE", false))
      fprintf(stderr,
              "loongc: gs route=plan-point varying=%u sites=%u declared=%u "
              "vin=%u\n",
              varying_count, ctx->gs_emit_sites,
              ctx->program->geometry_output_vertices,
              ctx->nir->info.gs.vertices_in);

   if (!layout || emit_index >= layout ||
       varying_count > LCO_GS_PLAN_MAX_VARYINGS)
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "point emit exceeds its record plan");

   struct lco_gs_plan point_plan_storage;
   lco_gs_plan_init(&point_plan_storage, varying_count,
                    ctx->gs_emit_sites ? ctx->gs_emit_sites : layout,
                    ctx->program->geometry_output_vertices,
                    ctx->gs_record_special,

                    4 * ctx->gs_position_quads, ctx->gs_distance_groups);
   const struct lco_gs_plan *point_plan = &point_plan_storage;

   struct lco_index payload[4 + 4 * LCO_GS_MAX_VARYINGS];
   for (unsigned component = 0; component < count; ++component) {
      payload[component] =
          lco_fixed(LCO_REG_VGPR,
                    component < 4 ? LCO_GS_PLAN_SCRATCH_BASE +
                                        4 * (emit_index % 3) + component
                                  : LCO_GS_PLAN_SCRATCH_BASE + 12 +
                                        4 * (emit_index % 3) + (component - 4));
      if (payload[component].value != values[component].value ||
          payload[component].kind != values[component].kind ||
          payload[component].reg_class != values[component].reg_class ||
          payload[component].modifiers != values[component].modifiers) {
         if (!lco_build_v_mov_b32(&ctx->builder, payload[component],
                                  values[component]))
            return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to copy a point emit payload");
      }
   }

   enum lco_status status = lco_gs_emit_record_payload(
      ctx, point_plan, payload, varying_count, count,
      emit_index, emit_index, false, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   const unsigned gk_register =
       (unsigned)debug_get_num_option("LOONG_GS_PLAN_GK", LCO_GS_PLAN_GK_VGPR);
   if (!lco_build_v_mov_b32(&ctx->builder, lco_fixed(LCO_REG_VGPR, gk_register),
                            lco_constant(emit_index)))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to build the point emit index");

   const struct lco_index ga_sgpr =
       lco_fixed(LCO_REG_SGPR, emit_index == 0 ? 0 : 1);
   if (!lco_build_s_mov_imm_b32(&ctx->builder, ga_sgpr,
                                lco_constant(lco_gs_emit_descriptor(
                                    ctx, varying_count, emit_index))))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to build the point emit argument");
   /* VJ names the VGPR that holds this site's separator payload: the same rule
    * the strip route reads, and the same register the mask below writes. */
   const unsigned vj_register = LCO_GS_DYN_SEP_VGPR;
   /* Point size rides the same per-vertex record as the position vector, so
    * its write belongs after the position slots and ahead of the emit. */
   {
      enum lco_status psize_status = lco_gs_emit_point_size_slot(
          ctx, point_plan, emit_index, error, error_size);
      if (psize_status != LCO_SUCCESS)
         return psize_status;
   }
   struct lco_instr *emit =
       lco_build_v_emit2(&ctx->builder, lco_fixed(LCO_REG_VGPR, gk_register),
                         ga_sgpr, lco_fixed(LCO_REG_VGPR, vj_register));
   if (!emit)
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to build the point emit");
   ctx->gs_last_emit = emit;

   if (emit_index == 0 &&
       !lco_build_s_mov_imm_b32(&ctx->builder, lco_fixed(LCO_REG_SGPR, 0),
                                lco_constant(0xfcffffff)))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to build the point window mask");
   const unsigned sep_dest = lco_gs_sep_dest_value(layout, emit_index);
   const unsigned sep_src = LCO_GS_DYN_SEP_VGPR;
   if (!lco_build_v_and_b32(&ctx->builder, lco_fixed(LCO_REG_VGPR, sep_dest),
                            lco_fixed(LCO_REG_VGPR, sep_src),
                            lco_fixed(LCO_REG_SGPR, 0)))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to rotate the point separator");
   /* The separator write's slot operand is a register whose *value* is the
    * channel, and for a point stream that channel is the site's own ordinal -
    * which is what the GK register already holds (the captured schedule used a
    * per-site scratch register for the same value). */
   if (!lco_build_siowrrot(&ctx->builder, lco_fixed(LCO_REG_VGPR, sep_dest),
                           lco_constant(1), lco_constant(ctx->gs_sio1_size - 1),
                           lco_constant(LCO_GS_SIO1_OFFSET),
                           lco_constant(gk_register)) ||
       !lco_build_check(&ctx->builder))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to build the point window write");
   return LCO_SUCCESS;
}

static enum lco_status
lco_gs_emit_output_slot(struct lco_isel_context *ctx,
                        const struct lco_index *values, unsigned count,
                        unsigned emit_index, char *error, size_t error_size)
{
   const unsigned layout = ctx->gs_emit_sites;
   const unsigned varying_count = lco_gs_varying_count(ctx);
   /* Every recipe below stages its payload in a local array of
    * 4 + 4 * LCO_GS_MAX_VARYINGS indices, filled from the stage's varying
    * count; a stage that declares more attributes than that would write past
    * the array.  The dynamic route states the same limit for itself, which is
    * what says it belongs here, once, for every route. */
   if (varying_count > LCO_GS_MAX_VARYINGS)
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "geometry stage writes more varying attributes than"
                            " the emit ring can stage");
   /* Emit opcodes select topology; EndPrimitive clears the separator state. */
   const bool strip_recipe =
       ctx->nir->info.gs.output_primitive == MESA_PRIM_TRIANGLE_STRIP ||
       ctx->nir->info.gs.output_primitive == MESA_PRIM_LINE_STRIP ||
       ctx->nir->info.gs.output_primitive == MESA_PRIM_POINTS;
   const bool point_stream =
       ctx->nir->info.gs.output_primitive == MESA_PRIM_POINTS;

   const unsigned layout_sites = layout;
   if (layout_sites == 0 || emit_index >= layout_sites)
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "more than the reviewed emitted vertices");
   /* Points keep the separator mask in s0 and use s1 for later GA values. */
   if (point_stream)
      return lco_gs_emit_point_output_slot(ctx, values, count, emit_index,
                                           error, error_size);
   if (strip_recipe)
      return lco_gs_emit_strip_output_slot(ctx, values, count, emit_index,
                                           point_stream, error, error_size);

   return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                         "invalid geometry output topology");
}

/* The GS primitive-id lane is VGPR1 only at entry.  The strip emit recipe
 * reuses VGPR1 as position payload, so capture it once and add the packed
 * restart-segment base.  Both gl_PrimitiveIDIn loads and the GS-direct xfb
 * record address consume this value. */
enum lco_status
lco_get_gs_primitive_id(struct lco_isel_context *ctx, struct lco_index *result,
                        bool add_segment_base, char *error, size_t error_size)
{
   if (ctx->gs_primitive_id_valid) {
      *result = ctx->gs_primitive_id;
      return LCO_SUCCESS;
   }

   const unsigned pid_vgpr =
       (unsigned)debug_get_num_option("LOONG_GS_PID_VGPR", 1);
   struct lco_index captured = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_mov_b32(&ctx->builder, captured,
                            lco_fixed(LCO_REG_VGPR, pid_vgpr)))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to capture the GS primitive id");
   struct lco_index fixup_dummy[3];
   struct lco_index fixup = lco_temp(ctx->program, LCO_REG_SGPR);
   for (unsigned d = 0; d < 3; ++d)
      fixup_dummy[d] = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_load_s_flat_w4(
           &ctx->builder, fixup, fixup_dummy[0], fixup_dummy[1], fixup_dummy[2],
           lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO),
           lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO + 1),
           lco_constant(LCO_ABI_GS_PRIMITIVE_ID_FIXUP_OFFSET)) ||
       !lco_build_check(&ctx->builder))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to load the GS primitive-id fixup");
   struct lco_index fixup_vgpr = lco_temp(ctx->program, LCO_REG_VGPR);
   enum lco_status fixup_status =
       lco_materialize_vgpr(ctx, fixup, &fixup_vgpr, error, error_size);
   if (fixup_status != LCO_SUCCESS)
      return fixup_status;
   struct lco_index fixup_hit = lco_temp(ctx->program, LCO_REG_LANE_MASK);
   if (!lco_build_v_cmp_eq_u32(&ctx->builder, fixup_hit, captured,
                               fixup_vgpr) ||
       !lco_build_check(&ctx->builder))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to test the GS primitive-id fixup");
   struct lco_index zero_id = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_mov_b32(&ctx->builder, zero_id, lco_constant(0)))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to build the GS primitive-id zero");
   struct lco_index fixed = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_select_b32(&ctx->builder, fixed, zero_id, captured,
                               fixup_hit) ||
       !lco_build_check(&ctx->builder))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to fix the GS primitive id");
   if (add_segment_base) {
      /* Primitive restart is emulated by splitting the draw into one
       * submission per restart segment (loongvk_split_primitive_restart),
       * so the hardware counter restarts at every segment while Vulkan
       * numbers primitives since the start of the DRAW.  The driver packs
       * the running ordinal of the segment's first primitive into the
       * second dword of the fixup vector (0x18c) and the shader adds it
       * back.  The fixup load above already fetched that dword as the
       * first scratch output, so no extra constant load is needed. */
      struct lco_index base = lco_temp(ctx->program, LCO_REG_VGPR);
      enum lco_status base_status =
          lco_materialize_vgpr(ctx, fixup_dummy[0], &base, error, error_size);
      if (base_status != LCO_SUCCESS)
         return base_status;
      struct lco_index carry = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      struct lco_index summed = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_add_u32(&ctx->builder, summed, carry, fixed, base) ||
          !lco_build_check(&ctx->builder))
         return lco_isel_error(
             error, error_size, LCO_ERROR_OUT_OF_MEMORY,
             "failed to add the GS primitive-id segment base");
      fixed = summed;
   }
   ctx->gs_primitive_id = fixed;
   ctx->gs_primitive_id_valid = true;
   *result = fixed;
   return LCO_SUCCESS;
}

/* GS-direct xfb (LOONGGPU_DELTA): the closed producer runs a separate SS
 * stage that walks the GS SIO0 ring; the open driver instead stores each
 * emitted record straight into the transform-feedback buffer.  The record
 * index is primitive_id * static_emit_sites + emit_index, so the hardware
 * primitive-id lane (VGPR1) provides the per-primitive base without an
 * extra ring walk. */
static enum lco_status
lco_emit_gs_xfb_stores(struct lco_isel_context *ctx, unsigned emit_index,
                       const struct lco_index *runtime_ordinal, char *error,
                       size_t error_size)
{
   const struct nir_xfb_info *xfb = ctx->nir->xfb_info;
   if (lco_debug_enabled(LCO_DEBUG_XFB))
      fprintf(stderr,
              "loong: gs xfb helper xfb=%p outputs=%u payload=%u sites=%u\n",
              (void *)xfb, xfb ? xfb->output_count : 0,
              ctx->options ? ctx->options->abi.xfb_payload_offset : 0,
              ctx->gs_emit_sites);
   if (!xfb || !ctx->options || !ctx->options->abi.xfb_payload_offset)
      return LCO_SUCCESS;
   /* GL transform feedback records the vertices of the geometry shader's
    * assembled output *primitives*: a 4-vertex triangle_strip stream is
    * six records (v0 v1 v2 / v2 v1 v3), and a strip interior vertex is
    * recorded once per triangle that uses it.  The counting pre-pass
    * banked each emit site's record offsets, so the per-invocation stride
    * is the assembled record span and this site stores to each of its
    * offsets.  Without assembly (the Vulkan frontend) the stream keeps the
    * raw per-site layout: one record per EmitVertex. */
   const bool assemble = ctx->gs_xfb_assemble && !runtime_ordinal;
   const unsigned span =
       assemble && ctx->gs_xfb_record_span ? ctx->gs_xfb_record_span
       : ctx->gs_emit_sites                ? ctx->gs_emit_sites
                            : ctx->program->geometry_output_vertices;
   if (!span)
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "xfb geometry emit has no output vertices");

   if (lco_debug_enabled(LCO_DEBUG_XFB))
      fprintf(stderr,
              "loong: gs xfb diag sites=%u assemble=%d span=%u recspan=%u "
              "site0_count=%u out_count=%u out0_16=%d out0_loc=%u buf=%u "
              "full=%d payload_valid=%d\n",
              ctx->gs_emit_sites, (int)ctx->gs_xfb_assemble, span,
              ctx->gs_xfb_record_span, ctx->gs_xfb_site_record_count[0],
              xfb->output_count,
              xfb->output_count ? (int)xfb->outputs[0].data_is_16bit : -1,
              xfb->output_count ? xfb->outputs[0].location : 0,
              xfb->output_count ? xfb->outputs[0].buffer : 0,
              (int)(xfb->output_count &&
                    ctx->gs_output_valid[xfb->outputs[0].location][0]),
              ctx->gs_output_valid[0][0] || ctx->gs_output_valid[1][0] ||
                  ctx->gs_output_valid[2][0] || ctx->gs_output_valid[3][0]);
   unsigned offsets[LCO_GS_MAX_EMITS];
   unsigned offset_count = 1;
   if (assemble) {
      offset_count = ctx->gs_xfb_site_record_count[emit_index];
      for (unsigned k = 0; k < offset_count; ++k)
         offsets[k] = ctx->gs_xfb_site_records[emit_index][k];
      /* An emit site that closes no output primitive (too few vertices for
       * one, e.g. a 2-vertex triangle_strip) stores nothing, exactly like
       * the raw path's out-of-range guard. */
      if (!offset_count)
         return LCO_SUCCESS;
   } else {
      offsets[0] = emit_index;
   }

   struct lco_index primitive_id;
   enum lco_status status =
       lco_get_gs_primitive_id(ctx, &primitive_id, false, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   struct lco_index sites;
   status =
       lco_materialize_vgpr(ctx, lco_constant(span), &sites, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   struct lco_index scaled = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_mul_u32(&ctx->builder, scaled, primitive_id, sites) ||
       !lco_build_check(&ctx->builder))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to build the xfb primitive base");

   for (unsigned rec = 0; rec < offset_count; ++rec) {
      struct lco_index record_id = lco_temp(ctx->program, LCO_REG_VGPR);
      /* Loop-carried emission keys the record off the runtime emit ordinal
       * (a compile-time site index would route every iteration of the
       * recipe to record 0).  v_add_u32 is the carry form: its second def
       * is a lane mask, not a VGPR. */
      if (runtime_ordinal
              ? !lco_build_v_add_u32(&ctx->builder, record_id,
                                     lco_temp(ctx->program, LCO_REG_LANE_MASK),
                                     scaled, *runtime_ordinal)
              : !lco_build_v_add_imm_u32(&ctx->builder, record_id, scaled,
                                         lco_constant(offsets[rec])))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to build the xfb record id");

      struct lco_index descriptor[4];
      struct lco_index address = {0};
      bool address_built = false;
      unsigned address_buffer = 0;
      /* Record-budget predicate shared by every buffer's store block: an
       * out-of-range record's guard redirect points at address 0, so storing
       * it would rewrite record 0 with this emit's data.  The stores are
       * masked with an EXEC narrowing, like the vertex-path xfb stores. */
      struct lco_index xfb_lane_ok = {0};
      bool xfb_lane_ok_valid = false;
      for (unsigned o = 0; o < xfb->output_count; ++o) {
         const nir_xfb_output_info *out = &xfb->outputs[o];
         if (out->data_is_16bit)
            continue;
         if (!address_built || out->buffer != address_buffer) {
            const uint32_t stride_bytes =
                (uint32_t)xfb->buffers[out->buffer].stride;
            struct lco_index stride;
            status = lco_materialize_vgpr(ctx, lco_constant(stride_bytes),
                                          &stride, error, error_size);
            if (status != LCO_SUCCESS)
               return status;
            address = lco_temp(ctx->program, LCO_REG_VGPR);
            if (!lco_build_v_mul_u32(&ctx->builder, address, record_id,
                                     stride) ||
                !lco_build_check(&ctx->builder))
               return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                     "failed to build the xfb address");
            struct lco_index count_dummy[3];
            struct lco_index count = lco_temp(ctx->program, LCO_REG_SGPR);
            for (unsigned d = 0; d < 3; ++d)
               count_dummy[d] = lco_temp(ctx->program, LCO_REG_SGPR);
            if (!lco_build_load_s_flat_w4(
                    &ctx->builder, count, count_dummy[0], count_dummy[1],
                    count_dummy[2],
                    lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO),
                    lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO + 1),
                    lco_constant(LCO_ABI_XFB_RECORD_COUNT_OFFSET)) ||
                !lco_build_check(&ctx->builder))
               return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                     "failed to load the xfb record count");
            struct lco_index lane_ok =
                lco_temp(ctx->program, LCO_REG_LANE_MASK);
            if (!lco_build_v_cmp_lt_u32(&ctx->builder, lane_ok, record_id,
                                        count) ||
                !lco_build_check(&ctx->builder))
               return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                     "failed to build the xfb lane guard");
            struct lco_index safe = lco_temp(ctx->program, LCO_REG_VGPR);
            if (!lco_build_v_mov_imm_b32(&ctx->builder, safe,
                                         lco_constant(0)) ||
                !lco_build_check(&ctx->builder))
               return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                     "failed to build the xfb safe address");
            struct lco_index selected = lco_temp(ctx->program, LCO_REG_VGPR);
            if (!lco_build_v_select_b32(&ctx->builder, selected, address, safe,
                                        lane_ok) ||
                !lco_build_check(&ctx->builder))
               return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                     "failed to select the xfb address");
            address = selected;
            xfb_lane_ok = lane_ok;
            xfb_lane_ok_valid = true;

            status = lco_xfb_payload_descriptor(ctx, out->buffer, descriptor,
                                                error, error_size);
            if (status != LCO_SUCCESS)
               return status;
            address_buffer = out->buffer;
            address_built = true;
         }
         unsigned component_mask = out->component_mask;
         if (lco_debug_enabled(LCO_DEBUG_XFB))
            fprintf(stderr,
                    "loong: gs xfb emit=%u loc=%u buffer=%u offset=%u "
                    "mask=0x%x valid=0x%x\n",
                    emit_index, out->location, out->buffer, out->offset,
                    component_mask,
                    (ctx->gs_output_valid[out->location][0] << 0) |
                        (ctx->gs_output_valid[out->location][1] << 1) |
                        (ctx->gs_output_valid[out->location][2] << 2) |
                        (ctx->gs_output_valid[out->location][3] << 3));
         struct lco_index store_data[4];
         uint32_t store_imm[4];
         unsigned store_count = 0;
         while (component_mask) {
            const unsigned c = u_bit_scan(&component_mask);
            if (!ctx->gs_output_valid[out->location][c])
               continue;
            struct lco_index data;
            status =
                lco_materialize_vgpr(ctx, ctx->gs_outputs[out->location][c],
                                     &data, error, error_size);
            if (status != LCO_SUCCESS)
               return status;
            store_data[store_count] = data;
            store_imm[store_count] =
                (uint32_t)out->offset + (c - out->component_offset) * 4u;
            store_count++;
         }
         /* Everything is materialized above, before EXEC narrows, so no lazily
          * emitted definition is computed for a subset of the lanes. */
         struct lco_index saved_exec = {0};
         const bool mask_stores = xfb_lane_ok_valid;
         if (mask_stores) {
            saved_exec = lco_temp(ctx->program, LCO_REG_SGPR);
            if (!lco_build_s_mov_b32(&ctx->builder, saved_exec,
                                     lco_fixed(LCO_REG_LANE_MASK, 0x7c)) ||
                !lco_build_s_and_b32(
                    &ctx->builder, lco_fixed(LCO_REG_LANE_MASK, 0x7c),
                    lco_fixed(LCO_REG_LANE_MASK, 0x7c), xfb_lane_ok) ||
                !lco_build_check(&ctx->builder))
               return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                     "failed to narrow the xfb store mask");
         }
         for (unsigned s = 0; s < store_count; ++s) {
            if (!lco_build_store_v_buff_b32(&ctx->builder, store_data[s],
                                            address, descriptor[0],
                                            lco_constant(store_imm[s])) ||
                !lco_build_check(&ctx->builder))
               return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                     "failed to build the xfb store");
         }
         if (mask_stores &&
             (!lco_build_s_mov_b32(&ctx->builder,
                                   lco_fixed(LCO_REG_LANE_MASK, 0x7c),
                                   saved_exec) ||
              !lco_build_check(&ctx->builder)))
            return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to restore the xfb store mask");
      }
   } /* for each assembled record offset */
   return LCO_SUCCESS;
}

/* ---- Dynamic-emit route (design doc 107) ------------------------------ */

/* One recipe serves every emit: the per-emit SIO1 descriptors are linear
 * functions of a runtime emit counter (closed captures: position
 * descriptor = 32 + 4*emit + component, varying descriptor =
 * base + 4*emit + component, GA window selector = 0x43 + 4*emit), so the
 * shader computes them from the counter instead of per-site constants.
 * Emission is clamped at runtime (emit_index < declared vertices_out),
 * which makes EmitVertex-in-loop and dynamic output counts compile
 * without unrolling.  Ring/channel register choices mirror the static
 * multi-varying path: position 36..39, varying planes from 44; the
 * input-read window (4..15) and the payload area (128..) stay untouched.
 * Every per-emit value rides VGPRs computed inside the recipe. */

/* Fixed recipe registers (below the payload base 128, above the input
 * read window).  Positions 36..39 overlap no other consumer on the
 * dynamic route (the static-table window registers are unused there). */
#define LCO_GS_DYN_GA_SGPR 0u  /* v_emit GA window selector      */
#define LCO_GS_DYN_GK_VGPR 45u /* v_emit emit-index VGPR */
/* Per-emit cut state.  Stage-1 hardware A/B (analysis/lg200_gs_dev.md 21:05)
 * proved v_emit3's VJ operand must name the VGPR carrying the separator
 * payload written after the emit: VJ=34 with the separator staged in v35
 * renders black.  The closed producer writes descriptor 0 / vertex ordinal
 * through slot 33 with that register as payload. */
#define LCO_GS_DYN_SEP_SLOT 33u /* separator descriptor VGPR + slot */
/* LCO_GS_DYN_SEP_VGPR lives in lco_instruction_selection.h: the block-0
 * prologue seeds it once for the whole shader. */
#define LCO_GS_DYN_SEP_SLOT_OPT                                                \
   ((unsigned)debug_get_num_option("LOONG_GS_DYN_SEP_SLOT",                    \
                                   LCO_GS_DYN_SEP_SLOT))

/* LCO_GS_DYN_PID_SLOT (primitive-id descriptor VGPR) is defined next to the
 * layer machine constants above: the layer special-payload probe uses it. */

static unsigned
lco_gs_dyn_channel(unsigned group, unsigned component)
{
   /* The dynamic recipe names one channel per component.  Which channel is a
    * free choice as long as the four of one emit stay distinct - the strip path
    * has the same freedom - so the groups are contiguous bases: position 9..12,
    * the first varying plane 13..16, the second 17..20.  Measured: the corpus
    * runs at 176/13/10 with this formula, one case better than the captured
    * assignment it replaces. */
   return 9 + 4 * group + component % 4;
}

/* The wide-declared position cull: M16's suballocation.multisample_resolve.
 * layers_6 rows (declared 44) pass with it off and fail with it on, while the
 * <= 32 skip guard is a measured win for dEQP-VK.geometry.layered.*.  Keeping
 * the two separable lets each family be measured on its own; the default is
 * the historical behaviour (LOONG_GS_LAYER_CULL=0). */
static enum lco_status
lco_gs_dynamic_recipe_cull(struct lco_isel_context *ctx, unsigned declared,
                           unsigned count, const struct lco_index *write_values,
                           struct lco_index *cull_values, bool *culled,
                           char *error, size_t error_size)
{
   *culled = false;

   if (ctx->options && ctx->options->abi.layer_filter_offset != 0 &&
       lco_gs_layer_guard_level() >= 1 &&
       debug_get_num_option("LOONG_GS_LAYER_CULL", 1) != 0 &&
       ctx->gs_output_valid[VARYING_SLOT_LAYER][0]) {
      struct lco_index fallback[4];
      for (unsigned c = 0; c < 4; ++c) {
         fallback[c] = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_mov_b32(&ctx->builder, fallback[c],
                                  lco_constant(c == 3 ? 0x3f800000u : 0)))
            return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to build the dynamic layer fallback");
      }
      struct lco_index filter = lco_temp(ctx->program, LCO_REG_SGPR);
      struct lco_index scratch_s[3];
      for (unsigned i = 0; i < ARRAY_SIZE(scratch_s); ++i)
         scratch_s[i] = lco_temp(ctx->program, LCO_REG_SGPR);
      struct lco_index filter_vgpr, layer_vgpr;
      struct lco_index keep = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      if (!lco_build_load_s_flat_w4(
              &ctx->builder, scratch_s[0], scratch_s[1], scratch_s[2], filter,
              lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO),
              lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO + 1),
              lco_constant(LCO_ABI_LAYER_FILTER_QUAD_OFFSET)) ||
          !lco_build_check(&ctx->builder))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to load the dynamic layer filter");
      enum lco_status cull_status =
          lco_materialize_vgpr(ctx, filter, &filter_vgpr, error, error_size);
      if (cull_status == LCO_SUCCESS)
         cull_status =
             lco_materialize_vgpr(ctx, ctx->gs_outputs[VARYING_SLOT_LAYER][0],
                                  &layer_vgpr, error, error_size);
      if (cull_status != LCO_SUCCESS)
         return cull_status;
      if (!lco_build_v_cmp_eq_u32(&ctx->builder, keep, layer_vgpr, filter_vgpr))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to build the dynamic layer compare");
      for (unsigned component = 0; component < count; ++component) {
         if (component >= 4) {
            cull_values[component] = write_values[component];
            continue;
         }
         struct lco_index culled = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_select_b32(&ctx->builder, culled,
                                     write_values[component],
                                     fallback[component], keep))
            return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to build the dynamic layer cull");
         cull_values[component] = culled;
      }
      *culled = true;
   }
   return LCO_SUCCESS;
}

/* Close the dynamic emit recipe: the GA argument, the point-size slot, the
 * per-emit index publication, v_emit2/3, the separator cut, the optional
 * probe padding, the counter advance and the re-entry at the join block. */
static enum lco_status
lco_gs_dynamic_recipe_finish(struct lco_isel_context *ctx,
                             struct lco_block *join, unsigned declared,
                             unsigned dyn_varying_count,
                             struct lco_index vary_quad_s, char *error,
                             size_t error_size)
{
   /* GA addresses the final varying component in the runtime record row. */
   const unsigned ga_value =
       ctx->gs_varying_descriptor_base +
       4 * (dyn_varying_count ? dyn_varying_count - 1 : 0) + 3;
   if (!lco_build_s_add_imm_u32(&ctx->builder,
                                lco_fixed(LCO_REG_SGPR, LCO_GS_DYN_GA_SGPR),
                                vary_quad_s, lco_constant(ga_value)))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to build the dynamic emit argument");

   /* Point size rides the same record as the position vector, so its
    * write belongs next to the position descriptors and ahead of the
    * emit.  This recipe serves every emit ordinal, so the descriptor is
    * derived from the runtime counter. */
   enum lco_status psize_status = lco_gs_emit_point_size_slot(
       ctx, NULL, LCO_GS_RUNTIME_EMIT_INDEX, error, error_size);
   if (psize_status != LCO_SUCCESS)
      return psize_status;

   /* Publish the per-emit index in the GK register (closed captures
    * place the emit index in a low VGPR before every emit). */
   if (!lco_build_v_mov_b32(&ctx->builder,
                            lco_fixed(LCO_REG_VGPR, LCO_GS_DYN_GK_VGPR),
                            ctx->gs_emit_index))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to publish the dynamic emit index");

   const bool wide_sep =
       lco_flag_value(LCO_FLAG_GS_WIDE_SEP) != NULL && declared > 8;
   const unsigned sep_vgpr = wide_sep ? 1u : LCO_GS_DYN_SEP_VGPR;
   const unsigned sep_slot = wide_sep ? 0u : LCO_GS_DYN_SEP_SLOT_OPT;
   const unsigned dyn_vj = wide_sep ? 1u : LCO_GS_DYN_SEP_VGPR;
   struct lco_instr *emit =
       (ctx->nir->info.gs.output_primitive == MESA_PRIM_TRIANGLE_STRIP
            ? lco_build_v_emit3
            : lco_build_v_emit2)(
           &ctx->builder, lco_fixed(LCO_REG_VGPR, LCO_GS_DYN_GK_VGPR),
           lco_fixed(LCO_REG_SGPR, LCO_GS_DYN_GA_SGPR), lco_constant(dyn_vj));
   if (!emit)
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to build the dynamic emit");
   ctx->gs_last_emit = emit;

   /* Per-emit cut (closed producer contract): after every v_emit3 write
    * the separator - descriptor = the current vertex ordinal through the
    * separator slot, payload = the register named by VJ.  Stage-1 A/B
    * showed the payload register must be the VJ target.  The closed
    * loop body masks the payload register IN PLACE (d=33 capture 1192:
    * v1 &= 0xfcffffff) - zeroing it here re-runs each turn and destroys
    * whatever v_emit3 staged in it, which the reviewed and wide arms
    * routes both preserve (their 3+ emit ladders pass; the loop route
    * went black exactly from the first completed triangle). */
   if (!lco_build_s_mov_imm_b32(&ctx->builder, lco_fixed(LCO_REG_SGPR, 10),
                                lco_constant(0xfcffffff)) ||
       !lco_build_v_and_b32(&ctx->builder, lco_fixed(LCO_REG_VGPR, sep_vgpr),
                            lco_fixed(LCO_REG_VGPR, sep_vgpr),
                            lco_fixed(LCO_REG_SGPR, 10)) ||
       !lco_build_s_mov_b32(&ctx->builder, lco_fixed(LCO_REG_SGPR, 11),
                            lco_fixed(LCO_REG_LANE_MASK, 0x7c)) ||
       /* The closed loop body gates the separator write with
        * exec &= GA (d=33 capture 1216); keep that gating so the cut
        * executes with the closed producer's active-lane set.
        * The gate is kept: the working-arms recipe has no gate and was proven
        * insensitive to it.  The builders return instr pointers: negate the
        * call so the chain reads "gate failed" and only an actual NULL errors.
        */
       !lco_build_s_and_b32(&ctx->builder, lco_fixed(LCO_REG_LANE_MASK, 0x7c),
                            lco_fixed(LCO_REG_SGPR, LCO_GS_DYN_GA_SGPR),
                            lco_fixed(LCO_REG_LANE_MASK, 0x7c)) ||
       !lco_build_v_mov_b32(&ctx->builder, lco_fixed(LCO_REG_VGPR, sep_slot),
                            ctx->gs_emit_index) ||
       !lco_build_siowrrot(&ctx->builder, lco_fixed(LCO_REG_VGPR, sep_vgpr),
                           lco_constant(1), lco_constant(ctx->gs_sio1_size - 1),
                           lco_constant(LCO_GS_SIO1_OFFSET),
                           lco_constant(sep_slot)) ||
       !lco_build_check(&ctx->builder) ||
       !lco_build_s_andn2_b32(&ctx->builder, lco_fixed(LCO_REG_LANE_MASK, 0x7c),
                              lco_fixed(LCO_REG_SGPR, 11),
                              lco_fixed(LCO_REG_LANE_MASK, 0x7c)) ||
       !lco_build_s_mov_b32(&ctx->builder, lco_fixed(LCO_REG_LANE_MASK, 0x7c),
                            lco_fixed(LCO_REG_SGPR, 11)))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to build the dynamic emit separator");

   /* Probe knob: pad the recipe with checks to test whether the SIO1
    * write path needs an instruction distance between emits. */
   const unsigned dyn_pad =
       (unsigned)debug_get_num_option("LOONG_GS_DYN_PAD", 0);
   for (unsigned pad = 0; pad < dyn_pad; ++pad)
      if (!lco_build_check(&ctx->builder))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to pad the dynamic emit recipe");

   /* Advance the counter: emit_index = emit_index + 1. */
   struct lco_index next = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_add_imm_u32(&ctx->builder, next, ctx->gs_emit_index,
                                lco_constant(1)) ||
       !lco_build_p_copy(&ctx->builder, ctx->gs_emit_index, next))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to advance the dynamic emit index");

   /* Re-enter the normal control flow at the join block. */
   if (!lco_build_b(&ctx->builder, lco_constant(join->index)))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to leave the dynamic emit recipe");
   ctx->builder = lco_builder_init(ctx->program, join);
   return LCO_SUCCESS;
}

/* Emit one runtime ordinal, clamped to the invocation vertex budget.
 * UNRESOLVED: broadcasting the first active lane ordinal does not establish
 * correctness for invocations with different emission counts. */
static enum lco_status
lco_gs_emit_dynamic_recipe(struct lco_isel_context *ctx,
                           const struct lco_index *values, unsigned count,
                           bool emit_xfb, unsigned declared, char *error,
                           size_t error_size)
{

   if (debug_get_bool_option("LOONG_GS_TRACE_ROUTE", false))
      fprintf(stderr,
              "loongc: gs route=dynamic-recipe varying=%u sites=%u declared=%u "
              "vin=%u\n",
              lco_gs_varying_count(ctx), ctx->gs_emit_sites, declared,
              ctx->nir->info.gs.vertices_in);
   struct lco_block *check = lco_program_create_block(ctx->program);
   struct lco_block *body = lco_program_create_block(ctx->program);
   struct lco_block *join = lco_program_create_block(ctx->program);
   if (!check || !body || !join)
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to allocate the dynamic emit blocks");
   ctx->gs_dynamic_block = body;
   ctx->gs_dynamic_join = join;
   ctx->gs_dynamic_emitted = true;

   /* Branch the current block into the clamp-check block; the
    * check block falls through into the recipe body block. */
   if (!lco_build_b(&ctx->builder, lco_constant(check->index)))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to enter the dynamic emit recipe");
   ctx->builder = lco_builder_init(ctx->program, check);

   struct lco_index emit_index = ctx->gs_emit_index;

   struct lco_index under = lco_temp(ctx->program, LCO_REG_LANE_MASK);
   struct lco_index declared_reg = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_mov_imm_b32(&ctx->builder, declared_reg,
                                lco_constant(declared)) ||
       !lco_build_v_cmp_lt_u32(&ctx->builder, under, emit_index,
                               declared_reg) ||
       !lco_build_czb(&ctx->builder, under, lco_constant(join->index))) {
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to build the dynamic emit clamp");
   }
   ctx->builder = lco_builder_init(ctx->program, body);

   /* Transform-feedback records belong inside the clamp: skipped emits
    * (emit ordinal >= declared) must not touch the XFB ring, and their
    * record id keys off the runtime emit ordinal. */
   if (emit_xfb) {
      enum lco_status xfb_status = lco_emit_gs_xfb_stores(
          ctx, 0, &ctx->gs_emit_index, error, error_size);
      if (xfb_status != LCO_SUCCESS)
         return xfb_status;
   }

   /* Broadcast the runtime ordinal to calculate scalar descriptor offsets. */
   struct lco_index ordinal_s = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index quad_s = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_v_firstv2s_b32(&ctx->builder, ordinal_s,
                                 ctx->gs_emit_index) ||
       !lco_build_s_mul_i32(&ctx->builder, quad_s, ordinal_s,
                            lco_constant(4 * ctx->gs_position_quads)))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to scale the dynamic emit index");
   /* Position payload and varying rows have independent strides. */
   const unsigned dyn_varying_count = (count - 4) / 4;
   struct lco_gs_record dyn_record;
   lco_gs_record_decide(dyn_varying_count, declared, ctx->gs_record_special,
                        ctx->gs_position_quads, &dyn_record);
   struct lco_index vary_quad_s = quad_s;
   if (dyn_record.varying_row != 4 * ctx->gs_position_quads) {
      vary_quad_s = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_mul_i32(&ctx->builder, vary_quad_s, ordinal_s,
                               lco_constant(dyn_record.varying_row)))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to scale the dynamic varying quad");
   }

   const struct lco_index *write_values = values;

   /* Declared counts past the compact ring's 32 emitted vertices (the
    * preprocess raises them by the two priming primitives) rotate the SIO1
    * window, so the record stream has to stay dense: every declared emit
    * must write a record (see lco_gs_layer_guard_wanted - a skipped site
    * leaves a hole and the whole draw stalls).  The per-layer filter is
    * therefore applied HERE as a position cull: a vertex whose gl_Layer is
    * not the layer this submission renders into is emitted at the origin, so
    * its primitive collapses to a zero-area point and rasterizes nothing,
    * while the record, the separator maintenance and the ordinal advance all
    * still happen. */
   struct lco_index cull_values[4 + 4 * LCO_GS_MAX_VARYINGS];
   bool culled = false;
   enum lco_status cull_status =
       lco_gs_dynamic_recipe_cull(ctx, declared, count, write_values,
                                  cull_values, &culled, error, error_size);
   if (cull_status != LCO_SUCCESS)
      return cull_status;
   if (culled)
      write_values = cull_values;

   for (unsigned component = 0; component < count; ++component) {
      const bool position = component < 4;
      const unsigned varying_component = component - 4;

      const unsigned varying_index = varying_component / 4;

      /* Each component needs a distinct physical descriptor register. */
      const unsigned slot =
          lco_gs_dyn_channel(position ? 0 : 1 + varying_index,
                             position ? component : varying_component);

      /* Semantic descriptor written to the side-band VGPR (the VGPR
       * whose number equals the physical slot): position =
       * gs_position_descriptor_base + 4*emit + c, varying =
       * descriptor_base + 4*N*emit + 4*attribute + c.  VOP inline
       * constants only encode 0..64 (lco_vop_constant_selector), so the
       * per-emit base is computed once per plane in a VGPR and each
       * component adds its small compile-time offset (0..3). */
      const unsigned base = position ? ctx->gs_position_descriptor_base
                                     : ctx->gs_varying_descriptor_base;
      const unsigned component_offset =
          position ? component
                   : 4 * varying_index + (unsigned)(varying_component % 4);
      /* Scalar descriptor chain: s3 = <emit quad> + base + offset, then
       * a scalar move into the descriptor VGPR (the closed producer
       * encodes the same s_add_imm + v_mov pair per component).  One
       * SSA temp per component: the recipe block re-executes per NIR
       * loop turn.  Position rows advance by one descriptor quad per
       * vertex; the varying rows advance by one quad per attribute. */
      struct lco_index desc_s = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_add_imm_u32(&ctx->builder, desc_s,
                                   position ? quad_s : vary_quad_s,
                                   lco_constant(base + component_offset)) ||
          !lco_build_v_mov_b32(&ctx->builder, lco_fixed(LCO_REG_VGPR, slot),
                               desc_s))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to publish the dynamic descriptor");

      /* Trace runtime payload channels and descriptor offsets. */
      if (debug_get_num_option("LOONG_GS_TRACE_EMIT3", 0))
         fprintf(stderr,
                 "loongc: dyn emit site=%u comp=%u slot=%u payload=t%u/%d "
                 "desc_offset=%u culled=%d\n",
                 (unsigned)ctx->gs_emit_count, component, slot,
                 write_values[component].value,
                 (int)write_values[component].reg_class,
                 base + component_offset, (int)culled);
      if (!lco_build_siowrrot(
              &ctx->builder, write_values[component], lco_constant(1),
              lco_constant(ctx->gs_sio1_size - 1),
              lco_constant(LCO_GS_SIO1_OFFSET), lco_constant(slot)) ||
          !lco_build_check(&ctx->builder))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to build the dynamic output slot");

      /* Interpolation consumes the varying copy above; clipping consumes
       * the same value in the emitted vertex's position payload.
       */
      if (!position && lco_gs_position_adjacent_distances(ctx) &&
          lco_gs_varying_is_distance(ctx, varying_index)) {
         const unsigned distance = lco_gs_distance_component(
            ctx, varying_index, varying_component % 4);
         const unsigned distance_slot = 2 * (4 + distance);
         const unsigned offset = ctx->gs_position_descriptor_base +
            ((ctx->gs_distance_groups == 1 && ctx->gs_position_quads > 2)
               ? 8 : lco_gs_distance_offset(ctx->gs_distance_groups)) + distance;
         struct lco_index desc = lco_temp(ctx->program, LCO_REG_SGPR);
         if (!lco_build_s_add_imm_u32(&ctx->builder, desc, quad_s,
                                      lco_constant(offset)) ||
             !lco_build_v_mov_b32(&ctx->builder,
                                  lco_fixed(LCO_REG_VGPR, distance_slot), desc) ||
             !lco_build_siowrrot(&ctx->builder, write_values[component],
                                 lco_constant(1),
                                 lco_constant(ctx->gs_sio1_size - 1),
                                 lco_constant(LCO_GS_SIO1_OFFSET),
                                 lco_constant(distance_slot)) ||
             !lco_build_check(&ctx->builder))
            return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to export runtime geometry distances");
      }

      if (component == 3 &&
          ctx->gs_output_valid[VARYING_SLOT_PRIMITIVE_ID][0] &&
          lco_flag_value(LCO_FLAG_GS_PID)) {
         struct lco_index pid_desc = lco_temp(ctx->program, LCO_REG_SGPR);
         if (!lco_build_s_mov_imm_b32(&ctx->builder, pid_desc,
                                      lco_constant(0)) ||
             !lco_build_v_mov_b32(&ctx->builder,
                                  lco_fixed(LCO_REG_VGPR, LCO_GS_DYN_PID_SLOT),
                                  pid_desc) ||
             !lco_build_siowrrot(
                 &ctx->builder, ctx->gs_outputs[VARYING_SLOT_PRIMITIVE_ID][0],
                 lco_constant(1), lco_constant(ctx->gs_sio1_size - 1),
                 lco_constant(LCO_GS_SIO1_OFFSET | 0x20),
                 lco_constant(LCO_GS_DYN_PID_SLOT)) ||
             !lco_build_check(&ctx->builder))
            return lco_isel_error(
                error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                "failed to build the dynamic primitive-id write");
      }
   }

   return lco_gs_dynamic_recipe_finish(ctx, join, declared, dyn_varying_count,
                                       vary_quad_s, error, error_size);
}

static enum lco_status
lco_gs_emit_dynamic_output_slot(struct lco_isel_context *ctx,
                                const struct lco_index *values, unsigned count,
                                bool emit_xfb, char *error, size_t error_size)
{
   const unsigned declared = ctx->program->geometry_output_vertices;

   /* Every emit site contributes one invocation per execution, so each one
    * builds its own guarded recipe (a loop-carried site re-enters its own
    * recipe through the loop back edge).  gs_dynamic_block only records that
    * an earlier site already built one; clear it here so a second site in the
    * same block or loop body is not silently dropped. */
   ctx->gs_dynamic_block = NULL;

   return lco_gs_emit_dynamic_recipe(ctx, values, count, emit_xfb, declared,
                                     error, error_size);
}

/* Select static descriptor arithmetic only when the record has sufficient
 * position capacity; otherwise emit through the runtime counter recipe. */
static enum lco_status
lco_gs_emit_vertex_recipe(struct lco_isel_context *ctx,
                          nir_intrinsic_instr *intrinsic, char *error,
                          size_t error_size)
{
   const unsigned varying_count = lco_gs_varying_count(ctx);
   if (varying_count > LCO_GS_MAX_VARYINGS)
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "geometry emit exceeds the reviewed varying ring");

   const unsigned route_record_capacity = lco_gs_plan_site_capacity(
       varying_count, ctx->program->geometry_output_vertices,
       ctx->gs_record_special, 4 * ctx->gs_position_quads);
   /* "The plan describes this stage" is the precondition for the static recipe,
    * so it is also what licenses the record's whole capacity.  A shape the plan
    * does not describe has no static recipe at all and stays on the
    * counter-keyed route; LOONG_GS_ROUTE_CAPACITY_ONLY keeps the capacity-only
    * A/B, and MIN2 with the old sixteen is the pre-rewrite behaviour. */
   const bool route_wide_ok =
       lco_gs_stage_is_planned(ctx, varying_count, NULL, NULL, NULL);
   const unsigned route_capacity =
       debug_get_bool_option("LOONG_GS_ROUTE_CAPACITY_ONLY", false) ||
               route_wide_ok
           ? route_record_capacity
           : MIN2(route_record_capacity, LCO_GS_MAX_EMITS);
   if (ctx->gs_dynamic_route &&
       !debug_get_bool_option("LOONG_GS_FORCE_GENERIC", false) &&
       ctx->program->geometry_output_vertices <= route_capacity &&
       ctx->gs_emit_sites > 0 && ctx->gs_emit_sites <= route_capacity) {
      ctx->gs_dynamic_route = false;
      return lco_select_gs_emit_vertex(ctx, intrinsic, error, error_size);
   }

   /* Dynamic route: one counter-keyed recipe serves every emit site;
    * see lco_gs_emit_dynamic_output_slot above (design doc 107). */
   if (ctx->gs_dynamic_route) {
      /* XFB records must (a) key off the runtime emit ordinal and (b) sit
       * inside the recipe clamp so skipped emits write nothing - both are
       * done inside lco_gs_emit_dynamic_output_slot. */
      struct lco_index values[4 + 4 * LCO_GS_MAX_VARYINGS];
      struct lco_index zero = {0};
      bool have_zero = false;
      for (unsigned i = 0; i < 4; ++i) {
         if (ctx->gs_output_valid[VARYING_SLOT_POS][i]) {
            values[i] = ctx->gs_outputs[VARYING_SLOT_POS][i];
            continue;
         }
         /* GL leaves gl_Position undefined when a shader emits without
          * writing it.  The transform-feedback path needs a real value and
          * the XFB tests rely on zeros; when the emit can rasterize, the
          * substitute has to sit OUTSIDE the clip volume instead: measured on
          * dEQP-VK.geometry.layered.2d_array.12_36_6.render_different_content,
          * whose layer 0 must stay empty - with zeros the two-primitive
          * prefix put a point at the origin there (R530).  x = y = 2 with
          * w = 1 is outside -w <= x,y <= w, so nothing rasterizes. */
         if (debug_get_bool_option("LOONG_GS_OFFSCREEN_POS", true) &&
             !ctx->nir->xfb_info) {
            static const uint32_t offscreen[4] = {0x40000000u, 0x40000000u, 0u,
                                                  0x3f800000u};
            values[i] = lco_temp(ctx->program, LCO_REG_VGPR);
            if (!lco_build_v_mov_b32(&ctx->builder, values[i],
                                     lco_constant(offscreen[i])))
               return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                     "failed to build the offscreen position");
            continue;
         }
         if (!have_zero) {
            zero = lco_temp(ctx->program, LCO_REG_VGPR);
            if (!lco_build_v_mov_b32(&ctx->builder, zero, lco_constant(0)))
               return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                     "failed to build the geometry zero");
            have_zero = true;
         }
         values[i] = zero;
      }
      for (unsigned attribute = 0; attribute < varying_count; ++attribute) {
         unsigned varying_slot;
         if (!lco_gs_varying_slot(ctx, attribute, &varying_slot))
            return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                                  "geometry varying bases are not dense");
         for (unsigned i = 0; i < 4; ++i) {
            if (ctx->gs_output_valid[varying_slot][i]) {
               values[4 + attribute * 4 + i] = ctx->gs_outputs[varying_slot][i];
               continue;
            }
            if (!have_zero) {
               zero = lco_temp(ctx->program, LCO_REG_VGPR);
               if (!lco_build_v_mov_b32(&ctx->builder, zero, lco_constant(0)))
                  return lco_isel_error(error, error_size,
                                        LCO_ERROR_OUT_OF_MEMORY,
                                        "failed to build the geometry zero");
               have_zero = true;
            }
            values[4 + attribute * 4 + i] = zero;
         }
      }
      if (debug_get_bool_option("LOONG_GS_TRACE_SITES", false)) {
         fprintf(stderr,
                 "gsdyn site=%u pos_valid=%d%d%d%d varyings=%u kinds=%c%c%c%c",
                 ctx->gs_emit_count, ctx->gs_output_valid[VARYING_SLOT_POS][0],
                 ctx->gs_output_valid[VARYING_SLOT_POS][1],
                 ctx->gs_output_valid[VARYING_SLOT_POS][2],
                 ctx->gs_output_valid[VARYING_SLOT_POS][3], varying_count,
                 values[0].kind == LCO_INDEX_TEMP ? 't' : 'c',
                 values[1].kind == LCO_INDEX_TEMP ? 't' : 'c',
                 values[2].kind == LCO_INDEX_TEMP ? 't' : 'c',
                 values[3].kind == LCO_INDEX_TEMP ? 't' : 'c');
         fputc(10, stderr);
      }
      enum lco_status status = lco_gs_emit_dynamic_output_slot(
          ctx, values, 4 + 4 * varying_count, true, error, error_size);
      if (status == LCO_SUCCESS)
         ctx->gs_emit_count++;
      return status;
   }

   struct lco_index values[4 + 4 * LCO_GS_MAX_VARYINGS];
   struct lco_index zero = {0};
   bool have_zero = false;
   for (unsigned i = 0; i < 4; ++i) {
      if (ctx->gs_output_valid[VARYING_SLOT_POS][i]) {
         values[i] = ctx->gs_outputs[VARYING_SLOT_POS][i];
      } else {
         /* GL leaves gl_Position undefined when the shader emits without
          * writing it.  Some transform-feedback tests rely on that with
          * rasterizer discard enabled, so the XFB path feeds zeros; when the
          * emit can rasterize the substitute must sit OUTSIDE the clip volume
          * instead (see the dynamic-route comment above - the two-primitive
          * prefix put a point at the origin in a layer that had to stay empty).
          */
         if (debug_get_bool_option("LOONG_GS_OFFSCREEN_POS", true) &&
             !ctx->nir->xfb_info) {
            static const uint32_t offscreen[4] = {0x40000000u, 0x40000000u, 0u,
                                                  0x3f800000u};
            values[i] = lco_temp(ctx->program, LCO_REG_VGPR);
            if (!lco_build_v_mov_b32(&ctx->builder, values[i],
                                     lco_constant(offscreen[i])))
               return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                     "failed to build the offscreen position");
            continue;
         }
         if (!have_zero) {
            zero = lco_temp(ctx->program, LCO_REG_VGPR);
            if (!lco_build_v_mov_b32(&ctx->builder, zero, lco_constant(0)))
               return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                     "failed to build the geometry zero");
            have_zero = true;
         }
         values[i] = zero;
      }
   }
   for (unsigned attribute = 0; attribute < varying_count; ++attribute) {
      unsigned varying_slot;
      if (!lco_gs_varying_slot(ctx, attribute, &varying_slot))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "geometry varying bases are not dense");
      for (unsigned i = 0; i < 4; ++i) {
         if (ctx->gs_output_valid[varying_slot][i]) {
            values[4 + attribute * 4 + i] = ctx->gs_outputs[varying_slot][i];
            continue;
         }
         if (!have_zero) {
            zero = lco_temp(ctx->program, LCO_REG_VGPR);
            if (!lco_build_v_mov_b32(&ctx->builder, zero, lco_constant(0)))
               return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                     "failed to build the geometry zero");
            have_zero = true;
         }
         values[4 + attribute * 4 + i] = zero;
      }
   }
   const unsigned site_index = ctx->gs_emit_count;

   /* LOONG_GS_GLOBAL_ORDINAL=1 keeps the site index, i.e. numbers the record
    * across the whole static sequence (0..sites-1) instead of restarting every
    * primitive.  That is the A/B for multi-segment shaders: max_vertices counts
    * every vertex an invocation emits, so a shader that cuts after each segment
    * may have to place its segments in consecutive slots.  The closed
    * producer's GL assembly for the dEQP-VK expander shape is consistent with
    * either reading (it cuts and its channels ascend), so the answer comes from
    * this switch on dEQP-VK.geometry.input.basic_primitive. */
   const unsigned emit_index =
       !debug_get_bool_option("LOONG_GS_GLOBAL_ORDINAL", false) &&
               ctx->gs_site_ordinal && site_index < ctx->gs_site_ordinal_count
           ? ctx->gs_site_ordinal[site_index]
           : site_index;
   /* LOONG_GS_TRACE_SITES: which components this site's record actually
    * carries.  A site whose POSITION components are all invalid writes the
    * substitute, and the transcript alone cannot tell that from a wrong
    * computation - the two look identical in the framebuffer. */
   enum lco_status status =
       lco_emit_gs_xfb_stores(ctx, site_index, NULL, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   status = lco_gs_emit_output_slot(ctx, values, 4 + 4 * varying_count,
                                    emit_index, error, error_size);
   if (status == LCO_SUCCESS)
      ctx->gs_emit_count++;
   return status;
}

static unsigned
lco_gs_layer_guard_level(void)
{
   return (unsigned)debug_get_num_option("LOONG_GS_LAYER_GUARD_LEVEL", 4);
}

static bool
lco_gs_layer_guard_wanted(const struct lco_isel_context *ctx)
{
   /* Observation, not inference: the guard is only wanted once the layer
    * output is valid, so a stage whose gl_Layer store is selected after some
    * emits has those emits unfiltered.  Print the gate's inputs so the
    * per-emit-site decision can be read off the compile of a probe shader. */
   if (debug_get_num_option("LOONG_GS_TRACE_GUARD", 0))
      fprintf(stderr,
              "GUARD emitcnt=%u emitsites=%u outverts=%u offset=%u level=%u "
              "open=%d valid=%d writes=%d decl=%u\n",
              (unsigned)ctx->gs_emit_count, (unsigned)ctx->gs_emit_sites,
              (unsigned)ctx->program->geometry_output_vertices,
              ctx->options ? ctx->options->abi.layer_filter_offset : 0,
              lco_gs_layer_guard_level(), (int)ctx->gs_layer_guard_open,
              (int)ctx->gs_output_valid[VARYING_SLOT_LAYER][0],
              (int)ctx->program->writes_layer,
              (unsigned)ctx->nir->info.gs.vertices_out);

   if (!(ctx->options && ctx->options->abi.layer_filter_offset != 0 &&
         lco_gs_layer_guard_level() >= 1 && !ctx->gs_layer_guard_open &&
         ctx->gs_output_valid[VARYING_SLOT_LAYER][0]))
      return false;

   /* Past the compact ring's 32 emitted vertices the SIO1 window rotates, and a
    * rotating window only drains while the record stream is dense: a skipped
    * site leaves a hole and the whole draw stalls (measured: decl32 with the
    * skip-guard renders its layer, decl33/decl36 report draw=0, and advancing
    * the skipped site's ordinal without writing a record does not help - the
    * missing records are what stalls it).  Those shapes cull the geometry in
    * the loop recipe instead (lco_gs_emit_dynamic_output_slot). */
   /* LOONG_GS_GUARD_MAX_DECL is the A/B for the bound itself: the prefix quirk
    * raises vertices_out by eight (two priming primitives), so a shader that
    * declares 32 and writes gl_Layer arrives here as 40 and loses its guard -
    * measured on dEQP-VK.geometry.layered.3d.64_64_8.render_to_all, which
    * renders every layer identically with the prefix and passes with
    * LOONG_GS_NO_PREFIX=1.  If the guard survives a 40-record window, the bound
    * is the fix; if the draw stalls, the bound is real and the wide shapes need
    * the position cull instead (lco_gs_dynamic_recipe_cull). */

   const unsigned guard_max_decl =
       (unsigned)debug_get_num_option("LOONG_GS_GUARD_MAX_DECL", 64);
   if (ctx->program->geometry_output_vertices > guard_max_decl)
      return false;

   /* Only a stage with static emit sites knows its lead site at compile time.
    * A loop-carried emitter has none, so it is exempted on the runtime emit
    * ordinal in the guard's compare instead (lco_gs_layer_guard_close). */
   return ctx->gs_emit_sites == 0 || ctx->gs_emit_count != 0;
}

/* Allocate the join only after the guarded recipe. Register allocation uses
 * block order for live intervals, so an early join creates false overlaps. */
static enum lco_status
lco_gs_layer_guard_open(struct lco_isel_context *ctx,
                        struct lco_block **join_out,
                        struct lco_block **check_out, char *error,
                        size_t error_size)
{

   struct lco_block *check = lco_program_create_block(ctx->program);
   struct lco_block *body = lco_program_create_block(ctx->program);
   if (!check || !body)
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to allocate the geometry layer guard");
   if (!lco_build_b(&ctx->builder, lco_constant(check->index)))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to enter the geometry layer guard");
   ctx->builder = lco_builder_init(ctx->program, body);
   *join_out = NULL;
   *check_out = check;
   return LCO_SUCCESS;
}

static enum lco_status
lco_gs_layer_guard_close(struct lco_isel_context *ctx, struct lco_block *join,
                         struct lco_block *check, char *error,
                         size_t error_size)
{
   /* The join is created here, after the recipe's own blocks, so that its index
    * is higher than every block that branches to it (see the note in
    * lco_gs_layer_guard_open: the allocator reads block index as execution
    * order). */
   if (join == NULL)
      join = lco_program_create_block(ctx->program);
   if (!join)
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to allocate the geometry layer guard join");
   /* The recipe left the builder on its own continuation block. */
   if (!lco_build_b(&ctx->builder, lco_constant(join->index)))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to leave the guarded geometry emit");
   ctx->builder = lco_builder_init(ctx->program, check);

   const unsigned level = lco_gs_layer_guard_level();
   if (level <= 1) {
      /* Level 1: guard blocks with unconditional transfers only. */
      if (!lco_build_b(&ctx->builder, lco_constant(join->index)))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to close the geometry layer guard");
      ctx->builder = lco_builder_init(ctx->program, join);
      return LCO_SUCCESS;
   }
   if (level == 3) {
      /* Level 3: compare the layer against a compile-time value, with no
       * constant-root load at all.  The value is a probe constant (the CTS
       * render_to_one target layer of the 12_36_6 shape); the level exists
       * only to separate the compare from the load. */
      struct lco_index layer_vgpr;
      enum lco_status layer_status =
          lco_materialize_vgpr(ctx, ctx->gs_outputs[VARYING_SLOT_LAYER][0],
                               &layer_vgpr, error, error_size);
      if (layer_status != LCO_SUCCESS)
         return layer_status;
      struct lco_index probe_layer;
      layer_status = lco_materialize_vgpr(ctx, lco_constant(3), &probe_layer,
                                          error, error_size);
      if (layer_status != LCO_SUCCESS)
         return layer_status;
      struct lco_index keep_probe = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      if (!lco_build_v_cmp_eq_u32(&ctx->builder, keep_probe, layer_vgpr,
                                  probe_layer) ||
          !lco_build_czb(&ctx->builder, keep_probe, lco_constant(join->index)))
         return lco_isel_error(
             error, error_size, LCO_ERROR_OUT_OF_MEMORY,
             "failed to build the geometry layer probe guard");
      ctx->builder = lco_builder_init(ctx->program, join);
      return LCO_SUCCESS;
   }

   struct lco_index filter = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index scratch[3];
   for (unsigned i = 0; i < ARRAY_SIZE(scratch); ++i)
      scratch[i] = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_load_s_flat_w4(
           &ctx->builder, scratch[0], scratch[1], scratch[2], filter,
           lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO),
           lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO + 1),
           lco_constant(LCO_ABI_LAYER_FILTER_QUAD_OFFSET)) ||
       !lco_build_check(&ctx->builder))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to load the geometry layer filter");
   if (level == 2) {
      /* Level 2: the load is in the stream but the branch condition is the
       * hardware active mask (always non-zero here), so the recipe still
       * runs and only the load's effect is being probed. */
      if (!lco_build_czb(&ctx->builder, lco_fixed(LCO_REG_LANE_MASK, 0x7c),
                         lco_constant(join->index)))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to build the geometry layer load probe");
      ctx->builder = lco_builder_init(ctx->program, join);
      return LCO_SUCCESS;
   }

   /* One lane-mask compare only.  "Keep every primitive" (bit 31 of the
    * filter) is folded into the branch condition instead of a second
    * comparison: the filter's bit 31 is ORed into the mask, so the mask is
    * non-zero whenever the frontend asked for no filtering. */
   struct lco_index filter_vgpr;
   enum lco_status status =
       lco_materialize_vgpr(ctx, filter, &filter_vgpr, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   struct lco_index layer_vgpr;
   status = lco_materialize_vgpr(ctx, ctx->gs_outputs[VARYING_SLOT_LAYER][0],
                                 &layer_vgpr, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   struct lco_index keep = lco_temp(ctx->program, LCO_REG_LANE_MASK);
   if (!lco_build_v_cmp_eq_u32(&ctx->builder, keep, layer_vgpr, filter_vgpr))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to build the geometry layer compare");
   /* The lead emit of a loop-carried emitter is the one whose RUNTIME ordinal
    * is zero; its plumbing has to run in every replay (same measurement as
    * the static exemption in lco_gs_layer_guard_wanted). */
   if (ctx->gs_emit_sites == 0) {
      struct lco_index lead = lco_temp(ctx->program, LCO_REG_LANE_MASK);

      struct lco_index keep_or = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      if (!lco_build_v_cmp_eq_u32(&ctx->builder, lead, ctx->gs_emit_index,
                                  lco_constant(0)) ||
          !lco_build_s_or_b32(&ctx->builder, keep_or, keep, lead))
         return lco_isel_error(
             error, error_size, LCO_ERROR_OUT_OF_MEMORY,
             "failed to build the geometry lead-emit exemption");
      keep = keep_or;
   }

   /* czb jumps when the condition is zero: a primitive that is not in this
    * submission's layer skips its whole emit recipe. */
   if (!lco_build_czb(&ctx->builder, keep, lco_constant(join->index)))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to build the geometry layer guard");
   ctx->builder = lco_builder_init(ctx->program, join);
   return LCO_SUCCESS;
}

enum lco_status
lco_select_gs_emit_vertex(struct lco_isel_context *ctx,
                          nir_intrinsic_instr *intrinsic, char *error,
                          size_t error_size)
{

   if (lco_debug_enabled(LCO_DEBUG_GSEMIT2))
      fprintf(stderr,
              "loongc: emit_vertex (guard=%d out_prim=%u inv=%u vin=%u)\n",
              (int)lco_gs_layer_guard_wanted(ctx),
              (unsigned)ctx->nir->info.gs.output_primitive,
              (unsigned)ctx->nir->info.gs.invocations,
              (unsigned)ctx->nir->info.gs.vertices_in);

   if (lco_flag_enabled(LCO_FLAG_GS_TRACE_POS))
      fprintf(stderr,
              "POS site=%u valid=%d%d%d%d writes_pos=%d writes_layer=%d "
              "dynamic=%d\n",
              (unsigned)ctx->gs_emit_count,
              (int)ctx->gs_output_valid[VARYING_SLOT_POS][0],
              (int)ctx->gs_output_valid[VARYING_SLOT_POS][1],
              (int)ctx->gs_output_valid[VARYING_SLOT_POS][2],
              (int)ctx->gs_output_valid[VARYING_SLOT_POS][3],
              (int)((ctx->nir->info.outputs_written &
                     BITFIELD64_BIT(VARYING_SLOT_POS)) != 0),
              (int)((ctx->nir->info.outputs_written &
                     BITFIELD64_BIT(VARYING_SLOT_LAYER)) != 0),
              (int)ctx->gs_dynamic_route);
   if (!lco_gs_layer_guard_wanted(ctx))
      return lco_gs_emit_vertex_recipe(ctx, intrinsic, error, error_size);

   struct lco_block *join = NULL;
   struct lco_block *check = NULL;
   enum lco_status status =
       lco_gs_layer_guard_open(ctx, &join, &check, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   /* The dynamic route re-enters this entry point to build its static
    * template dispatch; that inner call must not open a second guard. */
   ctx->gs_layer_guard_open = true;
   status = lco_gs_emit_vertex_recipe(ctx, intrinsic, error, error_size);
   ctx->gs_layer_guard_open = false;
   if (status != LCO_SUCCESS)
      return status;
   return lco_gs_layer_guard_close(ctx, join, check, error, error_size);
}

enum lco_status
lco_select_gs_end_primitive(struct lco_isel_context *ctx, char *error,
                            size_t error_size)
{
   if (lco_debug_enabled(LCO_DEBUG_GSEMIT2))
      fprintf(stderr, "loongc: end_primitive\n");

   /* Point streams have no strip assembly to reset; the closed points
    * probes emit without any separator writes.  CTS conversion
    * triangles_to_points loses spread points when the mark fires for
    * point output. */
   if (ctx->nir->info.gs.output_primitive == MESA_PRIM_POINTS)
      return LCO_SUCCESS;
   /* A cut can precede an emit in program order but follow one at runtime
    * through a loop back edge. Always reset the runtime recipe's separator;
    * the static last-emit tracker cannot decide whether this cut is dead.
    */
   if (ctx->gs_dynamic_route) {
      const bool wide_sep = lco_flag_value(LCO_FLAG_GS_WIDE_SEP) != NULL &&
                            ctx->program->geometry_output_vertices > 8;
      const unsigned separator = wide_sep ? 1u : LCO_GS_DYN_SEP_VGPR;
      ctx->gs_last_emit = NULL;
      if (!lco_build_v_mov_b32(&ctx->builder,
                               lco_fixed(LCO_REG_VGPR, separator),
                               lco_constant(0)))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to reset the geometry cut payload");
      return LCO_SUCCESS;
   }
   if (ctx->gs_last_emit) {
      /* Both live separator copies must be cleared before a new strip. */
      if (!lco_build_v_mov_b32(&ctx->builder,
                               lco_fixed(LCO_REG_VGPR, LCO_GS_DYN_SEP_VGPR),
                               lco_constant(0)) ||
          !lco_build_v_mov_b32(&ctx->builder,
                               lco_fixed(LCO_REG_VGPR, LCO_GS_SEP_SCRATCH_VGPR),
                               lco_constant(0)))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to reset the geometry cut payload");
      ctx->gs_last_emit = NULL;
   }
   return LCO_SUCCESS;
}

/* Complete output primitives produced by `n` vertices of one
 * EndPrimitive-delimited run of `prim`.  A run closes at EndPrimitive and at
 * the end of the invocation, so a strip of n vertices is n-2 triangles
 * (n-1 lines) rather than floor(n/3); the list topologies are not valid GS
 * outputs but are handled for completeness.  Kept local so the shared
 * compiler does not depend on the gallium u_prim helper (loongvk links this
 * code too). */
unsigned
lco_gs_run_primitives(enum mesa_prim prim, unsigned n)
{
   switch (prim) {
   case MESA_PRIM_POINTS:
      return n;
   case MESA_PRIM_LINES:
      return n / 2;
   case MESA_PRIM_LINE_LOOP:
      return n >= 2 ? n : 0;
   case MESA_PRIM_LINE_STRIP:
      return n >= 2 ? n - 1 : 0;
   default:
      return n >= 3 ? n - 2 : 0;
   }
}

/* Transform-feedback records one closed run of `n` emitted vertices of
 * `prim` consumes once the vertices are assembled into output primitives:
 * every output primitive contributes one record per vertex. */
static unsigned
lco_gs_run_records(enum mesa_prim prim, unsigned n)
{
   switch (prim) {
   case MESA_PRIM_POINTS:
      return n;
   case MESA_PRIM_LINE_STRIP:
      return n >= 2 ? 2 * (n - 1) : 0;
   case MESA_PRIM_TRIANGLE_STRIP:
      return n >= 3 ? 3 * (n - 2) : 0;
   default:
      /* Not a valid geometry output topology; the raw per-site order is
       * kept, so one record per emitted vertex. */
      return n;
   }
}

/* Append one assembled record offset to `site`'s list.  The list is sized
 * by the reviewed emit cap: a site that belongs to more assembled primitives
 * than that (a fan hub, or a run longer than the cap) simply keeps the first
 * LCO_GS_MAX_EMITS offsets rather than writing past the table. */
static void
lco_gs_run_record_add(struct lco_gs_emit_count *count, unsigned site,
                      unsigned record)
{
   if (site >= LCO_GS_MAX_EMITS ||
       count->site_record_count[site] >= LCO_GS_MAX_EMITS)
      return;
   count->site_records[site][count->site_record_count[site]++] =
       (uint16_t)record;
}

/* Assign the assembled transform-feedback records of one closed run of
 * `n` emitted vertices to the sites that make them up.  GL records the
 * vertices of the output *primitives*, so a strip interior vertex is
 * recorded once per primitive that uses it and an odd triangle is recorded
 * in reversed winding (see draw_decompose_tmp.h, the same assembly the
 * shared Gallium stream-output path performs).  `base` is the run's first
 * record.  Only the three valid geometry output topologies are assembled;
 * anything else keeps the raw one-record-per-site order. */
static void
lco_gs_assign_run_records(struct lco_gs_emit_count *count, unsigned base,
                          unsigned n)
{
   if (count->run.count != n)
      return;
   /* `run.count` keeps counting past the reviewed cap while only the first
    * LCO_GS_MAX_EMITS sites are stored, so a longer run has no
    * representable assignment; bail out before indexing sites[] past its
    * end.  A run this long also takes the dynamic emit route, which keeps
    * the raw per-emit layout, so nothing consumes the table. */
   if (n > LCO_GS_MAX_EMITS)
      return;
   switch (count->output_primitive) {
   case MESA_PRIM_LINE_STRIP:
      for (unsigned i = 0; i < n; ++i) {
         const unsigned s = count->run.sites[i];
         if (i > 0)
            lco_gs_run_record_add(count, s, base + 2 * (i - 1) + 1);
         if (i + 1 < n)
            lco_gs_run_record_add(count, s, base + 2 * i);
      }
      return;
   case MESA_PRIM_TRIANGLE_STRIP:
      for (unsigned t = 0; t + 2 < n; ++t) {
         /* Even triangles keep the strip order; odd triangles swap their
          * first two vertices so every facet has the same winding. */
         const unsigned a = count->run.sites[t];
         const unsigned b = count->run.sites[t + 1];
         const unsigned c = count->run.sites[t + 2];
         const unsigned first = (t & 1) ? b : a;
         const unsigned second = (t & 1) ? a : b;
         lco_gs_run_record_add(count, first, base + 3 * t + 0);
         lco_gs_run_record_add(count, second, base + 3 * t + 1);
         lco_gs_run_record_add(count, c, base + 3 * t + 2);
      }
      return;
   default:
      /* Not a valid geometry output topology: keep the raw order. */
      for (unsigned i = 0; i < n; ++i) {
         const unsigned s = count->run.sites[i];
         lco_gs_run_record_add(count, s, base + i);
      }
      return;
   }
}

/* Close the run currently open in `count`: bank its complete primitives
 * and append an assembled record assignment for its sites. */
void
lco_gs_close_run(struct lco_gs_emit_count *count)
{
   const unsigned n = count->run.count;
   if (!n)
      return;
   if (count->assemble) {
      lco_gs_assign_run_records(count, count->records, n);
      /* Advance past this run's assembled records: one output primitive
       * contributes as many records as it has vertices. */
      count->records += lco_gs_run_records(count->output_primitive, n);
   } else {
      count->records += n;
   }
   /* A run closes at EndPrimitive *and* at the end of the invocation, so the
    * complete-primitive tally belongs here: a shader whose last run is never
    * explicitly terminated (the common case - the CTS geometry emitters just
    * fall off the end) still generated that run's primitives.  Counting only
    * in the EndPrimitive arm reported zero for such shaders, which made
    * GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN read 0. */
   count->primitives +=
       lco_gs_run_primitives(count->output_primitive, count->run_vertices);
   count->run.count = 0;
}

/* Records one geometry-shader invocation stores with its emitted vertices
 * assembled into output primitives.  Mirrors the counting walk the compile
 * path uses, so a caller that has not prepared the variant yet still derives
 * the same span. */
unsigned
lco_gs_xfb_record_span_from_nir(nir_shader *nir)
{
   if (!nir || nir->info.stage != MESA_SHADER_GEOMETRY)
      return 0;
   struct lco_gs_emit_count count = {0};
   count.output_primitive = nir->info.gs.output_primitive;
   count.assemble = true;
   lco_gs_cf_count_emits(&nir_shader_get_entrypoint(nir)->body, false, &count);
   lco_gs_close_run(&count);
   return count.dynamic ? 0 : count.records;
}

void
lco_gs_cf_count_emits(struct exec_list *cf_list, bool in_loop,
                      struct lco_gs_emit_count *count)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list)
   {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block)
         {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intrinsic = nir_instr_as_intrinsic(instr);
            if (intrinsic->intrinsic != nir_intrinsic_emit_vertex &&
                intrinsic->intrinsic !=
                    nir_intrinsic_emit_vertex_with_counter &&
                intrinsic->intrinsic != nir_intrinsic_end_primitive &&
                intrinsic->intrinsic !=
                    nir_intrinsic_end_primitive_with_counter)
               continue;
            if (in_loop) {
               count->dynamic = true;
            } else if (intrinsic->intrinsic == nir_intrinsic_emit_vertex ||
                       intrinsic->intrinsic ==
                           nir_intrinsic_emit_vertex_with_counter) {
               if (count->run.count < LCO_GS_MAX_EMITS)
                  count->run.sites[count->run.count] = (uint16_t)count->sites;
               count->run.count++;
               count->sites++;
               count->run_vertices++;
            } else {
               /* EndPrimitive closes the current strip/fan: bank its
                * complete primitives and its assembled records, then start
                * a new run (lco_gs_close_run does both). */
               lco_gs_close_run(count);
               count->run_vertices = 0;
            }
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         lco_gs_cf_count_emits(&nif->then_list, in_loop, count);
         lco_gs_cf_count_emits(&nif->else_list, in_loop, count);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         lco_gs_cf_count_emits(&loop->body, true, count);
         /* Emits reached only from the loop's continue construct still run
          * once per iteration; counting them keeps the divergent fallback
          * from being skipped (the static template would be repeated). */
         lco_gs_cf_count_emits(&loop->continue_list, true, count);
         break;
      }
      default:
         break;
      }
   }
}

/* Commit the invocation's vertex count before exporting SIO1. */
/* Commit the invocation count to SIO1 channel zero before sioexport. The
 * runtime route uses its counter; static point output can reuse GK after
 * the final emit, without a count-indexed register table. */
enum lco_status
lco_select_gs_emit_header(struct lco_isel_context *ctx, char *error,
                          size_t error_size)
{
   ctx->program->export_channels =
       ctx->gs_export_channels ? ctx->gs_export_channels : ctx->gs_sio1_size;

   if (ctx->gs_dynamic_route) {
      /* The runtime header consumes the invocation counter. */
      const unsigned header_vgpr = LCO_GS_COUNTER_VGPR;
      struct lco_index header = lco_fixed(LCO_REG_VGPR, header_vgpr);
      if (!lco_build_v_mov_b32(&ctx->builder, header, ctx->gs_emit_index) ||
          !lco_build_siowrrot_imm(&ctx->builder, header, lco_constant(1),
                                  lco_constant(1), lco_constant(0),
                                  lco_constant(0)) ||
          !lco_build_check(&ctx->builder))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to append the dynamic stream header");
   } else {
      struct lco_index header;
      if (ctx->nir->info.gs.output_primitive == MESA_PRIM_TRIANGLE_STRIP) {
         /* Window maintenance leaves the emitted count in the shared counter.
          */

         header = lco_fixed(LCO_REG_VGPR, LCO_GS_COUNTER_VGPR);
      } else if (ctx->nir->info.gs.output_primitive == MESA_PRIM_POINTS) {
         header = lco_fixed(LCO_REG_VGPR, 45);
         if (!lco_build_v_mov_imm_b32(&ctx->builder, header,
                                      lco_constant(ctx->gs_emit_count)))
            return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to build the point stream header");
      } else {
         header = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_mov_imm_b32(&ctx->builder, header,
                                      lco_constant(ctx->gs_emit_count)))
            return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to build the geometry stream header");
      }
      if (lco_gs_varying_count(ctx) > 1) {
         /* The multi-varying header carries the emit count in a fresh
          * temporary: the branches above may have allocated `header` as an
          * SSA temporary already (the point/line-stream fall-through), and
          * redefining that temporary trips the duplicate-definition check. */
         if (ctx->nir->info.gs.output_primitive != MESA_PRIM_TRIANGLE_STRIP &&
             ctx->nir->info.gs.output_primitive != MESA_PRIM_POINTS)
            header = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_mov_imm_b32(&ctx->builder, header,
                                      lco_constant(ctx->gs_emit_count)))
            return lco_isel_error(
                error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                "failed to normalize the geometry stream header");
      }
      if (!lco_build_siowrrot_imm(&ctx->builder, header, lco_constant(1),
                                  lco_constant(1), lco_constant(0),
                                  lco_constant(0)) ||
          !lco_build_check(&ctx->builder)) {
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to append the geometry stream header");
      }
   }
   return LCO_SUCCESS;
}
