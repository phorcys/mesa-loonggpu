/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include "lco_instruction_selection.h"
#include "lco_flags.h"
#include "compiler/nir/nir_builder.h"

/* SIO0 reads must advance by channel. Hoisting all reads satisfies that
 * constraint, but keeps the entire input array live until the shader uses it.
 * For constant entry-block inputs, order the loads first, then schedule their
 * pure consumers immediately after the last input they need. Output stores
 * and emits retain their relative order after the reads and computations.
 * Generated passthrough capture stores have disjoint addresses and can
 * instead follow the last input needed for each private record field.
 */
struct input_rank {
   unsigned *ranks;
   unsigned maximum;
};

static bool
rank_src(nir_src *src, void *data)
{
   struct input_rank *rank = data;
   rank->maximum = MAX2(rank->maximum, rank->ranks[src->ssa->index]);
   return true;
}

struct reduction_leaf {
   nir_def *def;
   unsigned rank;
};

static int
compare_leaves(const void *a, const void *b)
{
   const struct reduction_leaf *x = a, *y = b;
   if (x->rank != y->rank)
      return (x->rank > y->rank) - (x->rank < y->rank);
   return (x->def->index > y->def->index) - (x->def->index < y->def->index);
}

static bool
is_reduction(const nir_instr *instr, nir_op op)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != op || alu->def.bit_size != 1 ||
       alu->def.num_components != 1)
      return false;
   for (unsigned i = 0; i < 2; ++i) {
      if (alu->src[i].src.ssa->num_components != 1 ||
          alu->src[i].swizzle[0] != 0)
         return false;
   }
   return true;
}

/* Boolean reductions often follow vertex order while SIO reads follow channel
 * order. Reassociate single-use scalar boolean interiors so that a reduction
 * consumes each comparison before the next input, instead of retaining one
 * comparison result per input. Integer and floating-point trees stay intact.
 */
static bool
order_reductions(struct lco_isel_context *ctx)
{
   nir_index_ssa_defs(ctx->impl);
   const unsigned alloc = ctx->impl->ssa_alloc;
   const size_t capacity = (size_t)alloc * 2 + 1;
   unsigned *ranks = calloc(alloc, sizeof(*ranks));
   nir_alu_instr **roots = calloc(alloc, sizeof(*roots));
   nir_def **stack = calloc(capacity, sizeof(*stack));
   struct reduction_leaf *leaves = calloc(capacity, sizeof(*leaves));
   bool success = false;
   if (!ranks || !roots || !stack || !leaves)
      goto done;

   nir_block *entry = nir_start_block(ctx->impl);
   unsigned input_rank = 0, root_count = 0;
   nir_foreach_instr(instr, entry) {
      nir_def *def = nir_instr_def(instr);
      if (!def)
         continue;
      struct input_rank rank = {.ranks = ranks};
      nir_foreach_src(instr, rank_src, &rank);
      if (instr->type == nir_instr_type_intrinsic)
         rank.maximum = ++input_rank;
      ranks[def->index] = rank.maximum;

      if (instr->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if ((alu->op != nir_op_iand && alu->op != nir_op_ior &&
           alu->op != nir_op_ixor) || !is_reduction(instr, alu->op) ||
          nir_def_is_unused(def))
         continue;
      bool interior = false;
      if (list_is_singular(&def->uses)) {
         nir_foreach_use(use, def) {
            interior = !nir_src_is_if(use) &&
                       nir_src_use_instr(use)->block == entry &&
                       is_reduction(nir_src_use_instr(use), alu->op);
         }
      }
      if (!interior)
         roots[root_count++] = alu;
   }

   nir_builder b = nir_builder_create(ctx->impl);
   /* Gather roots before creating SSA definitions. Reverse order ensures
    * their leaves still refer to the original, ranked definitions.
    */
   while (root_count) {
      nir_alu_instr *root = roots[--root_count];
      size_t nstack = 0, nleaf = 0;
      stack[nstack++] = &root->def;
      while (nstack) {
         nir_def *def = stack[--nstack];
         nir_instr *producer = nir_def_instr(def);
         bool flatten = producer->block == entry &&
                        is_reduction(producer, root->op) &&
                        (def == &root->def || list_is_singular(&def->uses));
         if (flatten) {
            if (nstack + 2 > capacity)
               goto done;
            nir_alu_instr *inner = nir_instr_as_alu(producer);
            stack[nstack++] = inner->src[0].src.ssa;
            stack[nstack++] = inner->src[1].src.ssa;
         } else {
            if (nleaf == capacity || def->index >= alloc)
               goto done;
            leaves[nleaf++] = (struct reduction_leaf){def, ranks[def->index]};
         }
      }
      if (nleaf < 16)
         continue;
      qsort(leaves, nleaf, sizeof(*leaves), compare_leaves);
      b.cursor = nir_before_instr(&root->instr);
      nir_def *value = leaves[0].def;
      for (size_t i = 1; i < nleaf; ++i)
         value = nir_build_alu2(&b, root->op, value, leaves[i].def);
      nir_def_rewrite_uses(&root->def, value);
      nir_instr_remove(&root->instr);
   }
   success = true;
done:
   free(ranks);
   free(roots);
   free(stack);
   free(leaves);
   NIR_PASS(_, ctx->nir, nir_opt_dce);
   return success;
}

static bool
schedule_consumers(struct lco_isel_context *ctx, bool capture)
{
   nir_block *entry = nir_start_block(ctx->impl);
   nir_index_ssa_defs(ctx->impl);
   unsigned *ranks = calloc(ctx->impl->ssa_alloc, sizeof(*ranks));
   unsigned count = 0;
   nir_foreach_instr(instr, entry)
      ++count;
   nir_instr **order = calloc(count, sizeof(*order));
   unsigned *ready = calloc(count, sizeof(*ready));
   bool success = false;
   if (!ranks || !order || !ready)
      goto done;

   unsigned input_rank = 0, n = 0;
   nir_foreach_instr(instr, entry) {
      order[n] = instr;
      nir_def *def = nir_instr_def(instr);
      const bool record_store = capture && instr->type == nir_instr_type_intrinsic &&
         nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_store_ssbo;
      if (def || record_store) {
         struct input_rank rank = {.ranks = ranks};
         nir_foreach_src(instr, rank_src, &rank);
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_per_vertex_input)
            rank.maximum = ++input_rank;
         if (def)
            ranks[def->index] = rank.maximum;
         ready[n] = rank.maximum;
      } else {
         ready[n] = UINT32_MAX;
      }
      ++n;
   }
   nir_cursor cursor = nir_before_block(entry);
   for (unsigned r = 0; r <= input_rank; ++r) {
      for (unsigned i = 0; i < count; ++i) {
         if (ready[i] == r) {
            nir_instr_move(cursor, order[i]);
            cursor = nir_after_instr(order[i]);
         }
      }
   }
   success = true;
done:
   free(ranks);
   free(order);
   free(ready);
   return success;
}

void
lco_select_gs_schedule_inputs(struct lco_isel_context *ctx)
{
   if (ctx->program->stage != MESA_SHADER_GEOMETRY ||
       lco_flag_enabled(LCO_FLAG_GS_NO_READ_ASCEND))
      return;
   const char *ascend = lco_flag_value(LCO_FLAG_GS_READ_ASCEND);
   if (ascend && ascend[0] == '2' && ascend[1] == '\0')
      return;
   const bool capture = ctx->options && ctx->options->frontend.gs_disjoint_capture_stores;
   nir_block *entry = nir_start_block(ctx->impl);
   nir_foreach_instr(instr, entry) {
      if (instr->type == nir_instr_type_alu ||
          instr->type == nir_instr_type_load_const)
         continue;
      if (instr->type != nir_instr_type_intrinsic)
         return;
      nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
      if (capture && (op == nir_intrinsic_load_push_constant ||
                      op == nir_intrinsic_load_primitive_id || op == nir_intrinsic_store_ssbo))
         continue;
      if (op != nir_intrinsic_load_per_vertex_input &&
          op != nir_intrinsic_store_output &&
          op != nir_intrinsic_emit_vertex &&
          op != nir_intrinsic_end_primitive)
         return;
   }
   unsigned count = 0;
   nir_foreach_block(block, ctx->impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_input)
            return;
         if (intr->intrinsic != nir_intrinsic_load_per_vertex_input)
            continue;
         if (block != entry || !nir_src_is_const(intr->src[0]) ||
             !nir_src_is_const(intr->src[1]))
            return;
         ++count;
      }
   }
   if (count < 16)
      return;
   nir_instr **loads = calloc(count, sizeof(*loads));
   unsigned *channels = calloc(count, sizeof(*channels));
   const unsigned quads = DIV_ROUND_UP(ctx->gs_input_channels, 4);
   uint8_t *vertices_by_quad = calloc(quads, sizeof(*vertices_by_quad));
   if (!loads || !channels || !vertices_by_quad)
      goto done;

   unsigned n = 0, reads = 0;
   nir_foreach_instr(instr, entry) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic != nir_intrinsic_load_per_vertex_input)
         continue;
      loads[n] = instr;
      const unsigned channel = lco_select_gs_input_channel(ctx, intr);
      const unsigned vertex = nir_src_as_uint(intr->src[0]);
      /* Group components of one input quad so the capture consumes each
       * vertex's four lanes before advancing to the next ring read. */
      channels[n++] = capture && channel / 4 < quads ? (channel / 4) * 6 + vertex : channel;
      if (channel / 4 < quads && vertex < 6) {
         const unsigned bit = BITFIELD_BIT(vertex);
         if (!(vertices_by_quad[channel / 4] & bit)) {
            vertices_by_quad[channel / 4] |= bit;
            ++reads;
         }
      }
   }
   /* Small input sets can share a read for each vertex and quad in the
    * prologue without creating pressure in the streaming scheduler. */
   if (reads <= 15)
      goto done;
   for (unsigned i = 1; i < count; ++i) {
      nir_instr *load = loads[i];
      unsigned channel = channels[i];
      unsigned j = i;
      while (j && channels[j - 1] > channel) {
         loads[j] = loads[j - 1];
         channels[j] = channels[j - 1];
         --j;
      }
      loads[j] = load;
      channels[j] = channel;
   }
   nir_cursor cursor = nir_before_block(entry);
   nir_foreach_instr_safe(instr, entry) {
      if (instr->type == nir_instr_type_load_const) {
         nir_instr_move(cursor, instr);
         cursor = nir_after_instr(instr);
      }
   }
   for (unsigned i = 0; i < count; ++i) {
      nir_instr_move(cursor, loads[i]);
      cursor = nir_after_instr(loads[i]);
   }
   if ((capture || order_reductions(ctx)) && schedule_consumers(ctx, capture))
      ctx->gs_input_streaming = true;
   nir_progress(true, ctx->impl, nir_metadata_control_flow);
   nir_index_ssa_defs(ctx->impl);
done:
   free(loads);
   free(channels);
   free(vertices_by_quad);
}
