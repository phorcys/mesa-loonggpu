/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_exec_lower.h"
#include "lco_instruction_selection.h"
#include "lco_debug.h"
#include "lco_passes.h"
#include "lco_alloc.h"

#include <stdio.h>
#include <stdlib.h>


bool
lco_phi_plan_build(struct lco_phi_plan *plan, nir_function_impl *impl,
                   char *error, size_t error_size)
{
   memset(plan, 0, sizeof(*plan));
   plan->block_count = impl->num_blocks;
   plan->by_block = calloc(impl->num_blocks, sizeof(*plan->by_block));
   if (impl->num_blocks && !plan->by_block)
      return false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_phi)
            continue;
         nir_phi_instr *phi = nir_instr_as_phi(instr);
         if (plan->count == plan->capacity) {
            unsigned capacity = plan->capacity ? plan->capacity * 2 : 8;
            struct lco_phi_entry *entries =
               realloc(plan->entries, capacity * sizeof(*entries));
            if (!entries)
               return false;
            plan->entries = entries;
            plan->capacity = capacity;
         }
         struct lco_phi_entry *entry = &plan->entries[plan->count++];
          /* realloc does not zero new entries and every plan field is read
           * before it is written. */
         memset(entry, 0, sizeof(*entry));
         entry->phi = phi;
         entry->block = block;
         /* Use NIR predecessor indices while resolving SSA sources. Selection
          * may split an edge. Bind each source to its selected incoming arm.
          */
         {
            unsigned edges = 0;
            nir_foreach_phi_src(edge_src, phi) {
               if (edges == LCO_MAX_SRCS) {
                  edges = 0;
                  break;
               }
               uint32_t at = edges;
               while (at > 0 &&
                      entry->pred_index[at - 1] > edge_src->pred->index) {
                  entry->pred_index[at] = entry->pred_index[at - 1];
                  --at;
               }
               entry->pred_index[at] = edge_src->pred->index;
               ++edges;
            }
            entry->edge_count = edges;
         }

         unsigned src_index = 0;
         nir_foreach_phi_src(phi_src, phi) {
            if (lco_debug_enabled(LCO_DEBUG_CFG))
               fprintf(stderr, "lco: phi-plan phi=%%%u src%u pred=blk%u\n",
                       phi->def.index, src_index, phi_src->pred->index);
            struct lco_block_phis *block_phis =
               &plan->by_block[phi_src->pred->index];
            if (block_phis->count == block_phis->capacity) {
               unsigned capacity =
                  block_phis->capacity ? block_phis->capacity * 2 : 4;
               struct lco_block_phi_src *srcs =
                  realloc(block_phis->srcs,
                          capacity * sizeof(*srcs));
               if (!srcs)
                  return false;
               block_phis->srcs = srcs;
               block_phis->capacity = capacity;
            }
            block_phis->srcs[block_phis->count].entry = plan->count - 1;
            block_phis->srcs[block_phis->count].src_index = src_index;
            ++block_phis->count;
            ++src_index;
         }
      }
   }
   return true;
}


enum lco_status
lco_phi_plan_bind_edges(struct lco_isel_context *ctx, char *error, size_t error_size)
{
   for (unsigned p = 0; p < ctx->phi_plan.count; ++p) {
      const struct lco_phi_entry *entry = &ctx->phi_plan.entries[p];
      if (!entry->words[0])
         continue;
      struct lco_block *join = lco_selected_block(ctx, entry->block);
      if (!join->phi_join) {
         join->phi_join = ++ctx->program->last_phi_join;
         join->phi_arguments = entry->edge_count;
      }
      if (join->phi_arguments != entry->edge_count)
         goto invalid;

      for (unsigned i = 0; i < entry->edge_count; ++i) {
         struct lco_block *pred = entry->selected_pred[i];
         uint32_t succ[2];
         if (!pred || !lco_block_successors(ctx->program, pred->index, succ))
            goto invalid;
         unsigned arm = succ[0] == join->index ? 0 : 1;
         if (succ[arm] != join->index || succ[1 - arm] == join->index)
            goto invalid;
         struct lco_phi_edge *edge = &pred->phi_edge[arm];
         if (edge->join && (edge->join != join->phi_join || edge->argument != i))
            goto invalid;
         *edge = (struct lco_phi_edge){join->phi_join, i};
      }
   }
   return LCO_SUCCESS;
invalid:
   return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                         "selected phi source does not identify a unique incoming edge");
}

void
lco_phi_plan_finish(struct lco_phi_plan *plan)
{
   free(plan->entries);
   /* block_count is set before by_block is allocated, so a failed build can
    * reach finish with by_block == NULL; the loop must not dereference it. */
   if (plan->by_block) {
      for (unsigned b = 0; b < plan->block_count; ++b)
         free(plan->by_block[b].srcs);
   }
   free(plan->by_block);
   memset(plan, 0, sizeof(*plan));
}


/* Narrow values occupy the low bits of one word on every incoming edge.
 * Only a 64-bit phi needs a second word in the parallel copy. */
static bool
lco_supported_phi(const nir_def *def)
{
   return def->num_components == 1 &&
          (def->bit_size == 1 || def->bit_size == 8 || def->bit_size == 16 ||
           def->bit_size == 32 || def->bit_size == 64);
}

enum lco_status
lco_select_phi(struct lco_isel_context *ctx, nir_phi_instr *phi,
               struct lco_phi_entry *entry, char *error, size_t error_size)
{
   /* Scalar NIR (lower_alu_to_scalar) keeps phi nodes scalar. */
   if (!lco_supported_phi(&phi->def)) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "phi requires a supported scalar bit size");
   }
   if (entry->select_srcs[2].kind == LCO_INDEX_TEMP) {
      struct lco_instr *select = lco_build_v_select_b32(
         &ctx->builder, entry->temp, entry->select_srcs[0], entry->select_srcs[1], entry->select_srcs[2]);
      if (!select)
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to select the incoming divergent phi words");
      select->merge_form = LCO_MERGE_SELECT;
   }
   struct lco_isel_value value = {
      .num_components = 1,
      .bit_size = phi->def.bit_size,
      .components = {entry->temp},
   };
   if (phi->def.bit_size == 64)
      value.components[1] = entry->temp_hi;
   if (!lco_set_ssa(ctx, &phi->def, value))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid phi SSA definition");
   return LCO_SUCCESS;
}


/* NIR-level uniform analysis: a def is uniform when it can only produce a
 * single value across lanes (constants, and ALUs over uniform sources).
 * Phi nodes are resolved optimistically (assume uniform) so uniform loop
 * induction variables keep SGPR temporaries and their conditions stay
 * selectable as SCC; non-uniform sources propagate downward. */
/* Per-instruction uniformity rule, shared by the worklist below.  Float ALUs
 * always vectorize in this compiler (the FS and VS float paths emit VOP), so
 * their results must never claim an SGPR phi class; the back-edge copy of a
 * float accumulator would otherwise lower to an unencodable scalar move. */
static uint8_t
lco_instr_uniformity(nir_instr *instr, const uint8_t *uniform)
{
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (nir_alu_type_get_base_type(nir_op_infos[alu->op].output_type) == nir_type_float)
         return LCO_UNIFORM_NO;
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
         /* Float comparisons return a lane mask. A select consuming it
          * produces a VGPR even when both float operands are uniform. */
         if (nir_alu_type_get_base_type(nir_op_infos[alu->op].input_types[i]) ==
             nir_type_float)
            return LCO_UNIFORM_NO;
         if (!alu->src[i].src.ssa)
            continue;
         if (uniform[alu->src[i].src.ssa->index] == LCO_UNIFORM_NO)
            return LCO_UNIFORM_NO;
      }
      return LCO_UNIFORM_YES;
   }
   if (instr->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      nir_foreach_phi_src(src, phi) {
         if (uniform[src->src.ssa->index] == LCO_UNIFORM_NO)
            return LCO_UNIFORM_NO;
      }
      return LCO_UNIFORM_YES;
   }
   return LCO_UNIFORM_YES;
}


/* Grow the uniformity worklist on demand.  A def can change twice
 * (UNKNOWN -> YES -> NO), so the old fixed bound of one push per use could be
 * exceeded and overflowed the heap; the crash was a later free aborting with
 * "corrupted size vs. prev_size". */
static bool
lco_uniform_work_push(unsigned **work, unsigned *capacity, unsigned *tail,
                      unsigned value)
{
   if (*tail == *capacity) {
      unsigned grown = *capacity * 2u + 1u;
      unsigned *next = realloc(*work, grown * sizeof(*next));
      if (!next)
         return false;
      *work = next;
      *capacity = grown;
   }
   (*work)[(*tail)++] = value;
   return true;
}


static bool
lco_analyze_uniformity(nir_function_impl *impl, uint8_t *uniform)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         uint8_t state;
         switch (instr->type) {
         case nir_instr_type_load_const:
         case nir_instr_type_undef:
            state = LCO_UNIFORM_YES;
            break;
         case nir_instr_type_tex:
            state = LCO_UNIFORM_NO;
            break;
         case nir_instr_type_intrinsic:
            state = nir_instr_as_intrinsic(instr)->intrinsic ==
                          nir_intrinsic_read_first_invocation
                       ? LCO_UNIFORM_YES
                       : LCO_UNIFORM_NO;
            break;
         default:
            continue;
         }
         nir_def *def = NULL;
         if (instr->type == nir_instr_type_load_const)
            def = &nir_instr_as_load_const(instr)->def;
         else if (instr->type == nir_instr_type_undef)
            def = &nir_instr_as_undef(instr)->def;
         else if (instr->type == nir_instr_type_tex)
            def = &nir_instr_as_tex(instr)->def;
         else if (instr->type == nir_instr_type_intrinsic)
            /* SSA index 0 is a valid destination, so it cannot stand for
             * "no destination"; ask the instruction instead. */
            def = nir_instr_def(instr);
         if (def)
            uniform[def->index] = state;
      }
   }

   /* Worklist from each definition to its users.  A def can only move
    * UNKNOWN/YES -> NO (once), so every use edge is processed at most once
    * and the analysis is linear in instructions + uses instead of rescanning
    * every block until nothing changes (R6-05). */
   if (!impl->ssa_alloc)
      return true;
   unsigned instr_count = 0;
   nir_foreach_block(block, impl)
      nir_foreach_instr(instr, block)
         ++instr_count;
   if (!instr_count)
      return true;

   nir_instr **instrs = malloc(instr_count * sizeof(*instrs));
   unsigned *use_start = calloc(impl->ssa_alloc + 1, sizeof(*use_start));
   if (!instrs || !use_start) {
      free(instrs);
      free(use_start);
      return false;
   }

   unsigned n = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         instrs[n++] = instr;
         if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
               if (alu->src[i].src.ssa)
                  ++use_start[alu->src[i].src.ssa->index + 1];
            }
         } else if (instr->type == nir_instr_type_phi) {
            nir_phi_instr *phi = nir_instr_as_phi(instr);
            nir_foreach_phi_src(src, phi)
               ++use_start[src->src.ssa->index + 1];
         }
      }
   }
   for (unsigned s = 0; s < impl->ssa_alloc; ++s)
      use_start[s + 1] += use_start[s];
   const unsigned total_uses = use_start[impl->ssa_alloc];
   unsigned *users = total_uses ? malloc(total_uses * sizeof(*users)) : NULL;
   unsigned *fill = calloc(impl->ssa_alloc, sizeof(*fill));
   unsigned work_cap = instr_count + total_uses + 1u;
   unsigned *work = malloc(work_cap * sizeof(*work));
   if ((total_uses && !users) || !fill || !work) {
      free(instrs);
      free(use_start);
      free(users);
      free(fill);
      free(work);
      return false;
   }

   n = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
               nir_def *src = alu->src[i].src.ssa;
               if (src)
                  users[use_start[src->index] + fill[src->index]++] = n;
            }
         } else if (instr->type == nir_instr_type_phi) {
            nir_phi_instr *phi = nir_instr_as_phi(instr);
            nir_foreach_phi_src(phi_src, phi) {
               nir_def *phi_def = phi_src->src.ssa;
               if (phi_def)
                  users[use_start[phi_def->index] + fill[phi_def->index]++] = n;
            }
         }
         ++n;
      }
   }

   unsigned head = 0;
   unsigned tail = 0;
   for (unsigned i = 0; i < instr_count; ++i) {
      if ((instrs[i]->type == nir_instr_type_alu ||
           instrs[i]->type == nir_instr_type_phi) &&
          !lco_uniform_work_push(&work, &work_cap, &tail, i))
         goto oom;
   }
   while (head < tail) {
      nir_instr *instr = instrs[work[head++]];
      nir_def *def = instr->type == nir_instr_type_alu
                        ? &nir_instr_as_alu(instr)->def
                        : &nir_instr_as_phi(instr)->def;
      if (uniform[def->index] == LCO_UNIFORM_NO)
         continue;
      const uint8_t state = lco_instr_uniformity(instr, uniform);
      if (uniform[def->index] == state)
         continue;
      uniform[def->index] = state;
      for (unsigned u = use_start[def->index]; u < use_start[def->index + 1]; ++u)
         if (!lco_uniform_work_push(&work, &work_cap, &tail, users[u]))
            goto oom;
   }

   free(instrs);
   free(use_start);
   free(users);
   free(fill);
   free(work);
   return true;

oom:
   free(instrs);
   free(use_start);
   free(users);
   free(fill);
   free(work);
   return false;
}


/* A nested join which supplies only its enclosing arm's exit can write the
 * outer result directly. Each leaf writes a subset of that arm; the sibling
 * arm retains its own lanes in the same word. Check the structured edge,
 * since an unrelated earlier join may cover lanes from both outer arms. */
static void
share_nested_phi_results(struct lco_isel_context *ctx, struct lco_phi_plan *plan)
{
   for (unsigned i = plan->count; i-- > 0;) {
      struct lco_phi_entry *inner = &plan->entries[i];
      if (inner->temp.reg_class != LCO_REG_VGPR || inner->phi->def.bit_size != 32 ||
          inner->phi->def.num_components != 1 || !list_is_singular(&inner->phi->def.uses))
         continue;
      const struct lco_divergent_if_entry *region = lco_exec_phi_partition(&ctx->divergent_if_plan, ctx->program, inner->block, inner->edge_count);
      if (!region || inner->block->successors[1] ||
          !nir_cf_node_is_last(&inner->block->cf_node))
         continue;
      const struct lco_block_phis *outgoing = &plan->by_block[inner->block->index];
      for (unsigned j = 0; j < outgoing->count; ++j) {
         struct lco_phi_entry *outer = &plan->entries[outgoing->srcs[j].entry];
         const struct lco_divergent_if_entry *parent = lco_exec_phi_partition(&ctx->divergent_if_plan, ctx->program, outer->block, outer->edge_count);
         if (parent && region->nif->cf_node.parent == &parent->nif->cf_node &&
             outer->temp.reg_class == LCO_REG_VGPR &&
             nir_phi_get_src_from_block(outer->phi, inner->block)->src.ssa == &inner->phi->def) {
            inner->temp = outer->temp;
            break;
         }
      }
   }
}

enum lco_status
lco_phi_preallocate_temps(struct lco_isel_context *ctx,
                          struct lco_phi_plan *plan, char *error,
                          size_t error_size)
{
   uint8_t *uniform =
      calloc(ctx->impl->ssa_alloc ? ctx->impl->ssa_alloc : 1, 1);
   if (ctx->impl->ssa_alloc && !uniform)
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "out of memory analyzing uniformity");
   for (unsigned i = 0; i < plan->count; ++i) {
      struct lco_phi_entry *entry = &plan->entries[i];
      nir_phi_instr *phi = entry->phi;
      if (!lco_supported_phi(&phi->def)) {
         free(uniform);
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "phi requires a supported scalar bit size");
      }
      /* Divergent loop exits can select a different iteration for each lane,
       * even if every incoming value is uniform. */
      const bool per_lane = lco_exec_phi_is_per_lane(&ctx->divergent_if_plan, &ctx->divergent_loop_plan,
                                                     entry->block);
      entry->per_lane = per_lane;
      /* Propagate forced vector phis before choosing a register class for
       * their users. A boolean phi is merged in a VGPR under each edge mask. */
      if (phi->def.bit_size == 1 || per_lane || phi->def.divergent)
         uniform[phi->def.index] = LCO_UNIFORM_NO;
   }
   if (!lco_analyze_uniformity(ctx->impl, uniform)) {
      free(uniform);
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "out of memory analyzing phi sources");
   }
   for (unsigned i = 0; i < plan->count; ++i) {
      struct lco_phi_entry *entry = &plan->entries[i];
      const nir_def *def = &entry->phi->def;
      const bool scalar = uniform[def->index] == LCO_UNIFORM_YES;
      const enum lco_reg_class reg_class = scalar ? LCO_REG_SGPR : LCO_REG_VGPR;
      entry->temp = lco_temp(ctx->program, reg_class);
      if (def->bit_size == 64)
         entry->temp_hi = lco_temp(ctx->program, reg_class);
   }
   free(uniform);
   share_nested_phi_results(ctx, plan);

   /* Bind the final destination words after nested phis have shared their
    * temporaries. Loop entry initializes the same words its exit edges update. */
   for (unsigned i = 0; i < ctx->divergent_loop_plan.count; ++i) {
      struct lco_divergent_loop_entry *loop = &ctx->divergent_loop_plan.entries[i];
      const struct lco_block_phis *phis = &plan->by_block[loop->break_block->index];
      if (!phis->count)
         continue;
      loop->exit_words = calloc(phis->count, 2 * sizeof(*loop->exit_words));
      if (!loop->exit_words)
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "out of memory binding loop exit words");
      for (unsigned j = 0; j < phis->count; ++j) {
         const struct lco_phi_entry *phi = &plan->entries[phis->srcs[j].entry];
         loop->exit_words[loop->exit_word_count++] = phi->temp;
         if (phi->phi->def.bit_size == 64)
            loop->exit_words[loop->exit_word_count++] = phi->temp_hi;
      }
   }
   return LCO_SUCCESS;
}


/* On an ordinary CFG join each machine word is a block parameter. Tuple
 * consumers impose their own constraints when they read the words. */
static bool
lco_phi_can_be_instruction(struct lco_isel_context *ctx,
                           const struct lco_phi_entry *entry)
{
   if (!entry || entry->per_lane)
      return false;
   /* A divergent if serializes its arms. Both masks can contribute to a
    * merge on one wave, even though only the last arm takes the physical
    * branch into the join. Emit the logical copies while selecting each arm. */
   if (lco_divif_role(&ctx->divergent_if_plan, entry->block->index,
                      LCO_DIVIF_ROLE_MERGE))
      return false;
   if (entry->temp.reg_class != LCO_REG_VGPR &&
       entry->temp.reg_class != LCO_REG_SGPR &&
       entry->temp.reg_class != LCO_REG_LANE_MASK)
      return false;
   if (!entry->edge_count || entry->edge_count > LCO_MAX_SRCS)
      return false;
   if (lco_debug_enabled(LCO_DEBUG_CFG))
      fprintf(stderr, "lco: phi-candidate blk=%u edges=%u last_pred=%u class=%u bit=%u lane=%d\n",
              entry->block->index, entry->edge_count,
              entry->edge_count ? entry->pred_index[entry->edge_count - 1] : 0,
              (unsigned)entry->temp.reg_class, entry->phi->def.bit_size,
              (int)entry->per_lane);
   return true;
}

static enum lco_status
record_phi_source(struct lco_isel_context *ctx, struct lco_phi_entry *entry,
                  nir_block *pred, const struct lco_phi_transfer *move, char *error, size_t error_size)
{
   unsigned rank = 0;
   while (rank < entry->edge_count && entry->pred_index[rank] != pred->index)
      ++rank;
   if (rank == entry->edge_count)
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "phi edge is not in the predecessor list");
   for (unsigned w = 0; w < move->words; ++w) {
      struct lco_instr *phi = entry->words[w];
      if (!phi) {
         struct lco_block *join = lco_selected_block(ctx, entry->block);
         phi = lco_instr_create(LCO_OPCODE_P_PHI);
         if (!phi || !lco_block_insert_instr_at(join, 0, phi)) {
            lco_free(phi);
            return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to create a phi");
         }
         lco_instr_set_def(phi, 0, move->dst[w]);
         entry->words[w] = phi;
      }
      if (!lco_instr_set_src(phi, rank, move->src[w]))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid phi source index");
   }
   entry->selected_pred[rank] = ctx->builder.block;
   return LCO_SUCCESS;
}

/* Both operands must already exist for the entire parent execution domain.
 * A source computed in an arm may be undefined if the wave skips that arm. */
static bool
plan_merge_select(struct lco_isel_context *ctx, struct lco_phi_entry *entry,
                  const struct lco_divergent_if_entry *region)
{
   if (entry->temp.reg_class != LCO_REG_VGPR || entry->phi->def.bit_size != 32 ||
       region->then_exit == region->else_entry ||
       !nir_block_has_pred(entry->block, region->then_exit) ||
       !nir_block_has_pred(entry->block, region->else_entry))
      return false;
   nir_block *preds[2] = { region->then_exit, region->else_entry };
   struct lco_index words[2];
   for (unsigned i = 0; i < 2; ++i) {
      nir_def *def = nir_phi_get_src_from_block(entry->phi, preds[i])->src.ssa;
      struct lco_isel_value value;
      if (nir_def_instr(def)->block != region->header || !lco_get_ssa(ctx, def, &value))
         return false;
      words[i] = value.components[0];
      if (words[i].kind != LCO_INDEX_TEMP || words[i].reg_class != LCO_REG_VGPR ||
          words[i].modifiers)
         return false;
   }
   if (words[0].value == words[1].value)
      return false;
   entry->select_srcs[0] = words[0];
   entry->select_srcs[1] = words[1];
   entry->select_srcs[2] = region->then_mask;
   return true;
}

enum lco_status
lco_emit_phi_copies(struct lco_isel_context *ctx, nir_block *block,
                    struct lco_phi_plan *plan, char *error, size_t error_size)
{
   const struct lco_block_phis *phis = &plan->by_block[block->index];
   if (!phis->count)
      return LCO_SUCCESS;
   struct lco_phi_transfer *moves = lco_calloc(phis->count, sizeof(*moves));
   if (!moves)
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to allocate phi edge transfers");

   enum lco_status status = LCO_SUCCESS;
   unsigned count = 0;
   for (unsigned i = 0; i < phis->count; ++i) {
      struct lco_phi_entry *entry = &plan->entries[phis->srcs[i].entry];
      nir_phi_src *edge = nir_phi_get_src_from_block(entry->phi, block);
      struct lco_isel_value value;
      if (!lco_get_ssa(ctx, edge->src.ssa, &value)) {
         status = lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                                 "phi source is not selected");
         break;
      }
      struct lco_phi_transfer *move = &moves[count];
      const struct lco_divergent_if_entry *region = lco_exec_phi_partition(&ctx->divergent_if_plan, ctx->program, entry->block, entry->edge_count);
      move->partition = region != NULL;
      if (entry->select_srcs[2].kind == LCO_INDEX_TEMP ||
          (move->partition && block == region->then_exit && plan_merge_select(ctx, entry, region)))
         continue;
      move->words = entry->phi->def.bit_size == 64 ? 2 : 1;
      move->dst[0] = entry->temp;
      move->dst[1] = entry->temp_hi;
      for (unsigned w = 0; w < move->words; ++w) {
         const struct lco_index src = value.components[w];
         if (entry->phi->def.bit_size == 1 &&
             (src.reg_class == LCO_REG_LANE_MASK || src.reg_class == LCO_REG_SCC))
            status = lco_bool_operand_to_vgpr(ctx, src, &move->src[w], error, error_size);
         else
            status = lco_prepare_vop_source(ctx, src, &move->src[w], error, error_size);
         if (status != LCO_SUCCESS)
            break;
      }
      if (status != LCO_SUCCESS)
         break;
      if (lco_phi_can_be_instruction(ctx, entry)) {
         status = record_phi_source(ctx, entry, block, move, error, error_size);
         if (status != LCO_SUCCESS)
            break;
      } else {
         ++count;
      }
   }
   if (status == LCO_SUCCESS &&
       !lco_emit_phi_transfers(&ctx->builder, ctx->builder.block->instruction_count, moves, count))
      status = lco_isel_error(error, error_size, lco_builder_failure(ctx),
                              "failed to build phi edge transfers");
   lco_free(moves);
   return status;
}

/* break/continue jump selection. */
static enum lco_status
lco_select_loop_jump(struct lco_isel_context *ctx, nir_block *block,
                     nir_jump_instr *jump, bool *terminated, char *error,
                     size_t error_size)
{
   struct lco_loop_jump edge;
   enum lco_status status = lco_plan_loop_jump(&ctx->divergent_if_plan,
      &ctx->divergent_loop_plan, block, jump->type, &edge);
   if (status != LCO_SUCCESS)
      return lco_isel_error(error, error_size, status,
                            status == LCO_ERROR_INVALID_IR ?
                            "per-lane break has no enclosing loop plan" :
                            "break/continue jump has no successor");
   if (edge.deferred_exit) {
      *terminated = true;
      return LCO_SUCCESS;
   }

   status = lco_emit_phi_copies(ctx, block, &ctx->phi_plan, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   struct lco_block *target = lco_selected_block(ctx, edge.target);
   if (!lco_lower_loop_jump(&ctx->builder, &ctx->divergent_if_plan, &edge,
                            &ctx->region_mask, target))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to emit loop jump");
   *terminated = true;
   return LCO_SUCCESS;
}

enum lco_status
lco_select_jump(struct lco_isel_context *ctx, nir_block *block,
                nir_jump_instr *jump, bool *terminated, char *error,
                size_t error_size)
{
   if (jump->type == nir_jump_break || jump->type == nir_jump_continue) {
      return lco_select_loop_jump(ctx, block, jump, terminated, error,
                                 error_size);
   }
   if (jump->type == nir_jump_return) {
      enum lco_status status =
         lco_emit_shader_export(ctx, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      if (!lco_build_exit(&ctx->builder)) {
         const enum lco_status builder_status =
            lco_builder_failure(ctx);
         return lco_isel_error(error, error_size, builder_status,
                               "failed to append a return exit");
      }
      *terminated = true;
      return LCO_SUCCESS;
   }
   return lco_isel_errorf(error, error_size, LCO_ERROR_UNSUPPORTED,
                          "jump type %d is not supported", jump->type);
}
