/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* The NIR tree says which mask gates each block.
 *
 * The fixtures build a small NIR shader and the matching LCO program by hand
 * (block indices are the same domain).  The mask temporaries are the ones the
 * selector emits: the branch condition is the then mask, the branch block
 * computes its complement with S_ANDN2, and a break narrows every value that
 * is still live after it.  The analysis must reproduce exactly those values,
 * and the verifier must catch a single mutated one. */

#include "lco_builder.h"
#include "lco_mask.h"
#include "lco_nir_internal.h"

#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"

#include "lco_test_util.h"

#include <string.h>

static bool
same_mask(struct lco_index a, struct lco_index b)
{
   return a.kind == b.kind && a.reg_class == b.reg_class &&
          a.modifiers == b.modifiers && a.value == b.value;
}

static struct lco_index
mask_temp(struct lco_program *program)
{
   return lco_temp(program, LCO_REG_LANE_MASK);
}

static struct lco_index
mask_p0(void)
{
   return lco_fixed(LCO_REG_LANE_MASK, LCO_PREDICATE_BASE);
}

static nir_builder
mask_shader(const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &lco_nir_options, "%s", name);
   b.shader->info.shared_size = 16;
   b.shader->info.workgroup_size[0] = 32;
   return b;
}

/* One LCO block per NIR block, so the indices agree, plus the entry mask. */
static struct lco_program
program_from_nir(nir_shader *nir)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block(block, impl) {
      while (program.block_count <= block->index)
         expect(lco_program_create_block(&program) != NULL,
                "create an LCO block per NIR block");
   }
   program.entry_exec = mask_temp(&program);
   return program;
}

/* The condition test of a loop body is its first if node. */
static nir_if *
loop_condition_if(nir_loop *loop)
{
   foreach_list_typed(nir_cf_node, node, node, &loop->body) {
      if (node->type == nir_cf_node_if)
         return nir_cf_node_as_if(node);
   }
   return NULL;
}

static void
store_lane(nir_builder *b, int value)
{
   nir_store_shared(b, nir_imm_int(b, value), nir_imm_int(b, 0),
                    .align_mul = 4, .align_offset = 0);
}

/* if (lane < 8) store 1; else store 2; */
static nir_shader *
build_if_nir(nir_if **out_if)
{
   nir_builder b = mask_shader("mask if");
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_if *nif = nir_push_if(&b, nir_ilt(&b, lane, nir_imm_int(&b, 8)));
   store_lane(&b, 1);
   nir_push_else(&b, nif);
   store_lane(&b, 2);
   nir_pop_if(&b, nif);
   nir_index_blocks(nir_shader_get_entrypoint(b.shader));
   *out_if = nif;
   return b.shader;
}

/* The branch block computes T = move(p0) and E = andn2(parent, T), then
 * branches to the else entry; both arms reach the merge. */
static void
build_if_ir(struct lco_program *program, nir_if *nif, struct lco_index *then_out,
            struct lco_index *else_out)
{
   nir_block *branch = nir_cf_node_cf_tree_prev(&nif->cf_node);
   nir_block *then_block = nir_if_first_then_block(nif);
   nir_block *else_block = nir_if_first_else_block(nif);
   nir_block *merge = nir_cf_node_cf_tree_next(&nif->cf_node);
   expect(branch && then_block && else_block && merge,
          "the if has a branch, two arms and a merge");

   struct lco_index then_mask = mask_temp(program);
   struct lco_index else_mask = mask_temp(program);
   struct lco_builder b =
      lco_builder_init(program, program->blocks[branch->index]);
   expect(lco_build_s_mov_b32(&b, then_mask, mask_p0()) != NULL &&
             lco_build_s_andn2_b32(&b, else_mask, program->entry_exec,
                                   then_mask) != NULL &&
             lco_build_czb(&b, then_mask, lco_constant(else_block->index)) !=
                NULL,
          "emit the branch masks");
   b = lco_builder_init(program, program->blocks[then_block->index]);
   expect(lco_build_b(&b, lco_constant(merge->index)) != NULL, "then to merge");
   b = lco_builder_init(program, program->blocks[else_block->index]);
   expect(lco_build_b(&b, lco_constant(merge->index)) != NULL, "else to merge");
   b = lco_builder_init(program, program->blocks[merge->index]);
   expect(lco_build_exit(&b) != NULL, "terminate at the merge");

   *then_out = then_mask;
   *else_out = else_mask;
}

void
test_mask_analysis_if(void)
{
   nir_if *nif = NULL;
   nir_shader *nir = build_if_nir(&nif);
   struct lco_program program = program_from_nir(nir);
   struct lco_index then_mask, else_mask;
   build_if_ir(&program, nif, &then_mask, &else_mask);

   struct lco_mask_plan plan;
   struct lco_mask_stats stats;
   char error[160] = {0};
   expect(lco_mask_analyze(nir, &program, &plan, &stats, error, sizeof(error)),
          error);

   nir_block *branch = nir_cf_node_cf_tree_prev(&nif->cf_node);
   expect(same_mask(plan.blocks[branch->index].mask, program.entry_exec),
          "the branch block runs under the parent mask");
   expect(same_mask(plan.blocks[nir_if_first_then_block(nif)->index].mask,
                    then_mask),
          "the then arm runs under the branch condition");
   expect(same_mask(plan.blocks[nir_if_first_else_block(nif)->index].mask,
                    else_mask),
          "the else arm runs under the andn2 complement");
   nir_block *merge = nir_cf_node_cf_tree_next(&nif->cf_node);
   expect(same_mask(plan.blocks[merge->index].mask, program.entry_exec),
          "the merge returns to the parent mask");
   expect(stats.regions == 1 && stats.loops == 0 && stats.max_depth == 1,
          "one region, one level deep");

   expect(lco_mask_verify(nir, &program, &plan, error, sizeof(error)), error);
   lco_mask_plan_finish(&plan);
   lco_program_finish(&program);
   ralloc_free(nir);
}

/* Nested if: the inner arms split the then mask, the else keeps its own. */
void
test_mask_analysis_nested_if(void)
{
   nir_builder b = mask_shader("mask nested");
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_if *outer = nir_push_if(&b, nir_ilt(&b, lane, nir_imm_int(&b, 16)));
   nir_if *inner = nir_push_if(&b, nir_ilt(&b, lane, nir_imm_int(&b, 8)));
   store_lane(&b, 1);
   nir_push_else(&b, inner);
   store_lane(&b, 2);
   nir_pop_if(&b, inner);
   nir_push_else(&b, outer);
   store_lane(&b, 3);
   nir_pop_if(&b, outer);
   nir_index_blocks(nir_shader_get_entrypoint(b.shader));

   struct lco_program program = program_from_nir(b.shader);

   /* The two ifs share blocks: the outer then arm ends at the inner branch, so
    * the IR is emitted in one go instead of per if. */
   struct lco_index outer_then = mask_temp(&program);
   struct lco_index outer_else = mask_temp(&program);
   struct lco_index inner_then = mask_temp(&program);
   struct lco_index inner_else = mask_temp(&program);

   nir_block *outer_branch = nir_cf_node_cf_tree_prev(&outer->cf_node);
   nir_block *outer_else_block = nir_if_first_else_block(outer);
   nir_block *outer_merge =
      nir_cf_node_cf_tree_next(&outer->cf_node);
   nir_block *inner_branch = nir_cf_node_cf_tree_prev(&inner->cf_node);
   nir_block *inner_then_block = nir_if_first_then_block(inner);
   nir_block *inner_else_block = nir_if_first_else_block(inner);
   nir_block *inner_merge = nir_cf_node_cf_tree_next(&inner->cf_node);

   struct lco_builder ib =
      lco_builder_init(&program, program.blocks[outer_branch->index]);
   expect(lco_build_s_mov_b32(&ib, outer_then, mask_p0()) != NULL &&
             lco_build_s_andn2_b32(&ib, outer_else, program.entry_exec,
                                   outer_then) != NULL &&
             lco_build_czb(&ib, outer_then,
                           lco_constant(outer_else_block->index)) != NULL,
          "emit the outer branch masks");
   ib = lco_builder_init(&program, program.blocks[inner_branch->index]);
   expect(lco_build_s_mov_b32(&ib, inner_then, mask_p0()) != NULL &&
             lco_build_s_andn2_b32(&ib, inner_else, outer_then,
                                   inner_then) != NULL &&
             lco_build_czb(&ib, inner_then,
                           lco_constant(inner_else_block->index)) != NULL,
          "emit the inner branch masks");
   ib = lco_builder_init(&program, program.blocks[inner_then_block->index]);
   expect(lco_build_b(&ib, lco_constant(inner_merge->index)) != NULL,
          "inner then to its merge");
   ib = lco_builder_init(&program, program.blocks[inner_else_block->index]);
   expect(lco_build_b(&ib, lco_constant(inner_merge->index)) != NULL,
          "inner else to its merge");
   ib = lco_builder_init(&program, program.blocks[inner_merge->index]);
   expect(lco_build_b(&ib, lco_constant(outer_merge->index)) != NULL,
          "inner merge leaves the outer then arm");
   ib = lco_builder_init(&program, program.blocks[outer_else_block->index]);
   expect(lco_build_b(&ib, lco_constant(outer_merge->index)) != NULL,
          "outer else to the merge");
   ib = lco_builder_init(&program, program.blocks[outer_merge->index]);
   expect(lco_build_exit(&ib) != NULL, "terminate at the outer merge");

   struct lco_mask_plan plan;
   struct lco_mask_stats stats;
   char error[160] = {0};
   expect(lco_mask_analyze(b.shader, &program, &plan, &stats, error,
                           sizeof(error)),
          error);
   expect(same_mask(plan.blocks[inner_then_block->index].mask, inner_then) &&
             same_mask(plan.blocks[inner_else_block->index].mask, inner_else),
          "the inner arms split the outer then mask");
   expect(same_mask(plan.blocks[inner_branch->index].mask, outer_then),
          "the inner branch runs under the outer then mask");
   expect(stats.regions == 2 && stats.max_depth == 2,
          "two regions, two levels deep");
   expect(lco_mask_verify(b.shader, &program, &plan, error, sizeof(error)),
          error);
   lco_mask_plan_finish(&plan);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* A uniform (SCC) branch keeps the mask on both arms. */
void
test_mask_analysis_uniform_branch(void)
{
   nir_if *nif = NULL;
   nir_shader *nir = build_if_nir(&nif);
   struct lco_program program = program_from_nir(nir);

   nir_block *branch = nir_cf_node_cf_tree_prev(&nif->cf_node);
   nir_block *then_block = nir_if_first_then_block(nif);
   nir_block *else_block = nir_if_first_else_block(nif);
   nir_block *merge = nir_cf_node_cf_tree_next(&nif->cf_node);
   struct lco_builder b = lco_builder_init(&program, program.blocks[branch->index]);
   expect(lco_build_czb(&b, lco_fixed(LCO_REG_SGPR, 0),
                        lco_constant(else_block->index)) != NULL,
          "uniform branch");
   b = lco_builder_init(&program, program.blocks[then_block->index]);
   expect(lco_build_b(&b, lco_constant(merge->index)) != NULL, "then to merge");
   b = lco_builder_init(&program, program.blocks[else_block->index]);
   expect(lco_build_b(&b, lco_constant(merge->index)) != NULL, "else to merge");
   b = lco_builder_init(&program, program.blocks[merge->index]);
   expect(lco_build_exit(&b) != NULL, "terminate");

   struct lco_mask_plan plan;
   struct lco_mask_stats stats;
   char error[160] = {0};
   expect(lco_mask_analyze(nir, &program, &plan, &stats, error, sizeof(error)),
          error);
   expect(stats.regions == 0 && stats.uniform_branches == 1,
          "a uniform branch is not a mask region");
   expect(same_mask(plan.blocks[then_block->index].mask, program.entry_exec) &&
             same_mask(plan.blocks[else_block->index].mask,
                       program.entry_exec),
          "both uniform arms keep the current mask");
   lco_mask_plan_finish(&plan);
   lco_program_finish(&program);
   ralloc_free(nir);
}

/* while (lane < 4) { store } with the condition as a per-lane break test:
 * bb1 branches to the exit under T (the lanes that leave), the break narrows
 * the loop value, and the rest of the body runs under the narrowed mask. */
void
test_mask_analysis_loop_break(void)
{
   nir_builder b = mask_shader("mask loop");
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_loop *loop = nir_push_loop(&b);
   nir_break_if(&b, nir_ilt(&b, lane, nir_imm_int(&b, 4)));
   store_lane(&b, 1);
   nir_pop_loop(&b, loop);
   nir_index_blocks(nir_shader_get_entrypoint(b.shader));

   struct lco_program program = program_from_nir(b.shader);
   nir_if *term = loop_condition_if(loop);
   expect(term != NULL, "the loop body starts with its condition");
   nir_block *header = nir_cf_node_cf_tree_prev(&term->cf_node);
   nir_block *break_block = nir_if_first_then_block(term);
   nir_block *body_block = nir_if_first_else_block(term);
   nir_block *latch = nir_loop_last_block(loop);
   nir_block *exit = nir_loop_successor_block(loop);

   struct lco_index removed = mask_temp(&program);
   struct lco_index body = mask_temp(&program);
   struct lco_index narrowed = mask_temp(&program);
   struct lco_builder ib = lco_builder_init(&program, program.blocks[header->index]);
   expect(lco_build_s_mov_b32(&ib, removed, mask_p0()) != NULL &&
             lco_build_s_andn2_b32(&ib, body, program.entry_exec, removed) !=
                NULL &&
             lco_build_czb(&ib, removed, lco_constant(exit->index)) != NULL,
          "emit the loop test and the body mask");
   ib = lco_builder_init(&program, program.blocks[break_block->index]);
   expect(lco_build_s_andn2_b32(&ib, narrowed, program.entry_exec, removed) !=
                NULL &&
             lco_build_czb(&ib, narrowed, lco_constant(exit->index)) != NULL,
          "the break narrows the loop value");
   ib = lco_builder_init(&program, program.blocks[body_block->index]);
   expect(lco_build_b(&ib, lco_constant(latch->index)) != NULL, "body to latch");
   ib = lco_builder_init(&program, program.blocks[latch->index]);
   expect(lco_build_b(&ib, lco_constant(header->index)) != NULL, "back edge");
   if (exit) {
      ib = lco_builder_init(&program, program.blocks[exit->index]);
      expect(lco_build_exit(&ib) != NULL, "loop exit");
   }

   struct lco_mask_plan plan;
   struct lco_mask_stats stats;
   char error[160] = {0};
   expect(lco_mask_analyze(b.shader, &program, &plan, &stats, error,
                           sizeof(error)),
          error);
   expect(plan.loop_count == 1 && plan.loops[0].header == header->index &&
             plan.loops[0].exit == exit->index,
          "one loop from the header to its exit");
   expect(same_mask(plan.loops[0].parent, program.entry_exec),
          "the loop is entered under the parent mask");
   expect(same_mask(plan.loops[0].back, narrowed),
          "the back edge carries the narrowed loop value");
   expect(plan.loops[0].needs_phi, "the back edge differs from the entry value");
   expect(plan.blocks[break_block->index].break_block &&
             same_mask(plan.blocks[break_block->index].out, narrowed),
          "the break block records its narrowed value");
   expect(same_mask(plan.blocks[latch->index].mask, narrowed),
          "the latch runs under the narrowed value");
   expect(stats.breaks == 1 && stats.loops == 1 && stats.phis == 1,
          "one break, one loop, one phi");

   expect(lco_mask_verify(b.shader, &program, &plan, error, sizeof(error)),
          error);
   lco_mask_plan_finish(&plan);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* A break that does not narrow a live enclosing value must be refused. */
void
test_mask_analysis_rejects_partial_break(void)
{
   nir_builder b = mask_shader("mask partial break");
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_loop *loop = nir_push_loop(&b);
   nir_break_if(&b, nir_ilt(&b, lane, nir_imm_int(&b, 4)));
   store_lane(&b, 1);
   nir_pop_loop(&b, loop);
   nir_index_blocks(nir_shader_get_entrypoint(b.shader));

   struct lco_program program = program_from_nir(b.shader);
   nir_if *term = loop_condition_if(loop);
   nir_block *header = nir_cf_node_cf_tree_prev(&term->cf_node);
   nir_block *break_block = nir_if_first_then_block(term);
   nir_block *body_block = nir_if_first_else_block(term);
   nir_block *latch = nir_loop_last_block(loop);
   nir_block *exit = nir_loop_successor_block(loop);

   struct lco_index removed = mask_temp(&program);
   struct lco_index body = mask_temp(&program);
   struct lco_builder ib = lco_builder_init(&program, program.blocks[header->index]);
   expect(lco_build_s_mov_b32(&ib, removed, mask_p0()) != NULL &&
             lco_build_s_andn2_b32(&ib, body, program.entry_exec, removed) !=
                NULL &&
             lco_build_czb(&ib, removed, lco_constant(exit->index)) != NULL,
          "loop test");
   /* The break narrows nothing: its condition is a fresh temporary. */
   struct lco_index unnarrowed = mask_temp(&program);
   ib = lco_builder_init(&program, program.blocks[break_block->index]);
   expect(lco_build_s_mov_b32(&ib, unnarrowed, mask_p0()) != NULL &&
             lco_build_czb(&ib, unnarrowed, lco_constant(exit->index)) != NULL,
          "unnarrowed break");
   ib = lco_builder_init(&program, program.blocks[body_block->index]);
   expect(lco_build_b(&ib, lco_constant(latch->index)) != NULL, "body to latch");
   ib = lco_builder_init(&program, program.blocks[latch->index]);
   expect(lco_build_b(&ib, lco_constant(header->index)) != NULL, "back edge");
   if (exit) {
      ib = lco_builder_init(&program, program.blocks[exit->index]);
      expect(lco_build_exit(&ib) != NULL, "loop exit");
   }

   struct lco_mask_plan plan;
   struct lco_mask_stats stats;
   char error[160] = {0};
   expect(!lco_mask_analyze(b.shader, &program, &plan, &stats, error,
                            sizeof(error)),
          "a break that narrows nothing is refused");
   expect(strstr(error, "S_ANDN2") != NULL,
          "the rejection names the missing narrowing");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* The verifier must catch a single mutated block mask. */
void
test_mask_verify_detects_mutation(void)
{
   nir_if *nif = NULL;
   nir_shader *nir = build_if_nir(&nif);
   struct lco_program program = program_from_nir(nir);
   struct lco_index then_mask, else_mask;
   build_if_ir(&program, nif, &then_mask, &else_mask);

   struct lco_mask_plan plan;
   struct lco_mask_stats stats;
   char error[160] = {0};
   expect(lco_mask_analyze(nir, &program, &plan, &stats, error, sizeof(error)),
          error);

   nir_block *then_block = nir_if_first_then_block(nif);
   plan.blocks[then_block->index].mask = else_mask;
   expect(!lco_mask_verify(nir, &program, &plan, error, sizeof(error)),
          "a mutated then-arm mask is caught");
   expect(error[0] != '\0', "the verifier names the block");

   plan.blocks[then_block->index].mask = then_mask;
   expect(lco_mask_verify(nir, &program, &plan, error, sizeof(error)), error);
   lco_mask_plan_finish(&plan);
   lco_program_finish(&program);
   ralloc_free(nir);
}
