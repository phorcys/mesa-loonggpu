/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* The CFG shapes the mask equations assume.
 *
 * Each test builds one of the shapes the mask model must consume, runs
 * lco_nir_canonicalize_cf(), and asserts both the pass's verdict and the shape
 * facts the equations read (arm exits, merge, terminator arm order, break and
 * continue targets).  These are NIR-level tests on purpose: the pass runs
 * before selection, so a shape it refuses never reaches the selector. */

#include "lco_nir_internal.h"

#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"

#include "lco_test_util.h"

static nir_builder
cf_builder(const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &lco_nir_options, "%s", name);
   b.shader->info.shared_size = 16;
   b.shader->info.workgroup_size[0] = 32;
   return b;
}

static struct lco_cf_canon_stats
canon(nir_shader *shader)
{
   struct lco_cf_canon_stats stats = {0};
   char error[160] = {0};
   expect(lco_nir_canonicalize_cf(shader, &stats, error, sizeof(error)), error);
   if (getenv("CF_CANON_VERBOSE"))
      lco_nir_canonicalize_cf_stats_print(&stats, stderr);
   return stats;
}

static bool
block_ends_in_break(nir_block *block)
{
   nir_instr *last = nir_block_last_instr(block);
   return last && last->type == nir_instr_type_jump &&
          nir_instr_as_jump(last)->type == nir_jump_break;
}

static void
store_lane(nir_builder *b, int value)
{
   nir_store_shared(b, nir_imm_int(b, value), nir_imm_int(b, 0),
                    .align_mul = 4, .align_offset = 0);
}

/* if (lane < 8) store 1; else store 2; -- the ordinary diamond. */
void
test_cf_canon_diamond(void)
{
   nir_builder b = cf_builder("cf canon diamond");
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_if *nif = nir_push_if(&b, nir_ilt(&b, lane, nir_imm_int(&b, 8)));
   store_lane(&b, 1);
   nir_push_else(&b, nif);
   store_lane(&b, 2);
   nir_pop_if(&b, nif);

   struct lco_cf_canon_stats stats = canon(b.shader);
   expect(stats.ifs == 1 && stats.loops == 0 && stats.breaks == 0 &&
             stats.continues == 0 && stats.repairs == 0,
          "a diamond is already canonical");

   nir_block *then_last = nir_if_last_then_block(nif);
   nir_block *else_last = nir_if_last_else_block(nif);
   expect(then_last->successors[0] && !then_last->successors[1] &&
             then_last->successors[0] == else_last->successors[0],
          "both arms of a diamond converge on one merge");
   ralloc_free(b.shader);
}

/* A diamond nested in the then arm: two regions, two mask values. */
void
test_cf_canon_nested_if(void)
{
   nir_builder b = cf_builder("cf canon nested");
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

   struct lco_cf_canon_stats stats = canon(b.shader);
   expect(stats.ifs == 2 && stats.repairs == 0,
          "a nested diamond is two canonical ifs");
   expect(nir_if_last_then_block(inner)->successors[0] ==
             nir_if_last_else_block(inner)->successors[0],
          "the inner arms converge inside the outer then arm");
   ralloc_free(b.shader);
}

/* while (live) { store } -- the canonical terminator is "if (live) body else
 * break": the break is in the else arm, so the pass must swap the arms and
 * invert the condition, which is the one repair it performs. */
void
test_cf_canon_while_terminator(void)
{
   nir_builder b = cf_builder("cf canon while");
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_loop *loop = nir_push_loop(&b);
   nir_if *term =
      nir_push_if(&b, nir_ilt(&b, lane, nir_imm_int(&b, 4)));
   store_lane(&b, 1);
   nir_push_else(&b, term);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, term);
   nir_pop_loop(&b, loop);

   struct lco_cf_canon_stats stats = canon(b.shader);
   expect(stats.loops == 1 && stats.terminators == 1 && stats.breaks == 1,
          "the while shape has one loop, one terminator and one break");
   expect(stats.repairs == 1,
          "a break-in-else terminator is swapped to break-in-then");
   expect(block_ends_in_break(nir_if_first_then_block(term)),
          "after the repair the then arm is the break");
   ralloc_free(b.shader);
}

/* if (c) continue; rest; -- the continue leaves the region for the header. */
void
test_cf_canon_continue_from_if(void)
{
   nir_builder b = cf_builder("cf canon continue");
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_loop *loop = nir_push_loop(&b);
   /* A continue jump targets the loop's continue construct, which does not
    * exist until it is asked for; without this the builder inserts the jump
    * with no target block. */
   nir_loop_add_continue_construct(loop);
   nir_if *cont =
      nir_push_if(&b, nir_ilt(&b, lane, nir_imm_int(&b, 4)));
   nir_jump(&b, nir_jump_continue);
   nir_pop_if(&b, cont);
   store_lane(&b, 1);
   nir_pop_loop(&b, loop);

   struct lco_cf_canon_stats stats = canon(b.shader);
   expect(stats.continues == 1,
          "a continue inside an if is one region-exit edge");
   expect(nir_if_last_then_block(cont)->successors[0] ==
             nir_loop_first_continue_block(loop),
          "the continue arm targets the continue construct");
   ralloc_free(b.shader);
}

/* Two per-lane breaks in one loop body.  The single-exec pipeline merges these
 * into one loop-carried flag; the four-mask model narrows two masks and
 * needs no rewrite, so the canonicalizer must leave both breaks in place. */
void
test_cf_canon_double_break(void)
{
   nir_builder b = cf_builder("cf canon double break");
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_loop *loop = nir_push_loop(&b);
   nir_break_if(&b, nir_ilt(&b, lane, nir_imm_int(&b, 4)));
   nir_break_if(&b, nir_ilt(&b, nir_imm_int(&b, 20), lane));
   store_lane(&b, 1);
   nir_pop_loop(&b, loop);

   struct lco_cf_canon_stats stats = canon(b.shader);
   expect(stats.breaks == 2 && stats.repairs == 0,
          "two breaks stay two breaks, no terminator merge");
   nir_block *exit = nir_loop_successor_block(loop);
   unsigned breaks = 0;
   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      if (!block_ends_in_break(block))
         continue;
      ++breaks;
      expect(block->successors[0] == exit,
             "every break targets the loop exit directly");
   }
   expect(breaks == 2, "both break blocks are inside the loop");
   ralloc_free(b.shader);
}

/* A break as the last statement of the body: the else arm falls through the
 * back edge, so the merge is the header rather than a block after the if. */
void
test_cf_canon_tail_break(void)
{
   nir_builder b = cf_builder("cf canon tail break");
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_loop *loop = nir_push_loop(&b);
   store_lane(&b, 1);
   nir_if *tail =
      nir_push_if(&b, nir_ilt(&b, lane, nir_imm_int(&b, 4)));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, tail);
   nir_pop_loop(&b, loop);

   struct lco_cf_canon_stats stats = canon(b.shader);
   expect(stats.breaks == 1 && stats.terminators == 1 && stats.repairs == 0,
          "the tail break is already a break-first terminator");
   expect(block_ends_in_break(nir_if_first_then_block(tail)),
          "the tail break stays in the then arm");
   nir_block *latch = nir_loop_last_block(loop);
   expect(nir_if_last_else_block(tail)->successors[0] == latch &&
             latch->successors[0] == nir_loop_first_block(loop),
          "the non-breaking arm falls through the latch to the back edge");
   ralloc_free(b.shader);
}
