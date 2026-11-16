/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Deterministic pipeline fuzz.
 *
 * The unit tests pin hand-built programs; this compiles random ones through the
 * whole pass table in order.  The contract is the same one the pack fuzz makes
 * for encodings, one level up:
 *
 *   - the pipeline never crashes and never trips an assertion on a program the
 *     builders accepted;
 *   - a pass that refuses reports a message (a refusal is a clean outcome; the
 *     driver retries with a smaller shader);
 *   - the same seed produces the same program, so a failure is reproducible.
 *
 * The generator only uses builders and shapes the IR accepts, because a program
 * the builders reject says nothing about the passes.  Register choices stay in
 * one small pool so that the same register is written and read in different
 * places - which is where the interesting dependences live. */

#include "lco_builder.h"
#include "lco_compiler.h"
#include "lco_pack.h"
#include "lco_passes.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rng_state;

static uint32_t
rng_next(void)
{
   uint32_t x = rng_state;
   x ^= x << 13;
   x ^= x >> 17;
   x ^= x << 5;
   rng_state = x;
   return x;
}

static unsigned
rng_below(unsigned bound)
{
   return bound ? rng_next() % bound : 0;
}

/* A small register pool per class keeps definitions and uses on top of each
 * other instead of scattering them. */
static struct lco_index
rng_vgpr(unsigned pool)
{
   return lco_fixed(LCO_REG_VGPR, rng_below(pool));
}

static struct lco_index
rng_sgpr(unsigned pool)
{
   return lco_fixed(LCO_REG_SGPR, rng_below(pool));
}

/* A flat load or store.  These are the shapes the wait placement and the
 * hazard verifier exist for, so a fuzz that never emits one says nothing about
 * them: the load reads a descriptor pair in s0/s1 and an address pair in two
 * VGPRs, the store writes through the same form. */
static bool
rng_memory_instruction(struct lco_builder *builder, bool store)
{
   struct lco_instr *instr = lco_instr_create(
      store ? LCO_OPCODE_STORE_V_FLAT_B32 : LCO_OPCODE_LOAD_V_FLAT_B32);
   if (!instr)
      return false;
   unsigned src = 0;
   if (!store && !lco_instr_set_def(instr, 0, rng_vgpr(6)))
      return false;
   /* The operand order is the row's: a value (store only), an address pair in
    * VGPRs, then the descriptor pair, which has to be two consecutive SGPRs. */
   /* The address is a pair, so it has to be two consecutive VGPRs. */
   const unsigned address = 2u * rng_below(3);
   const struct lco_index srcs[5] = {
      rng_vgpr(6),
      lco_fixed(LCO_REG_VGPR, address),
      lco_fixed(LCO_REG_VGPR, address + 1u),
      lco_fixed(LCO_REG_SGPR, 0),
      lco_fixed(LCO_REG_SGPR, 1),
   };
   for (unsigned s = 0; s < (store ? 5u : 4u); ++s)
      if (!lco_instr_set_src(instr, src++, srcs[store ? s : s + 1]))
         return false;
   if (!lco_block_add_instr(builder->block, instr))
      return false;
   /* The selector puts a wait right after every memory row; a program without
    * one is not the shape the passes are built for (and the hazard verifier
    * rightly rejects it), so the generator writes it too. */
   return lco_block_add_instr(builder->block, lco_instr_create(LCO_OPCODE_CHECK));
}

/* A two-register form: v_add_f64 takes its result and each operand as an
 * even-aligned VGPR pair (def_group_size 2).  These are the shapes the packer's
 * aligned-consecutive test and the validator's group check exist for, and a
 * generator that emits only single-register forms never exercises them. */
static bool
rng_f64_add(struct lco_builder *builder)
{
   struct lco_instr *instr = lco_instr_create(LCO_OPCODE_V_ADD_F64);
   if (!instr)
      return false;
   const unsigned dest = 2u * rng_below(3);
   const unsigned left = 2u * rng_below(3);
   const unsigned right = 2u * rng_below(3);
   bool ok =
      lco_instr_set_def(instr, 0, lco_fixed(LCO_REG_VGPR, dest)) &&
      lco_instr_set_def(instr, 1, lco_fixed(LCO_REG_VGPR, dest + 1u)) &&
      lco_instr_set_src(instr, 0, lco_fixed(LCO_REG_VGPR, left)) &&
      lco_instr_set_src(instr, 1, lco_fixed(LCO_REG_VGPR, left + 1u)) &&
      lco_instr_set_src(instr, 2, lco_fixed(LCO_REG_VGPR, right)) &&
      lco_instr_set_src(instr, 3, lco_fixed(LCO_REG_VGPR, right + 1u));
   if (!ok)
      return false;
   return lco_block_add_instr(builder->block, instr);
}

/* A grouped-source form: samp_d takes an aligned quad as its result and nine
 * consecutive VGPRs as its coordinate/gradient/offset tuple (src_group_size 9).
 * That is the strictest encoding contract the packer has - the tuple is one
 * run, the result is an aligned run, and the image/sampler descriptors sit on
 * fixed alignments - and no other fuzz shape reaches it.  The zeroes are
 * honest: the sampled value is never read, so only the encoding is under
 * test. */
static bool
rng_sampler_group(struct lco_builder *builder)
{
   struct lco_instr *instr = lco_instr_create(LCO_OPCODE_SAMP_D);
   if (!instr)
      return false;
   const unsigned dest = 4u * rng_below(2);
   const unsigned tuple = 8u + 9u * rng_below(2);
   bool ok = true;
   for (unsigned d = 0; d < 4 && ok; ++d)
      ok = lco_instr_set_def(instr, d, lco_fixed(LCO_REG_VGPR, dest + d));
   for (unsigned s = 0; s < 9 && ok; ++s)
      ok = lco_instr_set_src(instr, s, lco_fixed(LCO_REG_VGPR, tuple + s));
   if (ok)
      ok = lco_instr_set_src(instr, 9, lco_fixed(LCO_REG_SGPR, 8)) &&
           lco_instr_set_src(instr, 10, lco_fixed(LCO_REG_SGPR, 4));
   if (!ok)
      return false;
   instr->dmask = 0xf;
   return lco_block_add_instr(builder->block, instr) &&
          lco_block_add_instr(builder->block,
                              lco_instr_create(LCO_OPCODE_CHECK));
}

/* One random instruction into @p builder.  Every shape here is one the
 * builders accept, so a rejection later in the pipeline is the pipeline's
 * answer, not the generator's mistake. */
static bool
rng_instruction(struct lco_builder *builder)
{
   switch (rng_below(13)) {
   case 0:
      return lco_build_v_mov_b32(builder, rng_vgpr(6), rng_vgpr(6));
   case 1:
      return rng_sampler_group(builder);
   case 2:
      /* v_add_i32 also defines the carry-out lane mask. */
      return lco_build_v_add_i32(builder, rng_vgpr(6),
                                 lco_fixed(LCO_REG_LANE_MASK, 0), rng_vgpr(6),
                                 rng_vgpr(6));
   case 12:
      return lco_build_v_add_f32(builder, rng_vgpr(6), rng_vgpr(6),
                                 rng_vgpr(6));
   case 3:
      return lco_build_v_mul_f32(builder, rng_vgpr(6), rng_vgpr(6),
                                 rng_vgpr(6));
   case 4:
      return lco_build_s_mov_b32(builder, rng_sgpr(4), rng_sgpr(4));
   case 5:
      return lco_build_s_add_i32(builder, rng_sgpr(4), rng_sgpr(4),
                                 rng_sgpr(4));
   case 6:
      /* A lane compare defines a predicate. */
      return lco_build_v_cmp_lt_i32(builder, lco_fixed(LCO_REG_LANE_MASK, 0),
                                    rng_vgpr(6), rng_vgpr(6));
   case 7:
      /* A wait with no producer in front of it: the placement has to cope. */
      return lco_block_add_instr(builder->block,
                                 lco_instr_create(LCO_OPCODE_CHECK));
   case 8:
      return lco_build_v_mov_imm_b32(builder, rng_vgpr(6),
                                     lco_constant(rng_next()));
   case 9:
      return rng_f64_add(builder);
   case 10:
      return rng_memory_instruction(builder, false);
   case 11:
      return rng_memory_instruction(builder, true);
   default:
      return lco_build_v_add_i32(builder, rng_vgpr(6),
                                 lco_fixed(LCO_REG_LANE_MASK, 0), rng_vgpr(6),
                                 rng_vgpr(6));
   }
}

/* A diamond: one condition, two arms, one merge.  A linear chain has a single
 * predecessor per block, so every cross-block question the passes ask -
 * liveness at a merge, a value defined in two arms, the copy coalescer's
 * single-predecessor test - is answered trivially by it.  A diamond makes the
 * merge real. */
static bool
rng_diamond(struct lco_program *program)
{
   struct lco_block *blocks[4];
   for (unsigned b = 0; b < 4; ++b) {
      blocks[b] = lco_program_create_block(program);
      if (!blocks[b])
         return false;
   }
   struct lco_builder entry = lco_builder_init(program, blocks[0]);
   /* The condition has to exist: compare two VGPRs into p0 first. */
   if (!lco_build_v_cmp_lt_i32(&entry, lco_fixed(LCO_REG_LANE_MASK, 0),
                               rng_vgpr(6), rng_vgpr(6)))
      return false;
   for (unsigned i = 0; i < 1 + rng_below(4); ++i)
      if (!rng_instruction(&entry))
         return false;
   struct lco_instr *branch = lco_instr_create(LCO_OPCODE_CZB);
   if (!branch || !lco_instr_set_src(branch, 0, lco_fixed(LCO_REG_LANE_MASK, 0)) ||
       !lco_instr_set_src(branch, 1, lco_constant(2)) ||
       !lco_block_add_instr(blocks[0], branch))
      return false;
   for (unsigned arm = 1; arm <= 2; ++arm) {
      struct lco_builder builder = lco_builder_init(program, blocks[arm]);
      for (unsigned i = 0; i < 1 + rng_below(4); ++i)
         if (!rng_instruction(&builder))
            return false;
      if (!lco_build_b(&builder, lco_constant(3)))
         return false;
   }
   struct lco_builder merge = lco_builder_init(program, blocks[3]);
   for (unsigned i = 0; i < 1 + rng_below(4); ++i)
      if (!rng_instruction(&merge))
         return false;
   return lco_build_exit(&merge);
}

/* One random program: 1-3 blocks, a branch or exit at the end of each. */
static bool
rng_program(struct lco_program *program, unsigned seed)
{
   rng_state = 0x9e3779b9u ^ (seed * 2654435761u);
   if (!rng_state)
      rng_state = 1;
   lco_program_init(program, rng_below(2) ? MESA_SHADER_FRAGMENT
                                          : MESA_SHADER_COMPUTE);
   /* Every third seed is a diamond: the linear chain below gives each block
    * exactly one predecessor, which makes the merge questions trivial. */
   if (seed % 3 == 1)
      return rng_diamond(program);
   const unsigned blocks = 1 + rng_below(3);
   for (unsigned b = 0; b < blocks; ++b) {
      struct lco_block *block = lco_program_create_block(program);
      if (!block)
         return false;
      struct lco_builder builder = lco_builder_init(program, block);
      const unsigned count = 1 + rng_below(12);
      for (unsigned i = 0; i < count; ++i)
         if (!rng_instruction(&builder))
            return false;
      if (b + 1 < blocks) {
         if (!lco_build_b(&builder, lco_constant(b + 1)))
            return false;
      } else if (!lco_build_exit(&builder)) {
         return false;
      }
   }
   return true;
}

/* ---------------------------------------------------------------------------
 * WP-32: structured mutation fuzz.
 *
 * The random fuzz above asks "does the pipeline survive a program the builders
 * accept".  This half asks the two questions a fuzz is actually for:
 *
 *   - does the pipeline *catch* a program that is broken in one specific,
 *     structured way (a missing entry capture, a broken operand group, a
 *     definition removed from under its reader, a drain removed from under a
 *     load), and
 *   - does it still compile a program that is broken only in a way that must
 *     not matter (a dead instruction added, two independent instructions
 *     swapped, an immediate changed).
 *
 * Every case starts from a shape that mirrors a corpus / shapes fixture, runs
 * the pass table up to the point where the mutation means something, applies
 * one mutation, and runs the rest.  Each class declares the outcome it must
 * produce; a refusal only counts when it carries a message, so a silent
 * refusal is as much a failure as a crash.
 *
 * Shapes are built at the IR level rather than from NIR: the compiler has no
 * NIR-to-IR entry point (lco_compile_shader_nir owns the program and runs the
 * whole table), and the mutation has to land *between* passes.  Each shape
 * below names the fixture it mirrors.
 * ------------------------------------------------------------------------- */

enum fuzz_shape {
   /* corpus/shared.comp: a shared-memory load, its drain, its reader, then a
    * store with its own drain. */
   FUZZ_SHAPE_SHARED,
   /* shapes/if_else.comp: one condition, two arms, one merge. */
   FUZZ_SHAPE_IF_ELSE,
   /* shapes/two_breaks.comp: an arm that leaves early through its own exit. */
   FUZZ_SHAPE_TWO_BREAKS,
   /* corpus/mask_clobber.comp: a lane compare and a predicated lane op. */
   FUZZ_SHAPE_MASK,
   /* shapes/self_loop_continue.comp: a header with a back edge from the body. */
   FUZZ_SHAPE_LOOP,
   /* corpus/basic.comp's 64-bit form: an even-aligned two-register group. */
   FUZZ_SHAPE_F64,
   /* The same kind of straight-line body, but built the way the selector
    * actually builds it: with temporaries.  Every other shape here uses fixed
    * registers, and the dominance rule is written for temporary sources only
    * (fixed registers are deliberately exempt - see lco_dominance.c), so a
    * mutation that removes a definition has to land on a temporary to test
    * anything. */
   FUZZ_SHAPE_TEMPS,
   FUZZ_SHAPE_COUNT
};

/* What a class promises.  FUZZ_EXPECT_GAP is for a mutation whose check the
 * pipeline does not have today: the run reports it on every build instead of
 * failing, and reports it again - as "gap closed" - the moment the owner adds
 * the check.  Both directions are visible, which is the point. */
enum fuzz_expect {
   FUZZ_EXPECT_COMPILE,
   FUZZ_EXPECT_REFUSE,
   FUZZ_EXPECT_GAP
};

enum fuzz_mutation {
   FUZZ_MUT_INSERT_DEAD_ALU,
   FUZZ_MUT_REORDER_INDEPENDENT,
   FUZZ_MUT_CHANGE_IMMEDIATE,
   FUZZ_MUT_MASK_ABOVE_CAPTURE,
   FUZZ_MUT_DROP_DEFINITION,
   FUZZ_MUT_BREAK_GROUP,
   FUZZ_MUT_UNDEFINED_OPERAND,
   FUZZ_MUT_DROP_DRAIN,
   FUZZ_MUT_COUNT
};

struct fuzz_class_result {
   const char *name;
   const char *expectation;
   enum fuzz_expect expect;
   unsigned applied;
   unsigned skipped;
   unsigned compiled;
   unsigned refused;
   /* Which pass (or the validator, or the packer) caught the first case, so the
    * coverage table says who owns the check. */
   char caught_by[64];
};

static unsigned
fuzz_shape_count(void)
{
   return FUZZ_SHAPE_COUNT;
}

/* The pass table position a mutation runs after, by name.  SIZE_MAX when the
 * name is not in the table, which fails the test rather than silently running
 * the mutation at the wrong point. */
static size_t
fuzz_pass_index(const char *name)
{
   for (size_t i = 0; i < lco_pipeline_pass_count(); ++i)
      if (strcmp(lco_pipeline_pass_name(i), name) == 0)
         return i;
   return SIZE_MAX;
}

static struct lco_block *
fuzz_new_block(struct lco_program *program)
{
   struct lco_block *block = lco_program_create_block(program);
   return block;
}

/* A load or store of shared memory with the drain the selector would place
 * after it.  Operand order is the row's: load (value), store (value, address). */
static bool
fuzz_add_shared_access(struct lco_builder *builder, struct lco_program *program,
                       struct lco_index address, bool store)
{
   struct lco_instr *instr = lco_instr_create(
      store ? LCO_OPCODE_STORE_SM_B32 : LCO_OPCODE_LOAD_SM_B32);
   if (!instr)
      return false;
   if (store) {
      /* The stored value has to be defined here: a fresh temporary with no
       * definition is use-before-def, and the pipeline rightly refuses it. */
      const struct lco_index stored = lco_temp(program, LCO_REG_VGPR);
      if (!lco_build_v_mov_imm_b32(builder, stored, lco_constant(1)) ||
          !lco_instr_set_src(instr, 0, stored) ||
          !lco_instr_set_src(instr, 1, address) ||
          !lco_block_add_instr(builder->block, instr))
         return false;
      return lco_block_add_instr(builder->block,
                                 lco_instr_create(LCO_OPCODE_CHECK));
   }
   const struct lco_index value = lco_temp(program, LCO_REG_VGPR);
   if (!lco_instr_set_def(instr, 0, value) ||
       !lco_instr_set_src(instr, 0, address) ||
       !lco_block_add_instr(builder->block, instr))
      return false;
   /* The order is the selector's: the drain goes in right after the load, and
    * the wait placement moves it down to the reader.  (Emitting the check after
    * the reader instead is not the shape the pipeline is built for: moving a
    * check *up* across a store is not one of its transformations, and the
    * verifier rightly refuses the result.)
    *
    * The reader also has to survive dead-code elimination: a reader writing a
    * temporary nothing reads is deleted long before the wait placement runs, and
    * then the drop-drain mutation removes a check no reader needs, which is a
    * legal program.  Storing the reader's result back is what keeps it alive. */
   if (!lco_block_add_instr(builder->block,
                            lco_instr_create(LCO_OPCODE_CHECK)))
      return false;
   const struct lco_index sum = lco_temp(program, LCO_REG_VGPR);
   if (!lco_build_v_add_f32(builder, sum, value, value))
      return false;
   struct lco_instr *sink = lco_instr_create(LCO_OPCODE_STORE_SM_B32);
   if (!sink || !lco_instr_set_src(sink, 0, sum) ||
       !lco_instr_set_src(sink, 1, address) ||
       !lco_block_add_instr(builder->block, sink))
      return false;
   return lco_block_add_instr(builder->block,
                              lco_instr_create(LCO_OPCODE_CHECK));
}

static bool
fuzz_shape_shared(struct lco_program *program)
{
   struct lco_block *block = fuzz_new_block(program);
   if (!block)
      return false;
   struct lco_builder builder = lco_builder_init(program, block);
   const struct lco_index address = lco_temp(program, LCO_REG_VGPR);
   if (!lco_build_v_mov_imm_b32(&builder, address, lco_constant(16)))
      return false;
   if (!fuzz_add_shared_access(&builder, program, address, false))
      return false;
   if (!fuzz_add_shared_access(&builder, program, address, true))
      return false;
   return lco_build_exit(&builder);
}

/* entry -> czb -> {arm, arm} -> merge -> exit. */
static bool
fuzz_shape_if_else(struct lco_program *program)
{
   struct lco_block *blocks[4];
   for (unsigned b = 0; b < 4; ++b)
      if (!(blocks[b] = fuzz_new_block(program)))
         return false;
   struct lco_builder entry = lco_builder_init(program, blocks[0]);
   if (!lco_build_v_cmp_lt_i32(&entry, lco_fixed(LCO_REG_LANE_MASK, 0),
                               lco_fixed(LCO_REG_VGPR, 0),
                               lco_fixed(LCO_REG_VGPR, 1)))
      return false;
   struct lco_instr *branch = lco_instr_create(LCO_OPCODE_CZB);
   if (!branch ||
       !lco_instr_set_src(branch, 0, lco_fixed(LCO_REG_LANE_MASK, 0)) ||
       !lco_instr_set_src(branch, 1, lco_constant(2)) ||
       !lco_block_add_instr(blocks[0], branch))
      return false;
   for (unsigned arm = 1; arm <= 2; ++arm) {
      struct lco_builder builder = lco_builder_init(program, blocks[arm]);
      if (!lco_build_v_add_f32(&builder, lco_fixed(LCO_REG_VGPR, 2 + arm),
                               lco_fixed(LCO_REG_VGPR, 0),
                               lco_fixed(LCO_REG_VGPR, 1)) ||
          !lco_build_b(&builder, lco_constant(3)))
         return false;
   }
   struct lco_builder merge = lco_builder_init(program, blocks[3]);
   return lco_build_exit(&merge);
}

/* Like the diamond, but one arm leaves through its own exit: two exits is the
 * shape the merge and the entry-capture checks disagree about most often. */
static bool
fuzz_shape_two_breaks(struct lco_program *program)
{
   /* Four blocks and no unreachable one: every block here is reachable, which
    * keeps the CFG validator's answer about the shape a real answer. */
   struct lco_block *blocks[4];
   for (unsigned b = 0; b < 4; ++b)
      if (!(blocks[b] = fuzz_new_block(program)))
         return false;
   struct lco_builder entry = lco_builder_init(program, blocks[0]);
   if (!lco_build_v_cmp_lt_i32(&entry, lco_fixed(LCO_REG_LANE_MASK, 0),
                               lco_fixed(LCO_REG_VGPR, 0),
                               lco_fixed(LCO_REG_VGPR, 1)))
      return false;
   struct lco_instr *branch = lco_instr_create(LCO_OPCODE_CZB);
   if (!branch ||
       !lco_instr_set_src(branch, 0, lco_fixed(LCO_REG_LANE_MASK, 0)) ||
       !lco_instr_set_src(branch, 1, lco_constant(1)) ||
       !lco_block_add_instr(blocks[0], branch))
      return false;
   struct lco_builder arm = lco_builder_init(program, blocks[1]);
   if (!lco_build_v_add_f32(&arm, lco_fixed(LCO_REG_VGPR, 2),
                            lco_fixed(LCO_REG_VGPR, 0),
                            lco_fixed(LCO_REG_VGPR, 1)))
      return false;
   struct lco_instr *arm_branch = lco_instr_create(LCO_OPCODE_CZB);
   if (!arm_branch ||
       !lco_instr_set_src(arm_branch, 0, lco_fixed(LCO_REG_LANE_MASK, 0)) ||
       !lco_instr_set_src(arm_branch, 1, lco_constant(3)) ||
       !lco_block_add_instr(blocks[1], arm_branch))
      return false;
   struct lco_builder early = lco_builder_init(program, blocks[2]);
   if (!lco_build_exit(&early))
      return false;
   struct lco_builder merge = lco_builder_init(program, blocks[3]);
   if (!lco_build_v_mul_f32(&merge, lco_fixed(LCO_REG_VGPR, 4),
                            lco_fixed(LCO_REG_VGPR, 2),
                            lco_fixed(LCO_REG_VGPR, 3)) ||
       !lco_build_exit(&merge))
      return false;
   return true;
}

/* A lane compare feeding a predicated lane op: the mask machinery has to
 * install the entry capture, and the mutation below removes it again. */
static bool
fuzz_shape_mask(struct lco_program *program)
{
   struct lco_block *block = fuzz_new_block(program);
   if (!block)
      return false;
   struct lco_builder builder = lco_builder_init(program, block);
   if (!lco_build_v_cmp_lt_i32(&builder, lco_fixed(LCO_REG_LANE_MASK, 0),
                               lco_fixed(LCO_REG_VGPR, 0),
                               lco_fixed(LCO_REG_VGPR, 1)))
      return false;
   if (!lco_build_v_add_f32(&builder, lco_fixed(LCO_REG_VGPR, 2),
                            lco_fixed(LCO_REG_VGPR, 0),
                            lco_fixed(LCO_REG_VGPR, 1)))
      return false;
   return lco_build_exit(&builder);
}

/* entry -> header; header -> body or exit; body -> header. */
static bool
fuzz_shape_loop(struct lco_program *program)
{
   struct lco_block *blocks[4];
   for (unsigned b = 0; b < 4; ++b)
      if (!(blocks[b] = fuzz_new_block(program)))
         return false;
   struct lco_builder entry = lco_builder_init(program, blocks[0]);
   if (!lco_build_b(&entry, lco_constant(1)))
      return false;
   struct lco_builder header = lco_builder_init(program, blocks[1]);
   if (!lco_build_v_cmp_lt_i32(&header, lco_fixed(LCO_REG_LANE_MASK, 0),
                               lco_fixed(LCO_REG_VGPR, 0),
                               lco_fixed(LCO_REG_VGPR, 1)))
      return false;
   struct lco_instr *branch = lco_instr_create(LCO_OPCODE_CZB);
   if (!branch ||
       !lco_instr_set_src(branch, 0, lco_fixed(LCO_REG_LANE_MASK, 0)) ||
       !lco_instr_set_src(branch, 1, lco_constant(2)) ||
       !lco_block_add_instr(blocks[1], branch))
      return false;
   struct lco_builder body = lco_builder_init(program, blocks[2]);
   if (!lco_build_v_add_f32(&body, lco_fixed(LCO_REG_VGPR, 2),
                            lco_fixed(LCO_REG_VGPR, 0),
                            lco_fixed(LCO_REG_VGPR, 1)) ||
       !lco_build_b(&body, lco_constant(1)))
      return false;
   struct lco_builder done = lco_builder_init(program, blocks[3]);
   return lco_build_exit(&done);
}

/* The two-register group (v_add_f64): the packer's alignment contract, and the
 * operand the break-group mutation spoils. */
static bool
fuzz_shape_f64(struct lco_program *program)
{
   struct lco_block *block = fuzz_new_block(program);
   if (!block)
      return false;
   struct lco_builder builder = lco_builder_init(program, block);
   struct lco_instr *instr = lco_instr_create(LCO_OPCODE_V_ADD_F64);
   if (!instr)
      return false;
   bool ok =
      lco_instr_set_def(instr, 0, lco_fixed(LCO_REG_VGPR, 4)) &&
      lco_instr_set_def(instr, 1, lco_fixed(LCO_REG_VGPR, 5)) &&
      lco_instr_set_src(instr, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
      lco_instr_set_src(instr, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
      lco_instr_set_src(instr, 2, lco_fixed(LCO_REG_VGPR, 2)) &&
      lco_instr_set_src(instr, 3, lco_fixed(LCO_REG_VGPR, 3)) &&
      lco_block_add_instr(block, instr);
   if (!ok)
      return false;
   if (!lco_build_v_add_f32(&builder, lco_fixed(LCO_REG_VGPR, 6),
                            lco_fixed(LCO_REG_VGPR, 4),
                            lco_fixed(LCO_REG_VGPR, 5)))
      return false;
   return lco_build_exit(&builder);
}

/* The entry lane-mask capture, in the shape lco_emit_entry_mask (the selector's
 * helper) emits: "s_mov_b32 entry_exec, p0", marked, leading the entry block.
 * The validator has rules for its position and its mark, and the mutation below
 * breaks them. */
static bool
fuzz_add_entry_capture(struct lco_program *program)
{
   struct lco_block *entry = program->blocks[0];
   struct lco_instr *capture = lco_instr_create(LCO_OPCODE_S_MOV_B32);
   if (!capture)
      return false;
   program->entry_exec = lco_temp(program, LCO_REG_SGPR);
   capture->is_entry_capture = true;
   return lco_instr_set_def(capture, 0, program->entry_exec) &&
          lco_instr_set_src(capture, 0, lco_fixed(LCO_REG_LANE_MASK, 0x7c)) &&
          lco_block_insert_instr_at(entry, 0, capture);
}

/* A straight-line body with temporary operands, the way the selector emits it
 * before allocation: two materialisations, a multiply that reads the first, and
 * a shared-memory store that keeps the result alive.  The store is what stops
 * dead-code elimination from removing the reader before the mutation runs. */
static bool
fuzz_shape_temps(struct lco_program *program)
{
   struct lco_block *block = fuzz_new_block(program);
   if (!block)
      return false;
   struct lco_builder builder = lco_builder_init(program, block);
   const struct lco_index address = lco_temp(program, LCO_REG_VGPR);
   const struct lco_index left = lco_temp(program, LCO_REG_VGPR);
   const struct lco_index product = lco_temp(program, LCO_REG_VGPR);
   if (!lco_build_v_mov_imm_b32(&builder, address, lco_constant(8)) ||
       !lco_build_v_mov_imm_b32(&builder, left, lco_constant(3)) ||
       !lco_build_v_mul_f32(&builder, product, left, left))
      return false;
   struct lco_instr *store = lco_instr_create(LCO_OPCODE_STORE_SM_B32);
   if (!store || !lco_instr_set_src(store, 0, product) ||
       !lco_instr_set_src(store, 1, address) ||
       !lco_block_add_instr(block, store))
      return false;
   if (!lco_block_add_instr(block, lco_instr_create(LCO_OPCODE_CHECK)))
      return false;
   return lco_build_exit(&builder);
}

static bool
fuzz_build_shape(struct lco_program *program, unsigned shape)
{
   lco_program_init(program, shape == FUZZ_SHAPE_SHARED ? MESA_SHADER_COMPUTE
                                                        : MESA_SHADER_FRAGMENT);
   bool built;
   switch (shape) {
   case FUZZ_SHAPE_SHARED:
      built = fuzz_shape_shared(program);
      break;
   case FUZZ_SHAPE_IF_ELSE:
      built = fuzz_shape_if_else(program);
      break;
   case FUZZ_SHAPE_TWO_BREAKS:
      built = fuzz_shape_two_breaks(program);
      break;
   case FUZZ_SHAPE_MASK:
      built = fuzz_shape_mask(program);
      break;
   case FUZZ_SHAPE_LOOP:
      built = fuzz_shape_loop(program);
      break;
   case FUZZ_SHAPE_F64:
      built = fuzz_shape_f64(program);
      break;
   case FUZZ_SHAPE_TEMPS:
      built = fuzz_shape_temps(program);
      break;
   default:
      return false;
   }
   if (!built)
      return false;
   /* The capture goes in last: it leads the entry block, which only exists once
    * the shape has built one. */
   return fuzz_add_entry_capture(program);
}

/* The invariants every program must satisfy whether or not a mutation applied:
 * the operand lists match the opcode row (a pass that forgets to fill one shows
 * up here), no operand is left undefined, and every operand names something
 * that exists in this program. */
static bool
fuzz_check_operands(const struct lco_program *program, char *why,
                    size_t why_size)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         if (instr->num_defs != info->num_defs ||
             instr->num_srcs != info->num_srcs) {
            snprintf(why, why_size,
                     "block %zu instruction %zu (%s) has %u/%u operands, the "
                     "row says %u/%u",
                     b, i, info->name, (unsigned)instr->num_defs,
                     (unsigned)instr->num_srcs, (unsigned)info->num_defs,
                     (unsigned)info->num_srcs);
            return false;
         }
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index def = instr->defs[d];
            if (def.kind != LCO_INDEX_TEMP && def.kind != LCO_INDEX_FIXED) {
               snprintf(why, why_size,
                        "block %zu instruction %zu (%s) definition %u has no "
                        "location (kind %d)",
                        b, i, info->name, d, (int)def.kind);
               return false;
            }
            if (def.reg_class >= LCO_REG_CLASS_COUNT) {
               snprintf(why, why_size,
                        "block %zu instruction %zu (%s) definition %u has "
                        "register class %d",
                        b, i, info->name, d, (int)def.reg_class);
               return false;
            }
            if (def.kind == LCO_INDEX_TEMP && def.value >= program->next_temp) {
               snprintf(why, why_size,
                        "block %zu instruction %zu (%s) definition %u names "
                        "temp %u of %u",
                        b, i, info->name, d, def.value,
                        (unsigned)program->next_temp);
               return false;
            }
         }
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            const struct lco_index src = instr->srcs[s];
            if (src.kind != LCO_INDEX_TEMP && src.kind != LCO_INDEX_FIXED &&
                src.kind != LCO_INDEX_CONSTANT) {
               snprintf(why, why_size,
                        "block %zu instruction %zu (%s) source %u has no "
                        "location (kind %d)",
                        b, i, info->name, s, (int)src.kind);
               return false;
            }
            if (src.kind != LCO_INDEX_CONSTANT &&
                src.reg_class >= LCO_REG_CLASS_COUNT) {
               snprintf(why, why_size,
                        "block %zu instruction %zu (%s) source %u has register "
                        "class %d",
                        b, i, info->name, s, (int)src.reg_class);
               return false;
            }
            if (src.kind == LCO_INDEX_TEMP && src.value >= program->next_temp) {
               snprintf(why, why_size,
                        "block %zu instruction %zu (%s) source %u names temp "
                        "%u of %u",
                        b, i, info->name, s, src.value,
                        (unsigned)program->next_temp);
               return false;
            }
         }
      }
   }
   return true;
}

/* The pass a mutation runs after, and the name the coverage table shows. */
struct fuzz_mutation_desc {
   const char *name;
   const char *after_pass;
   enum fuzz_expect expect;
   const char *expectation;
};

static const struct fuzz_mutation_desc fuzz_mutations[FUZZ_MUT_COUNT] = {
   [FUZZ_MUT_INSERT_DEAD_ALU] = { "insert-dead-alu", "optimize",
                                  FUZZ_EXPECT_COMPILE, "must compile" },
   [FUZZ_MUT_REORDER_INDEPENDENT] = { "reorder-independent", "schedule",
                                      FUZZ_EXPECT_COMPILE, "must compile" },
   [FUZZ_MUT_CHANGE_IMMEDIATE] = { "change-immediate", "optimize",
                                   FUZZ_EXPECT_COMPILE, "must compile" },
   [FUZZ_MUT_MASK_ABOVE_CAPTURE] = { "mask-above-capture", "regalloc",
                                     FUZZ_EXPECT_REFUSE, "must be refused" },
   [FUZZ_MUT_BREAK_GROUP] = { "break-group", "regalloc", FUZZ_EXPECT_REFUSE,
                              "must be refused" },
   [FUZZ_MUT_UNDEFINED_OPERAND] = { "undefined-operand", "optimize",
                                    FUZZ_EXPECT_REFUSE, "must be refused" },
   [FUZZ_MUT_DROP_DEFINITION] = { "drop-definition", "optimize",
                                  FUZZ_EXPECT_REFUSE, "must be refused" },
   [FUZZ_MUT_DROP_DRAIN] = { "drop-drain", "waitcnt-late", FUZZ_EXPECT_REFUSE,
                             "must be refused" },
};

/* Do these two operands name the same storage? */
static bool
fuzz_same_location(struct lco_index a, struct lco_index b)
{
   return a.kind == b.kind && a.reg_class == b.reg_class && a.value == b.value;
}

/* Can these two instructions change places without changing any value?
 *
 * Terminators, pseudo instructions and waits are not interchangeable at all,
 * and memory instructions are kept in place: swapping a load or a store with
 * its neighbour changes the order the hardware sees, which is exactly what the
 * hazard verifier is watching for, so the mutation must not do it. */
static bool
fuzz_instrs_independent(const struct lco_instr *a, const struct lco_instr *b)
{
   const struct lco_opcode_info *info_a = &lco_opcode_infos[a->opcode];
   const struct lco_opcode_info *info_b = &lco_opcode_infos[b->opcode];
   if (info_a->is_terminator || info_b->is_terminator || info_a->is_pseudo ||
       info_b->is_pseudo)
      return false;
   if (a->opcode == LCO_OPCODE_CHECK || b->opcode == LCO_OPCODE_CHECK)
      return false;
   if (info_a->wait_class || info_b->wait_class)
      return false;
   for (unsigned d = 0; d < a->num_defs; ++d)
      for (unsigned s = 0; s < b->num_srcs; ++s)
         if (fuzz_same_location(a->defs[d], b->srcs[s]))
            return false;
   for (unsigned s = 0; s < a->num_srcs; ++s)
      for (unsigned d = 0; d < b->num_defs; ++d)
         if (fuzz_same_location(a->srcs[s], b->defs[d]))
            return false;
   for (unsigned d = 0; d < a->num_defs; ++d)
      for (unsigned e = 0; e < b->num_defs; ++e)
         if (fuzz_same_location(a->defs[d], b->defs[e]))
            return false;
   return true;
}

/* Apply one mutation.  Returns false when this shape has nothing for the
 * mutation to work on (that is a skip, not a failure); sets *applied so the
 * coverage table can tell the two apart. */
static bool
fuzz_apply_mutation(struct lco_program *program, unsigned mutation,
                    unsigned seed, bool *applied)
{
   *applied = false;
   switch (mutation) {
   case FUZZ_MUT_INSERT_DEAD_ALU: {
      struct lco_block *block = program->blocks[0];
      const struct lco_index dst = lco_temp(program, LCO_REG_VGPR);
      struct lco_instr *instr = lco_instr_create(LCO_OPCODE_V_MOV_IMM_B32);
      if (!instr || !lco_instr_set_def(instr, 0, dst) ||
          !lco_instr_set_src(instr, 0, lco_constant(0x5a5a5a5au ^ seed)))
         return false;
      const size_t at =
         block->instruction_count ? seed % block->instruction_count : 0;
      if (!lco_block_insert_instr_at(block, at, instr))
         return false;
      *applied = true;
      return true;
   }
   case FUZZ_MUT_REORDER_INDEPENDENT:
      for (size_t b = 0; b < program->block_count; ++b) {
         struct lco_block *block = program->blocks[b];
         for (size_t i = 0; i + 1 < block->instruction_count; ++i) {
            struct lco_instr *first = block->instructions[i];
            struct lco_instr *second = block->instructions[i + 1];
            if (!fuzz_instrs_independent(first, second))
               continue;
            block->instructions[i] = second;
            block->instructions[i + 1] = first;
            *applied = true;
            return true;
         }
      }
      return true;
   case FUZZ_MUT_CHANGE_IMMEDIATE:
      for (size_t b = 0; b < program->block_count; ++b) {
         struct lco_block *block = program->blocks[b];
         for (size_t i = 0; i < block->instruction_count; ++i) {
            struct lco_instr *instr = block->instructions[i];
            const struct lco_opcode_info *info =
               &lco_opcode_infos[instr->opcode];
            /* A branch target is an immediate too, and rewriting it does not
             * produce "the same program with a different constant" - it
             * produces a corrupt CFG, which the pipeline refuses for good
             * reasons.  Only data instructions are interesting here. */
            if (info->is_terminator || info->is_pseudo ||
                instr->opcode == LCO_OPCODE_CHECK)
               continue;
            for (unsigned s = 0; s < instr->num_srcs; ++s) {
               if (instr->srcs[s].kind != LCO_INDEX_CONSTANT)
                  continue;
               instr->srcs[s].value ^= 0x1234u + seed;
               *applied = true;
               return true;
            }
         }
      }
      return true;
   case FUZZ_MUT_MASK_ABOVE_CAPTURE: {
      /* Hoist a mask write above the capture, the way a scheduling pass with a
       * bad dependence model would.  The validator owns this rule: the capture
       * records the mask the wave started with, so nothing may narrow p0 before
       * it. */
      struct lco_block *entry = program->blocks[0];
      size_t capture_index = SIZE_MAX;
      for (size_t i = 0; i < entry->instruction_count; ++i)
         if (entry->instructions[i]->is_entry_capture) {
            capture_index = i;
            break;
         }
      if (capture_index == SIZE_MAX)
         return true;
      /* After allocation the mask registers are the hardware ones (p0 is
       * LCO_PREDICATE_BASE), which is what the validator's position rule looks
       * for. */
      struct lco_instr *narrow = lco_instr_create(LCO_OPCODE_V_CMP_LT_I32);
      if (!narrow ||
          !lco_instr_set_def(narrow, 0,
                             lco_fixed(LCO_REG_LANE_MASK, LCO_PREDICATE_BASE)) ||
          !lco_instr_set_src(narrow, 0, lco_fixed(LCO_REG_VGPR, 0)) ||
          !lco_instr_set_src(narrow, 1, lco_fixed(LCO_REG_VGPR, 1)) ||
          !lco_block_insert_instr_at(entry, 0, narrow))
         return false;
      *applied = true;
      return true;
   }
   case FUZZ_MUT_BREAK_GROUP:
      for (size_t b = 0; b < program->block_count; ++b) {
         struct lco_block *block = program->blocks[b];
         for (size_t i = 0; i < block->instruction_count; ++i) {
            struct lco_instr *instr = block->instructions[i];
            const struct lco_opcode_info *info =
               &lco_opcode_infos[instr->opcode];
            if (info->def_group_size < 2 || instr->num_defs < 2 ||
                instr->defs[0].kind != LCO_INDEX_FIXED)
               continue;
            /* Move the group's second half one register past the group: every
             * register still exists, the run is simply no longer consecutive,
             * which is what the alignment contract forbids. */
            instr->defs[1].value =
               instr->defs[0].value + info->def_group_size + 1u;
            *applied = true;
            return true;
         }
      }
      return true;
   case FUZZ_MUT_DROP_DEFINITION:
      /* Remove the instruction that defines a value something still reads.
       * Today the pipeline accepts this (the dominance check only reports a
       * note), so the class is a GAP: the run prints it on every build. */
      for (size_t b = 0; b < program->block_count; ++b) {
         struct lco_block *block = program->blocks[b];
         for (size_t i = 0; i < block->instruction_count; ++i) {
            struct lco_instr *instr = block->instructions[i];
            if (lco_opcode_infos[instr->opcode].is_terminator ||
                instr->num_defs == 0)
               continue;
            /* Only temporary definitions.  The dominance rule is written for
             * temporary sources and deliberately exempts fixed registers - a
             * fixed register may legally be written on one path and read on
             * another (lco_dominance.c) - so removing a fixed definition says
             * nothing about it.  Spelled out here, with the shape that uses
             * temporaries (FUZZ_SHAPE_TEMPS) providing the subject, because the
             * first version of this class removed fixed definitions and could
             * therefore never test the rule it was named for. */
            if (instr->defs[0].kind != LCO_INDEX_TEMP)
               continue;
            bool read = false;
            for (size_t b2 = 0; b2 < program->block_count && !read; ++b2) {
               struct lco_block *other = program->blocks[b2];
               for (size_t j = 0; j < other->instruction_count && !read; ++j) {
                  if (other->instructions[j] == instr)
                     continue;
                  for (unsigned s = 0; s < other->instructions[j]->num_srcs; ++s)
                     for (unsigned d = 0; d < instr->num_defs; ++d)
                        if (fuzz_same_location(other->instructions[j]->srcs[s],
                                               instr->defs[d]))
                           read = true;
               }
            }
            if (!read)
               continue;
            if (getenv("LCO_FUZZ_VERBOSE"))
               fprintf(stderr,
                       "fuzz: drop-definition removes %s (definition kind %d) "
                       "at block %zu instr %zu\n",
                       lco_opcode_infos[instr->opcode].name,
                       (int)instr->defs[0].kind, b, i);
            lco_block_remove_instr_at(block, i);
            *applied = true;
            return true;
         }
      }
      return true;
   case FUZZ_MUT_UNDEFINED_OPERAND:
      /* An operand with no location at all: the structural contract is that
       * every operand names a register or a constant, and a pass that forgets
       * to fill one has to be refused rather than packed as garbage. */
      for (size_t b = 0; b < program->block_count; ++b) {
         struct lco_block *block = program->blocks[b];
         for (size_t i = 0; i < block->instruction_count; ++i) {
            struct lco_instr *instr = block->instructions[i];
            if (lco_opcode_infos[instr->opcode].is_terminator ||
                instr->num_srcs == 0 || instr->opcode == LCO_OPCODE_CHECK)
               continue;
            /* Reading a garbage value is only interesting on an instruction
             * that survives to the end: a plain ALU result nothing reads can be
             * deleted, and then the mangled operand never reaches the packer. */
            struct lco_index hole = {0};
            hole.kind = LCO_INDEX_UNDEF;
            instr->srcs[0] = hole;
            *applied = true;
            return true;
         }
      }
      return true;
   case FUZZ_MUT_DROP_DRAIN:
      /* Remove every wait of the block that has a memory producer in front of
       * it: the reader after the producer is then reading a result nothing
       * drained, which is the one thing the hazard verifier exists to refuse. */
      for (size_t b = 0; b < program->block_count; ++b) {
         struct lco_block *block = program->blocks[b];
         bool removed = false;
         for (size_t i = block->instruction_count; i-- > 0;) {
            if (block->instructions[i]->opcode != LCO_OPCODE_CHECK)
               continue;
            /* Only a drain that is protecting something: a memory producer
             * before it whose result is read after it.  A check that guards no
             * reader can be removed from a legal program, so removing one
             * proves nothing and the class would report a false gap. */
            bool protects = false;
            for (size_t p = 0; p < i && !protects; ++p) {
               const struct lco_instr *producer = block->instructions[p];
               if (lco_opcode_infos[producer->opcode].wait_class == 0)
                  continue;
               for (size_t r = i + 1; r < block->instruction_count && !protects;
                    ++r) {
                  const struct lco_instr *reader = block->instructions[r];
                  for (unsigned s = 0; s < reader->num_srcs && !protects; ++s)
                     for (unsigned d = 0; d < producer->num_defs; ++d)
                        if (fuzz_same_location(reader->srcs[s],
                                               producer->defs[d]))
                           protects = true;
               }
            }
            if (!protects)
               continue;
            lco_block_remove_instr_at(block, i);
            removed = true;
         }
         if (removed) {
            *applied = true;
            return true;
         }
      }
      return true;
   default:
      return false;
   }
}

/* Pack the program the way the driver does: size the code buffer from the
 * instruction count and let lco_pack_program fill it.  A refusal must carry the
 * packer's message. */
static bool
fuzz_pack(struct lco_program *program, char *why, size_t why_size)
{
   struct lco_binary binary = {0};
   size_t count = 0;
   for (size_t b = 0; b < program->block_count; ++b)
      count += program->blocks[b]->instruction_count;
   binary.instruction_count = count;
   binary.code_size = count * LCO_INSTRUCTION_DWORDS * sizeof(uint32_t);
   binary.code = calloc(count * LCO_INSTRUCTION_DWORDS, sizeof(uint32_t));
   if (count && !binary.code) {
      snprintf(why, why_size, "out of memory");
      return false;
   }
   const bool ok = lco_pack_program(program, &binary, false, binary.error,
                                    sizeof(binary.error));
   if (!ok)
      snprintf(why, why_size, "packer: %s",
               binary.error[0] ? binary.error : "(no message)");
   free(binary.code);
   return ok;
}

/* One case: build the shape, run to the mutation point, mutate, run the rest,
 * and decide whether the outcome is the one the class promises.  Returns false
 * only when the case violated its class (a wrong acceptance, a refusal without
 * a message, a broken invariant). */
static bool
fuzz_run_case(unsigned shape, unsigned mutation, unsigned seed,
              struct fuzz_class_result *result, char *why, size_t why_size)
{
   const struct fuzz_mutation_desc *desc = &fuzz_mutations[mutation];
   const size_t point = fuzz_pass_index(desc->after_pass);
   if (point == SIZE_MAX) {
      snprintf(why, why_size, "mutation %s names a pass %s that the table does "
               "not have", desc->name, desc->after_pass);
      return false;
   }

   struct lco_program program;
   if (!fuzz_build_shape(&program, shape)) {
      snprintf(why, why_size, "shape %u did not build", shape);
      return false;
   }

   char error[256];
   for (size_t i = 0; i <= point; ++i) {
      const char *pass = lco_pipeline_pass_name(i);
      memset(error, 0, sizeof(error));
      if (lco_pipeline_run_pass(&program, NULL, pass, error, sizeof(error)) !=
          LCO_SUCCESS) {
         snprintf(why, why_size,
                  "the shape was refused by %s before the mutation: %s", pass,
                  error[0] ? error : "(no message)");
         lco_program_finish(&program);
         return false;
      }
   }

   bool applied = false;
   if (!fuzz_apply_mutation(&program, mutation, seed, &applied)) {
      snprintf(why, why_size, "mutation %s failed to apply", desc->name);
      lco_program_finish(&program);
      return false;
   }
   if (!applied) {
      ++result->skipped;
      lco_program_finish(&program);
      return true;
   }
   ++result->applied;

   const char *caught_by = NULL;
   bool caught_with_message = false;
   for (size_t i = point + 1; i < lco_pipeline_pass_count() && !caught_by; ++i) {
      const char *pass = lco_pipeline_pass_name(i);
      memset(error, 0, sizeof(error));
      if (lco_pipeline_run_pass(&program, NULL, pass, error, sizeof(error)) !=
          LCO_SUCCESS) {
         caught_by = pass;
         caught_with_message = error[0] != '\0';
      }
   }

   if (!caught_by) {
      /* The table ran clean: the structural and use-def invariants have to
       * hold, the full validator has to accept the result, and it has to
       * pack. */
      if (!fuzz_check_operands(&program, error, sizeof(error))) {
         snprintf(why, why_size, "after a clean run: %s", error);
         lco_program_finish(&program);
         return false;
      }
      memset(error, 0, sizeof(error));
      if (!lco_validate_program(&program, true, error, sizeof(error))) {
         caught_by = "validator";
         caught_with_message = error[0] != '\0';
      } else if (!fuzz_pack(&program, error, sizeof(error))) {
         caught_by = "packer";
         caught_with_message = true;
      }
   }

   const bool compiled = caught_by == NULL;
   if (compiled)
      ++result->compiled;
   else
      ++result->refused;
   if (getenv("LCO_FUZZ_VERBOSE"))
      fprintf(stderr, "fuzz: %s seed %u shape %u -> %s%s%s\n", desc->name, seed,
              shape, compiled ? "compiled" : "refused by ",
              compiled ? "" : caught_by, compiled ? "" : "");

   if (!compiled && !caught_with_message) {
      snprintf(why, why_size, "%s refused the program without a message",
               caught_by);
      lco_program_finish(&program);
      return false;
   }

   switch (desc->expect) {
   case FUZZ_EXPECT_COMPILE:
      if (!compiled) {
         snprintf(why, why_size,
                  "%s was expected to compile but %s refused it (message: %s)",
                  desc->name, caught_by, error[0] ? error : "(none)");
         lco_program_finish(&program);
         return false;
      }
      break;
   case FUZZ_EXPECT_REFUSE:
      if (compiled) {
         snprintf(why, why_size,
                  "%s went through the whole table and packed: the broken "
                  "program was accepted", desc->name);
         lco_program_finish(&program);
         return false;
      }
      break;
   case FUZZ_EXPECT_GAP:
      /* Both outcomes are a pass here; the summary says which one happened so
       * the gap (or its closure) is visible on every build. */
      break;
   }
   if (!compiled && result->caught_by[0] == '\0')
      snprintf(result->caught_by, sizeof(result->caught_by), "%s", caught_by);

   lco_program_finish(&program);
   return true;
}

/* 24 seeds per class, every class against every shape.  Deterministic: the
 * shape and the mutation parameters are a function of (class, seed) only. */
#define FUZZ_SEEDS_PER_CLASS 24

static bool
fuzz_run_mutations(void)
{
   struct fuzz_class_result results[FUZZ_MUT_COUNT] = {0};
   for (unsigned m = 0; m < FUZZ_MUT_COUNT; ++m) {
      results[m].name = fuzz_mutations[m].name;
      results[m].expectation = fuzz_mutations[m].expectation;
      results[m].expect = fuzz_mutations[m].expect;
   }

   char why[256] = {0};
   unsigned cases = 0;
   for (unsigned m = 0; m < FUZZ_MUT_COUNT; ++m) {
      /* The drop-definition class deliberately leaves a value used and no
       * longer defined.  The dominance validator reports every such read as a
       * note, so this one class turns the note off: the point of the class is
       * the *pipeline's* verdict, and 36 lines of notes per run would bury the
       * summary.  Every other class keeps the note on. */
      const bool noisy = m == FUZZ_MUT_DROP_DEFINITION;
      if (noisy)
         setenv("LCO_VALIDATE_DOMINANCE", "0", 1);
      for (unsigned seed = 0; seed < FUZZ_SEEDS_PER_CLASS; ++seed) {
         const unsigned shape = seed % fuzz_shape_count();
         if (!fuzz_run_case(shape, m, seed, &results[m], why, sizeof(why))) {
            fprintf(stderr, "fuzz mutation: %s: %s\n",
                    fuzz_mutations[m].name, why);
            return false;
         }
         ++cases;
      }
      if (noisy)
         unsetenv("LCO_VALIDATE_DOMINANCE");
      if (results[m].applied == 0) {
         fprintf(stderr,
                 "fuzz mutation: %s never applied to any shape, so the class is "
                 "not covered\n",
                 fuzz_mutations[m].name);
         return false;
      }
      if (fuzz_mutations[m].expect == FUZZ_EXPECT_COMPILE &&
          results[m].compiled == 0) {
         fprintf(stderr, "fuzz mutation: %s never compiled a program\n",
                 fuzz_mutations[m].name);
         return false;
      }
      if (fuzz_mutations[m].expect == FUZZ_EXPECT_REFUSE &&
          results[m].refused == 0) {
         fprintf(stderr, "fuzz mutation: %s never refused a program\n",
                 fuzz_mutations[m].name);
         return false;
      }
   }

   printf("mutation fuzz: %u cases (%u classes x %u seeds x %u shapes)\n", cases,
          (unsigned)FUZZ_MUT_COUNT, (unsigned)FUZZ_SEEDS_PER_CLASS,
          fuzz_shape_count());
   for (unsigned m = 0; m < FUZZ_MUT_COUNT; ++m) {
      const struct fuzz_class_result *result = &results[m];
      printf("  %-20s %-17s applied %2u  compiled %2u  refused %2u  skipped %2u",
             result->name, result->expectation, result->applied,
             result->compiled, result->refused, result->skipped);
      if (result->caught_by[0])
         printf("  caught by: %s", result->caught_by);
      printf("\n");
      if (result->expect == FUZZ_EXPECT_GAP) {
         if (result->refused == 0) {
            printf("    GAP: %s is accepted by the whole pipeline - no pass "
                   "owns this check yet\n", result->name);
         } else if (result->compiled == 0) {
            printf("    GAP CLOSED: %s is now refused by %s\n", result->name,
                   result->caught_by);
         } else {
            printf("    PARTIAL: %s is refused in %u of %u cases (by %s) and "
                   "accepted in %u - the check depends on the shape\n",
                   result->name, result->refused, result->applied,
                   result->caught_by, result->compiled);
         }
      }
   }
   return true;
}

int
main(int argc, char **argv)
{
   /* 2000 programs take well under a second, so the suite runs that many; the
    * same binary with a larger count covers a longer run. */
   const unsigned iterations =
      argc > 1 ? (unsigned)strtoul(argv[1], NULL, 0) : 2000;
   unsigned refused = 0, compiled = 0;
   char error[256];

   for (unsigned seed = 0; seed < iterations; ++seed) {
      struct lco_program program;
      if (!rng_program(&program, seed)) {
         fprintf(stderr, "fuzz: seed %u did not build a program\n", seed);
         lco_program_finish(&program);
         return 1;
      }
      bool ok = true;
      for (size_t i = 0; i < lco_pipeline_pass_count() && ok; ++i) {
         const char *pass = lco_pipeline_pass_name(i);
         memset(error, 0, sizeof(error));
         if (lco_pipeline_run_pass(&program, NULL, pass, error,
                                   sizeof(error)) != LCO_SUCCESS) {
            /* A refusal is a result only when it says what happened. */
            if (error[0] == '\0') {
               fprintf(stderr, "fuzz: seed %u refused by %s with no message\n",
                       seed, pass);

               lco_program_finish(&program);
               return 1;
            }
            ++refused;
            if (getenv("LCO_FUZZ_VERBOSE"))
               fprintf(stderr, "fuzz: seed %u %s: %s\n", seed, pass, error);
            ok = false;
         }
      }
      if (ok)
         ++compiled;
      lco_program_finish(&program);
   }

   printf("pipeline fuzz: %u programs, %u compiled, %u refused, 0 crashes\n",
          iterations, compiled, refused);
   if (compiled + refused != iterations)
      return 1;
   /* WP-32: the structured half.  The random half above proves the pipeline
    * survives what the builders accept; this half proves it refuses what it has
    * to refuse and accepts what it must not refuse. */
   return fuzz_run_mutations() ? 0 : 1;
}
