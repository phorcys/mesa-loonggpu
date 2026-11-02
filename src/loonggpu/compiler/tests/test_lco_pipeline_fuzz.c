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
   return (compiled + refused == iterations) ? 0 : 1;
}
