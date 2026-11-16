/* Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */
#include "lco_compiler.h"
#include "lco_eval.h"
#include "lco_isel.h"
#include "lco_nir_internal.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { PATH_WORDS = 64 + 2 * 3 * 5 * 2 * 32 };

enum exit_kind { COUNTED, EARLY_BREAK, SKIP, BREAK_AND_SKIP, SKIP_AND_BREAK };

struct shape {
   unsigned depth, loops;
   enum exit_kind exits;
   bool inverted, store_inside;
};

/* Each lane walks the source loop independently. Check both the last value
 * and the side effect of the innermost arm, including words never written. */
static void
reference(const struct shape *s, unsigned lane, uint32_t *expected, bool paths)
{
   unsigned value = lane + 3;
   for (unsigned outer = 0; outer < (s->loops == 2 ? 2 : 1); ++outer) {
      for (unsigned i = 0; i < 3; ++i) {
         unsigned key = lane + i + outer;
         if (s->exits == SKIP_AND_BREAK && (key & 1))
            continue;
         if ((s->exits == EARLY_BREAK || s->exits == BREAK_AND_SKIP ||
              s->exits == SKIP_AND_BREAK) && (key & 3) == 2)
            break;
         if ((s->exits == SKIP || s->exits == BREAK_AND_SKIP) && (key & 1))
            continue;
         unsigned depth = 0;
         while (depth < s->depth && ((key >> depth) & 1) == s->inverted)
            ++depth;
         /* One distinct cell per (iteration, depth, arm, lane). Both arms
          * writing a lane, a missing parent lane or a stale loop value each
          * changes a different cell. Exited iterations retain the sentinel. */
         if (paths) {
            for (unsigned d = 0; d < s->depth && d <= depth; ++d) {
               unsigned arm = d == depth;
               expected[64 + ((((outer * 3 + i) * 5 + d) * 2 + arm) * 32) + lane] = value;
            }
         }
         if (depth == s->depth) {
            value += 17;
            if (s->store_inside)
               expected[32 + lane] = value;
         } else {
            value += 1 + depth;
         }
      }
   }
   expected[lane] = value;
}

static void
jump_if(nir_builder *b, nir_def *cond, nir_jump_type kind)
{
   nir_if *branch = nir_push_if(b, cond);
   nir_jump(b, kind);
   nir_pop_if(b, branch);
}

static nir_def *
loop_counter(nir_builder *b, unsigned limit, nir_loop **loop)
{
   nir_variable *v = nir_local_variable_create(b->impl, glsl_uint_type(), "counter");
   nir_store_var(b, v, nir_imm_int(b, 0), 1);
   *loop = nir_push_loop(b);
   nir_def *i = nir_load_var(b, v);
   nir_break_if(b, nir_uge_imm(b, i, limit));
   nir_store_var(b, v, nir_iadd_imm(b, i, 1), 1);
   return i;
}

static void
build_shape(nir_builder *b, const struct shape *s, bool paths)
{
   b->shader->info.workgroup_size[0] = 32;
   nir_def *lane = nir_channel(b, nir_load_local_invocation_id(b), 0);
   nir_def *address = nir_ishl_imm(b, lane, 2);
   nir_def *zero = nir_imm_int(b, 0);
   nir_variable *v = nir_local_variable_create(b->impl, glsl_uint_type(), "value");
   nir_store_var(b, v, nir_iadd_imm(b, lane, 3), 1);
   nir_loop *outer = NULL, *inner;
   nir_def *base = lane;
   nir_def *j = zero;
   if (s->loops == 2) {
      j = loop_counter(b, 2, &outer);
      base = nir_iadd(b, lane, j);
   }
   nir_def *i = loop_counter(b, 3, &inner);
   if (s->exits >= SKIP)
      nir_loop_add_continue_construct(inner);
   nir_def *key = nir_iadd(b, base, i);
   nir_def *skip = nir_ine_imm(b, nir_iand_imm(b, key, 1), 0);
   nir_def *stop = nir_ieq_imm(b, nir_iand_imm(b, key, 3), 2);
   if (s->exits == SKIP_AND_BREAK)
      jump_if(b, skip, nir_jump_continue);
   if (s->exits == EARLY_BREAK || s->exits == BREAK_AND_SKIP || s->exits == SKIP_AND_BREAK)
      jump_if(b, stop, nir_jump_break);
   if (s->exits == SKIP || s->exits == BREAK_AND_SKIP)
      jump_if(b, skip, nir_jump_continue);
   nir_def *trace = NULL;
   if (paths) {
      nir_def *iteration = nir_iadd(b, nir_imul_imm(b, j, 3), i);
      trace = nir_iadd(b, address, nir_imul_imm(b, iteration, 5 * 2 * 32 * 4));
      trace = nir_iadd_imm(b, trace, 64 * 4);
   }
   nir_if *arms[5];
   for (unsigned d = 0; d < s->depth; ++d) {
      unsigned bit = 1u << d;
      arms[d] = nir_push_if(b, nir_ieq_imm(b, nir_iand_imm(b, key, bit),
                                           s->inverted ? bit : 0));
      if (paths)
         nir_store_ssbo(b, nir_load_var(b, v), zero, nir_iadd_imm(b, trace, 256 * d),
                        .align_mul = 4, .write_mask = 1);
   }
   nir_def *sum = nir_iadd_imm(b, nir_load_var(b, v), 17);
   nir_store_var(b, v, sum, 1);
   if (s->store_inside)
      nir_store_ssbo(b, sum, zero, nir_iadd_imm(b, address, 128), .align_mul = 4, .write_mask = 1);
   for (unsigned d = s->depth; d-- > 0;) {
      nir_push_else(b, arms[d]);
      if (paths)
         nir_store_ssbo(b, nir_load_var(b, v), zero, nir_iadd_imm(b, trace, 256 * d + 128),
                        .align_mul = 4, .write_mask = 1);
      nir_store_var(b, v, nir_iadd_imm(b, nir_load_var(b, v), 1 + d), 1);
      nir_pop_if(b, arms[d]);
   }
   nir_pop_loop(b, inner);
   if (outer)
      nir_pop_loop(b, outer);
   nir_store_ssbo(b, nir_load_var(b, v), zero, address, .align_mul = 4, .write_mask = 1);
}

static bool
run_shape(const struct shape *s, const char *id, bool paths)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &lco_nir_options, "%s", id);
   build_shape(&b, s, paths);
   nir_validate_shader(b.shader, id);
   NIR_PASS(_, b.shader, nir_lower_continue_constructs);
   lco_preprocess_nir(b.shader);
   struct lco_program program = {0};
   struct lco_binary binary = {0};
   char error[192] = {0};
   bool ok = lco_select_program(b.shader, NULL, &program, error, sizeof(error)) == LCO_SUCCESS;
   if (ok)
      ok = lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS;
   if (!ok) {
      fprintf(stderr, "%s: %s %s\n", id, error, binary.error);
      goto done;
   }
   struct lco_eval state;
   uint32_t expected[PATH_WORDS], observed[PATH_WORDS];
   const unsigned words = paths ? PATH_WORDS : 64;
   memset(expected, 0xa5, sizeof(expected));
   lco_eval_init(&state, 0);
   memcpy(observed, expected, sizeof(expected));
   state.ssbo = observed;
   state.ssbo_words = words;
   state.lanes = 32;
   state.mask[0] = UINT32_MAX;
   state.mask[1] = 0x33333333;
   state.mask[2] = 0xcccccccc;
   state.mask[3] = 0x55aa55aa;
   for (unsigned lane = 0; lane < 32; ++lane) {
      state.vgpr[0][lane] = lane;
      reference(s, lane, expected, paths);
   }
   ok = lco_eval_run(&program, &state);
   if (!ok) {
      fprintf(stderr, "%s: interpreter stopped after %u steps (%s)\n",
              id, state.steps, lco_eval_unsupported_name(&state));
   } else {
      for (unsigned w = 0; w < words; ++w) {
         if (observed[w] != expected[w]) {
            fprintf(stderr, "%s: word %u got %08x expected %08x\n",
                    id, w, observed[w], expected[w]);
            ok = false;
            break;
         }
      }
   }
   if (ok && !paths) {
      printf("%s %zu %u %u ", id, binary.instruction_count,
             binary.info.num_sgprs, binary.info.num_vgprs);
      for (unsigned w = 0; w < words; ++w)
         printf("%08x", observed[w]);
      putchar('\n');
   }
done:
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
   return ok;
}

int
main(int argc, char **argv)
{
   if (argc > 2)
      return 2;
   glsl_type_singleton_init_or_ref();
   const bool paths = argc == 2 && !strcmp(argv[1], "--paths");
   unsigned ran = 0, failed = 0;
   for (unsigned depth = 1; depth <= 5; ++depth)
      for (unsigned loops = 1; loops <= 2; ++loops)
         for (unsigned exit = COUNTED; exit <= SKIP_AND_BREAK; ++exit)
            for (unsigned invert = 0; invert <= 1; ++invert)
               for (unsigned store = 0; store <= 1; ++store) {
                  char id[40];
                  snprintf(id, sizeof(id), "d%u-l%u-e%u-i%u-s%u", depth, loops, exit, invert, store);
                  if (argc == 2 && !paths && strcmp(argv[1], id))
                     continue;
                  struct shape s = {depth, loops, exit, invert, store};
                  ++ran;
                  failed += !run_shape(&s, id, paths);
               }
   glsl_type_singleton_decref();
   return failed || ran != (argc == 2 && !paths ? 1u : 200u);
}
