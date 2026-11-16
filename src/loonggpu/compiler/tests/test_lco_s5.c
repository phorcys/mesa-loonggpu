/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Scalar compare and immediate selection tests. */

#include "lco_builder.h"
#include "lco_eval.h"
#include "lco_cfg.h"
#include "lco_flags.h"
#include "lco_compiler.h"
#include "lco_gather.h"
#include "lco_isel.h"
#include "lco_nir_internal.h"
#include "lco_pack.h"
#include "lco_passes.h"
#include "lco_streamout.h"

#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_constant_expressions.h"
#include "util/ralloc.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "lco_test_util.h"
#include "lco_test_shared.h"

static nir_def *
compare_input(nir_builder *b, bool uniform, unsigned word)
{
   nir_def *offset = nir_imm_int(b, 4 * word);
   if (uniform)
      return nir_load_ubo(b, 1, 32, nir_imm_int(b, 0x40), offset, .align_mul = 4, .range = 4);
   return nir_load_ssbo(b, 1, 32, nir_imm_int(b, 0), offset, .align_mul = 4);
}

static void
check_compare_results(unsigned bits, bool uniform, bool immediate)
{
   static const struct { nir_op op; bool reverse; } predicates[] = {
      {nir_op_ieq}, {nir_op_ine}, {nir_op_ige}, {nir_op_ige, true},
      {nir_op_ilt}, {nir_op_ilt, true}, {nir_op_uge}, {nir_op_uge, true},
      {nir_op_ult}, {nir_op_ult, true}, {nir_op_feq}, {nir_op_fneu},
      {nir_op_fneo}, {nir_op_fequ}, {nir_op_ford}, {nir_op_funord},
      {nir_op_fge}, {nir_op_fge, true}, {nir_op_flt}, {nir_op_flt, true},
      {nir_op_fgeu}, {nir_op_fgeu, true}, {nir_op_fltu}, {nir_op_fltu, true},
   };
   /* The inputs live beyond the outputs and guard word in the model's memory. */
   enum { LEFT = 56, RIGHT, TRUE_VALUE };
   const uint32_t literal = bits == 8 ? 0x80 : bits == 16 ? 0x3c00 : 0x3f800000;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &lco_nir_options,
                                                   "observable comparison results");
   nir_def *left_word = compare_input(&b, uniform, LEFT);
   nir_def *left = nir_u2uN(&b, left_word, bits);
   nir_def *right = NULL;
   if (immediate) {
      right = nir_imm_intN_t(&b, literal, bits);
   } else {
      right = compare_input(&b, uniform, RIGHT);
      if (bits == 8)
         right = nir_u2u8(&b, nir_ushr_imm(&b, right, 24));
      else if (bits == 16)
         right = nir_unpack_32_2x16_split_y(&b, right);
   }

   /* Keep conditions live across subsequent comparisons, including an SCC
    * condition whose consumer selects lane data. A stale SCC changes a store. */
   nir_def *condition[ARRAY_SIZE(predicates)];
   nir_def *on_true = compare_input(&b, false, TRUE_VALUE);
   unsigned count = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(predicates); ++i) {
      if (bits == 8 && nir_op_infos[predicates[i].op].input_types[0] == nir_type_float)
         break;
      ++count;
      condition[i] = nir_build_alu2(&b, predicates[i].op,
                                    predicates[i].reverse ? right : left,
                                    predicates[i].reverse ? left : right);
   }
   for (unsigned i = 0; i < count; ++i) {
      nir_store_ssbo(&b, nir_b2i32(&b, condition[i]), nir_imm_int(&b, 0),
                     nir_imm_int(&b, 4 * i), .write_mask = 1, .align_mul = 4);
      nir_def *selected = nir_bcsel(&b, condition[i],
                                    predicates[i].reverse ? left_word : on_true,
                                    nir_imm_int(&b, 0xbaadf00d));
      nir_store_ssbo(&b, selected, nir_imm_int(&b, 0), nir_imm_int(&b, 4 * (count + i)),
                     .write_mask = 1, .align_mul = 4);
   }

   if (bits < 32) {
      nir_def *extended[] = {nir_i2i32(&b, left), nir_u2u32(&b, left),
                             nir_i2i32(&b, right), nir_u2u32(&b, right)};
      for (unsigned i = 0; i < ARRAY_SIZE(extended); ++i)
         nir_store_ssbo(&b, extended[i], nir_imm_int(&b, 0), nir_imm_int(&b, 4 * (2 * count + i)),
                        .write_mask = 1, .align_mul = 4);
   }

   lco_preprocess_nir(b.shader);
   char error[160] = {0};
   struct lco_program program = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
          LCO_SUCCESS, error);
   struct lco_binary binary;
   expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
   expect(binary.info.uses_ssbo && (!uniform || binary.info.uses_ubo),
          "launch information includes the buffers consumed by the shader");

   /* Neighbours of the literal, opposite signs, signed zeros, infinities and
    * unordered floats. Vary both register operands and poison unused bits. */
   static const uint32_t bytes[] = {0x80, 0x7f, 0x81, 0xff, 0, 1, 0xfe, 0x40, 0x55};
   static const uint32_t halves[] = {0x3c00, 0x3bff, 0x3c01, 0xbc00, 0,
                                     0x8000, 0x7c00, 0xfc00, 0x7e01};
   static const uint32_t words[] = {0x3f800000, 0x3f7fffff, 0x3f800001, 0xbf800000,
                                    0, 0x80000000, 0x7f800000, 0xff800000, 0x7fc00001};
   const uint32_t *inputs = bits == 8 ? bytes : bits == 16 ? halves : words;
   STATIC_ASSERT(ARRAY_SIZE(bytes) == ARRAY_SIZE(words));
   STATIC_ASSERT(ARRAY_SIZE(halves) == ARRAY_SIZE(words));
   for (unsigned x = 0; x < ARRAY_SIZE(words); ++x) {
      for (unsigned y = 0; y < (immediate ? 1 : ARRAY_SIZE(words)); ++y) {
         const uint32_t a = inputs[x], d = inputs[y];
         struct lco_eval state;
         lco_eval_init(&state, 0);
         memset(state.memory, 0xa5, sizeof(state.memory));
         state.memory[LEFT] = (0xdeadbeef & ~BITFIELD_MASK(bits)) | a;
         state.memory[RIGHT] = (d << (32 - bits)) | (0xc0ffee & BITFIELD_MASK(32 - bits));
         state.memory[TRUE_VALUE] = 0xc001cafe;
         uint32_t expected[ARRAY_SIZE(state.memory)];
         memcpy(expected, state.memory, sizeof(expected));
         for (unsigned i = 0; i < count; ++i) {
            nir_const_value lhs = nir_const_value_for_raw_uint(a, bits);
            nir_const_value rhs = nir_const_value_for_raw_uint(immediate ? literal : d, bits);
            nir_const_value *sources[] = {predicates[i].reverse ? &rhs : &lhs,
                                          predicates[i].reverse ? &lhs : &rhs};
            nir_const_value value;
            nir_eval_const_opcode(predicates[i].op, &value, NULL, 1, bits, sources,
                                  b.shader->info.float_controls_execution_mode);
            expected[i] = value.b;
            const uint32_t selected = state.memory[predicates[i].reverse ? LEFT : TRUE_VALUE];
            expected[count + i] = value.b ? selected : 0xbaadf00d;
         }
         if (bits < 32) {
            uint32_t rhs = immediate ? literal : d;
            expected[2 * count] = bits == 8 ? (int8_t)a : (int16_t)a;
            expected[2 * count + 1] = a;
            expected[2 * count + 2] = bits == 8 ? (int8_t)rhs : (int16_t)rhs;
            expected[2 * count + 3] = rhs;
         }
         bool ran = lco_eval_run(&program, &state);
         expect(ran, lco_eval_unsupported_name(&state));
         for (unsigned word = 0; word < ARRAY_SIZE(expected); ++word) {
            if (state.memory[word] == expected[word])
               continue;
            const unsigned i = word % count;
            fprintf(stderr, "%s%s %u-bit %s/%s (%08x, %08x), word %u: got %08x expected %08x\n",
                    word < 2 * count ? nir_op_infos[predicates[i].op].name : "extension/guard",
                    predicates[i].reverse ? " reversed" : "", bits, uniform ? "UBO" : "SSBO",
                    immediate ? "literal" : "register", a, immediate ? literal : d, word,
                    state.memory[word], expected[word]);
            expect(false, "wrong comparison output or side effect");
         }
      }
   }
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_compare_results(void)
{
   for (unsigned uniform = 0; uniform <= 1; ++uniform) {
      for (unsigned immediate = 0; immediate <= 1; ++immediate) {
         check_compare_results(8, uniform, immediate);
         check_compare_results(16, uniform, immediate);
         check_compare_results(32, uniform, immediate);
      }
   }
}

void
test_s5_native_nir_preprocess(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options,
      "LCO S5 native NIR preprocess");
   nir_def *left =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *right =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 1,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0 + 1);

   nir_def *finds = nir_iadd(
      &b, nir_ufind_msb(&b, left),
      nir_iadd(&b, nir_ifind_msb(&b, right), nir_find_lsb(&b, left)));
   nir_def *rotated =
      nir_ixor(&b, nir_urol(&b, left, right), nir_uror(&b, left, right));
   nir_def *multiply_add = nir_imad(&b, left, right, rotated);
   nir_def *integer = nir_iadd(&b, multiply_add, finds);
   nir_def *half = nir_f2f16_rtz(&b, nir_i2f32(&b, integer));
   nir_def *pair = nir_vec2(&b, left, right);
   nir_def *packed_signed = nir_pack_sint_2x16(&b, pair);
   nir_def *packed_unsigned = nir_pack_uint_2x16(&b, pair);
   nir_store_output(
      &b,
      nir_vec4(&b, nir_f2f32(&b, half), nir_i2f32(&b, packed_signed),
               nir_u2f32(&b, packed_unsigned), nir_imm_float(&b, 1.0)),
      nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_POS);

   lco_preprocess_nir(b.shader);

   struct lco_binary binary = {0};
   const enum lco_status status = lco_compile_shader_nir(b.shader, NULL, &binary);
   if (status != LCO_SUCCESS)
      fprintf(stderr, "combined integer and half shader: %s\n", binary.error);
   expect(status == LCO_SUCCESS && binary.code_size > 0,
          "compile find-bit, rotations, multiply-add, half conversion and packs together");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_ssbo_copy_and_partial_store(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "SSBO copies and masked stores");
   nir_def *descriptor = nir_imm_int(&b, 0x40);
   for (unsigned components = 1; components <= 4; ++components) {
      const unsigned offset = (components - 1) * 16;
      nir_def *value = nir_load_ssbo(
         &b, components, 32, descriptor, nir_imm_int(&b, offset),
         .align_mul = 4);
      nir_store_ssbo(&b, value, descriptor, nir_imm_int(&b, 64 + offset),
                     .write_mask = BITFIELD_MASK(components), .align_mul = 4);
   }

   nir_def *four = nir_imm_ivec4(&b, 11, 22, 33, 44);
   nir_store_ssbo(&b, four, descriptor, nir_imm_int(&b, 128),
                  .write_mask = 0x6, .align_mul = 4);
   nir_def *three = nir_vec3(&b, nir_imm_int(&b, 55), nir_imm_int(&b, 66),
                             nir_imm_int(&b, 77));
   nir_store_ssbo(&b, three, descriptor, nir_imm_int(&b, 160),
                  .write_mask = 0x7, .align_mul = 4);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select bounded fragment SSBO loads and stores");
   struct lco_binary binary;
   expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
   expect(binary.info.uses_ssbo && !binary.info.uses_ubo,
          "the launch metadata advertises the SSBO used by the copies");

   struct lco_eval state;
   lco_eval_init(&state, 0);
   state.mask[0] = 1;
   uint32_t expected[ARRAY_SIZE(state.memory)];
   for (unsigned word = 0; word < ARRAY_SIZE(expected); ++word)
      expected[word] = state.memory[word] = 0x12340000u + word;
   for (unsigned width = 1; width <= 4; ++width) {
      const unsigned src = (width - 1) * 4;
      for (unsigned channel = 0; channel < width; ++channel)
         expected[16 + src + channel] = state.memory[src + channel];
   }
   expected[33] = 22;
   expected[34] = 33;
   expected[40] = 55;
   expected[41] = 66;
   expected[42] = 77;
   const bool ran = lco_eval_run(&program, &state);
   expect(ran, lco_eval_unsupported_name(&state));
   for (unsigned word = 0; word < ARRAY_SIZE(expected); ++word) {
      if (state.memory[word] != expected[word])
         fprintf(stderr, "SSBO word %u: got %08x, expected %08x\n",
                 word, state.memory[word], expected[word]);
      expect(state.memory[word] == expected[word], "SSBO store changed the wrong word");
   }
   lco_program_finish(&program);
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}
