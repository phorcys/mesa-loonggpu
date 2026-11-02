/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Integer selection tests. */

#include "lco_builder.h"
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
#include "util/ralloc.h"

#include <stdio.h>
#include <stdlib.h>
#include "lco_test_util.h"
#include "lco_test_shared.h"


/* A constant the VOP inline selectors cannot spell reaches the instruction's
 * literal slot through lco_build_vector_immediate() (vop_imm_binary, one
 * dword), so not every non-zero constant becomes a v_mov_imm_b32.  What the
 * move does do is appear in the raw selection output as a dead definition -
 * the NIR constant is selected on its own - and only dead-code elimination
 * removes it.  This test pins that end state: 100, 0x1234, 333, 0x5500 and
 * 0x7700 are all outside the inline set (0, 1..64, -1..-16), and after
 * lco_dce_liveness_program() there is one instruction per operation and no
 * constant move at all.  The assertion runs after the pass rather than on the
 * raw selection because that is where the dead move is gone. */
void
test_integer_immediate_source(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "integer immediate source");
   nir_def *value =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                     .io_semantics.location = VARYING_SLOT_VAR0);
   value = nir_iadd(&b, value, nir_imm_int(&b, 100));
   value = nir_iand(&b, value, nir_imm_int(&b, 0x1234));
   value = nir_isub(&b, value, nir_imm_int(&b, 333));
   value = nir_ior(&b, value, nir_imm_int(&b, 0x5500));
   value = nir_ixor(&b, value, nir_imm_int(&b, 0x7700));
   nir_store_output(&b, nir_vec4(&b, value, value, value, value),
                   nir_imm_int(&b, 0), .write_mask = 0xf,
                   .src_type = nir_type_uint32,
                   .io_semantics.location = FRAG_RESULT_DATA0);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          error);
   /* The constant move is dead by construction, so the assertion runs after
    * the pass that removes it. */
   lco_dce_liveness_program(&program);
   dump_program("integer-immediate", &program);
   const unsigned immediate_forms =
      count_program_opcode(&program, LCO_OPCODE_V_ADD_IMM_U32) +
      count_program_opcode(&program, LCO_OPCODE_V_SUB_IMM_U32) +
      count_program_opcode(&program, LCO_OPCODE_V_AND_IMM_B32) +
      count_program_opcode(&program, LCO_OPCODE_V_OR_IMM_B32) +
      count_program_opcode(&program, LCO_OPCODE_V_XOR_IMM_B32);
   expect(immediate_forms >= 4,
          "constants outside the inline set ride the instruction's literal");
   expect(count_program_opcode(&program, LCO_OPCODE_V_MOV_IMM_B32) == 0,
          "no constant is materialized into a temporary any more");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_integer_texel_fetch_targets(void)
{
   static const struct {
      enum glsl_sampler_dim dim;
      bool is_array;
      unsigned coords;
      const char *name;
   } forms[] = {
      {GLSL_SAMPLER_DIM_1D, false, 1, "integer 1D texel fetch"},
      {GLSL_SAMPLER_DIM_2D, false, 2, "integer 2D texel fetch"},
      {GLSL_SAMPLER_DIM_3D, false, 3, "integer 3D texel fetch"},
      {GLSL_SAMPLER_DIM_1D, true, 2, "integer 1D-array texel fetch"},
      {GLSL_SAMPLER_DIM_2D, true, 3, "integer 2D-array texel fetch"},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(forms); ++i) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &lco_nir_options, "integer texel fetch target");
      nir_def *coord = forms[i].coords == 1
         ? nir_imm_int(&b, 2)
         : forms[i].coords == 2
              ? nir_imm_ivec2(&b, 2, 3)
              : nir_imm_ivec3(&b, 2, 3, 1);
      nir_def *value = nir_txf(
         &b, coord, .dim = forms[i].dim, .is_array = forms[i].is_array,
         .lod = nir_imm_int(&b, 0), .texture_handle = nir_imm_int(&b, 0x400),
         .dest_type = nir_type_uint32);
      nir_store_output(&b, value, nir_imm_int(&b, 0), .write_mask = 0xf,
                       .src_type = nir_type_uint32,
                       .io_semantics.location = FRAG_RESULT_DATA0);
      struct lco_program program = {0};
      char error[160] = {0};
      expect(lco_select_program(b.shader, NULL, &program, error,
                                sizeof(error)) == LCO_SUCCESS,
             forms[i].name);
      expect(count_program_opcode(&program, LCO_OPCODE_LOAD_V_TEX_MIP) == 1,
             "integer texel fetch uses the reviewed image-only load");
      lco_program_finish(&program);
      ralloc_free(b.shader);
   }

   nir_builder buffer = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "integer buffer texel fetch");
   nir_tex_instr *fetch = nir_tex_instr_create(buffer.shader, 3);
   fetch->op = nir_texop_txf;
   fetch->sampler_dim = GLSL_SAMPLER_DIM_BUF;
   fetch->coord_components = 1;
   fetch->dest_type = nir_type_uint32;
   fetch->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                        nir_imm_int(&buffer, 3));
   fetch->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod,
                                        nir_imm_int(&buffer, 0));
   fetch->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_handle,
                                        nir_imm_int(&buffer, 0x400));
   nir_def_init(&fetch->instr, &fetch->def, 4, 32);
   nir_builder_instr_insert(&buffer, &fetch->instr);
   nir_store_output(&buffer, &fetch->def, nir_imm_int(&buffer, 0),
                    .write_mask = 0xf, .src_type = nir_type_uint32,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(buffer.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          error[0] ? error : "select integer buffer texel fetch");
   expect(count_program_opcode(
             &program, LCO_OPCODE_LOAD_V_BUFF_FMTDESC_C4) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_LOAD_V_TEX_MIP) == 0,
          "buffer texel fetch uses the reviewed typed buffer carrier");
   const struct lco_instr *descriptor_load =
      first_program_opcode(&program, LCO_OPCODE_LOAD_S_FLAT_W4);
   expect(descriptor_load &&
             descriptor_load->srcs[0].kind == LCO_INDEX_FIXED &&
             descriptor_load->srcs[0].reg_class == LCO_REG_SGPR &&
             descriptor_load->srcs[0].value == LCO_ABI_FS_RESOURCE_ROOT_LO,
          "buffer texel fetch loads its descriptor from the FS resource root");
   lco_program_finish(&program);
   ralloc_free(buffer.shader);

   nir_builder robust_buffer = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "robust integer buffer texel fetch");
   nir_tex_instr *robust_fetch = nir_tex_instr_create(robust_buffer.shader, 3);
   robust_fetch->op = nir_texop_txf;
   robust_fetch->sampler_dim = GLSL_SAMPLER_DIM_BUF;
   robust_fetch->coord_components = 1;
   robust_fetch->dest_type = nir_type_uint32;
   robust_fetch->src[0] = nir_tex_src_for_ssa(
      nir_tex_src_coord, nir_imm_int(&robust_buffer, 0x40));
   robust_fetch->src[1] = nir_tex_src_for_ssa(
      nir_tex_src_lod, nir_imm_int(&robust_buffer, 0));
   robust_fetch->src[2] = nir_tex_src_for_ssa(
      nir_tex_src_texture_handle, nir_imm_int(&robust_buffer, 0x400));
   nir_def_init(&robust_fetch->instr, &robust_fetch->def, 4, 32);
   nir_builder_instr_insert(&robust_buffer, &robust_fetch->instr);
   nir_store_output(&robust_buffer, &robust_fetch->def,
                    nir_imm_int(&robust_buffer, 0), .write_mask = 0xf,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   const struct lco_compile_options robust_texel_options = {
      .target.robust_ssbo_access = true,
   };
   struct lco_program robust_program = {0};
   memset(error, 0, sizeof(error));
   expect(lco_select_program(robust_buffer.shader, &robust_texel_options,
                             &robust_program, error, sizeof(error)) ==
             LCO_SUCCESS,
          error[0] ? error : "select robust integer buffer texel fetch");
   expect(count_program_opcode(&robust_program,
                               LCO_OPCODE_LOAD_V_BUFF_FMTDESC_C4) == 1 &&
             count_program_opcode(&robust_program, LCO_OPCODE_V_CMP_LG_I32) >=
                2,
          "robust buffer texel fetch rebuilds its predicate after the formatted load");
   struct lco_binary robust_binary;
   expect(lco_compile_shader_nir(robust_buffer.shader, &robust_texel_options,
                                 &robust_binary) == LCO_SUCCESS,
          "compile robust buffer texel fetch through register allocation");
   lco_binary_finish(&robust_binary);
   lco_program_finish(&robust_program);
   ralloc_free(robust_buffer.shader);

   nir_builder dynamic_buffer = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "dynamic integer buffer texel fetch");
   nir_def *dynamic_handle = nir_load_ubo(
      &dynamic_buffer, 1, 32, nir_imm_int(&dynamic_buffer, 0x40),
      nir_imm_int(&dynamic_buffer, 0), .align_mul = 4, .range = 4);
   nir_def *dynamic_value = nir_txf(
      &dynamic_buffer, nir_imm_int(&dynamic_buffer, 3),
      .dim = GLSL_SAMPLER_DIM_BUF, .texture_handle = dynamic_handle,
      .dest_type = nir_type_uint32);
   nir_store_output(&dynamic_buffer, dynamic_value,
                    nir_imm_int(&dynamic_buffer, 0), .write_mask = 0xf,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(dynamic_buffer.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          error[0] ? error : "select a dynamic buffer texel descriptor");
   expect(count_program_opcode(&program, LCO_OPCODE_S_ADD_I32) >= 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_ADDC_U32) >= 1 &&
             count_program_opcode(&program, LCO_OPCODE_P_PARALLELCOPY_S2) >= 1 &&
             count_program_opcode(&program, LCO_OPCODE_LOAD_S_FLAT_W4) >= 2 &&
             count_program_opcode(
                &program, LCO_OPCODE_LOAD_V_BUFF_FMTDESC_C4) == 1,
          "dynamic buffer texel fetch computes, aligns, and loads its typed descriptor");
   lco_program_finish(&program);
   struct lco_binary dynamic_binary;
   expect(lco_compile_shader_nir(dynamic_buffer.shader, NULL,
                                 &dynamic_binary) == LCO_SUCCESS,
          "compile dynamic buffer texel descriptor through tuple-aware RA");
   lco_binary_finish(&dynamic_binary);
   ralloc_free(dynamic_buffer.shader);

   nir_builder invalid_buffer = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "invalid integer buffer texel fetch");
   nir_tex_instr *invalid_fetch =
      nir_tex_instr_create(invalid_buffer.shader, 3);
   invalid_fetch->op = nir_texop_txf;
   invalid_fetch->sampler_dim = GLSL_SAMPLER_DIM_BUF;
   invalid_fetch->coord_components = 1;
   invalid_fetch->dest_type = nir_type_uint32;
   invalid_fetch->src[0] = nir_tex_src_for_ssa(
      nir_tex_src_coord, nir_imm_int(&invalid_buffer, 3));
   invalid_fetch->src[1] = nir_tex_src_for_ssa(
      nir_tex_src_lod, nir_imm_int(&invalid_buffer, 1));
   invalid_fetch->src[2] = nir_tex_src_for_ssa(
      nir_tex_src_texture_handle, nir_imm_int(&invalid_buffer, 0x400));
   nir_def_init(&invalid_fetch->instr, &invalid_fetch->def, 4, 32);
   nir_builder_instr_insert(&invalid_buffer, &invalid_fetch->instr);
   nir_store_output(&invalid_buffer, &invalid_fetch->def,
                    nir_imm_int(&invalid_buffer, 0), .write_mask = 0xf,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(invalid_buffer.shader, NULL, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED &&
             strstr(error, "zero LOD") != NULL,
          "reject a nonzero buffer texel-fetch LOD");
   lco_program_finish(&program);
   ralloc_free(invalid_buffer.shader);
}

void
test_integer_fragment_exports(void)
{
   static const struct {
      enum lco_fragment_export_format format;
      nir_alu_type src_type;
      enum lco_opcode pack_opcode;
      unsigned pack_count;
      unsigned channels;
      const char *name;
   } cases[] = {
      {LCO_FRAGMENT_EXPORT_UINT8, nir_type_uint32,
       LCO_OPCODE_V_PACK_U8_U32, 4, 1, "unsigned 8-bit fragment export"},
      {LCO_FRAGMENT_EXPORT_SINT8, nir_type_int32,
       LCO_OPCODE_V_PACK_I8_I32, 4, 1, "signed 8-bit fragment export"},
      {LCO_FRAGMENT_EXPORT_UINT16, nir_type_uint32,
       LCO_OPCODE_V_PACK_U16_U32, 2, 2, "unsigned 16-bit fragment export"},
      {LCO_FRAGMENT_EXPORT_SINT16, nir_type_int32,
       LCO_OPCODE_V_PACK_I16_I32, 2, 2, "signed 16-bit fragment export"},
      {LCO_FRAGMENT_EXPORT_RGB10A2, nir_type_float32,
       LCO_OPCODE_V_PACK_UNORM16_F32, 2, 2,
       "native RGB10A2 fragment export"},
      {LCO_FRAGMENT_EXPORT_UINT32, nir_type_uint32, LCO_OPCODE_COUNT, 0, 4,
       "unsigned 32-bit fragment export"},
      {LCO_FRAGMENT_EXPORT_SINT32, nir_type_int32, LCO_OPCODE_COUNT, 0, 4,
       "signed 32-bit fragment export"},
      {LCO_FRAGMENT_EXPORT_RGB10A2_UINT, nir_type_uint32,
       LCO_OPCODE_COUNT, 0, 1, "unsigned RGB10A2 fragment export"},
   };

   for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &lco_nir_options, "%s", cases[c].name);
      nir_store_output(&b, nir_imm_ivec4(&b, 1, 2, 3, 4),
                       nir_imm_int(&b, 0), .write_mask = 0xf,
                       .src_type = cases[c].src_type,
                       .io_semantics.location = FRAG_RESULT_DATA0);
      const struct lco_compile_options options = {
         .target.fragment_output_count = 1,
         .target.fragment_export_formats = {cases[c].format},
         .target.fragment_export_channels = {cases[c].channels},
      };
      struct lco_program program = {0};
      char error[160] = {0};
      expect(lco_select_program(b.shader, &options, &program, error,
                                sizeof(error)) == LCO_SUCCESS,
             cases[c].name);
      if (cases[c].pack_opcode != LCO_OPCODE_COUNT)
         expect(count_program_opcode(&program, cases[c].pack_opcode) ==
                   cases[c].pack_count,
                "integer fragment export uses the captured pack sequence");
      if (cases[c].format == LCO_FRAGMENT_EXPORT_UINT8 ||
          cases[c].format == LCO_FRAGMENT_EXPORT_SINT8) {
         unsigned byte_index = 0;
         bool exact_indices = true;
         for (size_t block = 0; block < program.block_count; ++block) {
            for (size_t i = 0;
                 i < program.blocks[block]->instruction_count; ++i) {
               const struct lco_instr *instr =
                  program.blocks[block]->instructions[i];
               if (instr->opcode != cases[c].pack_opcode)
                  continue;
               exact_indices &= byte_index < 4 &&
                                instr->srcs[1].kind == LCO_INDEX_CONSTANT &&
                                instr->srcs[1].value == byte_index;
               byte_index++;
            }
         }
         expect(exact_indices && byte_index == 4,
                "8-bit export uses LG200 byte indices 0, 1, 2, and 3");
      }
      if (cases[c].format == LCO_FRAGMENT_EXPORT_RGB10A2_UINT)
         /* Each field SATURATES to its width (V_MIN_IMM_U32) instead of being
          * masked, so an out-of-range integer color attachment clamps exactly
          * like util_format_a2b10g10r10_uint_pack_unsigned (MIN2(src, 1023))
          * and the GL conversion rules require (deqp
          * KHR-GL3[23].packed_pixels.*rgb10_a2ui*).  V_SLL_B32 (not the
          * reversed V_SLLREV_IMM_B32) is the form that computes
          * "field << constant"; the reversed immediate form computes
          * "constant << field" and permuted every exported word. */
         expect(count_program_opcode(&program, LCO_OPCODE_V_MIN_IMM_U32) == 4 &&
                   count_program_opcode(&program, LCO_OPCODE_V_AND_IMM_B32) == 0 &&
                   count_program_opcode(&program, LCO_OPCODE_V_SLL_B32) == 4 &&
                   count_program_opcode(&program, LCO_OPCODE_V_SLLREV_IMM_B32) == 0,
                "RGB10A2UI export saturates and shifts each packed field");
      expect(count_program_opcode(&program, LCO_OPCODE_SIOWRROT_IMM) ==
                cases[c].channels &&
                program.export_channels == cases[c].channels,
             "integer fragment export uses its captured SIO channel count");

      struct lco_binary binary = {0};
      const enum lco_status compile_status =
         lco_compile_program(&program, &options, &binary);
      expect(compile_status == LCO_SUCCESS,
             "compile integer fragment export to LG200 machine code");
      unsigned machine_packs = 0;
      const uint32_t expected_pack_hi =
         cases[c].format == LCO_FRAGMENT_EXPORT_UINT8
            ? UINT32_C(0x101bc000)
            : cases[c].format == LCO_FRAGMENT_EXPORT_SINT8
                 ? UINT32_C(0x101b8000)
                 : 0;
      for (size_t i = 0; expected_pack_hi && i < binary.instruction_count;
           ++i) {
         const uint32_t hi = binary.code[i * LCO_INSTRUCTION_DWORDS + 1];
         machine_packs += (hi & UINT32_C(0xffffc000)) == expected_pack_hi;
      }
      if (expected_pack_hi)
         expect(machine_packs == 4,
                "8-bit export retains four exact LG200 pack opcodes after RA");
      lco_binary_finish(&binary);
      lco_program_finish(&program);
      ralloc_free(b.shader);
   }

   nir_builder invalid = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "invalid integer attachment output type");
   nir_store_output(&invalid, nir_imm_vec4(&invalid, 1.0, 2.0, 3.0, 4.0),
                    nir_imm_int(&invalid, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   const struct lco_compile_options invalid_options = {
      .target.fragment_output_count = 1,
      .target.fragment_export_formats = {LCO_FRAGMENT_EXPORT_UINT8},
      .target.fragment_export_channels = {1},
   };
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(invalid.shader, &invalid_options, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED &&
             strstr(error, "does not match") != NULL,
          "reject float output for an unsigned integer attachment");
   lco_program_finish(&program);
   ralloc_free(invalid.shader);
}

void
test_integer_division_lowering(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO integer division VS");
   nir_def *left =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_int32,
                     .io_semantics.location = VERT_ATTRIB_POS);
   nir_def *right =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 1,
                     .component = 0, .dest_type = nir_type_int32,
                     .io_semantics.location = VERT_ATTRIB_TEX0);
   (void)nir_idiv(&b, left, right);
   (void)nir_irem(&b, left, right);
   (void)nir_imod(&b, left, right);
   (void)nir_udiv(&b, left, right);
   (void)nir_umod(&b, left, right);

   struct lco_binary binary;
   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   lco_preprocess_nir(b.shader);
   expect(lco_compile_shader_nir(b.shader, &options, &binary) == LCO_SUCCESS,
          "signed and unsigned 32-bit division and remainder lower through the f32 reciprocal sequence");
   expect(binary.instruction_count > 0, "division lowering emits shader code");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}
