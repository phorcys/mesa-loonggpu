/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loonggpu/vulkan/loongvk_private.h"

#include "loonggpu/vulkan/loongvk_cs_kernarg.h"
#include "loonggpu/vulkan/loongvk_cs_limits.h"
#include "loonggpu/compiler/lco_isel.h"

#include "compiler/nir/nir_builder.h"
#include "util/format/u_format.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned failures;

unsigned loongvk_shader_tests(void);

#define CHECK(condition, message)                                           \
   do {                                                                      \
      if (!(condition)) {                                                    \
         fprintf(stderr, "FAIL: %s\n", message);                           \
         failures++;                                                         \
      }                                                                      \
   } while (0)

static nir_intrinsic_instr *
find_intrinsic(nir_shader *shader, nir_intrinsic_op op)
{
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op)
               return nir_instr_as_intrinsic(instr);
         }
      }
   }
   return NULL;
}

static unsigned
count_intrinsic(nir_shader *shader, nir_intrinsic_op op)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op)
               count++;
         }
      }
   }
   return count;
}

static nir_alu_instr *
find_alu(nir_shader *shader, nir_op op)
{
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               return nir_instr_as_alu(instr);
         }
      }
   }
   return NULL;
}

static unsigned
count_texop(nir_shader *shader, nir_texop op)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex &&
                nir_instr_as_tex(instr)->op == op)
               count++;
         }
      }
   }
   return count;
}

static nir_shader *
build_image_atomic_impl(mesa_shader_stage stage, enum glsl_sampler_dim dim,
                        enum pipe_format format, unsigned bit_size,
                        nir_atomic_op op, bool compare_swap,
                        bool dynamic_coord)
{
   nir_builder b = nir_builder_init_simple_shader(
      stage, &lco_nir_options, "LoongVK storage image atomic lowering");
   enum glsl_base_type base_type =
      format == PIPE_FORMAT_R32_SINT
         ? GLSL_TYPE_INT
         : format == PIPE_FORMAT_R32_FLOAT ? GLSL_TYPE_FLOAT : GLSL_TYPE_UINT;
   nir_variable *image = nir_variable_create(
      b.shader, nir_var_uniform, glsl_image_type(dim, false, base_type),
      "storage_image");
   image->data.descriptor_set = 0;
   image->data.binding = 0;
   image->data.image.format = format;
   image->data.access = ACCESS_COHERENT;

   nir_def *deref = &nir_build_deref_var(&b, image)->def;
   nir_def *x =
      dynamic_coord
         ? nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                          .component = 0, .dest_type = nir_type_int32,
                          .io_semantics.location = VARYING_SLOT_COL0)
         : nir_imm_int(&b, 3);
   nir_def *coord = nir_vec4(&b, x, nir_imm_int(&b, 2),
                             nir_imm_int(&b, 0), nir_imm_int(&b, 0));
   nir_def *sample = nir_imm_int(&b, 0);
   nir_def *data = bit_size == 64
                      ? nir_imm_int64(&b, 5)
                      : format == PIPE_FORMAT_R32_FLOAT
                           ? nir_imm_float(&b, 5.0f)
                           : nir_imm_int(&b, 5);
   if (compare_swap) {
      nir_def *replacement = bit_size == 64 ? nir_imm_int64(&b, 9)
                                             : nir_imm_int(&b, 9);
      (void)nir_image_deref_atomic_swap(
         &b, bit_size, deref, coord, sample, data, replacement,
         .image_dim = dim, .format = format, .access = ACCESS_VOLATILE,
         .atomic_op = op);
   } else {
      (void)nir_image_deref_atomic(
         &b, bit_size, deref, coord, sample, data, .image_dim = dim,
         .format = format, .access = ACCESS_VOLATILE, .atomic_op = op);
   }
   return b.shader;
}

static nir_shader *
build_image_atomic(mesa_shader_stage stage, enum glsl_sampler_dim dim,
                   enum pipe_format format, unsigned bit_size,
                   nir_atomic_op op, bool compare_swap)
{
   return build_image_atomic_impl(stage, dim, format, bit_size, op,
                                  compare_swap, false);
}

static enum glsl_base_type
storage_format_base_type(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_R8G8B8A8_SINT:
   case PIPE_FORMAT_R16G16B16A16_SINT:
   case PIPE_FORMAT_R32_SINT:
   case PIPE_FORMAT_R32G32_SINT:
   case PIPE_FORMAT_R32G32B32A32_SINT:
      return GLSL_TYPE_INT;
   case PIPE_FORMAT_R8G8B8A8_UINT:
   case PIPE_FORMAT_R16G16B16A16_UINT:
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32G32_UINT:
   case PIPE_FORMAT_R32G32B32A32_UINT:
      return GLSL_TYPE_UINT;
   default:
      return GLSL_TYPE_FLOAT;
   }
}

static nir_shader *
build_image_load_store_impl(enum glsl_sampler_dim dim,
                            enum pipe_format format, bool dynamic_coord)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LoongVK formatted storage image lowering");
   const enum glsl_base_type base_type = storage_format_base_type(format);
   nir_variable *image = nir_variable_create(
      b.shader, nir_var_uniform, glsl_image_type(dim, false, base_type),
      "storage_image");
   image->data.descriptor_set = 0;
   image->data.binding = 0;
   image->data.image.format = format;
   image->data.access = ACCESS_COHERENT;

   nir_def *deref = &nir_build_deref_var(&b, image)->def;
   nir_def *x =
      dynamic_coord
         ? nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                          .component = 0, .dest_type = nir_type_int32,
                          .io_semantics.location = VARYING_SLOT_COL0)
         : nir_imm_int(&b, 3);
   nir_def *coord = nir_vec4(&b, x, nir_imm_int(&b, 2),
                             nir_imm_int(&b, 0), nir_imm_int(&b, 0));
   nir_def *sample = nir_imm_int(&b, 0);
   nir_def *lod = nir_imm_int(&b, 0);
   const nir_alu_type type = nir_get_nir_type_for_glsl_base_type(base_type);
   nir_def *value = nir_image_deref_load(
      &b, 4, 32, deref, coord, sample, lod, .image_dim = dim,
      .format = format, .access = ACCESS_VOLATILE, .dest_type = type);
   nir_image_deref_store(&b, deref, coord, sample, value, lod,
                         .image_dim = dim, .format = format,
                         .access = ACCESS_VOLATILE, .src_type = type);
   return b.shader;
}

static nir_shader *
build_image_load_store(enum glsl_sampler_dim dim, enum pipe_format format)
{
   return build_image_load_store_impl(dim, format, false);
}

static nir_shader *
build_image_size(enum pipe_format format)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LoongVK storage texel size lowering");
   const enum glsl_base_type base_type = storage_format_base_type(format);
   nir_variable *image = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_image_type(GLSL_SAMPLER_DIM_BUF, false, base_type),
      "storage_image");
   image->data.image.format = format;
   image->data.descriptor_set = 0;
   image->data.binding = 0;
   nir_def *deref = &nir_build_deref_var(&b, image)->def;
   nir_def *size = nir_image_deref_size(
      &b, 1, 32, deref, nir_imm_int(&b, 0),
      .image_dim = GLSL_SAMPLER_DIM_BUF);
   nir_store_output(&b, nir_vec4(&b, size, size, size, size),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   return b.shader;
}

static bool
lower_image_shader_with_robustness(
   nir_shader *shader, VkDescriptorType type,
   VkPipelineRobustnessImageBehaviorEXT image_behavior, char *error,
   size_t error_size)
{
   struct loongvk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + sizeof(layout->binding[0]));
   if (!layout)
      return false;
   layout->binding_count = 1;
   layout->descriptor_count = 4;
   layout->binding[0] = (struct loongvk_descriptor_set_binding_layout) {
      .type = type,
      .stages = VK_SHADER_STAGE_FRAGMENT_BIT,
      .array_size = 1,
      .descriptor_index = 3,
      .descriptor_stride = 1,
   };
   struct vk_descriptor_set_layout *set_layouts[] = {&layout->vk};
   struct vk_pipeline_robustness_state robustness = {
      .images = image_behavior,
   };
   const struct vk_shader_compile_info info = {
      .stage = shader->info.stage,
      .nir = shader,
      .set_layout_count = 1,
      .set_layouts = set_layouts,
      .robustness = image_behavior !=
                       VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT
                       ? &robustness : NULL,
   };
   bool result = loongvk_lower_shader_descriptors(shader, &info, error,
                                                   error_size);
   if (result) {
      while (nir_opt_constant_folding(shader))
         ;
   }
   free(layout);
   return result;
}

static bool
lower_image_shader(nir_shader *shader, VkDescriptorType type, char *error,
                   size_t error_size)
{
   return lower_image_shader_with_robustness(
      shader, type, VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT,
      error, error_size);
}

static void
test_integer_atomic_matrix(void)
{
   static const nir_atomic_op operations[] = {
      nir_atomic_op_iadd,     nir_atomic_op_isub,
      nir_atomic_op_iand,     nir_atomic_op_ior,
      nir_atomic_op_ixor,     nir_atomic_op_xchg,
      nir_atomic_op_imin,     nir_atomic_op_umin,
      nir_atomic_op_imax,     nir_atomic_op_umax,
      nir_atomic_op_inc_wrap, nir_atomic_op_dec_wrap,
      nir_atomic_op_cmpxchg,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(operations); ++i) {
      const nir_atomic_op op = operations[i];
      const bool compare_swap = op == nir_atomic_op_cmpxchg;
      const enum pipe_format format =
         op == nir_atomic_op_imin || op == nir_atomic_op_imax
            ? PIPE_FORMAT_R32_SINT
            : PIPE_FORMAT_R32_UINT;
      nir_shader *shader = build_image_atomic(
         MESA_SHADER_FRAGMENT, GLSL_SAMPLER_DIM_BUF, format, 32, op,
         compare_swap);
      char error[160] = {0};
      CHECK(lower_image_shader(shader,
                               VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, error,
                               sizeof(error)),
            "lower a core 32-bit integer storage texel atomic");
      const nir_intrinsic_op expected =
         compare_swap ? nir_intrinsic_ssbo_atomic_swap
                      : nir_intrinsic_ssbo_atomic;
      nir_intrinsic_instr *atomic = find_intrinsic(shader, expected);
      CHECK(atomic && nir_intrinsic_atomic_op(atomic) == op &&
               atomic->def.bit_size == 32 && atomic->def.num_components == 1,
            "storage texel atomic preserves operation and result type");
      CHECK(atomic && nir_src_is_const(atomic->src[0]) &&
               nir_src_as_uint(atomic->src[0]) ==
                  loongvk_descriptor_offset(0, 3) &&
               nir_src_is_const(atomic->src[1]) &&
               nir_src_as_uint(atomic->src[1]) == 12,
            "storage texel atomic lowers to the exact descriptor and byte offset");
      CHECK(atomic &&
               (nir_intrinsic_access(atomic) &
                (ACCESS_COHERENT | ACCESS_VOLATILE)) ==
                  (ACCESS_COHERENT | ACCESS_VOLATILE),
            "storage texel atomic preserves variable and intrinsic access flags");
      CHECK(count_intrinsic(shader, nir_intrinsic_image_deref_atomic) == 0 &&
               count_intrinsic(shader,
                               nir_intrinsic_image_deref_atomic_swap) == 0,
            "storage texel atomic removes the deref image operation");

      lco_preprocess_nir(shader);
      struct lco_binary binary;
      CHECK(lco_compile_shader_nir(shader, NULL, &binary) == LCO_SUCCESS,
            "compile a lowered storage texel atomic through LCO");
      lco_binary_finish(&binary);
      ralloc_free(shader);
   }
}

static void
test_2d_atomic_address(void)
{
   nir_shader *shader = build_image_atomic(
      MESA_SHADER_FRAGMENT, GLSL_SAMPLER_DIM_2D, PIPE_FORMAT_R32_SINT, 32,
      nir_atomic_op_iadd, false);
   char error[160] = {0};
   CHECK(lower_image_shader(shader, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, error,
                            sizeof(error)),
         "lower a non-array 2D integer storage image atomic");
   nir_intrinsic_instr *atomic =
      find_intrinsic(shader, nir_intrinsic_ssbo_atomic);
   nir_intrinsic_instr *row_pitch =
      find_intrinsic(shader, nir_intrinsic_get_ssbo_size);
   CHECK(atomic && !nir_src_is_const(atomic->src[1]) && row_pitch &&
            nir_src_is_const(row_pitch->src[0]) &&
            nir_src_as_uint(row_pitch->src[0]) ==
               loongvk_descriptor_offset(0, 3) +
                  LOONGVK_STORAGE_IMAGE_ROW_PITCH_OFFSET,
         "2D image atomic forms y * row_pitch + x * 4 from the descriptor tuple");

   lco_preprocess_nir(shader);
   struct lco_binary binary;
   CHECK(lco_compile_shader_nir(shader, NULL, &binary) == LCO_SUCCESS,
         "compile a 2D storage image atomic through dynamic flat addressing");
   lco_binary_finish(&binary);
   ralloc_free(shader);
}

static void
test_atomic_gates(void)
{
   char error[160] = {0};
   nir_shader *floating = build_image_atomic(
      MESA_SHADER_FRAGMENT, GLSL_SAMPLER_DIM_2D, PIPE_FORMAT_R32_FLOAT, 32,
      nir_atomic_op_fadd, false);
   CHECK(!lower_image_shader(floating, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, error,
                             sizeof(error)) &&
            strstr(error, "integer R32") != NULL,
         "float storage image atomics remain fail-closed");
   ralloc_free(floating);

   memset(error, 0, sizeof(error));
   nir_shader *wide = build_image_atomic(
      MESA_SHADER_FRAGMENT, GLSL_SAMPLER_DIM_BUF, PIPE_FORMAT_R32_UINT, 64,
      nir_atomic_op_iadd, false);
   CHECK(!lower_image_shader(wide, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
                             error, sizeof(error)) &&
            strstr(error, "32-bit integer") != NULL,
         "64-bit operations on an R32 storage texel remain fail-closed");
   ralloc_free(wide);

   memset(error, 0, sizeof(error));
   nir_shader *vertex = build_image_atomic(
      MESA_SHADER_VERTEX, GLSL_SAMPLER_DIM_BUF, PIPE_FORMAT_R32_UINT, 32,
      nir_atomic_op_iadd, false);
   CHECK(!lower_image_shader(vertex, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
                             error, sizeof(error)) &&
            strstr(error, "fragment") != NULL,
         "storage image atomics remain fail-closed outside fragment shaders");
   ralloc_free(vertex);

   memset(error, 0, sizeof(error));
   nir_shader *rgba_atomic = build_image_atomic(
      MESA_SHADER_FRAGMENT, GLSL_SAMPLER_DIM_2D,
      PIPE_FORMAT_R8G8B8A8_UINT, 32, nir_atomic_op_iadd, false);
   CHECK(!lower_image_shader(rgba_atomic, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                             error, sizeof(error)) &&
            strstr(error, "integer R32") != NULL,
         "extended integer formats do not bypass the R32 atomic gate");
   ralloc_free(rgba_atomic);
}

static void
test_formatted_load_store_matrix(void)
{
   static const enum pipe_format formats[] = {
      PIPE_FORMAT_R8G8B8A8_UNORM,
      PIPE_FORMAT_R8G8B8A8_SNORM,
      PIPE_FORMAT_R8G8B8A8_UINT,
      PIPE_FORMAT_R8G8B8A8_SINT,
      PIPE_FORMAT_R16G16B16A16_UINT,
      PIPE_FORMAT_R16G16B16A16_SINT,
      PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R32_UINT,
      PIPE_FORMAT_R32_SINT,
      PIPE_FORMAT_R32_FLOAT,
      PIPE_FORMAT_R32G32_UINT,
      PIPE_FORMAT_R32G32_SINT,
      PIPE_FORMAT_R32G32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_UINT,
      PIPE_FORMAT_R32G32B32A32_SINT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
   };
   static const enum glsl_sampler_dim dims[] = {
      GLSL_SAMPLER_DIM_BUF,
      GLSL_SAMPLER_DIM_2D,
   };

   for (unsigned d = 0; d < ARRAY_SIZE(dims); d++) {
      for (unsigned f = 0; f < ARRAY_SIZE(formats); f++) {
         const unsigned block_size = util_format_get_blocksize(formats[f]);
         const unsigned raw_components = block_size / 4;
         nir_shader *shader = build_image_load_store(dims[d], formats[f]);
         char error[160] = {0};
         CHECK(lower_image_shader(
                  shader,
                  dims[d] == GLSL_SAMPLER_DIM_BUF
                     ? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER
                     : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                  error, sizeof(error)),
               "lower a mandatory formatted storage load/store pair");
         nir_intrinsic_instr *load =
            find_intrinsic(shader, nir_intrinsic_load_ssbo);
         nir_intrinsic_instr *store =
            find_intrinsic(shader, nir_intrinsic_store_ssbo);
         CHECK(load && store && load->def.num_components == raw_components &&
                  load->def.bit_size == 32 &&
                  store->src[0].ssa->num_components == raw_components &&
                  nir_intrinsic_write_mask(store) ==
                     BITFIELD_MASK(raw_components),
               "formatted storage access selects the exact raw dword width");
         CHECK(count_intrinsic(shader, nir_intrinsic_image_deref_load) == 0 &&
                  count_intrinsic(shader, nir_intrinsic_image_deref_store) == 0,
               "formatted storage lowering removes deref image operations");
         if (dims[d] == GLSL_SAMPLER_DIM_BUF) {
            /* The OOB steering wraps the folded byte offset in
             * bcsel(bounds_ok, coord * block_size, 0); unwrap it. */
            CHECK(store && nir_src_is_const(store->src[2]) &&
                     nir_src_as_uint(store->src[2]) == 3 * block_size,
                  "storage texel coordinates scale by the format block size");
         }

         lco_preprocess_nir(shader);

         struct lco_binary binary;
         const enum lco_status status =
            lco_compile_shader_nir(shader, NULL, &binary);
         if (status != LCO_SUCCESS) {
            fprintf(stderr, "formatted storage compile: format=%s dim=%u: %s\n",
                    util_format_short_name(formats[f]), dims[d], binary.error);
         }
         CHECK(status == LCO_SUCCESS,
               "compile mandatory formatted storage load/store through LCO");
         lco_binary_finish(&binary);
         ralloc_free(shader);
      }
   }
}

static void
test_robust_storage_images(void)
{
   char error[160] = {0};
   nir_shader *shader = build_image_load_store_impl(
      GLSL_SAMPLER_DIM_2D, PIPE_FORMAT_R32_UINT, true);
   const bool lowered = lower_image_shader_with_robustness(
      shader, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_EXT,
      error, sizeof(error));
   if (!lowered)
      fprintf(stderr, "robust image lowering: %s\n", error);
   CHECK(lowered,
         "lower robust 2D storage image accesses through image bounds");
   CHECK(count_intrinsic(shader, nir_intrinsic_image_deref_load) == 0 &&
            count_intrinsic(shader, nir_intrinsic_image_deref_store) == 0 &&
            count_intrinsic(shader, nir_intrinsic_get_ssbo_size) >= 2,
         "robust image lowering removes derefs and materializes dimensions");
   lco_preprocess_nir(shader);
   struct lco_binary binary;
   enum lco_status robust_status = lco_compile_shader_nir(shader, NULL, &binary);
   if (robust_status != LCO_SUCCESS)
      fprintf(stderr, "robust image compile: %s\n", binary.error);
   CHECK(robust_status == LCO_SUCCESS,
         "compile robust 2D storage image bounds through LCO");
   lco_binary_finish(&binary);
   ralloc_free(shader);

   memset(error, 0, sizeof(error));
   shader = build_image_atomic_impl(
      MESA_SHADER_FRAGMENT, GLSL_SAMPLER_DIM_2D, PIPE_FORMAT_R32_UINT, 32,
      nir_atomic_op_iadd, false, true);
   const bool atomic_lowered = lower_image_shader_with_robustness(
      shader, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_EXT,
      error, sizeof(error));
   if (!atomic_lowered)
      fprintf(stderr, "robust image atomic lowering: %s\n", error);
   CHECK(atomic_lowered,
         "lower robust storage image atomic bounds");
   CHECK(count_intrinsic(shader, nir_intrinsic_image_deref_atomic) == 0 &&
            count_intrinsic(shader, nir_intrinsic_ssbo_atomic) == 1 &&
            count_intrinsic(shader, nir_intrinsic_get_ssbo_size) >= 2,
         "robust image atomic keeps one checked integer SSBO atomic");
   lco_preprocess_nir(shader);
   robust_status = lco_compile_shader_nir(shader, NULL, &binary);
   if (robust_status != LCO_SUCCESS)
      fprintf(stderr, "robust image atomic compile: %s\n", binary.error);
   CHECK(robust_status == LCO_SUCCESS,
         "compile robust storage image atomic through LCO");
   lco_binary_finish(&binary);
   ralloc_free(shader);
}

static void
test_shader_demote_lowering(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LoongVK shader demote");
   nir_def *input = nir_load_input(
      &b, 1, 32, nir_imm_int(&b, 0), .base = 0, .component = 0,
      .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_COL0);
   nir_def *helper_before = nir_is_helper_invocation(&b, 1);
   nir_demote_if(&b, nir_flt(&b, nir_imm_float(&b, 0.0f), input));
   nir_push_if(&b, nir_flt(&b, input, nir_imm_float(&b, 0.0f)));
   nir_demote(&b);
   nir_pop_if(&b, NULL);
   nir_def *helper = nir_is_helper_invocation(&b, 1);
   nir_def *new_helper = nir_iand(&b, helper, nir_inot(&b, helper_before));
   nir_def *helper_float = nir_b2f32(&b, new_helper);
   nir_store_ssbo(&b, nir_imm_int(&b, 7), nir_imm_int(&b, 0x40),
                  nir_imm_int(&b, 0), .write_mask = 1, .align_mul = 4);
   (void)nir_ssbo_atomic(&b, 32, nir_imm_int(&b, 0x40),
                         nir_imm_int(&b, 4), nir_imm_int(&b, 1),
                         .atomic_op = nir_atomic_op_iadd);
   nir_def *dx = nir_ddx(&b, input);
   nir_store_output(
      &b, nir_vec4(&b, helper_float, dx, helper_float,
                   nir_imm_float(&b, 1.0f)),
      nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_float32,
      .io_semantics.location = FRAG_RESULT_COLOR);

   char error[160] = {0};
   const struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = b.shader,
   };
   CHECK(loongvk_lower_shader_descriptors(b.shader, &info, error,
                                          sizeof(error)),
         "lower Vulkan demote/helper intrinsics");
   lco_preprocess_nir(b.shader);
   struct lco_binary binary;
   const enum lco_status status =
      lco_compile_shader_nir(b.shader, NULL, &binary);
   if (status != LCO_SUCCESS)
      fprintf(stderr, "shader demote compile: %s\n", binary.error);
   CHECK(status == LCO_SUCCESS,
         "pack shader demote exact-mask sequence");
   CHECK(status == LCO_SUCCESS && binary.info.uses_wqm &&
            binary.info.uses_discard && binary.info.uses_ssbo,
         "demote retains WQM, discard, and exact memory-write metadata");
   /* Every instruction runs under the mask in its PJ2 selector, and the exact
    * mask lives only in the fixed ABI SGPR, accumulated in place: one entry
    * capture plus one "s12 &= ~demoted" update per demote site.  Check that
    * accumulation rather than a save/restore frame: every write of the ABI
    * SGPR must be the capture or an accumulate, so a clobber, or a copy of the
    * state through an ordinary scalar, makes the total disagree. */
   unsigned demote_updates = 0;
   unsigned exact_writes = 0;
   unsigned exact_state_writes = 0;
   for (size_t i = 0; status == LCO_SUCCESS &&
                      i < binary.instruction_count;
        ++i) {
      const uint32_t lo = binary.code[i * 2];
      const uint32_t hi = binary.code[i * 2 + 1];
      demote_updates +=
         hi == UINT32_C(0x0000001d) &&
         (lo & UINT32_C(0xff0000ff)) == UINT32_C(0x0c00000c);
      /* s_and_b32 p0, p0, s12: the exact mask gates the store and the
       * atomic. */
      exact_writes += hi == UINT32_C(0x00000014) &&
                      lo == UINT32_C(0x7c000c7c);
      /* RD8 (the SOP destination) is INST_LO[31:24]. */
      exact_state_writes +=
         (lo >> 24) == LCO_ABI_FRAGMENT_EXACT_MASK_SGPR;
   }
   if (status == LCO_SUCCESS &&
       !(demote_updates == 2 && exact_writes >= 2 &&
         exact_state_writes == demote_updates + 1)) {
      fprintf(stderr,
              "demote sequence counts: updates=%u writes=%u exact-state-writes=%u sgprs=%u\n",
              demote_updates, exact_writes, exact_state_writes,
              binary.info.num_sgprs);
   }
   CHECK(status == LCO_SUCCESS && demote_updates == 2 &&
            exact_writes >= 2 &&
            exact_state_writes == demote_updates + 1 &&
            binary.info.num_sgprs >=
               LCO_ABI_FRAGMENT_EXACT_MASK_SGPR + 1 &&
            binary.info.num_sgprs < LCO_ABI_ORDINARY_SGPR_COUNT,
         "demote accumulates exact state across divergent control flow and masks store/atomic side effects");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

static void
test_storage_texel_size_scaling(void)
{
   static const struct {
      enum pipe_format format;
      uint32_t shift;
   } cases[] = {
      {PIPE_FORMAT_R8G8B8A8_UINT, 2},
      {PIPE_FORMAT_R16G16B16A16_UINT, 3},
      {PIPE_FORMAT_R32G32B32A32_UINT, 4},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      nir_shader *shader = build_image_size(cases[i].format);
      char error[160] = {0};
      const bool lowered = lower_image_shader(
         shader, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, error,
         sizeof(error));
      if (!lowered)
         fprintf(stderr, "storage texel size lowering: format=%s: %s\n",
                 util_format_short_name(cases[i].format), error);
      CHECK(lowered,
            "lower storage texel size for a mandatory block width");
      nir_intrinsic_instr *bytes =
         find_intrinsic(shader, nir_intrinsic_get_ssbo_size);
      nir_alu_instr *divide = find_alu(shader, nir_op_ushr);
      CHECK(bytes && divide && nir_src_is_const(divide->src[1].src) &&
               nir_src_as_uint(divide->src[1].src) == cases[i].shift,
            "storage texel size divides descriptor bytes by the format block size");
      ralloc_free(shader);
   }
}

static void
test_ycbcr_descriptor_lowering(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LoongVK two-plane YCbCr lowering");
   const struct glsl_type *sampler_type =
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT);
   nir_variable *texture = nir_variable_create(
      b.shader, nir_var_uniform, sampler_type, "ycbcr_texture");
   texture->data.descriptor_set = 0;
   texture->data.binding = 0;
   nir_deref_instr *deref = nir_build_deref_var(&b, texture);
   nir_def *value = nir_tex(
      &b, nir_imm_vec2(&b, 0.25f, 0.75f), .texture_deref = deref,
      .sampler_deref = deref);
   nir_store_output(&b, value, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   struct loongvk_sampler_state immutable = {
      .min_filter = VK_FILTER_NEAREST,
      .mag_filter = VK_FILTER_NEAREST,
      .mipmap_mode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .address_mode_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .address_mode_v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .address_mode_w = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .border_color = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
      .ycbcr_conversion = {
         .format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
         .ycbcr_model = VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
         .ycbcr_range = VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
         .mapping = {
            VK_COMPONENT_SWIZZLE_IDENTITY,
            VK_COMPONENT_SWIZZLE_IDENTITY,
            VK_COMPONENT_SWIZZLE_IDENTITY,
            VK_COMPONENT_SWIZZLE_IDENTITY,
         },
         .chroma_offsets = {
            VK_CHROMA_LOCATION_MIDPOINT,
            VK_CHROMA_LOCATION_MIDPOINT,
         },
         .chroma_filter = VK_FILTER_NEAREST,
      },
      .ycbcr_plane_count = 2,
   };
   struct loongvk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + sizeof(layout->binding[0]));
   CHECK(layout != NULL, "allocate YCbCr descriptor layout fixture");
   if (!layout) {
      ralloc_free(b.shader);
      return;
   }
   layout->binding_count = 1;
   layout->descriptor_count = 5;
   layout->binding[0] = (struct loongvk_descriptor_set_binding_layout) {
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .stages = VK_SHADER_STAGE_FRAGMENT_BIT,
      .array_size = 1,
      .descriptor_index = 3,
      .descriptor_stride = 2,
      .immutable_samplers = &immutable,
   };
   struct vk_descriptor_set_layout *set_layouts[] = {&layout->vk};
   const struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = b.shader,
      .set_layout_count = 1,
      .set_layouts = set_layouts,
   };
   char error[160] = {0};
   CHECK(loongvk_lower_shader_descriptors(
            b.shader, &info, error, sizeof(error)),
         "lower YCbCr conversion into ordinary plane samples");
   while (nir_opt_constant_folding(b.shader))
      ;

   bool slots[2] = {false, false};
   unsigned texture_count = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            const int handle = nir_tex_instr_src_index(
               tex, nir_tex_src_texture_handle);
            CHECK(handle >= 0 &&
                     nir_src_is_const(tex->src[handle].src) &&
                     nir_tex_instr_src_index(tex, nir_tex_src_plane) < 0,
                  "lowered YCbCr plane sample has a constant physical handle");
            if (handle >= 0 && nir_src_is_const(tex->src[handle].src)) {
               const uint32_t offset =
                  nir_src_as_uint(tex->src[handle].src);
               if (offset == loongvk_descriptor_offset(0, 3))
                  slots[0] = true;
               if (offset == loongvk_descriptor_offset(0, 4))
                  slots[1] = true;
            }
            texture_count++;
         }
      }
   }
   CHECK(texture_count == 2 && slots[0] && slots[1],
         "two-plane conversion addresses adjacent descriptor slots");

   lco_preprocess_nir(b.shader);
   struct lco_binary binary;
   const enum lco_status status =
      lco_compile_shader_nir(b.shader, NULL, &binary);
   if (status != LCO_SUCCESS)
      fprintf(stderr, "YCbCr LCO compile: %s\n", binary.error);
   CHECK(status == LCO_SUCCESS,
         "compile YCbCr plane sampling and color conversion through LCO");
   lco_binary_finish(&binary);
   free(layout);
   ralloc_free(b.shader);
}

static void
test_gather_descriptor_lowering(enum glsl_sampler_dim dim, bool is_array,
                                enum glsl_base_type base_type, bool shadow,
                                bool constant_offset, bool explicit_lod,
                                bool dynamic_offset,
                                bool independent_offsets)
{
   const bool cube = dim == GLSL_SAMPLER_DIM_CUBE;
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      cube ? (is_array ? "LoongVK cube-array gather lowering"
                       : "LoongVK cube gather lowering")
           : (shadow ? (constant_offset
                           ? "LoongVK shadow offset gather lowering"
                           : "LoongVK shadow gather lowering")
                     : (is_array ? "LoongVK 2D-array gather lowering"
                                 : "LoongVK 2D gather lowering")));
   const struct glsl_type *sampler_type =
      glsl_sampler_type(dim, shadow, is_array, base_type);
   nir_variable *texture = nir_variable_create(
      b.shader, nir_var_uniform, sampler_type, "gather_texture");
   texture->data.descriptor_set = 0;
   texture->data.binding = 0;
   nir_deref_instr *deref = nir_build_deref_var(&b, texture);
   nir_def *coord = cube
      ? (is_array ? nir_imm_vec4(&b, 0.25f, 0.75f, 1.0f, 2.0f)
                  : nir_imm_vec3(&b, 0.25f, 0.75f, 1.0f))
      : (is_array ? nir_imm_vec3(&b, 0.25f, 0.75f, 2.0f)
                  : nir_imm_vec2(&b, 0.25f, 0.75f));
   nir_def *offset = NULL;
   if (!cube && (!shadow || constant_offset) && !independent_offsets) {
      offset = dynamic_offset
         ? nir_load_input(&b, 2, 32, nir_imm_int(&b, 0), .base = 0,
                          .component = 0, .dest_type = nir_type_int32,
                          .io_semantics.location = VARYING_SLOT_VAR0)
         : nir_imm_ivec2(&b, -3, 5);
   }
   nir_def *gather = nir_build_tex(
      &b, nir_texop_tg4, .coord = coord,
      .comparator = shadow ? nir_imm_float(&b, 0.5f) : NULL,
      .lod = explicit_lod ? nir_imm_float(&b, 1.0f) : NULL,
      .texture_deref = deref, .sampler_deref = deref,
      .dim = dim, .is_array = is_array,
      .dest_type = base_type == GLSL_TYPE_FLOAT
                      ? nir_type_float32
                      : base_type == GLSL_TYPE_INT
                           ? nir_type_int32
                           : nir_type_uint32);
   nir_tex_instr *tg4 = nir_instr_as_tex(nir_def_instr(gather));
   tg4->component = 2;
   if (shadow) {
      tg4->is_new_style_shadow = false;
      tg4->def.num_components = 4;
   }
   if (independent_offsets) {
      tg4->tg4_offsets[0][0] = -8;
      tg4->tg4_offsets[0][1] = -8;
      tg4->tg4_offsets[1][0] = -8;
      tg4->tg4_offsets[1][1] = 7;
      tg4->tg4_offsets[2][0] = 7;
      tg4->tg4_offsets[2][1] = -8;
      tg4->tg4_offsets[3][0] = 7;
      tg4->tg4_offsets[3][1] = 7;
   }
   if (offset)
      nir_tex_instr_add_src(tg4, nir_tex_src_offset, offset);
   nir_store_output(&b, gather, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   struct loongvk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + sizeof(layout->binding[0]));
   CHECK(layout != NULL, "allocate gather descriptor layout fixture");
   if (!layout) {
      ralloc_free(b.shader);
      return;
   }
   layout->binding_count = 1;
   layout->descriptor_count = 2;
   layout->binding[0] = (struct loongvk_descriptor_set_binding_layout) {
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .stages = VK_SHADER_STAGE_FRAGMENT_BIT,
      .array_size = 1,
      .descriptor_index = 0,
      .descriptor_stride = 2,
   };
   struct vk_descriptor_set_layout *set_layouts[] = {&layout->vk};
   const struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = b.shader,
      .set_layout_count = 1,
      .set_layouts = set_layouts,
   };
   char error[160] = {0};
   CHECK(loongvk_lower_shader_descriptors(
            b.shader, &info, error, sizeof(error)),
         "lower a component gather with a single offset");
   /* The native tuple has no placement for an array layer together with an
    * implementation offset.  Shadow offsets use the four-tap fallback because
    * the packed native compare result disagrees with Vulkan's
    * min-required-offset semantics; array shadow gathers likewise retain their
    * layer and comparator through scalar txl taps. */
   const bool native_surface = !cube && !dynamic_offset &&
                               !independent_offsets &&
                               !is_array && !(shadow && constant_offset);
   if (native_surface) {
      nir_tex_instr *native = NULL;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_tex &&
                   nir_instr_as_tex(instr)->op == nir_texop_tg4)
                  native = nir_instr_as_tex(instr);
            }
         }
      }
      CHECK(count_texop(b.shader, nir_texop_tg4) == 1 &&
               count_texop(b.shader, nir_texop_txs) == 0 &&
               count_texop(b.shader, nir_texop_txl) == 0,
            "reviewed 2D gathers remain native tg4 instructions");
      CHECK(native && native->sampler_dim == GLSL_SAMPLER_DIM_2D &&
               native->is_array == is_array &&
               native->coord_components == 2 + is_array &&
               nir_tex_instr_src_index(native, nir_tex_src_texture_handle) >= 0 &&
               nir_tex_instr_src_index(native, nir_tex_src_sampler_handle) >= 0 &&
               (shadow
                   ? native->is_shadow && !native->is_new_style_shadow &&
                     nir_tex_instr_src_index(native, nir_tex_src_comparator) >= 0 &&
                     (!explicit_lod ||
                      (nir_tex_instr_src_index(native, nir_tex_src_lod) >= 0 &&
                       native->src[nir_tex_instr_src_index(
                          native, nir_tex_src_lod)].src.ssa &&
                       native->src[nir_tex_instr_src_index(
                          native, nir_tex_src_lod)].src.ssa->num_components == 1 &&
                       native->src[nir_tex_instr_src_index(
                          native, nir_tex_src_lod)].src.ssa->bit_size == 32)) &&
                     (!constant_offset ||
                      (nir_tex_instr_src_index(native, nir_tex_src_offset) >= 0 &&
                       nir_src_is_const(native->src[nir_tex_instr_src_index(
                          native, nir_tex_src_offset)].src)))
                   : nir_tex_instr_src_index(native, nir_tex_src_offset) >= 0 &&
                     nir_src_is_const(native->src[nir_tex_instr_src_index(
                        native, nir_tex_src_offset)].src)),
            shadow ? "native shadow gather keeps comparator and handles"
                   : "native gather keeps normalized coordinates, handles, and offset");
      if (!shadow && explicit_lod) {
         const int lod_index =
            nir_tex_instr_src_index(native, nir_tex_src_lod);
         CHECK(lod_index >= 0 && native->src[lod_index].src.ssa &&
                  native->src[lod_index].src.ssa->num_components == 1 &&
                  native->src[lod_index].src.ssa->bit_size == 32,
               "native offset gather preserves its scalar explicit LOD");
      }
   } else {
      CHECK(count_texop(b.shader, nir_texop_tg4) == 0 &&
               count_texop(b.shader, nir_texop_txs) == 1 &&
               count_texop(b.shader, nir_texop_txl) == 4,
            dynamic_offset
               ? "dynamic gather uses the reviewed four-sample fallback"
               : "cube/array gather uses the reviewed four-sample fallback");

      const bool lowered_array = is_array || cube;
      unsigned sampled = 0;
      bool array_shape = true;
      bool shadow_comparator = true;
      bool samples_use_lod = true;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_tex)
                  continue;
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               if (tex->op == nir_texop_txs) {
                  array_shape &= tex->sampler_dim == GLSL_SAMPLER_DIM_2D &&
                                 tex->is_array == lowered_array;
                  continue;
               }
               if (tex->op != nir_texop_txl)
                  continue;
               array_shape &= tex->sampler_dim == GLSL_SAMPLER_DIM_2D &&
                              tex->is_array == lowered_array &&
                              tex->coord_components == 2 + lowered_array;
               if (explicit_lod) {
                  const int lod_index =
                     nir_tex_instr_src_index(tex, nir_tex_src_lod);
                  samples_use_lod &= lod_index >= 0 &&
                     tex->src[lod_index].src.ssa &&
                     tex->src[lod_index].src.ssa->num_components == 1 &&
                     tex->src[lod_index].src.ssa->bit_size == 32;
               }
               if (shadow) {
                  const int comparator_index =
                     nir_tex_instr_src_index(tex, nir_tex_src_comparator);
                  shadow_comparator &= tex->is_shadow && comparator_index >= 0 &&
                     tex->src[comparator_index].src.ssa &&
                     tex->src[comparator_index].src.ssa->num_components == 1 &&
                     tex->src[comparator_index].src.ssa->bit_size == 32;
               }
               sampled +=
                  nir_tex_instr_src_index(tex, nir_tex_src_texture_handle) >= 0 &&
                  nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) >= 0;
            }
         }
      }
      CHECK(sampled == 4 && array_shape,
            "every fallback gather tap retains handles and array shape");
      CHECK(!shadow || shadow_comparator,
            "shadow fallback retains the scalar comparator on every tap");
      CHECK(samples_use_lod,
            "fallback gather taps retain the scalar explicit LOD");
   }

   free(layout);
   ralloc_free(b.shader);
}

static void
test_gather_explicit_lod_preserved(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LoongVK explicit LOD gather descriptor lowering");
   const glsl_type *sampler_type =
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT);
   nir_variable *texture = nir_variable_create(
      b.shader, nir_var_uniform, sampler_type, "lod_gather_texture");
   texture->data.descriptor_set = 0;
   texture->data.binding = 0;
   nir_deref_instr *deref = nir_build_deref_var(&b, texture);
   nir_def *gather = nir_build_tex(
      &b, nir_texop_tg4,
      .coord = nir_imm_vec2(&b, 0.25f, 0.75f),
      .lod = nir_imm_float(&b, 1.0f),
      .texture_deref = deref, .sampler_deref = deref,
      .dim = GLSL_SAMPLER_DIM_2D, .dest_type = nir_type_float32);
   nir_store_output(&b, gather, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   struct loongvk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + sizeof(layout->binding[0]));
   CHECK(layout != NULL, "allocate explicit LOD gather descriptor layout");
   if (!layout) {
      ralloc_free(b.shader);
      return;
   }
   layout->binding_count = 1;
   layout->descriptor_count = 1;
   layout->binding[0] = (struct loongvk_descriptor_set_binding_layout) {
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .stages = VK_SHADER_STAGE_FRAGMENT_BIT,
      .array_size = 1,
      .descriptor_index = 0,
      .descriptor_stride = 2,
   };
   struct vk_descriptor_set_layout *set_layouts[] = {&layout->vk};
   const struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = b.shader,
      .set_layout_count = 1,
      .set_layouts = set_layouts,
   };
   char error[160] = {0};
   CHECK(loongvk_lower_shader_descriptors(b.shader, &info, error,
                                          sizeof(error)),
         error[0] ? error : "lower explicit LOD gather descriptors");
   nir_tex_instr *native = NULL;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex &&
                nir_instr_as_tex(instr)->op == nir_texop_tg4)
               native = nir_instr_as_tex(instr);
         }
      }
   }
   const int lod_index = native ?
      nir_tex_instr_src_index(native, nir_tex_src_lod) : -1;
   CHECK(count_texop(b.shader, nir_texop_tg4) == 1 &&
            count_texop(b.shader, nir_texop_txl) == 0 && native &&
            lod_index >= 0 && native->src[lod_index].src.ssa &&
            native->src[lod_index].src.ssa->num_components == 1 &&
            native->src[lod_index].src.ssa->bit_size == 32,
         "explicit LOD gather remains native with its scalar LOD source");

   free(layout);
   ralloc_free(b.shader);
}

static void
test_gather_integer_explicit_lod_native(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LoongVK integer explicit LOD gather native path");
   const glsl_type *sampler_type =
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_INT);
   nir_variable *texture = nir_variable_create(
      b.shader, nir_var_uniform, sampler_type, "int_lod_gather_texture");
   texture->data.descriptor_set = 0;
   texture->data.binding = 0;
   nir_deref_instr *deref = nir_build_deref_var(&b, texture);
   nir_def *lod = nir_imm_float(&b, 1.0f);
   nir_def *gather = nir_build_tex(
      &b, nir_texop_tg4,
      .coord = nir_imm_vec2(&b, 0.25f, 0.75f), .lod = lod,
      .texture_deref = deref, .sampler_deref = deref,
      .dim = GLSL_SAMPLER_DIM_2D, .dest_type = nir_type_int32);
   nir_store_output(&b, gather, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   struct loongvk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + sizeof(layout->binding[0]));
   CHECK(layout != NULL, "allocate integer explicit LOD gather layout");
   if (!layout) {
      ralloc_free(b.shader);
      return;
   }
   layout->binding_count = 1;
   layout->descriptor_count = 1;
   layout->binding[0] = (struct loongvk_descriptor_set_binding_layout) {
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .stages = VK_SHADER_STAGE_FRAGMENT_BIT,
      .array_size = 1,
      .descriptor_index = 0,
      .descriptor_stride = 2,
   };
   struct vk_descriptor_set_layout *set_layouts[] = {&layout->vk};
   const struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = b.shader,
      .set_layout_count = 1,
      .set_layouts = set_layouts,
   };
   char error[160] = {0};
   CHECK(loongvk_lower_shader_descriptors(b.shader, &info, error,
                                          sizeof(error)),
         error[0] ? error : "lower integer explicit LOD gather");

   unsigned tg4_count = 0;
   bool samples_use_lod = true;
   nir_tex_instr *native = NULL;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            const int lod_index = nir_tex_instr_src_index(tex, nir_tex_src_lod);
            if (tex->op == nir_texop_tg4) {
               tg4_count++;
               native = tex;
               samples_use_lod &= lod_index >= 0 &&
                  tex->src[lod_index].src.ssa == lod;
            }
         }
      }
   }
   CHECK(tg4_count == 1 && count_texop(b.shader, nir_texop_txl) == 0 &&
            count_texop(b.shader, nir_texop_txs) == 0 && native,
         "integer explicit LOD gather remains a native tg4");
   CHECK(samples_use_lod,
         "native integer gather preserves the requested LOD source");

   free(layout);
   ralloc_free(b.shader);
}

static void
test_gather_bias_native_preserved(void)
{
   /* The bias tuple is gated to the minimal contract: non-array, implicit-LOD,
    * scalar bias with direct handles. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LoongVK native gather bias descriptor lowering");
   nir_def *bias_value = nir_imm_float(&b, 0.0f);
   nir_def *gather = nir_build_tex(
      &b, nir_texop_tg4,
      .coord = nir_imm_vec2(&b, 0.25f, 0.75f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&b, 0x400),
      .sampler_handle = nir_imm_int(&b, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr *tg4 = nir_def_as_tex(gather);
   tg4->is_gather_implicit_lod = true;
   nir_tex_instr_add_src(tg4, nir_tex_src_bias, bias_value);
   nir_store_output(&b, gather, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   const struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = b.shader,
   };
   char error[160] = {0};
   CHECK(loongvk_lower_shader_descriptors(b.shader, &info, error,
                                          sizeof(error)),
         error[0] ? error : "preserve native gather bias");
   CHECK(count_texop(b.shader, nir_texop_tg4) == 1 &&
            count_texop(b.shader, nir_texop_txl) == 0 &&
            tg4->is_gather_implicit_lod &&
            nir_tex_instr_src_index(tg4, nir_tex_src_bias) >= 0,
         "native gather bias remains a reviewed tg4 tuple");
   ralloc_free(b.shader);
}

static void
test_gather_bias_array_preserved(void)
{
   /* Array bias has no native tuple.  Descriptor lowering must keep the
    * original tg4 visible to the later fail-closed compiler boundary. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LoongVK array gather bias preservation");
   nir_def *bias_value = nir_imm_float(&b, 0.0f);
   nir_def *gather = nir_build_tex(
      &b, nir_texop_tg4,
      .coord = nir_imm_vec3(&b, 0.25f, 0.75f, 1.0f),
      .dim = GLSL_SAMPLER_DIM_2D, .is_array = true,
      .texture_handle = nir_imm_int(&b, 0x400),
      .sampler_handle = nir_imm_int(&b, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr *tg4 = nir_def_as_tex(gather);
   tg4->is_gather_implicit_lod = true;
   nir_tex_instr_add_src(tg4, nir_tex_src_bias, bias_value);
   nir_store_output(&b, gather, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   const struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = b.shader,
   };
   char error[160] = {0};
   CHECK(loongvk_lower_shader_descriptors(b.shader, &info, error,
                                          sizeof(error)),
         error[0] ? error : "preserve array gather bias");
   CHECK(count_texop(b.shader, nir_texop_tg4) == 1 &&
            count_texop(b.shader, nir_texop_txl) == 0 &&
            tg4->is_gather_implicit_lod &&
            nir_tex_instr_src_index(tg4, nir_tex_src_bias) >= 0,
         "array gather bias remains outside the native tuple");
   ralloc_free(b.shader);
}

static void
test_gather_unsupported_source_preserved(void)
{
   /* The gather fallback must not silently drop a source it cannot model.
    * Use direct handles so this isolates the lowering pass from descriptor
    * deref conversion and checks the original tg4 remains intact. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LoongVK gather unsupported source preservation");
   nir_def *gather = nir_build_tex(
      &b, nir_texop_tg4,
      .coord = nir_imm_vec2(&b, 0.25f, 0.75f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&b, 0x400),
      .sampler_handle = nir_imm_int(&b, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr *tg4 = nir_instr_as_tex(nir_def_instr(gather));
   nir_tex_instr_add_src(tg4, nir_tex_src_min_lod, nir_imm_float(&b, 0.5f));
   nir_store_output(&b, gather, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   const struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = b.shader,
   };
   char error[160] = {0};
   CHECK(loongvk_lower_shader_descriptors(b.shader, &info, error,
                                          sizeof(error)),
         error[0] ? error : "preserve unsupported gather source");
   CHECK(count_texop(b.shader, nir_texop_tg4) == 1 &&
            count_texop(b.shader, nir_texop_txl) == 0 &&
            nir_tex_instr_src_index(tg4, nir_tex_src_min_lod) >= 0,
         "unsupported gather source remains on the original tg4");
   ralloc_free(b.shader);
}

static void
test_gather_duplicate_source_preserved(void)
{
   /* A second LOD source is not representable by either the native tuple or
    * the scalar fallback.  Keep both sources on the original tg4 instead of
    * letting nir_tex_instr_src_index() silently select only the first one. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LoongVK gather duplicate source preservation");
   nir_def *gather = nir_build_tex(
      &b, nir_texop_tg4,
      .coord = nir_imm_vec2(&b, 0.25f, 0.75f),
      .lod = nir_imm_float(&b, 1.0f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&b, 0x400),
      .sampler_handle = nir_imm_int(&b, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr *tg4 = nir_instr_as_tex(nir_def_instr(gather));
   nir_tex_instr_add_src(tg4, nir_tex_src_lod, nir_imm_float(&b, 2.0f));
   nir_store_output(&b, gather, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   const struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = b.shader,
   };
   char error[160] = {0};
   CHECK(loongvk_lower_shader_descriptors(b.shader, &info, error,
                                          sizeof(error)),
         error[0] ? error : "preserve duplicate gather source");
   unsigned lod_count = 0;
   for (unsigned i = 0; i < tg4->num_srcs; ++i)
      lod_count += tg4->src[i].src_type == nir_tex_src_lod;
   CHECK(count_texop(b.shader, nir_texop_tg4) == 1 &&
            count_texop(b.shader, nir_texop_txl) == 0 && lod_count == 2,
         "duplicate gather LOD sources remain on the original tg4");
   ralloc_free(b.shader);
}

static void
test_gather_invalid_result_preserved(void)
{
   /* Gather results are always vec4.  Leave a malformed narrower result on
    * the original tg4 instead of widening it through the software fallback. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LoongVK gather invalid result preservation");
   nir_def *gather = nir_build_tex(
      &b, nir_texop_tg4,
      .coord = nir_imm_vec2(&b, 0.25f, 0.75f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&b, 0x400),
      .sampler_handle = nir_imm_int(&b, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr *tg4 = nir_instr_as_tex(nir_def_instr(gather));
   gather->num_components = 3;
   nir_store_output(&b, gather, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   const struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = b.shader,
   };
   char error[160] = {0};
   CHECK(loongvk_lower_shader_descriptors(b.shader, &info, error,
                                          sizeof(error)),
         error[0] ? error : "preserve invalid gather component");
   CHECK(count_texop(b.shader, nir_texop_tg4) == 1 &&
            count_texop(b.shader, nir_texop_txl) == 0 &&
            tg4->def.num_components == 3,
         "invalid gather result remains on the original tg4");
   ralloc_free(b.shader);
}

static void
test_gather_offset_bounds_preserved(void)
{
   /* The Vulkan device contract is min/maxTexelGatherOffset = -32/+31.  NIR's
    * signed 8-bit tg4_offsets can still be malformed by a producer, so the
    * descriptor pass must leave an out-of-range gather intact for the final
    * compiler diagnostic instead of folding it into four txl taps. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LoongVK gather offset bounds preservation");
   nir_def *gather = nir_build_tex(
      &b, nir_texop_tg4,
      .coord = nir_imm_vec2(&b, 0.25f, 0.75f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&b, 0x400),
      .sampler_handle = nir_imm_int(&b, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr *tg4 = nir_def_as_tex(gather);
   tg4->tg4_offsets[0][0] = 32;
   nir_store_output(&b, gather, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   const struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = b.shader,
   };
   char error[160] = {0};
   CHECK(loongvk_lower_shader_descriptors(b.shader, &info, error,
                                          sizeof(error)),
         error[0] ? error : "preserve an out-of-range 2D gather offset");
   CHECK(count_texop(b.shader, nir_texop_tg4) == 1 &&
            count_texop(b.shader, nir_texop_txl) == 0 &&
            tg4->tg4_offsets[0][0] == 32,
         "out-of-range 2D gather offsets remain on the original tg4");
   ralloc_free(b.shader);

   /* Cube gather uses a separate projection pass but shares the same Vulkan
    * offset limits.  Keep its malformed offset fail-closed as well. */
   nir_builder cube = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LoongVK cube gather offset bounds preservation");
   gather = nir_build_tex(
      &cube, nir_texop_tg4,
      .coord = nir_imm_vec3(&cube, 0.25f, 0.75f, 1.0f),
      .dim = GLSL_SAMPLER_DIM_CUBE,
      .texture_handle = nir_imm_int(&cube, 0x400),
      .sampler_handle = nir_imm_int(&cube, 0x400),
      .dest_type = nir_type_float32);
   tg4 = nir_def_as_tex(gather);
   tg4->tg4_offsets[1][1] = -33;
   nir_store_output(&cube, gather, nir_imm_int(&cube, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   const struct vk_shader_compile_info cube_info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = cube.shader,
   };
   memset(error, 0, sizeof(error));
   CHECK(loongvk_lower_shader_descriptors(cube.shader, &cube_info, error,
                                          sizeof(error)),
         error[0] ? error : "preserve an out-of-range cube gather offset");
   CHECK(count_texop(cube.shader, nir_texop_tg4) == 1 &&
            count_texop(cube.shader, nir_texop_txl) == 0 &&
            tg4->tg4_offsets[1][1] == -33,
         "out-of-range cube gather offsets remain on the original tg4");
   ralloc_free(cube.shader);

   /* A constant single-offset form is subject to the same implementation
    * limits as independent tg4 offsets. */
   nir_builder single = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LoongVK single gather offset bounds preservation");
   gather = nir_build_tex(
      &single, nir_texop_tg4,
      .coord = nir_imm_vec2(&single, 0.25f, 0.75f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&single, 0x400),
      .sampler_handle = nir_imm_int(&single, 0x400),
      .dest_type = nir_type_float32);
   tg4 = nir_def_as_tex(gather);
   nir_tex_instr_add_src(tg4, nir_tex_src_offset,
                         nir_imm_ivec2(&single, 32, 0));
   nir_store_output(&single, gather, nir_imm_int(&single, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   const struct vk_shader_compile_info single_info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = single.shader,
   };
   memset(error, 0, sizeof(error));
   CHECK(loongvk_lower_shader_descriptors(single.shader, &single_info, error,
                                          sizeof(error)),
         error[0] ? error : "preserve an out-of-range single gather offset");
   CHECK(count_texop(single.shader, nir_texop_tg4) == 1 &&
            count_texop(single.shader, nir_texop_txl) == 0 &&
            nir_tex_instr_src_index(tg4, nir_tex_src_offset) >= 0,
         "out-of-range single gather offset remains on the original tg4");
   ralloc_free(single.shader);

   /* NIR validation rejects this combination, but keep the descriptor pass
    * defensive if it is constructed by a lower-level producer. */
   nir_builder mixed = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LoongVK mixed gather offset bounds preservation");
   gather = nir_build_tex(
      &mixed, nir_texop_tg4,
      .coord = nir_imm_vec2(&mixed, 0.25f, 0.75f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&mixed, 0x400),
      .sampler_handle = nir_imm_int(&mixed, 0x400),
      .dest_type = nir_type_float32);
   tg4 = nir_def_as_tex(gather);
   tg4->tg4_offsets[0][0] = 1;
   nir_tex_instr_add_src(tg4, nir_tex_src_offset,
                         nir_imm_ivec2(&mixed, 1, 1));
   nir_store_output(&mixed, gather, nir_imm_int(&mixed, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   const struct vk_shader_compile_info mixed_info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = mixed.shader,
   };
   memset(error, 0, sizeof(error));
   CHECK(loongvk_lower_shader_descriptors(mixed.shader, &mixed_info, error,
                                          sizeof(error)),
         error[0] ? error : "preserve mixed gather offset sources");
   CHECK(count_texop(mixed.shader, nir_texop_tg4) == 1 &&
            count_texop(mixed.shader, nir_texop_txl) == 0 &&
            nir_tex_instr_src_index(tg4, nir_tex_src_offset) >= 0,
         "mixed gather offset sources remain on the original tg4");
   ralloc_free(mixed.shader);
}

static void
test_dynamic_descriptor_arrays(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LoongVK dynamically uniform descriptor arrays");
   nir_variable *push_index = nir_variable_create(
      b.shader, nir_var_mem_push_const, glsl_uint_type(), "index");
   nir_def *index = nir_load_deref(
      &b, nir_build_deref_var(&b, push_index));

   nir_def *ubo_index = nir_vulkan_resource_index(
      &b, 2, 32, index, .desc_set = 0, .binding = 0,
      .desc_type = nir_descriptor_type_uniform_buffer);
   nir_def *ubo_descriptor = nir_load_vulkan_descriptor(
      &b, 2, 32, ubo_index,
      .desc_type = nir_descriptor_type_uniform_buffer);
   nir_def *ubo_value = nir_load_ubo(
      &b, 1, 32, nir_channel(&b, ubo_descriptor, 0), nir_imm_int(&b, 0),
      .align_mul = 4, .range = 4);

   nir_def *ssbo_index = nir_vulkan_resource_index(
      &b, 2, 32, index, .desc_set = 0, .binding = 1,
      .desc_type = nir_descriptor_type_storage_buffer);
   nir_def *ssbo_descriptor = nir_load_vulkan_descriptor(
      &b, 2, 32, ssbo_index,
      .desc_type = nir_descriptor_type_storage_buffer);
   nir_def *ssbo_value = nir_load_ssbo(
      &b, 1, 32, nir_channel(&b, ssbo_descriptor, 0), nir_imm_int(&b, 0),
      .align_mul = 4);

   const glsl_type *sampler_type =
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT);
   nir_variable *textures = nir_variable_create(
      b.shader, nir_var_uniform, glsl_array_type(sampler_type, 2, 0),
      "textures");
   textures->data.descriptor_set = 0;
   textures->data.binding = 2;
   nir_deref_instr *texture = nir_build_deref_array(
      &b, nir_build_deref_var(&b, textures), index);
   nir_def *sampled = nir_tex(
      &b, nir_imm_vec2(&b, 0.25f, 0.75f), .texture_deref = texture,
      .sampler_deref = texture);

   const glsl_type *image_type =
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT);
   nir_variable *images = nir_variable_create(
      b.shader, nir_var_uniform, glsl_array_type(image_type, 2, 0), "images");
   images->data.descriptor_set = 0;
   images->data.binding = 3;
   images->data.image.format = PIPE_FORMAT_R32G32B32A32_FLOAT;
   nir_deref_instr *image = nir_build_deref_array(
      &b, nir_build_deref_var(&b, images), index);
   nir_def *stored = nir_image_deref_load(
      &b, 4, 32, &image->def, nir_imm_ivec4(&b, 0, 0, 0, 0),
      nir_imm_int(&b, 0), nir_imm_int(&b, 0),
      .image_dim = GLSL_SAMPLER_DIM_2D,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
      .dest_type = nir_type_float32);

   const glsl_type *texel_type =
      glsl_sampler_type(GLSL_SAMPLER_DIM_BUF, false, false, GLSL_TYPE_FLOAT);
   nir_variable *texels = nir_variable_create(
      b.shader, nir_var_uniform, glsl_array_type(texel_type, 2, 0), "texels");
   texels->data.descriptor_set = 0;
   texels->data.binding = 4;
   nir_deref_instr *texel = nir_build_deref_array(
      &b, nir_build_deref_var(&b, texels), index);
   nir_def *texel_value = nir_txf(
      &b, nir_imm_int(&b, 0), .texture_deref = texel,
      .dest_type = nir_type_float32);

   const glsl_type *storage_texel_type =
      glsl_image_type(GLSL_SAMPLER_DIM_BUF, false, GLSL_TYPE_FLOAT);
   nir_variable *storage_texels = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_array_type(storage_texel_type, 2, 0), "storage_texels");
   storage_texels->data.descriptor_set = 0;
   storage_texels->data.binding = 5;
   storage_texels->data.image.format = PIPE_FORMAT_R32_FLOAT;
   nir_deref_instr *storage_texel = nir_build_deref_array(
      &b, nir_build_deref_var(&b, storage_texels), index);
   nir_def *storage_texel_value = nir_image_deref_load(
      &b, 4, 32, &storage_texel->def, nir_imm_ivec4(&b, 0, 0, 0, 0),
      nir_imm_int(&b, 0), nir_imm_int(&b, 0),
      .image_dim = GLSL_SAMPLER_DIM_BUF, .format = PIPE_FORMAT_R32_FLOAT,
      .dest_type = nir_type_float32);

   nir_def *result = nir_fadd(&b, sampled, stored);
   result = nir_fadd(&b, result, texel_value);
   result = nir_fadd(&b, result, storage_texel_value);
   result = nir_fadd(
      &b, result, nir_u2f32(&b, nir_iadd(&b, ubo_value, ssbo_value)));
   nir_store_output(&b, result, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   struct loongvk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + 6 * sizeof(layout->binding[0]));
   CHECK(layout != NULL, "allocate dynamic descriptor layout fixture");
   if (!layout) {
      ralloc_free(b.shader);
      return;
   }
   layout->binding_count = 6;
   layout->descriptor_count = 12;
   const VkDescriptorType types[] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
   };
   for (uint32_t i = 0; i < ARRAY_SIZE(types); i++) {
      layout->binding[i] =
         (struct loongvk_descriptor_set_binding_layout) {
            .type = types[i],
            .stages = VK_SHADER_STAGE_FRAGMENT_BIT,
            .array_size = 2,
            .descriptor_index = i * 2,
            .descriptor_stride = 1,
         };
   }
   struct vk_descriptor_set_layout *set_layouts[] = {&layout->vk};
   const struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = b.shader,
      .set_layout_count = 1,
      .set_layouts = set_layouts,
   };
   char error[160] = {0};
   CHECK(loongvk_lower_shader_descriptors(
            b.shader, &info, error, sizeof(error)),
         "lower all six dynamically uniform descriptor array classes");
   CHECK(find_intrinsic(b.shader, nir_intrinsic_vulkan_resource_index) ==
            NULL &&
            find_intrinsic(b.shader, nir_intrinsic_load_vulkan_descriptor) ==
               NULL &&
            find_intrinsic(b.shader, nir_intrinsic_load_deref) == NULL &&
            count_intrinsic(b.shader,
                            nir_intrinsic_load_push_constant) == 1,
         "dynamic descriptor lowering removes Vulkan handles and push-constant derefs");

   lco_preprocess_nir(b.shader);
   struct lco_binary binary;
   const enum lco_status status =
      lco_compile_shader_nir(b.shader, NULL, &binary);
   if (status != LCO_SUCCESS)
      fprintf(stderr, "dynamic descriptor LCO compile: %s\n", binary.error);
   CHECK(status == LCO_SUCCESS,
         "compile dynamic buffer, image, and texel-buffer arrays through LCO");
   lco_binary_finish(&binary);
   free(layout);
   ralloc_free(b.shader);
}

static void
test_non_uniform_descriptor_arrays(mesa_shader_stage stage)
{
   nir_builder b = nir_builder_init_simple_shader(
      stage, &lco_nir_options, "LoongVK non-uniform descriptor arrays");
   nir_def *index;
   if (stage == MESA_SHADER_FRAGMENT) {
      nir_def *coord = nir_load_frag_coord(&b);
      index =
         nir_iand_imm(&b, nir_f2u32(&b, nir_channel(&b, coord, 0)), 1);
   } else {
      index = nir_iand_imm(&b, nir_load_vertex_id(&b), 1);
   }

   nir_def *ubo_index = nir_vulkan_resource_index(
      &b, 2, 32, index, .desc_set = 0, .binding = 0,
      .desc_type = nir_descriptor_type_uniform_buffer);
   nir_def *ubo_descriptor = nir_load_vulkan_descriptor(
      &b, 2, 32, ubo_index,
      .desc_type = nir_descriptor_type_uniform_buffer);
   nir_def *ubo_value = nir_load_ubo(
      &b, 1, 32, nir_channel(&b, ubo_descriptor, 0), nir_imm_int(&b, 0),
      .align_mul = 4, .range = 4, .access = ACCESS_NON_UNIFORM);

   nir_def *ssbo_index = nir_vulkan_resource_index(
      &b, 2, 32, index, .desc_set = 0, .binding = 1,
      .desc_type = nir_descriptor_type_storage_buffer);
   nir_def *ssbo_descriptor = nir_load_vulkan_descriptor(
      &b, 2, 32, ssbo_index,
      .desc_type = nir_descriptor_type_storage_buffer);
   nir_def *ssbo_value = nir_load_ssbo(
      &b, 1, 32, nir_channel(&b, ssbo_descriptor, 0), nir_imm_int(&b, 0),
      .align_mul = 4, .access = ACCESS_NON_UNIFORM);

   const glsl_type *sampler_type =
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT);
   nir_variable *textures = nir_variable_create(
      b.shader, nir_var_uniform, glsl_array_type(sampler_type, 2, 0),
      "non_uniform_textures");
   textures->data.descriptor_set = 0;
   textures->data.binding = 2;
   nir_deref_instr *texture = nir_build_deref_array(
      &b, nir_build_deref_var(&b, textures), index);
   nir_def *sampled = nir_tex(
      &b, nir_imm_vec2(&b, 0.25f, 0.75f), .texture_deref = texture,
      .sampler_deref = texture);
   nir_tex_instr *tex = nir_instr_as_tex(nir_def_instr(sampled));
   tex->texture_non_uniform = true;
   tex->sampler_non_uniform = true;

   const glsl_type *image_type =
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT);
   nir_variable *images = nir_variable_create(
      b.shader, nir_var_uniform, glsl_array_type(image_type, 2, 0),
      "non_uniform_images");
   images->data.descriptor_set = 0;
   images->data.binding = 3;
   images->data.image.format = PIPE_FORMAT_R32G32B32A32_FLOAT;
   nir_deref_instr *image = nir_build_deref_array(
      &b, nir_build_deref_var(&b, images), index);
   nir_def *stored = nir_image_deref_load(
      &b, 4, 32, &image->def, nir_imm_ivec4(&b, 0, 0, 0, 0),
      nir_imm_int(&b, 0), nir_imm_int(&b, 0),
      .image_dim = GLSL_SAMPLER_DIM_2D,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
      .access = ACCESS_NON_UNIFORM, .dest_type = nir_type_float32);

   const glsl_type *texel_type =
      glsl_sampler_type(GLSL_SAMPLER_DIM_BUF, false, false, GLSL_TYPE_FLOAT);
   nir_variable *texels = nir_variable_create(
      b.shader, nir_var_uniform, glsl_array_type(texel_type, 0, 0),
      "non_uniform_texels");
   texels->data.descriptor_set = 0;
   texels->data.binding = 4;
   nir_deref_instr *texel = nir_build_deref_array(
      &b, nir_build_deref_var(&b, texels), index);
   nir_def *texel_value = nir_txf(
      &b, nir_imm_int(&b, 0), .texture_deref = texel,
      .dest_type = nir_type_float32);
   nir_tex_instr *texel_instr = nir_instr_as_tex(nir_def_instr(texel_value));
   texel_instr->texture_non_uniform = true;

   const glsl_type *storage_texel_type =
      glsl_image_type(GLSL_SAMPLER_DIM_BUF, false, GLSL_TYPE_FLOAT);
   nir_variable *storage_texels = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_array_type(storage_texel_type, 2, 0),
      "non_uniform_storage_texels");
   storage_texels->data.descriptor_set = 0;
   storage_texels->data.binding = 5;
   storage_texels->data.image.format = PIPE_FORMAT_R32_FLOAT;
   nir_deref_instr *storage_texel = nir_build_deref_array(
      &b, nir_build_deref_var(&b, storage_texels), index);
   nir_def *storage_texel_value = nir_image_deref_load(
      &b, 4, 32, &storage_texel->def, nir_imm_ivec4(&b, 0, 0, 0, 0),
      nir_imm_int(&b, 0), nir_imm_int(&b, 0),
      .image_dim = GLSL_SAMPLER_DIM_BUF, .format = PIPE_FORMAT_R32_FLOAT,
      .access = ACCESS_NON_UNIFORM, .dest_type = nir_type_float32);

   nir_def *input_value = NULL;
   if (stage == MESA_SHADER_FRAGMENT) {
      const glsl_type *input_type =
         glsl_image_type(GLSL_SAMPLER_DIM_SUBPASS, false, GLSL_TYPE_FLOAT);
      nir_variable *inputs = nir_variable_create(
         b.shader, nir_var_uniform, glsl_array_type(input_type, 2, 0),
         "non_uniform_inputs");
      inputs->data.descriptor_set = 0;
      inputs->data.binding = 6;
      inputs->data.index = 0;
      nir_deref_instr *input = nir_build_deref_array(
         &b, nir_build_deref_var(&b, inputs), index);
      input_value = nir_image_deref_load(
         &b, 4, 32, &input->def, nir_imm_ivec4(&b, 0, 0, 0, 0),
         nir_imm_int(&b, 0), nir_imm_int(&b, 0),
         .image_dim = GLSL_SAMPLER_DIM_SUBPASS, .format = PIPE_FORMAT_NONE,
         .access = ACCESS_NON_UNIFORM, .dest_type = nir_type_float32);
   }

   nir_def *result = nir_fadd(&b, sampled, stored);
   result = nir_fadd(&b, result, texel_value);
   result = nir_fadd(&b, result, storage_texel_value);
   if (input_value)
      result = nir_fadd(&b, result, input_value);
   result = nir_fadd(
      &b, result, nir_u2f32(&b, nir_iadd(&b, ubo_value, ssbo_value)));
   nir_store_output(&b, result, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location =
                       stage == MESA_SHADER_FRAGMENT ? FRAG_RESULT_COLOR
                                                     : VARYING_SLOT_POS);

   const uint32_t binding_count = stage == MESA_SHADER_FRAGMENT ? 7 : 6;
   struct loongvk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) +
                   binding_count * sizeof(layout->binding[0]));
   CHECK(layout != NULL, "allocate non-uniform descriptor layout fixture");
   if (!layout) {
      ralloc_free(b.shader);
      return;
   }
   layout->binding_count = binding_count;
   layout->descriptor_count = binding_count * 2;
   const VkDescriptorType types[] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
   };
   for (uint32_t i = 0; i < binding_count; ++i) {
      layout->binding[i] =
         (struct loongvk_descriptor_set_binding_layout) {
            .type = types[i],
            .stages = stage == MESA_SHADER_FRAGMENT
                         ? VK_SHADER_STAGE_FRAGMENT_BIT
                         : VK_SHADER_STAGE_VERTEX_BIT,
            .array_size = 2,
            .descriptor_index = i * 2,
            .descriptor_stride = 1,
         };
   }
   struct vk_descriptor_set_layout *set_layouts[] = {&layout->vk};
   const struct vk_shader_compile_info info = {
      .stage = stage,
      .nir = b.shader,
      .set_layout_count = 1,
      .set_layouts = set_layouts,
   };
   char error[160] = {0};
   CHECK(loongvk_lower_shader_descriptors(
            b.shader, &info, error, sizeof(error)),
         "lower every stage-legal non-uniform graphics descriptor class");
   CHECK(count_intrinsic(b.shader,
                         nir_intrinsic_read_first_invocation) >= binding_count,
         "non-uniform descriptor loops read a first active handle");

   lco_preprocess_nir(b.shader);
   struct lco_binary binary;
   const enum lco_status status =
      lco_compile_shader_nir(b.shader, NULL, &binary);
   if (status != LCO_SUCCESS)
      fprintf(stderr, "non-uniform descriptor LCO compile: %s\n", binary.error);
   CHECK(status == LCO_SUCCESS,
         "compile every stage-legal non-uniform graphics descriptor class through LCO");
   unsigned first_count = 0;
   unsigned vector_load_count = 0;
   if (status == LCO_SUCCESS) {
      for (size_t i = 0; i < binary.instruction_count; ++i) {
         first_count +=
            (binary.code[i * 2 + 1] & UINT32_C(0xffffc000)) == 0x100ec000;
         /* load_v_buff_b32 / load_v_buff_b128: the comparison stops at bit
          * 18 and therefore covers only the opcode and the fixed encoding
          * bits.  Bits [17:16] are the PJ2 per-instruction mask selector
          * (lco_disasm.c: a mask selector, not an operand), which the
          * non-uniform descriptor path legitimately sets on every access it
          * runs under a descriptor-loop region mask.  Including PJ2 in the
          * "opcode" makes this check count no loads at all. */
         const uint32_t opcode =
            binary.code[i * 2 + 1] & UINT32_C(0xfffc0000);
         vector_load_count += opcode == UINT32_C(0x29bc0000) ||
                              opcode == UINT32_C(0x29c80000);
      }
   }
   CHECK(first_count >= binding_count,
         "non-uniform descriptor loops retain firstv2s machine operations");
   if (vector_load_count < 4)
      fprintf(stderr, "vector loads=%u first=%u\n", vector_load_count,
              first_count);
   CHECK(vector_load_count >= 4,
         "non-uniform buffer and image loads retain per-lane VGPR results");
   lco_binary_finish(&binary);
   free(layout);
   ralloc_free(b.shader);
}

static void
test_inline_uniform_block(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LoongVK inline uniform block");
   nir_def *resource = nir_vulkan_resource_index(
      &b, 2, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0,
      .desc_type = nir_descriptor_type_uniform_buffer);
   nir_def *descriptor = nir_load_vulkan_descriptor(
      &b, 2, 32, resource,
      .desc_type = nir_descriptor_type_uniform_buffer);
   nir_def *value = nir_load_ubo(
      &b, 1, 32, nir_channel(&b, descriptor, 0), nir_imm_int(&b, 12),
      .align_mul = 4, .range = 4);
   nir_def *color = nir_u2f32(&b, value);
   nir_store_output(&b, nir_vec4(&b, color, color, color, color),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   struct loongvk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + sizeof(layout->binding[0]));
   CHECK(layout != NULL, "allocate inline uniform shader layout");
   if (!layout) {
      ralloc_free(b.shader);
      return;
   }
   layout->binding_count = 1;
   layout->descriptor_count = 6;
   layout->inline_uniform_size = 16;
   layout->inline_uniform_block_count = 1;
   layout->binding[0] = (struct loongvk_descriptor_set_binding_layout) {
      .type = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK,
      .stages = VK_SHADER_STAGE_FRAGMENT_BIT,
      .array_size = 1,
      .descriptor_index = 5,
      .descriptor_stride = 1,
      .inline_uniform_size = 16,
   };
   struct vk_descriptor_set_layout *set_layouts[] = {&layout->vk};
   const struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = b.shader,
      .set_layout_count = 1,
      .set_layouts = set_layouts,
   };
   char error[160] = {0};
   CHECK(loongvk_lower_shader_descriptors(
            b.shader, &info, error, sizeof(error)),
         "lower an inline uniform block through the ordinary UBO path");
   while (nir_opt_constant_folding(b.shader))
      ;
   nir_intrinsic_instr *load =
      find_intrinsic(b.shader, nir_intrinsic_load_ubo);
   CHECK(load && nir_src_is_const(load->src[0]) &&
            nir_src_as_uint(load->src[0]) ==
               loongvk_descriptor_offset(0, 5) &&
            nir_src_is_const(load->src[1]) &&
            nir_src_as_uint(load->src[1]) == 12,
         "inline uniform lowering keeps the root descriptor and byte offset");

   lco_preprocess_nir(b.shader);
   struct lco_binary binary;
   const enum lco_status status =
      lco_compile_shader_nir(b.shader, NULL, &binary);
   if (status != LCO_SUCCESS)
      fprintf(stderr, "inline uniform LCO compile: %s\n", binary.error);
   CHECK(status == LCO_SUCCESS,
         "compile an inline uniform fragment load through LCO");
   lco_binary_finish(&binary);
   free(layout);
   ralloc_free(b.shader);
}


/*
 * A realistic compute shader end to end through LCO with the driver's own
 * options: exactly the shape CTS dEQP-VK.compute.pipeline.basic.copy_ssbo*
 * compiles at vkCreateComputePipelines.  Every other test in this file is a
 * graphics stage, and the graphics path leaves cs_implicit_arg_staged false,
 * so this is the only case that exercises the compute contract the driver
 * sets: a non-zero block offset read from the kernarg pointer, which for
 * compute is also the descriptor resource root.
 *
 * The shader: read the global invocation id, load one dword from an SSBO at
 * that index, store it to a second SSBO.  That covers, in one compile:
 *   - the implicit block (grid / local size) read at the driver's offset from
 *     s[6:7],
 *   - SSBO descriptor resolution through the same s[6:7] set-pointer table,
 *   - an SSBO store selected for the compute stage.
 */
static void
test_compute_ssbo_copy_contract(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LoongVK compute ssbo copy");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   /* global_invocation_id is derived by nir_lower_compute_system_values from
    * workgroup_id / local_invocation_id / workgroup size, so building it here
    * gives the same primitives the real pipeline uses. */
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   /* get_num_groups() reads the implicit block, which is what makes this test
    * exercise the driver's cs_implicit_arg_offset.  With a STATIC workgroup
    * size, global_invocation_id alone would fold to group id (s11) times the
    * constant size plus the lane id, and the block would never be read. */
   nir_def *ngroups = nir_load_num_workgroups(&b);
   nir_def *index = nir_iadd(&b, nir_channel(&b, gid, 0),
                             nir_channel(&b, ngroups, 0));

   /* source SSBO (set 0, binding 0) and destination (set 0, binding 1) */
   nir_def *src_idx = nir_vulkan_resource_index(
      &b, 2, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0,
      .desc_type = nir_descriptor_type_storage_buffer);
   nir_def *src = nir_load_vulkan_descriptor(
      &b, 2, 32, src_idx, .desc_type = nir_descriptor_type_storage_buffer);
   nir_def *dst_idx = nir_vulkan_resource_index(
      &b, 2, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 1,
      .desc_type = nir_descriptor_type_storage_buffer);
   nir_def *dst = nir_load_vulkan_descriptor(
      &b, 2, 32, dst_idx, .desc_type = nir_descriptor_type_storage_buffer);

   /* The real shader sizes the work from the UNSIZED destination buffer:
    *   size = gl_NumWorkGroups * gl_WorkGroupSize
    *   numValuesPerInv = sb_out.values.length() / (size.x*size.y*size.z)
    * so get_ssbo_size() is on this case's critical path, not optional. */
   nir_def *dst_size = nir_get_ssbo_size(&b, 32, nir_channel(&b, dst, 0));
   nir_def *invocations = nir_imul(
      &b, nir_imul(&b, nir_channel(&b, ngroups, 0),
                   nir_channel(&b, ngroups, 1)),
      nir_channel(&b, ngroups, 2));
   nir_def *per_inv = nir_idiv(&b, dst_size, invocations);

   /* A loop, as in the CTS shader, so the sequence survives real control flow
    * instead of being one straight-line store. */
   nir_def *counter = nir_imm_int(&b, 0);
   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *at_end = nir_ige(&b, counter, per_inv);
      nir_if *done = nir_push_if(&b, at_end);
      { nir_jump(&b, nir_jump_break); }
      nir_pop_if(&b, done);

      nir_def *byte = nir_imul_imm(
         &b, nir_iadd(&b, nir_imul(&b, per_inv, index), counter), 4);
      nir_def *loaded = nir_load_ssbo(&b, 1, 32, nir_channel(&b, src, 0), byte,
                                      .align_mul = 4);
      nir_store_ssbo(&b, nir_inot(&b, loaded), nir_channel(&b, dst, 0), byte,
                     .align_mul = 4);
      counter = nir_iadd_imm(&b, counter, 1);
   }
   nir_pop_loop(&b, loop);

   /* The driver's real lowering: vulkan_resource_index / load_vulkan_descriptor
    * are driver-side intrinsics that LCO does not select, so the compute path
    * lowers them exactly as the graphics path does - with the pipeline's set
    * layouts.  Two SSBO bindings in set 0. */
   struct loongvk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + 2 * sizeof(layout->binding[0]));
   CHECK(layout != NULL, "allocate the compute set layout");
   if (!layout) {
      ralloc_free(b.shader);
      return;
   }
   layout->binding_count = 2;
   layout->descriptor_count = 2;
   layout->binding[0] = (struct loongvk_descriptor_set_binding_layout) {
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .stages = VK_SHADER_STAGE_COMPUTE_BIT,
      .array_size = 1,
      .descriptor_index = 0,
      .descriptor_stride = 1,
   };
   layout->binding[1] = (struct loongvk_descriptor_set_binding_layout) {
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .stages = VK_SHADER_STAGE_COMPUTE_BIT,
      .array_size = 1,
      .descriptor_index = 1,
      .descriptor_stride = 1,
   };
   struct vk_descriptor_set_layout *set_layouts[] = {&layout->vk};
   char error[160] = {0};
   const struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_COMPUTE,
      .nir = b.shader,
      .set_layout_count = 1,
      .set_layouts = set_layouts,
   };
   CHECK(loongvk_lower_shader_descriptors(b.shader, &info, error,
                                          sizeof(error)),
         "lower the compute descriptor intrinsics");
   while (nir_opt_constant_folding(b.shader))
      ;

   /* The driver's real compute options. */
   struct lco_compile_options options = {0};
   options.frontend.vulkan_descriptor_handles_are_indirect = true;
   options.frontend.ssbo_descriptor_indices_are_slots = false;
   options.abi.cs_implicit_arg_offset = LOONGVK_CS_IMPLICIT_ARG_OFFSET;
   options.abi.cs_implicit_arg_staged = true;

   lco_preprocess_nir(b.shader);
   struct lco_binary binary;
   const enum lco_status status =
      lco_compile_shader_nir(b.shader, &options, &binary);
   if (status != LCO_SUCCESS)
      fprintf(stderr, "compute ssbo copy compile: %s\n", binary.error);
   CHECK(status == LCO_SUCCESS,
         "a realistic compute SSBO copy compiles with the driver's options");

   /* The block must be read from the kernarg pointer at the driver's offset,
    * not from 0: that is what lets the geometry and the descriptor table share
    * one staging buffer. */
   unsigned block_loads = 0;
   if (status == LCO_SUCCESS) {
      struct lco_program program = {0};
      char sel_error[160] = {0};
      if (lco_select_program(b.shader, &options, &program, sel_error,
                             sizeof(sel_error)) == LCO_SUCCESS) {
         for (size_t blk = 0; blk < program.block_count; ++blk) {
            for (size_t n = 0; n < program.blocks[blk]->instruction_count;
                 ++n) {
               const struct lco_instr *instr =
                  program.blocks[blk]->instructions[n];
               if (instr->opcode == LCO_OPCODE_LOAD_S_FLAT_W4 &&
                   instr->srcs[0].kind == LCO_INDEX_FIXED &&
                   instr->srcs[0].reg_class == LCO_REG_SGPR &&
                   instr->srcs[0].value == LCO_ABI_CS_KERNARG_SGPR_LO &&
                   instr->srcs[2].kind == LCO_INDEX_CONSTANT &&
                   (instr->srcs[2].value == LOONGVK_CS_IMPLICIT_ARG_OFFSET ||
                    instr->srcs[2].value ==
                       LOONGVK_CS_IMPLICIT_ARG_OFFSET + 16u))
                  block_loads++;
            }
         }
         lco_program_finish(&program);
      }
   }
   CHECK(block_loads == 2,
         "the geometry block is read from s6 at the driver's offset and +16");

   if (status == LCO_SUCCESS)
      lco_binary_finish(&binary);
   free(layout);
   ralloc_free(b.shader);
}

/*
 * The SPIR-V float-control execution modes must reach rsrc1's denorm fields.
 *
 * The NIR carries float_controls_execution_mode =
 * FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32 (0x10); if nothing reads it, the
 * compute pipe keeps the hardware default (FLUSH_NONE) and denormal inputs
 * reappear in the results.
 *
 * Checked at the helper as well as at shape_rsrc1: a helper that writes the
 * field with the wrong mode satisfies the shape but produces the wrong shader.
 */
static void
test_compute_denorm_mode_translation(void)
{
   nir_shader *nir = nir_shader_create(NULL, MESA_SHADER_COMPUTE, NULL);

   /* No float controls: the hardware default, FLUSH_NONE in both widths
    * (rsrc1 0x083C2076). */
   nir->info.float_controls_execution_mode = 0;
   uint32_t mode = loongvk_denorm_mode_for_nir(nir);
   CHECK(((mode >> 18) & 0x3u) == LOONGVK_KD_DENORM_NO_FLUSH &&
            ((mode >> 20) & 0x3u) == LOONGVK_KD_DENORM_NO_FLUSH,
         "no execution mode leaves the hardware default FLUSH_NONE");

   /* DenormFlushToZero for any width flushes both fields, because the device
    * reports denormBehaviorIndependence = INDEPENDENCE_NONE: the mode is not
    * per-width, and programming only the 16/64 field leaves fp16 denormals
    * unflushed. */
   const unsigned width_bits[3] = {
      FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16,
      FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32,
      FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP64,
   };
   for (unsigned i = 0; i < 3; ++i) {
      nir->info.float_controls_execution_mode = width_bits[i];
      mode = loongvk_denorm_mode_for_nir(nir);
      CHECK(((mode >> 18) & 0x3u) == LOONGVK_KD_DENORM_FLUSH_SOURCE_OUTPUT &&
               ((mode >> 20) & 0x3u) == LOONGVK_KD_DENORM_FLUSH_SOURCE_OUTPUT,
            "a flush request for any width programs both denorm fields");
   }

   /* Nothing outside the four mode fields may be set: the mode is OR-ed into
    * the dispatch word, so a stray bit would corrupt rsrc1. */
   nir->info.float_controls_execution_mode =
      FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16 |
      FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32 |
      FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP64;
   mode = loongvk_denorm_mode_for_nir(nir);
   CHECK((mode & ~0x003FC000u) == 0u,
         "the translated mode stays inside rsrc1 bits 14:21");

   ralloc_free(nir);
}

static void
test_compute_launch_limits(void)
{
   const uint32_t max = loongvk_max_compute_workgroup_invocations();
   const uint32_t one[3] = {1, 1, 1};
   const uint32_t full[3] = {max, 1, 1};
   const uint32_t too_wide[3] = {max + 1, 1, 1};
   const uint32_t too_many[3] = {2, max / 2 + 1, 1};
   const uint32_t too_deep[3] = {1, 1, LOONGVK_MAX_COMPUTE_WORKGROUP_Z + 1};
   const uint32_t empty[3] = {0, 1, 1};

   CHECK(loongvk_compute_launch_valid(one, 0),
         "a one-invocation compute launch is valid");
   CHECK(loongvk_compute_launch_valid(full, LOONGVK_MAX_COMPUTE_SHARED_MEMORY),
         "the advertised invocation and shared-memory limits are inclusive");
   CHECK(!loongvk_compute_launch_valid(too_wide, 0),
         "a workgroup wider than the advertised X limit is rejected");
   CHECK(!loongvk_compute_launch_valid(too_many, 0),
         "a workgroup whose dimensions each fit but whose product overflows "
         "the invocation limit is rejected");
   CHECK(!loongvk_compute_launch_valid(too_deep, 0),
         "a workgroup deeper than the advertised Z limit is rejected");
   CHECK(!loongvk_compute_launch_valid(empty, 0),
         "a zero-sized workgroup is rejected");
   CHECK(!loongvk_compute_launch_valid(one,
                                       LOONGVK_MAX_COMPUTE_SHARED_MEMORY + 1),
         "a shader requesting more shared memory than the limit is rejected");
   CHECK(loongvk_lco_status_result(LCO_ERROR_OUT_OF_MEMORY) ==
            VK_ERROR_OUT_OF_HOST_MEMORY &&
            loongvk_lco_status_result(LCO_ERROR_UNSUPPORTED) ==
               VK_ERROR_FEATURE_NOT_PRESENT &&
            loongvk_lco_status_result(LCO_ERROR_UNENCODABLE) ==
               VK_ERROR_UNKNOWN,
         "OOM, unsupported and unencodable shaders map to distinct VkResults");
}

unsigned
loongvk_shader_tests(void)
{
   glsl_type_singleton_init_or_ref();
   failures = 0;
   test_compute_denorm_mode_translation();
   test_compute_ssbo_copy_contract();
   test_integer_atomic_matrix();
   test_2d_atomic_address();
   test_atomic_gates();
   test_formatted_load_store_matrix();
   test_robust_storage_images();
   test_shader_demote_lowering();
   test_storage_texel_size_scaling();
   test_ycbcr_descriptor_lowering();
   test_gather_descriptor_lowering(GLSL_SAMPLER_DIM_2D, false,
                                   GLSL_TYPE_FLOAT, false, false, false, false,
                                   false);
   test_gather_descriptor_lowering(GLSL_SAMPLER_DIM_2D, false,
                                   GLSL_TYPE_FLOAT, false, false, false, true,
                                   false);
   test_gather_descriptor_lowering(GLSL_SAMPLER_DIM_2D, true,
                                   GLSL_TYPE_FLOAT, false, false, false, false,
                                   false);
   test_gather_descriptor_lowering(GLSL_SAMPLER_DIM_CUBE, false,
                                   GLSL_TYPE_FLOAT, false, false, false, false,
                                   false);
   test_gather_descriptor_lowering(GLSL_SAMPLER_DIM_CUBE, true,
                                   GLSL_TYPE_FLOAT, false, false, false, false,
                                   false);
   test_gather_descriptor_lowering(GLSL_SAMPLER_DIM_CUBE, false,
                                   GLSL_TYPE_FLOAT, true, false, false, false,
                                   false);
   test_gather_descriptor_lowering(GLSL_SAMPLER_DIM_CUBE, true,
                                   GLSL_TYPE_FLOAT, true, false, false, false,
                                   false);
   test_gather_descriptor_lowering(GLSL_SAMPLER_DIM_CUBE, false,
                                   GLSL_TYPE_FLOAT, false, false, true, false,
                                   false);
   test_gather_descriptor_lowering(GLSL_SAMPLER_DIM_CUBE, true,
                                   GLSL_TYPE_FLOAT, false, false, true, false,
                                   false);
   test_gather_descriptor_lowering(GLSL_SAMPLER_DIM_CUBE, false,
                                   GLSL_TYPE_FLOAT, true, false, true, false,
                                   false);
   test_gather_descriptor_lowering(GLSL_SAMPLER_DIM_CUBE, true,
                                   GLSL_TYPE_FLOAT, true, false, true, false,
                                   false);
   test_gather_descriptor_lowering(GLSL_SAMPLER_DIM_2D, false,
                                   GLSL_TYPE_INT, false, false, false, false,
                                   false);
   test_gather_descriptor_lowering(GLSL_SAMPLER_DIM_2D, true,
                                   GLSL_TYPE_INT, false, false, false, false,
                                   false);
   test_gather_descriptor_lowering(GLSL_SAMPLER_DIM_2D, false,
                                   GLSL_TYPE_UINT, false, false, false, false,
                                   false);
   test_gather_descriptor_lowering(GLSL_SAMPLER_DIM_2D, true,
                                   GLSL_TYPE_UINT, false, false, false, false,
                                   false);
   test_gather_descriptor_lowering(GLSL_SAMPLER_DIM_2D, false,
                                   GLSL_TYPE_UINT, false, false, false, false,
                                   true);
   test_gather_descriptor_lowering(GLSL_SAMPLER_DIM_2D, false,
                                   GLSL_TYPE_FLOAT, false, true, false, false,
                                   false);
   test_gather_descriptor_lowering(GLSL_SAMPLER_DIM_2D, false,
                                   GLSL_TYPE_FLOAT, false, true, true, false,
                                   false);
   test_gather_descriptor_lowering(GLSL_SAMPLER_DIM_2D, false,
                                   GLSL_TYPE_FLOAT, true, false, false, false,
                                   false);
   test_gather_descriptor_lowering(GLSL_SAMPLER_DIM_2D, false,
                                   GLSL_TYPE_FLOAT, true, true, false, false,
                                   false);
   test_gather_descriptor_lowering(GLSL_SAMPLER_DIM_2D, false,
                                   GLSL_TYPE_FLOAT, true, true, true, false,
                                   false);
   test_gather_descriptor_lowering(GLSL_SAMPLER_DIM_2D, false,
                                   GLSL_TYPE_FLOAT, true, true, false, true,
                                   false);
   test_gather_descriptor_lowering(GLSL_SAMPLER_DIM_2D, true,
                                   GLSL_TYPE_FLOAT, true, false, false, false,
                                   false);
   test_gather_explicit_lod_preserved();
   test_gather_integer_explicit_lod_native();
   test_gather_bias_native_preserved();
   test_gather_bias_array_preserved();
   test_gather_unsupported_source_preserved();
   test_gather_duplicate_source_preserved();
   test_gather_invalid_result_preserved();
   test_gather_offset_bounds_preserved();
   test_dynamic_descriptor_arrays();
   test_non_uniform_descriptor_arrays(MESA_SHADER_FRAGMENT);
   test_non_uniform_descriptor_arrays(MESA_SHADER_VERTEX);
   test_inline_uniform_block();
   test_compute_launch_limits();
   glsl_type_singleton_decref();
   return failures;
}
