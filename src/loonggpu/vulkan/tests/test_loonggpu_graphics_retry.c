/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include "compiler/nir/nir_builder.h"
#include "loonggpu_shader.h"
#include "lco_compile.h"
#include "lco_alloc.h"
#include "lco_stats.h"
#include "util/os_file.h"

#include <assert.h>
#include <limits.h>
#include <string.h>
#include <stdlib.h>

static nir_shader *
build_checks(unsigned terms)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
      lco_get_nir_options(MESA_SHADER_FRAGMENT), "uniform range checks");
   nir_def *all = nir_imm_true(&b);
   for (unsigned i = 0; i < terms; ++i) {
      unsigned offset = 4096 + i * 4;
      nir_def *v = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0x40),
                                nir_imm_int(&b, offset), .align_mul = 4,
                                .range_base = offset, .range = 4);
      nir_def *difference = nir_fadd_imm(&b, v, -(float)(i + 1));
      nir_def *match = nir_flt(&b, nir_fabs(&b, difference), nir_imm_float(&b, i % 2 ? 0.5f : 0.25f));
      all = nir_iand(&b, all, match);
   }
   nir_def *color = nir_replicate(&b, nir_b2f32(&b, all), 4);
   nir_store_output(&b, color, nir_imm_int(&b, 0), .write_mask = 15,
                    .src_type = nir_type_float32, .io_semantics.location = FRAG_RESULT_COLOR);
   assert(lco_preprocess_vulkan_nir(b.shader, false));
   return b.shader;
}

struct cancellation {
   unsigned polls, allowed;
};

static bool
cancel_after_first_compile(void *data)
{
   struct cancellation *cancel = data;
   return ++cancel->polls > cancel->allowed;
}

static void
test_vertex_pressure(const char *path, bool needs_scratch)
{
   size_t bytes;
   void *words = os_read_file(path, &bytes);
   assert(words && bytes && bytes % sizeof(uint32_t) == 0);
   const struct loonggpu_graphics_stage vertex = {
      .spirv = words, .word_count = bytes / sizeof(uint32_t), .entrypoint = "main",
   };
   const struct loonggpu_descriptor_binding ssbo = {
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .count = 1, .stages = VK_SHADER_STAGE_VERTEX_BIT,
   };
   const struct loonggpu_shader_layout layout = {
      .set_count = 1, .binding_count = {1}, .bindings = {&ssbo},
   };
   struct loonggpu_shader_binary vs, fs;
   struct loonggpu_compile_result result = loonggpu_shader_link_compile(
      &vertex, NULL, NULL, NULL, 0, NULL, true, false, false, false, LOONGGPU_DEPTH_QUERY_NONE, MESA_PRIM_TRIANGLES, false, false,
      &layout, NULL, 0, 0, &vs, &fs, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL);
   if (needs_scratch) {
      assert(result.shader_stage == MESA_SHADER_VERTEX);
      assert(result.status != LCO_SUCCESS && result.reason == LCO_FAILURE_VGPR_EXHAUSTED);
      assert(!vs.code && !vs.code_size && !fs.code && !fs.code_size);
   } else {
      assert(result.status == LCO_SUCCESS && vs.code && vs.code_size && fs.code && fs.code_size);
      free(vs.code);
      free(fs.code);
   }
   free(words);
}

int
main(int argc, char **argv)
{
   glsl_type_singleton_init_or_ref();
   const unsigned samples[] = {1, 1, 4, 4};
   const uint32_t masks[] = {0, 1, 5, 15};
   for (unsigned i = 0; i < ARRAY_SIZE(samples); i++) {
      struct loonggpu_shader_binary capture = {0};
      assert(loonggpu_compile_depth_only_fs(samples[i], masks[i], &capture).status == LCO_SUCCESS);
      assert(capture.info.exports_coverage && capture.info.export_channels == 1);
      assert(!capture.info.fragment_output_slots && !capture.info.uses_ssbo);
      free(capture.code);
   }
   if (argc == 3) {
      test_vertex_pressure(argv[1], false);
      test_vertex_pressure(argv[2], true);
      glsl_type_singleton_decref();
      return 0;
   }
   assert(argc == 1);
   /* Alternating bounds retain independent comparisons. The large static
    * offsets leave enough scalar UBO checks for the driver's compact loop. */
   nir_shader *shader = build_checks(1152);
   struct lco_compile_stats stats = {0};
   struct cancellation cancel = {.allowed = UINT_MAX};
   struct lco_compile_options options = {
      .target = LCO_LG200_TARGET_INIT,
      .frontend.vulkan_descriptor_handles_are_indirect = true,
      .stats = &stats,
      .is_cancelled = cancel_after_first_compile,
      .cancel_data = &cancel,
   };
   nir_shader *copy = nir_shader_clone(NULL, shader);
   struct lco_binary direct = {0};
   assert(lco_compile_shader_nir(copy, &options, &direct) != LCO_SUCCESS);
   assert(direct.failure == LCO_FAILURE_SHADER_CODE_SIZE);
   const unsigned first_units = stats.work_units;
   const unsigned first_polls = cancel.polls;
   assert(first_units && first_polls);
   lco_binary_finish(&direct);
   ralloc_free(copy);

   lco_alloc_accounting(true);
   const size_t live = lco_alloc_live_blocks();
   struct loonggpu_shader_binary reference = {0};
   for (unsigned run = 0; run < 4; ++run) {
      struct loonggpu_shader_binary binary;
      cancel.polls = 0;
      cancel.allowed = run == 2 ? first_polls : UINT_MAX;
      options.attempt_limit = run == 1 ? first_units : 0;
      struct loonggpu_compile_result result = loonggpu_compile_nir(shader, &options, &binary);
      assert(result.shader_stage == MESA_SHADER_FRAGMENT);
      assert(lco_alloc_live_blocks() == live);
      assert(!shader->constant_data_size);
      if (run == 1 || run == 2) {
         assert(result.status == (run == 1 ? LCO_ERROR_ATTEMPT_LIMIT : LCO_ERROR_CANCELLED));
         assert(result.reason == (run == 1 ? LCO_FAILURE_ATTEMPT_LIMIT : LCO_FAILURE_CANCELLED));
         assert(!binary.code && !binary.code_size && !binary.constant_size);
         assert(stats.work_units == first_units);
         if (run == 2)
            assert(cancel.polls == first_polls + 1);
      } else {
         assert(result.status == LCO_SUCCESS && stats.work_units > first_units);
         assert(binary.code && binary.code_size && binary.code_size <= UINT16_MAX);
         assert(binary.constant_size && binary.constant_size % 8 == 0);
         if (run == 0) {
            reference = binary;
         } else {
            assert(binary.code_size == reference.code_size &&
                   binary.constant_size == reference.constant_size);
            assert(!memcmp(binary.code, reference.code, binary.code_size + binary.constant_size));
            free(binary.code);
         }
      }
   }
   free(reference.code);
   lco_alloc_accounting(false);
   ralloc_free(shader);
   glsl_type_singleton_decref();
   return 0;
}
