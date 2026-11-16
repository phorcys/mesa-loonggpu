/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

/* P3-4: the compiler has to be usable from several threads at once.  Vulkan
 * creates pipelines from application threads without a driver-wide lock, so the
 * only thing that may serialize two compiles is a lock on the object they share.
 *
 * This test compiles a fixed set of shaders once on the calling thread, records
 * the exact bytes, and then has four threads compile the same set repeatedly
 * against those bytes.  A shared mutable table inside the compiler - a cached
 * option read, a static scratch buffer, a lazily built index - shows up as a
 * byte difference or a crash here rather than as a wrong image in the field.
 * The shaders differ from one another so a thread that leaks one compilation's
 * state into the next cannot stay hidden behind identical inputs. */

#include "lco_compiler.h"
#include "lco_flags.h"
#include "lco_nir_internal.h"

#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lco_test_util.h"
#include "lco_test_shared.h"

#define CONCURRENCY_SHADERS 8
#define CONCURRENCY_THREADS 4

struct concurrency_reference {
   uint32_t *code;
   size_t dwords;
   enum lco_status status;
};

static struct concurrency_reference references[CONCURRENCY_SHADERS];

/* Each shader differs in its constants and in the shape of the arithmetic, so
 * two compilations that share state produce recognisably different bytes. */
static nir_shader *
concurrency_shader(unsigned index)
{
   if (index < 2) {
      nir_builder gs = nir_builder_init_simple_shader(
         MESA_SHADER_GEOMETRY, &lco_nir_options, "GS concurrency");
      gs.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
      gs.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
      gs.shader->info.gs.vertices_in = 1;
      gs.shader->info.gs.vertices_out = 1;
      gs.shader->info.gs.invocations = 1;
      gs.shader->info.gs.active_stream_mask = 1;
      nir_store_output(&gs, nir_imm_vec4(&gs, 0, 0, 0, 1),
                       nir_imm_int(&gs, 0), .write_mask = 0xf,
                       .io_semantics.location = VARYING_SLOT_POS);
      if (index)
         nir_store_output(&gs, nir_imm_int(&gs, 1), nir_imm_int(&gs, 0),
                          .write_mask = 1, .io_semantics.location = VARYING_SLOT_LAYER);
      nir_emit_vertex(&gs, 0);
      nir_end_primitive(&gs, 0);
      nir_shader_gather_info(gs.shader, gs.impl);
      return gs.shader;
   }
   if (index == 2) {
      nir_builder cs = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &lco_nir_options, "CS concurrency");
      cs.shader->info.workgroup_size[0] = 1;
      cs.shader->info.workgroup_size[1] = 1;
      cs.shader->info.workgroup_size[2] = 1;
      return cs.shader;
   }
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "concurrency");
   nir_def *value =
      nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                     .io_semantics.location = VARYING_SLOT_VAR0);
   for (unsigned i = 0; i <= index; ++i) {
      value = nir_fadd(&b, value, nir_imm_float(&b, 1.0f + (float)i));
      value = nir_fmul(&b, value, nir_imm_float(&b, 0.5f + (float)index));
   }
   nir_store_output(&b, value, nir_imm_int(&b, 0), .write_mask = 0xf,
                   .src_type = nir_type_float32,
                   .io_semantics.location = FRAG_RESULT_DATA0);
   return b.shader;
}

static void
concurrency_compile(unsigned index, struct lco_binary *binary)
{
   nir_shader *shader = concurrency_shader(index);
   memset(binary, 0, sizeof(*binary));
   const struct lco_compile_options options = { .validate_ir = true };
   (void)lco_compile_shader_nir(shader, &options, binary);
   ralloc_free(shader);
}

static void *
concurrency_worker(void *arg)
{
   const unsigned seed = (unsigned)(uintptr_t)arg;
   for (unsigned round = 0; round < 4; ++round) {
      for (unsigned i = 0; i < CONCURRENCY_SHADERS; ++i) {
         const unsigned index = (i + seed + round) % CONCURRENCY_SHADERS;
         struct lco_binary binary;
         concurrency_compile(index, &binary);
         const struct concurrency_reference *reference = &references[index];
         expect(binary.status == reference->status,
                "a concurrent compile reaches the same status");
         expect(binary.code && binary.code_size == reference->dwords * 4,
                "a concurrent compile returns the full binary");
         if (binary.status == reference->status && reference->code &&
             binary.code && binary.code_size == reference->dwords * 4)
            expect(memcmp(binary.code, reference->code,
                          reference->dwords * 4) == 0,
                   "a concurrent compile produces the same bytes");
         lco_binary_finish(&binary);
      }
   }
   return NULL;
}

void
test_compiler_concurrent_compiles(void)
{
   for (unsigned i = 0; i < CONCURRENCY_SHADERS; ++i) {
      struct lco_binary binary;
      concurrency_compile(i, &binary);
      references[i].status = binary.status;
      references[i].dwords = binary.code_size / 4;
      references[i].code = NULL;
      if (binary.status == LCO_SUCCESS && binary.code_size) {
         references[i].code = malloc(binary.code_size);
         expect(references[i].code != NULL, "save the serial binary");
         if (references[i].code)
            memcpy(references[i].code, binary.code, binary.code_size);
      }
      expect(binary.status == LCO_SUCCESS, "the reference compile succeeds");
      lco_binary_finish(&binary);
   }

   pthread_t threads[CONCURRENCY_THREADS];
   for (unsigned t = 0; t < CONCURRENCY_THREADS; ++t)
      expect(pthread_create(&threads[t], NULL, concurrency_worker,
                            (void *)(uintptr_t)t) == 0,
             "the concurrency worker starts");
   for (unsigned t = 0; t < CONCURRENCY_THREADS; ++t)
      pthread_join(threads[t], NULL);

   for (unsigned i = 0; i < CONCURRENCY_SHADERS; ++i)
      free(references[i].code);
}
