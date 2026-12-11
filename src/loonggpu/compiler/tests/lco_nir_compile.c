/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Recompile a dumped NIR blob offline.
 *
 * The driver-only shaders (llama.cpp's matmul, ...) cannot be compiled without
 * a device: loongvk builds the NIR from SPIR-V with capabilities taken from the
 * physical device, and its lowering runs in the pipeline-creation path.  So the
 * only way to look at such a shader was to run the application again, 2-3
 * minutes per round and, while a shader is being debugged, with the GPU in the
 * line of fire.
 *
 * LOONGVK_DUMP_NIR_BIN=/path writes the compile input itself - the serialized
 * NIR, right before lco_compile_shader_nir - and this tool reads that file back
 * and recompiles it here, with the whole LCO dump surface (LCO_DUMP=ir, the
 * spill statistics, the retry log) available.  The rewrite under test is then
 * compiled in milliseconds, on the CPU, as often as needed.
 *
 * Format of the dump, little-endian:
 *
 *     "LCONIR01"  8 bytes, so a text dump or a truncated file is refused
 *     stage       u32 (mesa_shader_stage)
 *     length      u32, bytes of the following blob
 *     blob        nir_serialize() output
 *
 * LCONIR02 adds a u32 standalone option word between length and blob.
 * Each record carries its own header and version.
 *
 * Usage:
 *     lco_nir_compile <dump.bin>            list every shader and its cost
 *     lco_nir_compile <dump.bin> <index>    compile one, printing its IR and
 *                                          the binary's own numbers
 */

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_serialize.h"
#include "compiler/shader_info.h"
#include "loonggpu/compiler/lco_offline.h"
#include "util/blob.h"
#include "util/ralloc.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LCO_NIR_DUMP_MAGIC "LCONIR01"
#define LCO_NIR_DUMP_MAGIC_LEN 8u

static uint32_t
read_u32(const uint8_t *p)
{
   return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
          ((uint32_t)p[3] << 24);
}

static const char *
status_name(enum lco_status status)
{
   switch (status) {
   case LCO_SUCCESS:
      return "ok";
   case LCO_ERROR_INVALID_ARGUMENT:
      return "invalid-argument";
   case LCO_ERROR_INVALID_IR:
      return "invalid-ir";
   case LCO_ERROR_UNSUPPORTED:
      return "unsupported";
   case LCO_ERROR_ATTEMPT_LIMIT:
      return "attempt-limit";
   case LCO_ERROR_CANCELLED:
      return "cancelled";
   case LCO_ERROR_UNENCODABLE:
      return "unencodable";
   case LCO_ERROR_OUT_OF_MEMORY:
      return "out-of-memory";
   default:
      return "unknown";
   }
}

int
main(int argc, char **argv)
{
   const bool measure_allocations = argc > 1 && !strcmp(argv[1], "--stats-json-memory");
   const bool coverage = argc > 1 && !strcmp(argv[1], "--coverage-json");
   const bool stats_json = coverage || measure_allocations || (argc > 1 && !strcmp(argv[1], "--stats-json"));
   const int first = stats_json ? 2 : 1;
   if (argc <= first) {
      fprintf(stderr, "usage: %s [--stats-json|--stats-json-memory|--coverage-json] <dump.bin> [index]\n", argv[0]);
      return 2;
   }
   const char *path = argv[first];
   const bool print_only = argc > first + 1 && !strcmp(argv[first + 1], "print");
   const int index_arg = first + (print_only ? 2 : 1);
   const int wanted = argc > index_arg ? atoi(argv[index_arg]) : -1;
   if (stats_json && print_only)
      return 2;
   FILE *file = fopen(path, "rb");
   if (!file) {
      fprintf(stderr, "%s: cannot open '%s'\n", argv[0], path);
      return 2;
   }
   /* nir_deserialize rebuilds glsl_type objects, which live in the singleton
    * cache: without this the process asserts in glsl_array_type. */
   glsl_type_singleton_init_or_ref();

   /* The magic is written per record, not once: a file that several shaders
    * were appended to has to be walkable record by record, and a single leading
    * magic only worked for the one-shader captures the format started with. */

   unsigned index = 0, compiled = 0, failed = 0;
   for (;;) {
      uint8_t header[LCO_NIR_DUMP_MAGIC_LEN + 8];
      const size_t got = fread(header, 1, sizeof(header), file);
      if (got == 0)
         break;
      if (got != sizeof(header)) {
         fprintf(stderr, "%s: truncated header at shader %u\n", argv[0], index);
         fclose(file);
         return 2;
      }
      const bool legacy = memcmp(header, LCO_NIR_DUMP_MAGIC, LCO_NIR_DUMP_MAGIC_LEN) == 0;
      if (!legacy && memcmp(header, "LCONIR02", LCO_NIR_DUMP_MAGIC_LEN) != 0) {
         fprintf(stderr, "%s: record %u has an unknown NIR capture version\n", argv[0], index);
         fclose(file);
         return 2;
      }
      const unsigned stage = read_u32(header + LCO_NIR_DUMP_MAGIC_LEN);
      const uint32_t length = read_u32(header + LCO_NIR_DUMP_MAGIC_LEN + 4);
      uint8_t flags[4] = {0};
      if (stage >= MESA_SHADER_STAGES ||
          (!legacy && fread(flags, 1, sizeof(flags), file) != sizeof(flags)) ||
          (read_u32(flags) & ~LCO_OFFLINE_OPTIONS)) {
         fprintf(stderr, "%s: invalid capture options or stage at record %u\n", argv[0], index);
         fclose(file);
         return 2;
      }
      uint8_t *blob = malloc(length ? length : 1u);
      if (!blob || fread(blob, 1, length, file) != length) {
         fprintf(stderr, "%s: truncated blob at shader %u\n", argv[0], index);
         free(blob);
         fclose(file);
         return 2;
      }
      if (wanted >= 0 && (unsigned)wanted != index) {
         free(blob);
         ++index;
         continue;
      }

      const mesa_shader_stage shader_stage =
         (mesa_shader_stage)stage;
      void *mem_ctx = ralloc_context(NULL);
      struct blob_reader reader;
      blob_reader_init(&reader, blob, length);
      nir_shader *nir =
         nir_deserialize(mem_ctx, lco_get_nir_options(shader_stage), &reader);
      free(blob);
      if (!nir || reader.overrun || nir->info.stage != shader_stage) {
         fprintf(stderr, "shader %u: nir_deserialize failed\n", index);
         ralloc_free(mem_ctx);
         ++index;
         ++failed;
         continue;
      }
      /* The blob carries the shader's own stage; the options have to match it,
       * because a compute shader with the wrong options is refused by the
       * selectors that read them. */
      nir->options = lco_get_nir_options(nir->info.stage);

      if (print_only) {
         fprintf(stdout, "==== shader %u stage %u ====\n", index, stage);
         nir_print_shader(nir, stdout);
         ralloc_free(mem_ctx);
         ++compiled;
         ++index;
         continue;
      }
      struct lco_compile_options options = lco_offline_options(read_u32(flags), legacy);
      options.dump_ir = getenv("LCO_DUMP") != NULL;
      struct lco_compile_stats stats = {
         .stream = stdout, .measure_allocations = measure_allocations,
         .collect_coverage = coverage,
      };
      options.stats = stats_json ? &stats : NULL;
      struct lco_binary binary = {0};
      const bool listing = wanted < 0 && !stats_json;
      enum lco_status status = LCO_SUCCESS;
      if (!listing)
         status = lco_preprocess_and_compile_nir(nir, &options, &binary);
      else if (!lco_preprocess_nir_gradients(nir, !options.native_implicit_gradients)) {
         status = LCO_ERROR_INVALID_IR;
         snprintf(binary.error, sizeof(binary.error), "NIR legalization did not converge");
      }
      if (stats_json) {
         failed += status != LCO_SUCCESS;
      } else if (listing && status == LCO_SUCCESS) {
         /* The listing pass only needs the shader's shape: printing the IR of
          * every shader in a llama-bench dump would bury the one being
          * investigated. */
         unsigned instructions = 0;
         nir_function_impl *entry = nir_shader_get_entrypoint(nir);
         nir_foreach_block(block, entry) {
            nir_foreach_instr(instr, block)
               ++instructions;
         }
         printf("shader %u: stage=%s nir_instrs=%u name=%s\n", index,
                mesa_shader_stage_name(nir->info.stage), instructions,
                nir->info.name ? nir->info.name : "?");
      } else if (status == LCO_SUCCESS) {
         printf("shader %u: %s (%zu instructions, %u SGPR, %u VGPR, "
                "%u bytes of code)\n",
                index, status_name(status), binary.instruction_count,
                (unsigned)binary.info.num_sgprs,
                (unsigned)binary.info.num_vgprs,
                (unsigned)binary.info.binary_size);
      } else {
         printf("shader %u: %s%s%s\n", index, status_name(status),
                binary.error[0] ? " " : "", binary.error);
         ++failed;
      }
      lco_binary_finish(&binary);
      ralloc_free(mem_ctx);
      ++compiled;
      ++index;
      if (wanted >= 0)
         break;
   }
   fclose(file);
   glsl_type_singleton_decref();
   if (wanted >= 0 && compiled == 0) {
      fprintf(stderr, "%s: no shader %d in '%s'\n", argv[0], wanted, path);
      return 2;
   }
   return failed ? 1 : 0;
}
