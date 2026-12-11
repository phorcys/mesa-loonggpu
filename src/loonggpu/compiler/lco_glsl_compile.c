/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

/* Offline GLSL -> NIR -> LCO compile check.  Compiles each stage of the
 * linked program with the reviewed LCO preprocessing and instruction
 * selection, reporting the first error per stage.  Intended for batch
 * validation against test shader corpora (piglit, CTS). */

#include "main/mtypes.h"
#include "main/shader_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_serialize.h"
#include "compiler/glsl/gl_nir.h"
#include "compiler/glsl/standalone.h"
#include "compiler/shader_enums.h"
#include "lco_offline.h"
#include "tests/lco_eval.h"
#include "util/u_math.h"
#include "lco_debug.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Mirror of the driver texture lowering: bindless-style byte offsets with a
 * 0x40-byte descriptor slot (loong_descriptor.h), matching the reviewed
 * FS_RESOURCE_ROOT image descriptor loads.  Dynamic array indices arrive as
 * texture/sampler offsets and are folded into the byte handle. */
static bool
lco_glsl_lower_texture(nir_builder *b, nir_tex_instr *tex, void *data)
{
   const int texture_deref =
      nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   const int sampler_deref =
      nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   const int texture_offset =
      nir_tex_instr_src_index(tex, nir_tex_src_texture_offset);
   if (texture_deref >= 0 || sampler_deref >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_texture_handle) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) >= 0)
      return false;

   b->cursor = nir_before_instr(&tex->instr);
   if (texture_offset >= 0) {
      nir_def *index = tex->src[texture_offset].src.ssa;
      nir_tex_instr_remove_src(tex, texture_offset);
      nir_tex_instr_add_src(
         tex, nir_tex_src_texture_handle,
         nir_imul_imm(b,
                      nir_iadd(b, nir_imm_int(b, tex->texture_index), index),
                      0x40));
   } else {
      nir_tex_instr_add_src(tex, nir_tex_src_texture_handle,
                            nir_imm_int(b, tex->texture_index * 0x40));
   }
   const int sampler_offset2 =
      nir_tex_instr_src_index(tex, nir_tex_src_sampler_offset);
   if (sampler_offset2 >= 0) {
      nir_def *index = tex->src[sampler_offset2].src.ssa;
      nir_tex_instr_remove_src(tex, sampler_offset2);
      nir_tex_instr_add_src(
         tex, nir_tex_src_sampler_handle,
         nir_imul_imm(b,
                      nir_iadd(b, nir_imm_int(b, tex->sampler_index), index),
                      0x40));
   } else {
      nir_tex_instr_add_src(tex, nir_tex_src_sampler_handle,
                            nir_imm_int(b, tex->sampler_index * 0x40));
   }
   (void)sampler_deref;
   return true;
}

/* Hand-written merge fixtures need an isolated invocation because outputs
 * can alias inputs. Generated wave fixtures use 32 lanes with disjoint
 * outputs. Each replay starts from the same 128-word input image. */
struct shape_replay {
   unsigned lanes;
   bool passed;
};

static void
replay_compute_shape(const struct lco_program *program, void *data)
{
   struct shape_replay *replay = data;
   const unsigned lanes = replay->lanes;
   const unsigned width = program->local_size[0];
   if (program->stage != MESA_SHADER_COMPUTE ||
       width * program->local_size[1] != 64 || program->local_size[2] != 1) {
      fprintf(stderr, "shape replay requires a 64-invocation XY compute workgroup\n");
      return;
   }
   uint32_t flat[LCO_ABI_CS_SSBO_DESCRIPTOR_OFFSET / 4 + 4] = {0};
   flat[LCO_ABI_VK_CS_IMPLICIT_ARG_OFFSET / 4] = 1;
   for (unsigned id = 0; id < 64; id += lanes) {
      struct lco_eval state;
      lco_eval_init(&state, 0);
      state.lanes = lanes;
      state.mask[0] = BITFIELD_MASK(lanes);
      for (unsigned lane = 0; lane < lanes; ++lane) {
         state.vgpr[0][lane] = (id + lane) % width;
         state.vgpr[1][lane] = (id + lane) / width;
      }
      state.flat = flat;
      state.flat_words = ARRAY_SIZE(flat);
      uint32_t words[128];
      for (unsigned j = 0; j < ARRAY_SIZE(words); ++j)
         words[j] = j < 64 ? (37 * j) % 213 : 0xa5a5a5a5;
      state.ssbo = words;
      state.ssbo_words = ARRAY_SIZE(words);
      if (!lco_eval_run(program, &state)) {
         fprintf(stderr, "invocation %u: %s\n", id, lco_eval_unsupported_name(&state));
         return;
      }
      if (lco_debug_enabled(LCO_DEBUG_IR))
         fprintf(stderr, "replay: first=%u lanes=%u executed=%u\n", id, lanes, state.executed_instructions);
      printf("%u", id);
      for (unsigned j = 0; j < ARRAY_SIZE(words); ++j)
         printf(" %08x", words[j]);
      putchar('\n');
   }
   replay->passed = true;
}

/* LCO_TRACE_NIR reports instruction counts at the GLSL-to-LCO boundaries. */
static void
trace_nir(const char *step, nir_shader *nir)
{
   if (!getenv("LCO_TRACE_NIR"))
      return;
   unsigned count = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block)
            ++count;
      }
   }
   fprintf(stderr, "trace %-22s %u instructions\n", step, count);
}

int
main(int argc, char **argv)
{
   static const char usage[] =
      "usage: lco_glsl_compile [--stats-json|--stats-json-memory|--coverage-json|"
      "--replay-compute-shape|--replay-compute-wave] [--asm]"
      " [--native-implicit] [--version N] <shader>...\n\n"
      "  --asm               print the final encoded LG200 instructions to stderr\n"
      "  --native-implicit   retain native implicit samples for offline comparison\n";
   if (argc < 2) {
      fputs(usage, stderr);
      return 2;
   }

   struct standalone_options options = {
      .glsl_version = 450,
      .do_link = 1,
      .frag_coord_is_sysval = true,
      /* loong Gallium max_shader_buffer_size and loongvk maxStorageBufferRange */
      .max_shader_storage_block_size = 1u << 30,
   };
   int first_file = 1;
   const bool measure_allocations = argc > 1 && !strcmp(argv[1], "--stats-json-memory");
   const bool coverage = argc > 1 && !strcmp(argv[1], "--coverage-json");
   const bool stats_json = coverage || measure_allocations || (strcmp(argv[first_file], "--stats-json") == 0);
   const bool wave = !strcmp(argv[first_file], "--replay-compute-wave");
   const bool replay = wave || !strcmp(argv[first_file], "--replay-compute-shape");
   if ((replay || stats_json) && ++first_file == argc)
      return 2;
   const bool dump_asm = !strcmp(argv[first_file], "--asm");
   if (dump_asm && ++first_file == argc)
      return 2;
   const bool native_implicit = !strcmp(argv[first_file], "--native-implicit");
   if (native_implicit && ++first_file == argc)
      return 2;
   if (strcmp(argv[first_file], "--version") == 0) {
      /* Without a file the option itself used to be compiled as one. */
      if (argc - first_file < 3) {
         fputs(usage, stderr);
         return 2;
      }
      options.glsl_version = atoi(argv[first_file + 1]);
      first_file += 2;
   }

   static struct gl_context local_ctx;
   struct gl_shader_program *program =
      standalone_compile_shader(&options, argc - first_file,
                                &argv[first_file], &local_ctx);
   bool linked = program && program->data->LinkStatus == LINKING_SUCCESS;
   for (unsigned i = 0; linked && i < program->NumShaders; ++i)
      linked = program->Shaders[i]->CompileStatus != COMPILE_FAILURE;
   if (!linked) {
      if (program)
         standalone_compiler_cleanup(program, &local_ctx);
      fprintf(stderr, "GLSL compile/link failed\n");
      return 3;
   }

   /* Also check for linker error diagnostics if link status was overwritten. */
   const char *log = program->data->InfoLog;
   if (log && (strncmp(log, "error: ", 7) == 0 || strstr(log, "\nerror: "))) {
      fprintf(stderr, "GLSL compile recorded errors:\n%s\n",
              log);
      standalone_compiler_cleanup(program, &local_ctx);
      return 3;
   }

   unsigned flags = 0;
   if (lco_env_flag("LCO_SSBO_SLOTS"))
      flags |= LCO_OFFLINE_DESCRIPTOR_SLOTS;
   if (lco_env_flag("LCO_ROBUST_SSBO"))
      flags |= LCO_OFFLINE_ROBUST_SSBO;
   if (lco_env_flag("LCO_GS_LAYER_FILTER"))
      flags |= LCO_OFFLINE_LAYER_REPLAY;
   if (native_implicit)
      flags |= LCO_OFFLINE_NATIVE_IMPLICIT;
   struct lco_compile_options lco_options = lco_offline_options(flags, false);
   lco_options.dump_ir = !dump_asm && lco_debug_enabled(LCO_DEBUG_IR);
   lco_options.dump_asm = dump_asm;
   int failures = 0;
   unsigned stages_seen = 0;
   for (unsigned stage = 0; stage < MESA_SHADER_STAGES; ++stage) {
      struct gl_linked_shader *shader = program->_LinkedShaders[stage];
      if (!shader || !shader->Program || !shader->Program->nir)
         continue;
      ++stages_seen;

      nir_shader *nir = shader->Program->nir;
      trace_nir("from-frontend", nir);
      nir->options = lco_get_nir_options(stage);
      /* A program linked with glTransformFeedbackVaryings reaches the driver
       * with this flag set (loong_create_shader_state() reads the stream-out
       * info), and the divergent-loop rewrite is gated on it: the hailstone
       * corpus case is vacuous without it.  The standalone linker has no
       * transform-feedback state, so the corpus asks for the flag explicitly. */
      if (stage == MESA_SHADER_VERTEX && lco_env_flag("LCO_XFB_VARYINGS"))
         nir->info.has_transform_feedback_varyings = true;
      /* The standalone linker runs with empty compiler options, so built-in
       * uniforms and samplers still reference variables.  Apply the
       * lowering that the GL state tracker normally runs before
       * preprocessing. */
      NIR_PASS(_, nir, gl_nir_lower_samplers, program);
      NIR_PASS(_, nir, nir_shader_tex_pass, lco_glsl_lower_texture,
               nir_metadata_control_flow, NULL);
      trace_nir("after-tex-lower", nir);
      NIR_PASS(_, nir, nir_lower_io, nir_var_uniform,
               glsl_count_attribute_slots, (nir_lower_io_options)0);
      NIR_PASS(_, nir, nir_lower_uniforms_to_ubo, false, false);
      trace_nir("after-uniforms-to-ubo", nir);
      /* The GLSL front end keeps buffer and uniform blocks as variables with
       * implicit layouts, while the Vulkan front end hands the compiler
       * explicit load_ssbo/load_ubo intrinsics.  Without this step the
       * explicit-IO lowering inside preprocessing asserts on the implicit
       * address (nir_lower_explicit_io addr_to_index, num_components == 2).
       * The GL state tracker runs the same pair after its block linking. */
      /* Var copies have to be lowered before the buffer interface lowering
       * (gl_nir_lower_buffers() asserts on a surviving copy_deref) and before
       * vars_to_ssa, which is the order the GL state tracker runs them in:
       * lowering copies afterwards asserts on a zero-length deref.  The
       * geometry path of a linked program still carries the copies; the
       * vertex path happened not to. */
      /* Diagnostic (LCO_DUMP_COPIES=1): the copy lowering asserts length > 0
       * on a deref whose type has no length, which for a geometry shader is
       * its interface arrays (the standalone link does not establish their
       * length).  Print what each copy actually touches first. */
      if (lco_debug_enabled(LCO_DEBUG_COPIES)) {
         nir_foreach_function_impl(impl, nir) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic != nir_intrinsic_copy_deref)
                     continue;
                  nir_deref_instr *dst = nir_src_as_deref(intr->src[0]);
                  nir_deref_instr *src = nir_src_as_deref(intr->src[1]);
                  fprintf(stderr,
                          "lco: copy_deref dst=%s len=%u src=%s len=%u\n",
                          glsl_get_type_name(dst->type),
                          glsl_get_length(dst->type),
                          src ? glsl_get_type_name(src->type) : "(none)",
                          src ? glsl_get_length(src->type) : 0);
               }
            }
         }
      }
      NIR_PASS(_, nir, nir_lower_var_copies);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, gl_nir_lower_buffers, program);
      trace_nir("after-lower-buffers", nir);
      if (lco_debug_enabled(LCO_DEBUG_TOOL_NIR))
         nir_print_shader(nir, stderr);
      /* LCO_DUMP_NIR_BIN: write the compile input in the format
       * lco_nir_compile reads back (layout documented in that tool).  Writing
       * it from here closes the replay loop offline: a corpus shader produces a
       * blob, and the blob reproduces the same compile without the GLSL front
       * end - which is how the driver-only shaders become reproducible too. */
      if (getenv("LCO_DUMP_NIR_BIN")) {
         FILE *bf = fopen(getenv("LCO_DUMP_NIR_BIN"), "ab");
         struct blob serialized;
         blob_init(&serialized);
         nir_serialize(&serialized, nir, false);
         const uint32_t header[] = {
            util_cpu_to_le32((uint32_t)stage),
            util_cpu_to_le32((uint32_t)serialized.size),
            util_cpu_to_le32(flags),
         };
         bool written = bf && !serialized.out_of_memory && serialized.size <= UINT32_MAX &&
                        fwrite("LCONIR02", 1, 8, bf) == 8 &&
                        fwrite(header, sizeof(header), 1, bf) == 1 &&
                        fwrite(serialized.data, 1, serialized.size, bf) == serialized.size;
         if (bf && fclose(bf))
            written = false;
         blob_finish(&serialized);
         if (!written) {
            fprintf(stderr, "could not write NIR capture for stage %u\n", stage);
            ++failures;
         }
      }
      struct shape_replay replay_state = {.lanes = wave ? 32 : 1};
      struct lco_compile_stats stats = {
         .stream = stats_json ? stdout : NULL, .measure_allocations = measure_allocations,
         .collect_coverage = coverage,
         .observe_packed = replay ? replay_compute_shape : NULL,
         .observer_data = &replay_state,
      };
      lco_options.stats = stats_json || replay ? &stats : NULL;
      struct lco_binary binary;
      enum lco_status status =
         lco_preprocess_and_compile_nir(nir, &lco_options, &binary);
      FILE *summary = stats_json || replay ? stderr : stdout;
      const char *status_name =
         status == LCO_SUCCESS        ? "ok"
         : status == LCO_ERROR_INVALID_ARGUMENT ? "invalid-argument"
         : status == LCO_ERROR_INVALID_IR ? "invalid-ir"
         : status == LCO_ERROR_UNSUPPORTED ? "unsupported"
         : status == LCO_ERROR_UNENCODABLE ? "unencodable"
         : status == LCO_ERROR_OUT_OF_MEMORY ? "out-of-memory"
         : status == LCO_ERROR_CANCELLED ? "cancelled"
         : status == LCO_ERROR_ATTEMPT_LIMIT ? "attempt-limit"
                                             : "unknown";
      if (status == LCO_SUCCESS) {
         if (replay)
            failures += !replay_state.passed;
         else if (!stats_json)
            fprintf(summary, "%s: ok (%zu instructions, %u SGPR, %u VGPR)\n",
                    mesa_shader_stage_name((mesa_shader_stage)stage), binary.instruction_count,
                    binary.info.num_sgprs, binary.info.num_vgprs);
         /* Diagnostic (LCO_GLSL_INFO=1): the shader-info fields the host keys
          * its layer routing on.  The layered render_different_content shape
          * writes gl_Layer from a loop counter; if layer_is_constant came back
          * true the host would take the constant-layer route and every
          * primitive would land in one array layer, which is what its empty
          * images look like.  Printing it here makes that reproducible without
          * a device. */
         if (getenv("LCO_GLSL_INFO"))
            fprintf(stderr,
                    "  info writes_layer=%d layer_is_constant=%d "
                    "layer_constant=%u writes_pos=%d writes_point_size=%d "
                    "declared=%u emit_sites=%u uniform_emit=%d varyings=%u "
                    "invocations=%u out_prim=%u\n",
                    (int)binary.info.writes_layer,
                    (int)binary.info.layer_is_constant,
                    (unsigned)binary.info.layer_constant,
                    (int)binary.info.writes_position,
                    (int)binary.info.writes_point_size,
                    (unsigned)binary.info.gs_output_vertices,
                    (unsigned)binary.info.gs_emit_sites,
                    (int)binary.info.gs_uniform_emit,
                    (unsigned)util_bitcount64(
                       binary.info.varying_outputs.slots),
                    (unsigned)binary.info.gs_invocations,
                    (unsigned)binary.info.gs_output_primitive);
      } else {
         fprintf(summary, "%s: %s: %s\n", mesa_shader_stage_name((mesa_shader_stage)stage),
                 status_name, binary.error);
         ++failures;
      }
      lco_binary_finish(&binary);
   }

   standalone_compiler_cleanup(program, &local_ctx);
   if (!stages_seen) {
      fprintf(stderr, "GLSL compile/link failed\n");
      return 3;
   }
   return failures ? 1 : 0;
}
