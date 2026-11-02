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
#include "compiler/glsl/gl_nir.h"
#include "compiler/glsl/standalone.h"
#include "compiler/shader_enums.h"
#include "lco_compile.h"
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

int
main(int argc, char **argv)
{
   if (argc < 2) {
      fprintf(stderr,
              "usage: lco_glsl_compile [--version N] <file.vert|file.frag|...>\n");
      return 2;
   }

   struct standalone_options options = {
      .glsl_version = 450,
      .do_link = 1,
   };
   int first_file = 1;
   if (strcmp(argv[1], "--version") == 0) {
      /* Without a file the option itself used to be compiled as one. */
      if (argc < 4) {
         fprintf(stderr,
                 "usage: lco_glsl_compile [--version N] "
                 "<file.vert|file.frag|...>\n");
         return 2;
      }
      options.glsl_version = atoi(argv[2]);
      first_file = 3;
   }

   static struct gl_context local_ctx;
   struct gl_shader_program *program =
      standalone_compile_shader(&options, argc - first_file,
                                &argv[first_file], &local_ctx);
   if (!program) {
      fprintf(stderr, "GLSL compile/link failed\n");
      return 3;
   }

   /* A compute shader needs the same options the Vulkan frontend passes:
    * without cs_implicit_arg_staged the num-workgroups / workgroup-size
    * selectors refuse ("the driver has not staged" the block), so every
    * real compute shader would report unsupported.  Mirroring them lets this
    * tool validate the compute path the driver actually compiles. */
   const struct lco_compile_options lco_options = {
      .validate_ir = true,
      .dump_ir = lco_debug_enabled(LCO_DEBUG_IR),
      .frontend.vulkan_descriptor_handles_are_indirect = true,
      /* The standalone GLSL front end hands the compiler a *binding number*
       * while the GL state tracker hands it a byte offset: a shader with
       * binding 1 is a constant 1 here and 16 through the driver, and the
       * selector's offset check rejects 1 ("SSBO descriptor exceeds the
       * aligned 20-bit root offset").  LCO_SSBO_SLOTS=1 selects the Vulkan
       * convention instead (the slot is mapped through lco_ssbo_descriptor_offset,
       * exactly as loongvk_shader.c compiles it), which is what a compute
       * corpus with more than one binding needs. */
      .frontend.ssbo_descriptor_indices_are_slots =
         lco_env_flag("LCO_SSBO_SLOTS"),
      .frontend.ubo_descriptor_indices_are_slots =
         lco_env_flag("LCO_SSBO_SLOTS"),
      .abi.cs_implicit_arg_offset = 0x50u,
      .abi.cs_implicit_arg_staged = true,
      .target.robust_ssbo_access = lco_env_flag("LCO_ROBUST_SSBO"),
      /* Mirror the Vulkan frontend's constant-root layout so the builtins
       * that read it (gl_ViewIndex, the per-layer replay filter behind
       * gl_Layer and the geometry keep-guard) compile offline too.
       * LCO_GS_LAYER_FILTER=1 asks the geometry stage for the per-layer
       * replay keep-guard, exactly like loongvk_shader.c does for a
       * geometry stage. */
      .abi.draw_params_offset = LCO_ABI_DRAW_PARAMS_OFFSET,
      .frontend.gs_layer_replay = lco_env_flag("LCO_GS_LAYER_FILTER"),
   };
   int failures = 0;
   unsigned stages_seen = 0;
   for (unsigned stage = 0; stage < MESA_SHADER_STAGES; ++stage) {
      struct gl_linked_shader *shader = program->_LinkedShaders[stage];
      if (!shader || !shader->Program || !shader->Program->nir)
         continue;
      ++stages_seen;

      nir_shader *nir = shader->Program->nir;
      nir->options = &lco_nir_options;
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
      NIR_PASS(_, nir, nir_lower_io, nir_var_uniform,
               glsl_count_attribute_slots, (nir_lower_io_options)0);
      NIR_PASS(_, nir, nir_lower_uniforms_to_ubo, false, false);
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
                          "loong: copy_deref dst=%s len=%u src=%s len=%u\n",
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
      if (lco_debug_enabled(LCO_DEBUG_TOOL_NIR))
         nir_print_shader(nir, stderr);
      lco_preprocess_nir(nir);
      struct lco_binary binary;
      enum lco_status status =
         lco_compile_shader_nir(nir, &lco_options, &binary);
      const char *status_name =
         status == LCO_SUCCESS        ? "ok"
         : status == LCO_ERROR_INVALID_ARGUMENT ? "invalid-argument"
         : status == LCO_ERROR_INVALID_IR ? "invalid-ir"
         : status == LCO_ERROR_UNSUPPORTED ? "unsupported"
         : status == LCO_ERROR_UNENCODABLE ? "unencodable"
         : status == LCO_ERROR_OUT_OF_MEMORY ? "out-of-memory"
                                             : "unknown";
      printf("%s: %s", mesa_shader_stage_name((mesa_shader_stage)stage),
             status_name);
      if (status == LCO_SUCCESS) {
         printf(" (%u instructions, %u SGPR, %u VGPR)\n",
                (unsigned)binary.instruction_count,
                (unsigned)binary.info.num_sgprs,
                (unsigned)binary.info.num_vgprs);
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
                    "declared=%u emit_sites=%u dynamic_emit=%d varyings=%u "
                    "invocations=%u out_prim=%u\n",
                    (int)binary.info.writes_layer,
                    (int)binary.info.layer_is_constant,
                    (unsigned)binary.info.layer_constant,
                    (int)binary.info.writes_position,
                    (int)binary.info.writes_point_size,
                    (unsigned)binary.info.gs_output_vertices,
                    (unsigned)binary.info.gs_emit_sites,
                    (int)binary.info.gs_dynamic_emit,
                    (unsigned)util_bitcount64(
                       binary.info.varying_outputs.slots),
                    (unsigned)binary.info.gs_invocations,
                    (unsigned)binary.info.gs_output_primitive);
      } else {
         printf(": %s\n", binary.error);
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
