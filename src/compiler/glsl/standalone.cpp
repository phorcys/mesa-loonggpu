/*
 * Copyright © 2008, 2009 Intel Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */
#include <getopt.h>

/** @file standalone.cpp
 *
 * Standalone compiler helper lib.  Used by standalone glsl_compiler and
 * also available to drivers to implement their own standalone compiler
 * with driver backend.
 */

#include "ast.h"
#include "glsl_parser_extras.h"
#include "ir_optimization.h"
#include "standalone_scaffolding.h"
#include "standalone.h"
#include "util/set.h"
#include "gl_nir_linker.h"
#include "glsl_parser_extras.h"
#include "builtin_functions.h"
#include "linker_util.h"
#include "main/mtypes.h"
#include "program/program.h"
#include "nir_shader_compiler_options.h"
#include "pipe/p_screen.h"

static const struct standalone_options *options;

static const struct nir_shader_compiler_options nir_vs_options = { 0 };
static const struct nir_shader_compiler_options nir_tcs_options = { 0 };
static const struct nir_shader_compiler_options nir_tes_options = { 0 };
static const struct nir_shader_compiler_options nir_gs_options = { 0 };
static const struct nir_shader_compiler_options nir_fs_options = { 0 };
static const struct nir_shader_compiler_options nir_cs_options = { 0 };

static void
initialize_context(struct gl_context *ctx, gl_api api)
{
   initialize_context_to_defaults(ctx, api);
   _mesa_glsl_builtin_functions_init_or_ref();

   ctx->Version = 450;

   /* Every stage that can be linked needs an options block: gl_nir_link_glsl()
    * inlines functions, and nir_functions.c dereferences shader->options
    * unconditionally, so a stage without one crashes the standalone
    * compiler. */
   ctx->screen->nir_options[MESA_SHADER_VERTEX] = &nir_vs_options;
   ctx->screen->nir_options[MESA_SHADER_TESS_CTRL] = &nir_tcs_options;
   ctx->screen->nir_options[MESA_SHADER_TESS_EVAL] = &nir_tes_options;
   ctx->screen->nir_options[MESA_SHADER_GEOMETRY] = &nir_gs_options;
   ctx->screen->nir_options[MESA_SHADER_FRAGMENT] = &nir_fs_options;
   ctx->screen->nir_options[MESA_SHADER_COMPUTE] = &nir_cs_options;


   /* The standalone compiler needs to claim support for almost
    * everything in order to compile the built-in functions.
    */
   /* Advertise up to GLSL 4.60 regardless of the command-line default so
    * shaders carry their own #version; the API profile is chosen from the
    * command-line version (CORE above 130, COMPAT below). */
   ctx->Const.GLSLVersion = 460;
   ctx->Const.GLSLFragCoordIsSysVal = options->frag_coord_is_sysval;
   ctx->Extensions.ARB_ES3_compatibility = true;
   ctx->Extensions.ARB_ES3_1_compatibility = true;
   ctx->Extensions.ARB_ES3_2_compatibility = true;

   /* Claim the GLSL-relevant extensions the offline compiler is expected to
    * accept. */
#define ENABLE_GL_EXT(name) ctx->Extensions.name = true
   ENABLE_GL_EXT(ARB_arrays_of_arrays);
   ENABLE_GL_EXT(ARB_base_instance);
   ENABLE_GL_EXT(ARB_bindless_texture);
   ENABLE_GL_EXT(ARB_clip_control);
   ENABLE_GL_EXT(ARB_compatibility);
   ENABLE_GL_EXT(ARB_compute_shader);
   ENABLE_GL_EXT(ARB_conservative_depth);
   ENABLE_GL_EXT(ARB_cull_distance);
   ENABLE_GL_EXT(ARB_derivative_control);
   ENABLE_GL_EXT(ARB_draw_instanced);
   ENABLE_GL_EXT(ARB_enhanced_layouts);
   ENABLE_GL_EXT(ARB_explicit_attrib_location);
   ENABLE_GL_EXT(ARB_explicit_uniform_location);
   ENABLE_GL_EXT(ARB_gl_spirv);
   ENABLE_GL_EXT(ARB_gpu_shader5);
   ENABLE_GL_EXT(ARB_gpu_shader_fp64);
   ENABLE_GL_EXT(ARB_gpu_shader_int64);
   ENABLE_GL_EXT(ARB_sample_shading);
   ENABLE_GL_EXT(ARB_shader_atomic_counter_ops);
   ENABLE_GL_EXT(ARB_shader_atomic_counters);
   ENABLE_GL_EXT(ARB_shader_ballot);
   ENABLE_GL_EXT(ARB_shader_bit_encoding);
   ENABLE_GL_EXT(ARB_shader_clock);
   ENABLE_GL_EXT(ARB_shader_draw_parameters);
   ENABLE_GL_EXT(ARB_shader_group_vote);
   ENABLE_GL_EXT(ARB_shader_image_load_store);
   ENABLE_GL_EXT(ARB_shader_image_size);
   ENABLE_GL_EXT(ARB_shader_stencil_export);
   ENABLE_GL_EXT(ARB_shader_storage_buffer_object);
   ENABLE_GL_EXT(ARB_shader_texture_image_samples);
   ENABLE_GL_EXT(ARB_shader_texture_lod);
   ENABLE_GL_EXT(ARB_shader_viewport_layer_array);
   ENABLE_GL_EXT(ARB_shading_language_420pack);
   ENABLE_GL_EXT(ARB_shading_language_packing);
   ENABLE_GL_EXT(ARB_sparse_texture);
   ENABLE_GL_EXT(ARB_stencil_texturing);
   ENABLE_GL_EXT(ARB_tessellation_shader);
   ENABLE_GL_EXT(ARB_texture_buffer_object);
   ENABLE_GL_EXT(ARB_texture_cube_map_array);
   ENABLE_GL_EXT(ARB_texture_gather);
   ENABLE_GL_EXT(ARB_texture_query_levels);
   ENABLE_GL_EXT(ARB_texture_query_lod);
   ENABLE_GL_EXT(ARB_uniform_buffer_object);
   ENABLE_GL_EXT(ARB_vertex_attrib_64bit);
   ENABLE_GL_EXT(ARB_vertex_type_10f_11f_11f_rev);
   ENABLE_GL_EXT(EXT_gpu_shader4);
   ENABLE_GL_EXT(EXT_shader_image_load_formatted);
   ENABLE_GL_EXT(EXT_shader_integer_mix);
   ENABLE_GL_EXT(EXT_texture_array);
   ENABLE_GL_EXT(EXT_texture_buffer_object);
   ENABLE_GL_EXT(EXT_texture_integer);
   ENABLE_GL_EXT(OES_texture_3D);
   ENABLE_GL_EXT(OES_texture_cube_map_array);
   ENABLE_GL_EXT(ARB_fragment_program);
   ENABLE_GL_EXT(ARB_vertex_program);
   ENABLE_GL_EXT(ARB_fragment_program_shadow);
   ENABLE_GL_EXT(ARB_texture_rg);
   ENABLE_GL_EXT(ARB_viewport_array);
   ENABLE_GL_EXT(EXT_provoking_vertex);
   ENABLE_GL_EXT(ARB_shader_precision);
   ENABLE_GL_EXT(ARB_fragment_layer_viewport);
   ENABLE_GL_EXT(NV_compute_shader_derivatives);
   ENABLE_GL_EXT(NV_shader_atomic_float);
   ENABLE_GL_EXT(MESA_shader_integer_functions);
   ENABLE_GL_EXT(ARB_compute_variable_group_size);
   ENABLE_GL_EXT(KHR_shader_subgroup);
#undef ENABLE_GL_EXT
   ctx->Const.MaxComputeWorkGroupCount[0] = 65535;
   ctx->Const.MaxComputeWorkGroupCount[1] = 65535;
   ctx->Const.MaxComputeWorkGroupCount[2] = 65535;
   ctx->Const.MaxComputeWorkGroupSize[0] = 1024;
   ctx->Const.MaxComputeWorkGroupSize[1] = 1024;
   ctx->Const.MaxComputeWorkGroupSize[2] = 64;
   ctx->Const.MaxComputeWorkGroupInvocations = 1024;
   ctx->Const.MaxComputeSharedMemorySize = 32768;
   ctx->Const.MaxComputeVariableGroupSize[0] = 512;
   ctx->Const.MaxComputeVariableGroupSize[1] = 512;
   ctx->Const.MaxComputeVariableGroupSize[2] = 64;
   ctx->Const.MaxComputeVariableGroupInvocations = 512;
   ctx->Const.Program[MESA_SHADER_COMPUTE].MaxTextureImageUnits = 16;
   ctx->Const.Program[MESA_SHADER_COMPUTE].MaxUniformComponents = 1024;
   ctx->Const.Program[MESA_SHADER_COMPUTE].MaxCombinedUniformComponents = 1024;
   ctx->Const.Program[MESA_SHADER_COMPUTE].MaxInputComponents = 0; /* not used */
   ctx->Const.Program[MESA_SHADER_COMPUTE].MaxOutputComponents = 0; /* not used */
   ctx->Const.Program[MESA_SHADER_COMPUTE].MaxAtomicBuffers = 8;
   ctx->Const.Program[MESA_SHADER_COMPUTE].MaxAtomicCounters = 8;
   ctx->Const.Program[MESA_SHADER_COMPUTE].MaxImageUniforms = 16;
   /* ast_to_hir checks Const.MaxImageUnits, the global unit count, not the
    * per-stage MaxImageUniforms above; without it the front end rejects every
    * image declaration. */
   ctx->Const.MaxImageUnits = 16;
   ctx->Const.Program[MESA_SHADER_COMPUTE].MaxUniformBlocks = 16;
   /* The standalone context installs none of the per-stage limits the state
    * tracker normally provides, so the linker rejects a compute shader that
    * declares a storage block unless the limit is set here.  The numbers are
    * the driver's own set-level limits (LoongVK advertises
    * maxDescriptorSetStorageBuffers = 16), so an offline compilation accepts a
    * corpus entry exactly when a real pipeline layout would - a smaller number
    * here silently narrows every corpus run. */
   ctx->Const.Program[MESA_SHADER_COMPUTE].MaxShaderStorageBlocks = 16;
   /* The graphics stages need the same limits: gl_nir_lower_buffers() aborts
    * on a block the linker has already dropped for a zero limit. */
   ctx->Const.Program[MESA_SHADER_VERTEX].MaxUniformBlocks = 16;
   ctx->Const.Program[MESA_SHADER_VERTEX].MaxShaderStorageBlocks = 16;
   ctx->Const.Program[MESA_SHADER_GEOMETRY].MaxUniformBlocks = 16;
   ctx->Const.Program[MESA_SHADER_GEOMETRY].MaxShaderStorageBlocks = 16;
   ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxUniformBlocks = 16;
   ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxShaderStorageBlocks = 16;
   /* The link checks the *combined* counts too, and this context leaves them
    * at zero: without this even a single block is rejected with "Too many
    * combined shader storage blocks (1/0)" while the per-stage limit above is
    * satisfied. */
   ctx->Const.MaxCombinedUniformBlocks = 16;
   ctx->Const.MaxCombinedShaderStorageBlocks = 16;
   /* check_image_resources() in gl_nir_linker.c compares the image + storage
    * block + fragment output totals against these two words, and this context
    * leaves them at zero.  The per-stage and combined block limits above are
    * satisfied, so the link still succeeds, but every compute shader that
    * declares one storage block came back with
    *     error: Too many combined image uniforms, shader storage  buffers and
    *     fragment outputs
    * in its info log - a diagnostic that says the opposite of the result, on
    * every corpus entry (round: the "solve_tri_f32" report).  The numbers
    * mirror what LoongVK advertises, so an offline run reports the over-limit
    * case a real pipeline layout would and only that:
    * maxPerStageDescriptorStorageBuffers = 8, maxPerStageDescriptor
    * StorageImages = 8, maxColorAttachments = 8. */
   ctx->Const.MaxCombinedImageUniforms = 24;
   ctx->Const.MaxCombinedShaderOutputResources = 24;

   switch (ctx->Const.GLSLVersion) {
   case 100:
      ctx->Const.MaxClipPlanes = 0;
      ctx->Const.MaxCombinedTextureImageUnits = 8;
      ctx->Const.MaxDrawBuffers = 2;
      ctx->Const.MinProgramTexelOffset = 0;
      ctx->Const.MaxProgramTexelOffset = 0;
      ctx->Const.MaxLights = 0;
      ctx->Const.MaxTextureCoordUnits = 0;
      ctx->Const.MaxTextureUnits = 8;

      ctx->Const.Program[MESA_SHADER_VERTEX].MaxAttribs = 8;
      ctx->Const.Program[MESA_SHADER_VERTEX].MaxTextureImageUnits = 0;
      ctx->Const.Program[MESA_SHADER_VERTEX].MaxUniformComponents = 128 * 4;
      ctx->Const.Program[MESA_SHADER_VERTEX].MaxCombinedUniformComponents = 128 * 4;
      ctx->Const.Program[MESA_SHADER_VERTEX].MaxInputComponents = 0; /* not used */
      ctx->Const.Program[MESA_SHADER_VERTEX].MaxOutputComponents = 32;

      ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxTextureImageUnits =
         ctx->Const.MaxCombinedTextureImageUnits;
      ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxUniformComponents = 16 * 4;
      ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxCombinedUniformComponents = 16 * 4;
      ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxInputComponents =
         ctx->Const.Program[MESA_SHADER_VERTEX].MaxOutputComponents;
      ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxOutputComponents = 0; /* not used */

      ctx->Const.MaxVarying = ctx->Const.Program[MESA_SHADER_VERTEX].MaxOutputComponents / 4;
      break;
   case 110:
   case 120:
      ctx->Const.MaxClipPlanes = 6;
      ctx->Const.MaxCombinedTextureImageUnits = 2;
      ctx->Const.MaxDrawBuffers = 1;
      ctx->Const.MinProgramTexelOffset = 0;
      ctx->Const.MaxProgramTexelOffset = 0;
      ctx->Const.MaxLights = 8;
      ctx->Const.MaxTextureCoordUnits = 2;
      ctx->Const.MaxTextureUnits = 2;

      ctx->Const.Program[MESA_SHADER_VERTEX].MaxAttribs = 16;
      ctx->Const.Program[MESA_SHADER_VERTEX].MaxTextureImageUnits = 0;
      ctx->Const.Program[MESA_SHADER_VERTEX].MaxUniformComponents = 512;
      ctx->Const.Program[MESA_SHADER_VERTEX].MaxCombinedUniformComponents = 512;
      ctx->Const.Program[MESA_SHADER_VERTEX].MaxInputComponents = 0; /* not used */
      ctx->Const.Program[MESA_SHADER_VERTEX].MaxOutputComponents = 32;

      ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxTextureImageUnits =
         ctx->Const.MaxCombinedTextureImageUnits;
      ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxUniformComponents = 64;
      ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxCombinedUniformComponents = 64;
      ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxInputComponents =
         ctx->Const.Program[MESA_SHADER_VERTEX].MaxOutputComponents;
      ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxOutputComponents = 0; /* not used */

      ctx->Const.MaxVarying = ctx->Const.Program[MESA_SHADER_VERTEX].MaxOutputComponents / 4;
      break;
   case 130:
   case 140:
      ctx->Const.MaxClipPlanes = 8;
      ctx->Const.MaxCombinedTextureImageUnits = 16;
      ctx->Const.MaxDrawBuffers = 8;
      ctx->Const.MinProgramTexelOffset = -8;
      ctx->Const.MaxProgramTexelOffset = 7;
      ctx->Const.MaxLights = 8;
      ctx->Const.MaxTextureCoordUnits = 8;
      ctx->Const.MaxTextureUnits = 2;
      ctx->Const.MaxUniformBufferBindings = 84;
      ctx->Const.MaxVertexStreams = 4;
      ctx->Const.MaxTransformFeedbackBuffers = 4;

      ctx->Const.Program[MESA_SHADER_VERTEX].MaxAttribs = 16;
      ctx->Const.Program[MESA_SHADER_VERTEX].MaxTextureImageUnits = 16;
      ctx->Const.Program[MESA_SHADER_VERTEX].MaxUniformComponents = 1024;
      ctx->Const.Program[MESA_SHADER_VERTEX].MaxCombinedUniformComponents = 1024;
      ctx->Const.Program[MESA_SHADER_VERTEX].MaxInputComponents = 0; /* not used */
      ctx->Const.Program[MESA_SHADER_VERTEX].MaxOutputComponents = 64;

      ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxTextureImageUnits = 16;
      ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxUniformComponents = 1024;
      ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxCombinedUniformComponents = 1024;
      ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxInputComponents =
         ctx->Const.Program[MESA_SHADER_VERTEX].MaxOutputComponents;
      ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxOutputComponents = 0; /* not used */

      ctx->Const.MaxVarying = ctx->Const.Program[MESA_SHADER_VERTEX].MaxOutputComponents / 4;
      break;
   case 150:
   case 330:
   case 400:
   case 410:
   case 420:
   case 430:
   case 440:
   case 450:
   case 460:
      ctx->Const.MaxClipPlanes = 8;
      ctx->Const.MaxDrawBuffers = 8;
      ctx->Const.MinProgramTexelOffset = -8;
      ctx->Const.MaxProgramTexelOffset = 7;
      ctx->Const.MaxLights = 8;
      ctx->Const.MaxTextureCoordUnits = 8;
      ctx->Const.MaxTextureUnits = 2;
      ctx->Const.MaxUniformBufferBindings = 84;
      ctx->Const.MaxVertexStreams = 4;
      ctx->Const.MaxTransformFeedbackBuffers = 4;
      ctx->Const.MaxShaderStorageBufferBindings = 4;
      ctx->Const.MaxShaderStorageBlockSize = 4096;
      ctx->Const.MaxAtomicBufferBindings = 4;

      ctx->Const.Program[MESA_SHADER_VERTEX].MaxAttribs = 16;
      ctx->Const.Program[MESA_SHADER_VERTEX].MaxTextureImageUnits = 16;
      ctx->Const.Program[MESA_SHADER_VERTEX].MaxUniformComponents = 1024;
      ctx->Const.Program[MESA_SHADER_VERTEX].MaxCombinedUniformComponents = 1024;
      ctx->Const.Program[MESA_SHADER_VERTEX].MaxInputComponents = 0; /* not used */
      ctx->Const.Program[MESA_SHADER_VERTEX].MaxOutputComponents = 64;

      ctx->Const.Program[MESA_SHADER_GEOMETRY].MaxTextureImageUnits = 16;
      ctx->Const.Program[MESA_SHADER_GEOMETRY].MaxUniformComponents = 1024;
      ctx->Const.Program[MESA_SHADER_GEOMETRY].MaxCombinedUniformComponents = 1024;
      ctx->Const.Program[MESA_SHADER_GEOMETRY].MaxInputComponents =
         ctx->Const.Program[MESA_SHADER_VERTEX].MaxOutputComponents;
      ctx->Const.Program[MESA_SHADER_GEOMETRY].MaxOutputComponents = 128;

      ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxTextureImageUnits = 16;
      ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxUniformComponents = 1024;
      ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxCombinedUniformComponents = 1024;
      ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxInputComponents =
         ctx->Const.Program[MESA_SHADER_GEOMETRY].MaxOutputComponents;
      ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxOutputComponents = 0; /* not used */

      ctx->Const.MaxCombinedTextureImageUnits =
         ctx->Const.Program[MESA_SHADER_VERTEX].MaxTextureImageUnits
         + ctx->Const.Program[MESA_SHADER_GEOMETRY].MaxTextureImageUnits
         + ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxTextureImageUnits;

      ctx->Const.MaxGeometryOutputVertices = 256;
      ctx->Const.MaxGeometryTotalOutputComponents = 1024;

      ctx->Const.MaxVarying = 60 / 4;
      break;
   case 300:
      ctx->Const.MaxClipPlanes = 8;
      ctx->Const.MaxCombinedTextureImageUnits = 32;
      ctx->Const.MaxDrawBuffers = 4;
      ctx->Const.MinProgramTexelOffset = -8;
      ctx->Const.MaxProgramTexelOffset = 7;
      ctx->Const.MaxLights = 0;
      ctx->Const.MaxTextureCoordUnits = 0;
      ctx->Const.MaxTextureUnits = 0;
      ctx->Const.MaxUniformBufferBindings = 84;
      ctx->Const.MaxVertexStreams = 4;
      ctx->Const.MaxTransformFeedbackBuffers = 4;

      ctx->Const.Program[MESA_SHADER_VERTEX].MaxAttribs = 16;
      ctx->Const.Program[MESA_SHADER_VERTEX].MaxTextureImageUnits = 16;
      ctx->Const.Program[MESA_SHADER_VERTEX].MaxUniformComponents = 1024;
      ctx->Const.Program[MESA_SHADER_VERTEX].MaxCombinedUniformComponents = 1024;
      ctx->Const.Program[MESA_SHADER_VERTEX].MaxInputComponents = 0; /* not used */
      ctx->Const.Program[MESA_SHADER_VERTEX].MaxOutputComponents = 16 * 4;

      ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxTextureImageUnits = 16;
      ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxUniformComponents = 224;
      ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxCombinedUniformComponents = 224;
      ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxInputComponents = 15 * 4;
      ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxOutputComponents = 0; /* not used */

      ctx->Const.MaxVarying = ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxInputComponents / 4;
      break;
   }

   ctx->Const.GenerateTemporaryNames = true;
   ctx->Const.MaxPatchVertices = 32;

   /* GL_ARB_explicit_uniform_location, GL_MAX_UNIFORM_LOCATIONS */
   ctx->Const.MaxUserAssignableUniformLocations =
      4 * MESA_SHADER_MESH_STAGES * MAX_UNIFORMS;
}

/* Returned string will have 'ctx' as its ralloc owner. */
static char *
load_text_file(void *ctx, const char *file_name)
{
   char *text = NULL;
   size_t size;
   size_t total_read = 0;
   FILE *fp = fopen(file_name, "rb");

   if (!fp) {
      return NULL;
   }

   fseek(fp, 0L, SEEK_END);
   size = ftell(fp);
   fseek(fp, 0L, SEEK_SET);

   text = (char *) ralloc_size(ctx, size + 1);
   if (text != NULL) {
      do {
         size_t bytes = fread(text + total_read,
               1, size - total_read, fp);
         if (bytes < size - total_read) {
            text = NULL;
            goto error;
         }

         if (bytes == 0) {
            break;
         }

         total_read += bytes;
      } while (total_read < size);

      text[total_read] = '\0';
      error:;
   }

   fclose(fp);

   return text;
}

static void
compile_shader(struct gl_context *ctx, struct gl_shader *shader)
{
   /* Print out the resulting IR if requested */
   FILE *print_file = options->dump_lir ? stdout : NULL;

   _mesa_glsl_compile_shader(ctx, shader, print_file, options->dump_ast,
                             options->dump_hir, true);
}

extern "C" struct gl_shader_program *
standalone_compile_shader(const struct standalone_options *_options,
      unsigned num_files, char* const* files, struct gl_context *ctx)
{
   int status = EXIT_SUCCESS;
   bool glsl_es = false;

   options = _options;

   switch (options->glsl_version) {
   case 100:
   case 300:
   case 310:
   case 320:
      glsl_es = true;
      break;
   case 110:
   case 120:
   case 130:
   case 140:
   case 150:
   case 330:
   case 400:
   case 410:
   case 420:
   case 430:
   case 440:
   case 450:
   case 460:
      glsl_es = false;
      break;
   default:
      fprintf(stderr, "Unrecognized GLSL version `%d'\n", options->glsl_version);
      return NULL;
   }

   if (glsl_es) {
      initialize_context(ctx, API_OPENGLES2);
   } else {
      initialize_context(ctx, options->glsl_version > 130 ? API_OPENGL_CORE : API_OPENGL_COMPAT);
   }

   if (options->max_shader_storage_block_size)
      ctx->Const.MaxShaderStorageBlockSize = options->max_shader_storage_block_size;

   if (options->lower_precision) {
      for (unsigned i = MESA_SHADER_VERTEX; i <= MESA_SHADER_COMPUTE; i++) {
         ((struct pipe_shader_caps*)&ctx->screen->shader_caps[i])->fp16 = true;
         ((struct pipe_shader_caps*)&ctx->screen->shader_caps[i])->int16 = true;
         ((struct pipe_shader_caps*)&ctx->screen->shader_caps[i])->fp16_derivatives = true;
         ((struct pipe_shader_caps*)&ctx->screen->shader_caps[i])->fp16_const_buffers = true;
         ((struct pipe_shader_caps*)&ctx->screen->shader_caps[i])->glsl_16bit_load_dst = true;
         ((struct pipe_shader_caps*)&ctx->screen->shader_caps[i])->glsl_16bit_consts = true;
      }
   }

   struct gl_shader_program *whole_program = standalone_create_shader_program();

   for (unsigned i = 0; i < num_files; i++) {
      const unsigned len = strlen(files[i]);
      if (len < 6)
         goto fail;

      const char *const ext = & files[i][len - 5];
      /* TODO add support to read a .shader_test */
      GLenum type;
      if (strncmp(".vert", ext, 5) == 0 || strncmp(".glsl", ext, 5) == 0)
         type = GL_VERTEX_SHADER;
      else if (strncmp(".tesc", ext, 5) == 0)
         type = GL_TESS_CONTROL_SHADER;
      else if (strncmp(".tese", ext, 5) == 0)
         type = GL_TESS_EVALUATION_SHADER;
      else if (strncmp(".geom", ext, 5) == 0)
         type = GL_GEOMETRY_SHADER;
      else if (strncmp(".frag", ext, 5) == 0)
         type = GL_FRAGMENT_SHADER;
      else if (strncmp(".comp", ext, 5) == 0)
         type = GL_COMPUTE_SHADER;
      else
         goto fail;

      const char *source = load_text_file(whole_program, files[i]);
      if (source == NULL) {
         printf("File \"%s\" does not exist.\n", files[i]);
         exit(EXIT_FAILURE);
      }

      struct gl_shader *shader = standalone_add_shader_source(ctx, whole_program, type, source);

      compile_shader(ctx, shader);

      if (strlen(shader->InfoLog) > 0) {
         if (!options->just_log)
            printf("Info log for %s:\n", files[i]);

         printf("%s", shader->InfoLog);
         if (!options->just_log)
            printf("\n");
      }

      if (!shader->CompileStatus) {
         status = EXIT_FAILURE;
         break;
      }
   }

   if (status == EXIT_SUCCESS && options->do_link) {
      _mesa_clear_shader_program_data(ctx, whole_program);

      whole_program->data->LinkStatus = LINKING_SUCCESS;
      link_shaders_init(ctx, whole_program);
      gl_nir_link_glsl(ctx, whole_program);

      status = (whole_program->data->LinkStatus) ? EXIT_SUCCESS : EXIT_FAILURE;

      if (strlen(whole_program->data->InfoLog) > 0) {
         printf("\n");
         if (!options->just_log)
            printf("Info log for linking:\n");
         printf("%s", whole_program->data->InfoLog);
         if (!options->just_log)
            printf("\n");
      }
   }

   return whole_program;

fail:
   for (unsigned i = 0; i < MESA_SHADER_MESH_STAGES; i++) {
      if (whole_program->_LinkedShaders[i])
         _mesa_delete_linked_shader(ctx, whole_program->_LinkedShaders[i]);
   }

   ralloc_free(whole_program);
   return NULL;
}

extern "C" void
standalone_compiler_cleanup(struct gl_shader_program *whole_program,
                            struct gl_context *ctx)
{
   standalone_destroy_shader_program(whole_program);

   free(ctx->screen);
   _mesa_glsl_builtin_functions_decref();
}
