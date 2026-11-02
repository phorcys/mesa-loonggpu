/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_debug.h"
#include "loongvk_private.h"
#include "loongvk_entrypoints.h"
#include "vk_common_entrypoints.h"
#include "loongvk_meta_spirv.h"

#include "compiler/nir/nir_builder.h"
#include "util/format/format_utils.h"
#include "util/format/u_format.h"
#include "util/u_memory.h"
#include "vk_format.h"
#include "vk_log.h"

#include <errno.h>

/* Pass-through point geometry shader: the LG200 plain point-list path never
 * rasterizes - only a GS-emitted point stream renders.  The driver installs
 * this meta stage for POINT_LIST pipelines without a user GS: it re-emits every
 * input vertex as a point, carrying gl_Position, gl_PointSize and the whole
 * generic varying range.
 *
 * An SIO0 read of the ring POSITION chunk (channel 0..3) kills every downstream
 * export - constant-position GS shapes included - while generic channels 4/8
 * return exact data.  The passthrough therefore consumes its position through
 * the mirrored VARYING_SLOT_VAR1 slot that the geometry-pipeline vertex variant
 * appends (loongvk_mirror_position_output in loongvk_shader.c). */
static nir_shader *
loongvk_meta_build_point_gs(bool cull_near)
{
   /* LOONGVK_META_GS_CONST=1 builds a fully constant GS (no input reads), to
    * separate shader content from install-path effects. */
   if (getenv("LOONGVK_META_GS_CONST")) {
      nir_builder c = nir_builder_init_simple_shader(
         MESA_SHADER_GEOMETRY, &lco_nir_options, "LoongVK const point GS");
      c.shader->info.gs.vertices_in = 1;
      c.shader->info.gs.vertices_out = 1;
      c.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
      c.shader->info.gs.invocations = 1;
      c.shader->info.separate_shader = true;
      nir_store_output(&c, nir_imm_vec4(&c, -0.5f, 0.9f, 0.0f, 1.0f),
                       nir_imm_int(&c, 0), .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics.location = VARYING_SLOT_POS);
      if (getenv("LOONGVK_META_GS_READ")) {
         /* Reads feed the color; position stays constant.
          * LOONGVK_META_GS_READ=1 -> one read (VAR0).  =2 -> two reads
          * (VAR0 + the VAR1 mirror). */
         nir_def *z2 = nir_imm_int(&c, 0);
         nir_def *col =
            nir_load_per_vertex_input(&c, 4, 32, z2, z2,
                                      .base = VARYING_SLOT_VAR0,
                                      .component = 0,
                                      .dest_type = nir_type_float32,
                                      .io_semantics.location =
                                         VARYING_SLOT_VAR0);
         nir_store_output(&c, col, nir_imm_int(&c, 0), .write_mask = 0xf,
                          .src_type = nir_type_float32,
                          .io_semantics.location = VARYING_SLOT_VAR0);
         if (getenv("LOONGVK_META_GS_READ2")) {
            nir_def *extra =
               nir_load_per_vertex_input(&c, 4, 32, z2, z2,
                                         .base = VARYING_SLOT_VAR1,
                                         .component = 0,
                                         .dest_type = nir_type_float32,
                                         .io_semantics.location =
                                            VARYING_SLOT_VAR1);
            /* Keep the second read's data live without using it for
             * position: add zero. */
            col = nir_fadd(&c, col, nir_fmul(&c, extra,
                                             nir_imm_float(&c, 0.0f)));
            nir_store_output(&c, col, nir_imm_int(&c, 0),
                             .write_mask = 0xf,
                             .src_type = nir_type_float32,
                             .io_semantics.location = VARYING_SLOT_VAR0);
         }
      } else {
         nir_store_output(&c, nir_imm_vec4(&c, 1.0f, 0.0f, 0.0f, 1.0f),
                          nir_imm_int(&c, 0), .write_mask = 0xf,
                          .src_type = nir_type_float32,
                          .io_semantics.location = VARYING_SLOT_VAR0);
      }
      nir_emit_vertex(&c);
      nir_end_primitive(&c);
      return c.shader;
   }
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &lco_nir_options, "LoongVK point passthrough GS");
   b.shader->info.gs.vertices_in = 1;
   b.shader->info.gs.vertices_out = 1;
   b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.invocations = 1;
   /* Match the pipeline linkage contract: without this the LCO treats the
    * passthrough outputs as internally dead and the emit-time staging loses the
    * leading reads. */
   b.shader->info.separate_shader = true;
   /* Match SPIR-V-derived info flags consumed by the emit lowering. */
   b.shader->info.gs.uses_end_primitive = true;
   b.shader->info.gs.active_stream_mask = 0x1;

   nir_def *zero = nir_imm_int(&b, 0);
   /* Position arrives through the VAR1 mirror (see above); reading the physical
    * POS chunk wedges the SIO0 read.  Loads/stores use base=0 + range=1 exactly
    * like SPIR-V-derived geometry NIR: LCO's GS slot mapping indexes arrays
    * with the intrinsic base, so a raw location in base reads the wrong slots.
    */
   nir_def *color =
      nir_load_per_vertex_input(&b, 4, 32, zero, zero,
                                .base = 0, .range = 1, .component = 0,
                                .dest_type = nir_type_float32,
                                .io_semantics.location = VARYING_SLOT_VAR0);
   nir_store_output(&b, color, nir_imm_int(&b, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .range = 1,
                    .io_semantics.location = VARYING_SLOT_VAR0);

   /* The link validator demands that the GS input set be a subset of the VS
    * output set, and the draw VS emits VAR0 alone with no point size.  The
    * passthrough therefore reads the leading generic slot plus the position
    * mirror; wider VS outputs need the per-pipeline adaptive variant. */
   nir_def *position =
      nir_load_per_vertex_input(&b, 4, 32, zero, zero,
                                .base = 0, .range = 1, .component = 0,
                                .dest_type = nir_type_float32,
                                .io_semantics.location = VARYING_SLOT_VAR1);
   nir_store_output(&b, position, nir_imm_int(&b, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .range = 1,
                    .io_semantics.location = VARYING_SLOT_POS);

   if (cull_near) {
      /* The LG200 has no native near-plane clip and the rasterizer clips
       * against the GS-emitted position payload, so a passthrough GS would lose
       * the VS's synthetic near value.  When the pipeline clips at the near
       * plane, the GS itself drops the point when NDC z < 0 (the far side is
       * clipped by hardware). */
      nir_def *z = nir_channel(&b, position, 2);
      nir_def *zero_f = nir_imm_float(&b, 0.0f);
      nir_push_if(&b, nir_fge(&b, z, zero_f));
      nir_emit_vertex(&b);
      nir_pop_if(&b, NULL);
   } else {
      nir_emit_vertex(&b);
   }
   nir_end_primitive(&b);
   return b.shader;
}

static nir_shader *
loongvk_meta_build_depth_clear_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LoongVK depth clear VS");
   nir_def *id = nir_load_vertex_id(&b);
   nir_def *x = nir_bcsel(&b, nir_ieq_imm(&b, id, 2),
                          nir_imm_float(&b, 3.0f),
                          nir_imm_float(&b, -1.0f));
   nir_def *y = nir_bcsel(&b, nir_ieq_imm(&b, id, 1),
                          nir_imm_float(&b, 3.0f),
                          nir_imm_float(&b, -1.0f));
   nir_store_output(&b,
                    nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f),
                             nir_imm_float(&b, 1.0f)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   return b.shader;
}

/* Resolve vertex shader: the depth-clear full-screen triangle plus a varying
 * that carries the pixel coordinate.  gl_FragCoord is unreliable in a meta draw
 * (a 0/1 step, (128,128)/(255,255), instead of the pixel coordinate), so the 4x
 * resolve takes its fetch coordinate from this varying - the same way
 * util_blitter drives the Gallium resolve.  Push constants carry
 * {delta.x, delta.y, dst_width, dst_height} as int32. */
static nir_shader *
loongvk_meta_build_resolve_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LoongVK 4x resolve VS");
   nir_def *id = nir_load_vertex_id(&b);
   nir_def *x = nir_bcsel(&b, nir_ieq_imm(&b, id, 2),
                          nir_imm_float(&b, 3.0f),
                          nir_imm_float(&b, -1.0f));
   nir_def *y = nir_bcsel(&b, nir_ieq_imm(&b, id, 1),
                          nir_imm_float(&b, 3.0f),
                          nir_imm_float(&b, -1.0f));
   nir_store_output(&b,
                    nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f),
                             nir_imm_float(&b, 1.0f)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   /* The varying interpolates linearly in NDC, so storing (clip + 1) / 2 at the
    * vertices makes the interpolated value at a fragment the normalized screen
    * coordinate u = (X + 0.5) / dst_size.  Scaling by the dst size therefore
    * yields the pixel coordinate the fetches need. */
   nir_def *size =
      nir_u2f32(&b, nir_load_push_constant(&b, 2, 32, nir_imm_int(&b, 8)));
   nir_def *nx = nir_fmul_imm(&b, nir_fadd_imm(&b, x, 1.0f), 0.5f);
   nir_def *ny = nir_fmul_imm(&b, nir_fadd_imm(&b, y, 1.0f), 0.5f);
   nir_def *coord = nir_fmul(&b, nir_vec2(&b, nx, ny), size);
   nir_store_output(&b, coord, nir_imm_int(&b, 0), .write_mask = 0x3,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_VAR0);
   return b.shader;
}

static nir_shader *
loongvk_meta_build_depth_clear_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LoongVK depth clear FS");
   nir_store_output(&b, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   return b.shader;
}

static nir_alu_type
loongvk_meta_color_type(VkFormat format)
{
   const enum pipe_format pipe_format = vk_format_to_pipe_format(format);
   if (pipe_format != PIPE_FORMAT_NONE && util_format_is_pure_uint(pipe_format))
      return nir_type_uint32;
   if (pipe_format != PIPE_FORMAT_NONE && util_format_is_pure_sint(pipe_format))
      return nir_type_int32;
   return nir_type_float32;
}

static nir_shader *
loongvk_meta_build_color_clear_fs(VkFormat format)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LoongVK color clear FS");
   const nir_alu_type type = loongvk_meta_color_type(format);
   nir_def *color =
      nir_load_push_constant(&b, 4, 32, nir_imm_int(&b, 0));
   nir_store_output(&b, color, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = type,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   return b.shader;
}

/* Fragment stage for a pipeline that declares none.  Vulkan skips the
 * fragment shader but still runs the per-fragment depth/stencil operations, so
 * an empty main is the faithful emulation; the compiler's null_fragment_export
 * option emits the completion export the LG200 rasterizer needs from a
 * fragment stage that writes no result (see loongvk_shader.c's side-effect-only
 * case). */
static nir_shader *
loongvk_meta_build_empty_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LoongVK empty FS");
   return b.shader;
}


static nir_def *
loongvk_meta_txf_ms(nir_builder *b, nir_def *coord, unsigned sample,
                    nir_alu_type type)
{
   /* The LCO texture selector reads texture_index / sampler_index as SOURCE
    * INDICES of the handle operands (nir_tex_instr_src_index of
    * nir_tex_src_texture_handle / nir_tex_src_sampler_handle), not as
    * descriptor indices: setting them to 0 makes the hardware take the
    * coordinate operand as the descriptor handle and every fetch returns zero.
    * Handle value 0 addresses set 0 / descriptor 0, where the meta path packs
    * the sampled view (the resource root table points set 0 at that slot). */
   nir_tex_instr *fetch = nir_tex_instr_create(b->shader, 4);
   fetch->op = nir_texop_txf_ms;
   fetch->sampler_dim = GLSL_SAMPLER_DIM_MS;
   fetch->dest_type = type;
   fetch->coord_components = 2;
   fetch->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   fetch->src[1] = nir_tex_src_for_ssa(nir_tex_src_ms_index,
                                       nir_imm_int(b, sample));
   /* Handle values are debug knobs (default 0 = set 0 / descriptor 0, where the
    * meta path packs the view); the resource-root table maps set 0 at that
    * slot. */
   fetch->src[2] = nir_tex_src_for_ssa(
      nir_tex_src_texture_handle,
      nir_imm_int(b, (int)debug_get_num_option("LOONGVK_META_TEX_HANDLE", 0)));
   fetch->src[3] = nir_tex_src_for_ssa(
      nir_tex_src_sampler_handle,
      nir_imm_int(b, (int)debug_get_num_option("LOONGVK_META_SMP_HANDLE", 0)));
   fetch->texture_index = 2;
   fetch->sampler_index = 3;
   nir_def_init(&fetch->instr, &fetch->def, 4, 32);
   nir_builder_instr_insert(b, &fetch->instr);
   return &fetch->def;
}

static nir_shader *
loongvk_meta_build_resolve_fs(VkFormat format)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LoongVK 4x resolve FS");
   const nir_alu_type type = loongvk_meta_color_type(format);
   /* Pixel coordinate from the resolve VS varying: gl_FragCoord comes out as a
    * 0/1 step in meta draws, so a fetch at it reads a garbage coordinate. */
   nir_def *bary = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_NOPERSPECTIVE);
   nir_def *vcoord = nir_load_interpolated_input(
      &b, 2, 32, bary, nir_imm_int(&b, 0), .component = 0,
      .io_semantics.location = VARYING_SLOT_VAR0,
      .dest_type = nir_type_float32);
   nir_def *coord = nir_f2i32(&b, vcoord);
   nir_def *delta =
      nir_load_push_constant(&b, 2, 32, nir_imm_int(&b, 0));
   coord = nir_iadd(&b, coord, delta);

   if (getenv("LOONGVK_RESOLVE_DEBUG_COORD")) {
      /* Debug-only: hand the coordinate the fetches use straight to the
       * colour output, so a broken coordinate source is visible as a wrong
       * ramp instead of an all-zero fetch.  1 = gl_FragCoord, 2 = VS varying
       * (the production source). */
      const int which = debug_get_num_option("LOONGVK_RESOLVE_DEBUG_COORD", 2);
      if (which == 3) {
         /* Constant output: proves the resolve draw itself writes colour. */
         nir_store_output(&b, nir_imm_vec4(&b, 1.0f, 0.5f, 0.25f, 1.0f),
                          nir_imm_int(&b, 0), .write_mask = 0xf,
                          .src_type = nir_type_float32,
                          .io_semantics.location = FRAG_RESULT_DATA0);
         return b.shader;
      }
      nir_def *dbg = which == 1 ? nir_load_frag_coord(&b) : vcoord;
      nir_store_output(&b, dbg, nir_imm_int(&b, 0), .write_mask = 0x3,
                       .src_type = nir_type_float32,
                       .io_semantics.location = FRAG_RESULT_DATA0);
      return b.shader;
   }
   nir_def *color = loongvk_meta_txf_ms(&b, coord, 0, type);
   if (type == nir_type_float32) {
      for (unsigned sample = 1; sample < 4; sample++)
         color = nir_fadd(&b, color,
                          loongvk_meta_txf_ms(&b, coord, sample, type));
      color = nir_fmul_imm(&b, color, 0.25f);
   }
   nir_store_output(&b, color, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = type,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   return b.shader;
}

static void
loongvk_meta_shader_finish(struct loongvk_device *device,
                           struct loongvk_shader_code *shader)
{
   loong_shader_upload_destroy(device->ws, &shader->upload);
   lco_binary_finish(&shader->binary);
   memset(shader, 0, sizeof(*shader));
}

static VkResult
loongvk_meta_shader_create(struct loongvk_device *device, nir_shader *nir,
                           const struct lco_compile_options *options,
                           VkFormat color_format,
                           VkSampleCountFlagBits rasterization_samples,
                           uint8_t sample_mask,
                           struct loongvk_shader_code *shader)
{
   memset(shader, 0, sizeof(*shader));

   if (getenv("LOONGVK_DUMP_META_NIR_BEFORE"))
      nir_print_shader(nir, stderr);
   /* Replicate the pipeline compile sequence: descriptor lowering runs before
    * preprocessing there.  The stage must be the shader's own - hard-coding it
    * makes the descriptor lowering of a fragment meta shader disagree with the
    * application pipeline path and leaves every txf_ms fetch reading zero. */
   struct vk_shader_compile_info lower_info = {
      .stage = nir->info.stage,
   };
   char lower_error[160] = {0};
   if (!loongvk_lower_shader_descriptors(nir, &lower_info, lower_error,
                                         sizeof(lower_error))) {
      fprintf(stderr, "loongvk: meta descriptor lowering failed: %s\n",
              lower_error);
   }
   lco_preprocess_nir_with_sample_v_flip(nir, false, 0, true);
   lco_drop_unobservable_vertex_point_size(nir);
   if (getenv("LOONGVK_DUMP_META_NIR_AFTER"))
      nir_print_shader(nir, stderr);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   enum lco_status status =
      lco_compile_shader_nir(nir, options, &shader->binary);
   ralloc_free(nir);
   if (status != LCO_SUCCESS) {
      VkResult result = loongvk_lco_status_result(status);
      VkResult error = vk_errorf(device, result, "meta LCO: %s",
                                 shader->binary.error);
      lco_binary_finish(&shader->binary);
      return error;
   }

   char error[160] = {0};
   int ret = loong_shader_upload_create(device->ws, &shader->binary,
                                        &shader->upload, error,
                                        sizeof(error));
   if (ret) {
      VkResult result = vk_errorf(
         device, ret == -ENOMEM ? VK_ERROR_OUT_OF_HOST_MEMORY
                                : VK_ERROR_OUT_OF_DEVICE_MEMORY,
         "%s", error);
      lco_binary_finish(&shader->binary);
      return result;
   }
   shader->color_attachment_count =
      color_format == VK_FORMAT_UNDEFINED ? 0 : 1;
   shader->color_attachment_formats[0] = color_format;
   shader->rasterization_samples = rasterization_samples;
   shader->sample_mask = sample_mask;
   shader->alpha_to_coverage = false;
   return VK_SUCCESS;
}

VkResult
loongvk_meta_get_point_gs_shader(struct loongvk_device *device,
                                 bool cull_near,
                                 struct loongvk_shader_code **shader_out)
{
   struct loongvk_shader **cache =
      cull_near ? &device->meta.point_gs_cull_shader
                : &device->meta.point_gs_shader;
   if (!*cache) {
      /* Compile the passthrough GS through the pipeline compile sequence:
       * standalone option sets diverge from pipeline codegen for multi-read
       * geometry shaders even when the emitted read/write streams decode
       * identically. */
      VkResult result =
         loongvk_meta_compile_gs_shader(device,
                                        loongvk_meta_build_point_gs(cull_near),
                                        cache);
      if (result != VK_SUCCESS)
         return result;
      const char *dump_path = getenv("LOONGVK_DUMP_META_GS");
      if (dump_path && *dump_path) {
         FILE *dump_file = fopen(dump_path, "wb");
         if (dump_file) {
            struct loongvk_shader_code *code = &(*cache)->code;
            (void)fwrite(code->binary.code, sizeof(uint32_t),
                         code->binary.code_size / sizeof(uint32_t),
                         dump_file);
            fclose(dump_file);
         }
      }
   }
   *shader_out = &(*cache)->code;
   return VK_SUCCESS;
}


VkResult
loongvk_meta_get_empty_fs_shader(struct loongvk_device *device,
                                 VkSampleCountFlagBits samples,
                                 struct loongvk_shader_code **shader_out)
{
   /* The baked fragment stage is cached per sample count: the draw validator
    * compares the stage's rasterization_samples with the pipeline's. */
   const unsigned index = samples == VK_SAMPLE_COUNT_4_BIT ? 1 : 0;
   struct loongvk_shader_code *code = &device->meta.empty_fs[index];
   if (!code->binary.code) {
      const struct lco_compile_options options = {
         .validate_ir = true,
         .target.fragment_output_count = 0,
         .target.multisample = index == 1,
         .target.sample_mask = index == 1 ? 0xf : 1,
         .target.null_fragment_export = true,
      };
      VkResult result = loongvk_meta_shader_create(
         device, loongvk_meta_build_empty_fs(), &options,
         VK_FORMAT_UNDEFINED, samples, options.target.sample_mask, code);
      if (result != VK_SUCCESS)
         return result;
   }
   *shader_out = code;
   return VK_SUCCESS;
}



static struct loongvk_meta_color_shader *
loongvk_meta_color_shader(struct loongvk_device *device, VkFormat format,
                          VkSampleCountFlagBits samples)
{
   for (uint32_t i = 0; i < device->meta.color_shader_count; i++) {
      struct loongvk_meta_color_shader *shader =
         &device->meta.color_shaders[i];
      if (shader->format == format && shader->samples == samples)
         return shader;
   }
   if (device->meta.color_shader_count >=
       LOONGVK_META_COLOR_SHADER_CACHE_SIZE)
      return NULL;

   struct loongvk_meta_color_shader *shader =
      &device->meta.color_shaders[device->meta.color_shader_count++];
   shader->format = format;
   shader->samples = samples;
   return shader;
}

static VkResult
loongvk_meta_get_clear_shader(struct loongvk_device *device, VkFormat format,
                              VkSampleCountFlagBits samples,
                              struct loongvk_shader_code **shader_out)
{
   struct loongvk_format_info info;
   struct loongvk_meta_color_shader *entry =
      loongvk_meta_color_shader(device, format, samples);
   if (!entry || !loongvk_get_format_info(format, &info) || !info.color)
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
   if (!entry->clear_ready) {
      struct lco_compile_options options = {
         .validate_ir = true,
         .dump_ir = lco_debug_enabled(LCO_DEBUG_IR),
         .target.fragment_output_count = 1,
         .target.multisample = samples == VK_SAMPLE_COUNT_4_BIT,
         .target.sample_mask = samples == VK_SAMPLE_COUNT_4_BIT ? 0xf : 1,
      };
      options.target.fragment_export_formats[0] = info.fragment_export_format;
      options.target.fragment_export_channels[0] = info.fragment_export_channels;
      VkResult result = loongvk_meta_shader_create(
         device, loongvk_meta_build_color_clear_fs(format), &options, format,
         samples, options.target.sample_mask, &entry->clear);
      if (result != VK_SUCCESS)
         return result;
      entry->clear_ready = true;
   }
   *shader_out = &entry->clear;
   return VK_SUCCESS;
}

static VkResult
loongvk_meta_get_resolve_shader(struct loongvk_device *device,
                                VkFormat format,
                                struct loongvk_shader_code **shader_out)
{
   struct loongvk_format_info info;
   struct loongvk_meta_color_shader *entry = loongvk_meta_color_shader(
      device, format, VK_SAMPLE_COUNT_1_BIT);
   if (!entry || !loongvk_get_format_info(format, &info) || !info.color)
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
   if (!entry->resolve_ready) {
      struct lco_compile_options options = {
         .validate_ir = true,
         .dump_ir = lco_debug_enabled(LCO_DEBUG_IR),
         .target.fragment_output_count = 1,
         .target.sample_mask = 1,
      };
      options.target.fragment_export_formats[0] = info.fragment_export_format;
      options.target.fragment_export_channels[0] = info.fragment_export_channels;
      /* The resolve FS runs into a 1x target: compiling it with 4x makes the
       * submit fail (FEATURE_NOT_PRESENT), so keep 1x.  The meta pipeline gives
       * this shader a broken gl_FragCoord (a 0/1 step, 128/255, instead of the
       * pixel coordinate), so the fetch coordinate comes from the resolve
       * vertex shader's varying, the same way util_blitter drives the Gallium
       * resolve. */
      VkResult result = loongvk_meta_shader_create(
         device, loongvk_meta_build_resolve_fs(format), &options, format,
         VK_SAMPLE_COUNT_1_BIT, 1, &entry->resolve);
      if (result != VK_SUCCESS)
         return result;
      entry->resolve_ready = true;
   }
   *shader_out = &entry->resolve;
   return VK_SUCCESS;
}

/* ------------------------------------------------------------------ *
 * Internal GPU resolve/blit path.
 *
 * A texture fetch issued from a meta shader through the sampled-view mechanism
 * (draw->meta_sampled_view) returns zero on this hardware, while the identical
 * fetch works through an application pipeline.  The resolve and blit therefore
 * build real Vulkan objects from the embedded SPIR-V (loongvk_meta_spirv.h) and
 * run through the same pipeline machinery the application path uses.
 * ------------------------------------------------------------------ */

static VkShaderModule
loongvk_meta_spv_module(struct loongvk_device *device,
                        const uint32_t *code, size_t size)
{
   const VkShaderModuleCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = code,
   };
   VkShaderModule module = VK_NULL_HANDLE;
   if (vk_common_CreateShaderModule(loongvk_device_to_handle(device), &info, NULL,
                            &module) != VK_SUCCESS)
      return VK_NULL_HANDLE;
   return module;
}

__attribute__((unused)) static VkResult
loongvk_meta_gpu_init(struct loongvk_device *device)
{
   VkDevice dev = loongvk_device_to_handle(device);
   struct loongvk_shader_code *vs = &device->meta.resolve_vs;
   (void)vs;
   device->meta.gpu.resolve_vs = loongvk_meta_spv_module(
      device, loongvk_meta_resolve_vs_spv,
      sizeof(loongvk_meta_resolve_vs_spv));
   device->meta.gpu.resolve_fs = loongvk_meta_spv_module(
      device, loongvk_meta_resolve_fs_spv,
      sizeof(loongvk_meta_resolve_fs_spv));
   device->meta.gpu.blit_fs = loongvk_meta_spv_module(
      device, loongvk_meta_blit_fs_spv, sizeof(loongvk_meta_blit_fs_spv));
   /* A 3D source is sampled through per-slice 2D_ARRAY views, so it needs the
    * array sampler variant of the blit shader. */
   device->meta.gpu.blit_fs_3d = loongvk_meta_spv_module(
      device, loongvk_meta_blit3d_fs_spv, sizeof(loongvk_meta_blit3d_fs_spv));
   if (!device->meta.gpu.resolve_vs || !device->meta.gpu.resolve_fs ||
       !device->meta.gpu.blit_fs || !device->meta.gpu.blit_fs_3d)
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);

   const VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   if (loongvk_CreateDescriptorSetLayout(dev, &set_info, NULL,
                                   &device->meta.gpu.set_layout) != VK_SUCCESS)
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);

   const VkPushConstantRange range = {
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      .offset = 0,
      /* 16 bytes carry the 2D mapping (scale + offset); the 3D blit shader
       * appends the slice index, so the range covers 20 bytes rounded up.
       * Every stage pushes less than the range, which is allowed. */
      .size = 32,
   };
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &device->meta.gpu.set_layout,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &range,
   };
   if (vk_common_CreatePipelineLayout(dev, &layout_info, NULL,
                              &device->meta.gpu.pipeline_layout) != VK_SUCCESS)
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);

   const VkDescriptorPoolSize pool_size = {
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .descriptorCount = 1024,
   };
   const VkDescriptorPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
      .maxSets = 1024,
      .poolSizeCount = 1,
      .pPoolSizes = &pool_size,
   };
   if (loongvk_CreateDescriptorPool(dev, &pool_info, NULL,
                              &device->meta.gpu.descriptor_pool) != VK_SUCCESS)
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);

   return VK_SUCCESS;
}

__attribute__((unused)) 
/* Formats the internal GPU blit/resolve path may handle.  The shader samples
 * and writes normalized values, so the round trip is bit-exact exactly when the
 * format's sample/write path is a bijection: true for the normalized and float
 * storage below, and also for 8-bit sRGB (the sampler decodes and the render
 * target re-encodes, and for 8 bits that round trip is the identity). */
static bool
loongvk_meta_gpu_format_supported(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_B8G8R8A8_UNORM:
   case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
    /* sRGB storage: the sampler decodes and the render target re-encodes, and
     * for 8-bit sRGB that round trip is the identity, so a shader blit copies
     * the stored bytes exactly. */
   case VK_FORMAT_R8G8B8A8_SRGB:
   case VK_FORMAT_B8G8R8A8_SRGB:
   case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
   case VK_FORMAT_R8G8_UNORM:
   case VK_FORMAT_R8_UNORM:
   /* Wider storage that round-trips through the shader exactly: the stored
    * value is representable in float32 and quantizes back to itself. */
   case VK_FORMAT_R16G16B16A16_UNORM:
    /* R16G16B16A16_SFLOAT stays on the host path: the internal blit pipeline
     * re-encodes fp16 through the same export tuple the application render path
     * uses (loongvk_format.c lists FLOAT32/4 for this format where the 8-bit
     * and UNORM16 entries use FLOAT16/2), and the round trip is not bit-exact.
     * Add the format here once that tuple is fixed. */
   case VK_FORMAT_R16G16_UNORM:
   case VK_FORMAT_R16_UNORM:
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
   case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
   case VK_FORMAT_R10X6G10X6B10X6A10X6_UNORM_4PACK16:
   /* 32-bit float storage round-trips exactly (a float32 value is its own
    * float32), so the shader path copies it bit for bit.  It is also the only
    * correct path for a 4x surface of these formats: the host resolve/copy
    * decode (loongvk_4x_pixel_offset) is the RGBA8 tile layout and cannot
    * address a 16-byte texel, so a 4x R32G32B32A32_SFLOAT resolve reads
    * zeros. */
   case VK_FORMAT_R32G32B32A32_SFLOAT:
   case VK_FORMAT_R32G32_SFLOAT:
   case VK_FORMAT_R32_SFLOAT:
      return true;
   default:
      return false;
   }
}

/* ------------------------------------------------------------------ *
 * Internal GPU blit path.
 *
 * The blit and the 4x resolve use real Vulkan objects built from the embedded
 * SPIR-V (loongvk_meta_spirv.h) and record ordinary draws into the application
 * command buffer, i.e. the same machinery the application pipeline path uses.
 * ------------------------------------------------------------------ */

static VkResult
loongvk_meta_gpu_ensure(struct loongvk_device *device)
{
   if (device->meta.gpu.pipeline_layout && device->meta.gpu.resolve_vs)
      return VK_SUCCESS;
   simple_mtx_lock(&device->meta.gpu_lock);
   VkResult result = (device->meta.gpu.pipeline_layout &&
                      device->meta.gpu.resolve_vs)
                        ? VK_SUCCESS
                        : loongvk_meta_gpu_init(device);
   simple_mtx_unlock(&device->meta.gpu_lock);
   return result;
}

static VkSampler
loongvk_meta_gpu_sampler(struct loongvk_device *device, VkFilter filter)
{
   const unsigned index = filter == VK_FILTER_LINEAR ? 1u : 0u;
   if (device->meta.gpu.blit_samplers[index])
      return device->meta.gpu.blit_samplers[index];
   simple_mtx_lock(&device->meta.gpu_lock);
   if (device->meta.gpu.blit_samplers[index]) {
      VkSampler cached = device->meta.gpu.blit_samplers[index];
      simple_mtx_unlock(&device->meta.gpu_lock);
      return cached;
   }
   const VkSamplerCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = filter,
      .minFilter = filter,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .maxLod = 0.0f,
   };
   VkSampler sampler = VK_NULL_HANDLE;
   if (loongvk_CreateSampler(loongvk_device_to_handle(device), &info, NULL,
                       &sampler) == VK_SUCCESS)
      device->meta.gpu.blit_samplers[index] = sampler;
   simple_mtx_unlock(&device->meta.gpu_lock);
   return sampler;
}

/* View type used to address one slice or layer of an image: a 3D image is
 * reached either through a core 2D_ARRAY view (whose baseArrayLayer selects
 * the depth slice, VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT) or through a
 * VK_EXT_image_2d_view_of_3d slice view, everything else through a plain 2D
 * view.  When the image carries neither opt-in the driver rejects the view
 * and the caller falls back to the host path.  The array view needs the array
 * sampler in the shader; the slice view does not, which is what the caller
 * keys the pipeline on. */
static VkImageViewType
loongvk_meta_gpu_view_type(const struct loongvk_device *device,
                           const struct loongvk_image *image)
{
   if (image->vk.image_type != VK_IMAGE_TYPE_3D)
      return VK_IMAGE_VIEW_TYPE_2D;
   if (image->vk.create_flags & VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT)
      return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
   (void)device;
   return VK_IMAGE_VIEW_TYPE_2D;
}

static VkImageView
loongvk_meta_gpu_image_view_unlocked(struct loongvk_device *device,
                                     struct loongvk_image *image)
{
   if (image->gpu_view)
      return image->gpu_view;
   /* A 3D image exposes its depth slices through a 2D_ARRAY view over the
    * chosen slice (VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT is required for
    * that, and view creation fails without it, which sends the region back to
    * the host path). */
   const VkImageViewCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = loongvk_image_to_handle(image),
      .viewType = loongvk_meta_gpu_view_type(device, image),
      .format = image->vk.format,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   VkImageView view = VK_NULL_HANDLE;
   if (loongvk_CreateImageView(loongvk_device_to_handle(device), &info, NULL,
                         &view) != VK_SUCCESS)
      return VK_NULL_HANDLE;
   image->gpu_view = view;
   return view;
}

static VkImageView
loongvk_meta_gpu_image_view(struct loongvk_device *device,
                            struct loongvk_image *image)
{
   simple_mtx_lock(&device->meta.gpu_lock);
   VkImageView view = loongvk_meta_gpu_image_view_unlocked(device, image);
   simple_mtx_unlock(&device->meta.gpu_lock);
   return view;
}

static VkImageView
loongvk_meta_gpu_image_view_subresource_unlocked(struct loongvk_device *device,
                                                 struct loongvk_image *image,
                                                 uint32_t mip, uint32_t layer);

/* View for an arbitrary (mip, layer) subresource.  (0,0) is cached in
 * gpu_view; other subresources use a small per-image cache, and a request
 * beyond it declines so the caller keeps the host path. */
static VkImageView
loongvk_meta_gpu_image_view_subresource(struct loongvk_device *device,
                                        struct loongvk_image *image,
                                        uint32_t mip, uint32_t layer)
{
   simple_mtx_lock(&device->meta.gpu_lock);
   VkImageView result =
      loongvk_meta_gpu_image_view_subresource_unlocked(device, image, mip,
                                                       layer);
   simple_mtx_unlock(&device->meta.gpu_lock);
   return result;
}

static VkImageView
loongvk_meta_gpu_image_view_subresource_unlocked(struct loongvk_device *device,
                                                 struct loongvk_image *image,
                                                 uint32_t mip, uint32_t layer)
{
   if (!mip && !layer)
      return loongvk_meta_gpu_image_view_unlocked(device, image);
   for (unsigned i = 0; i < image->gpu_sub_view_count; i++) {
      if (image->gpu_sub_views[i].mip == mip &&
          image->gpu_sub_views[i].layer == layer)
         return image->gpu_sub_views[i].view;
   }
   if (image->gpu_sub_view_count >= ARRAY_SIZE(image->gpu_sub_views))
      return VK_NULL_HANDLE;
   const VkImageViewCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = loongvk_image_to_handle(image),
      .viewType = loongvk_meta_gpu_view_type(device, image),
      .format = image->vk.format,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, layer, 1},
   };
   VkImageView view = VK_NULL_HANDLE;
   if (loongvk_CreateImageView(loongvk_device_to_handle(device), &info, NULL,
                               &view) != VK_SUCCESS)
      return VK_NULL_HANDLE;
   image->gpu_sub_views[image->gpu_sub_view_count].mip = mip;
   image->gpu_sub_views[image->gpu_sub_view_count].layer = layer;
   image->gpu_sub_views[image->gpu_sub_view_count].view = view;
   image->gpu_sub_view_count++;
   return view;
}

/* Build a full-screen-triangle pipeline that renders into dst with the given
 * fragment shader (the blit FS or the sampler2DMS resolve FS). */
static VkPipeline
loongvk_meta_gpu_make_pipeline(struct loongvk_device *device,
                               struct loongvk_image *dst,
                               VkShaderModule fs_module)
{
   VkDevice dev = loongvk_device_to_handle(device);
   const VkPipelineShaderStageCreateInfo stages[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = device->meta.gpu.resolve_vs,
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = fs_module,
         .pName = "main",
      },
   };
   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkViewport viewport = {
      .x = 0.0f,
      .y = 0.0f,
      .width = (float)dst->vk.extent.width,
      .height = (float)dst->vk.extent.height,
      .minDepth = 0.0f,
      .maxDepth = 1.0f,
   };
   const VkRect2D scissor = {
      .offset = {0, 0},
      .extent = {dst->vk.extent.width, dst->vk.extent.height},
   };
   const VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &viewport,
      .scissorCount = 1,
      .pScissors = &scissor,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
      .lineWidth = 1.0f,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineColorBlendAttachmentState cb_att = {
      .blendEnable = VK_FALSE,
      .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
   };
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &cb_att,
   };
   const VkFormat dst_format = dst->vk.format;
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &dst_format,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering,
      .stageCount = 2,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pColorBlendState = &cb,
      .layout = device->meta.gpu.pipeline_layout,
   };
   VkPipeline pipeline = VK_NULL_HANDLE;
   if (vk_common_CreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &info, NULL,
                                 &pipeline) != VK_SUCCESS)
      return VK_NULL_HANDLE;
   return pipeline;
}

static VkPipeline
loongvk_meta_gpu_blit_pipeline(struct loongvk_device *device,
                               struct loongvk_image *dst, bool src_array_view)
{
   const unsigned index = src_array_view ? 1u : 0u;
   if (dst->gpu_blit_pipeline[index])
      return dst->gpu_blit_pipeline[index];
   simple_mtx_lock(&device->meta.gpu_lock);
   if (!dst->gpu_blit_pipeline[index])
      dst->gpu_blit_pipeline[index] = loongvk_meta_gpu_make_pipeline(
         device, dst, src_array_view ? device->meta.gpu.blit_fs_3d
                                     : device->meta.gpu.blit_fs);
   VkPipeline pipeline = dst->gpu_blit_pipeline[index];
   simple_mtx_unlock(&device->meta.gpu_lock);
   return pipeline;
}



/* Allocate and fill one combined image sampler descriptor from the internal
 * pool, pointing at the given view. */
static VkDescriptorSet
loongvk_meta_gpu_alloc_set_unlocked(struct loongvk_device *device,
                                    VkSampler sampler, VkImageView view)
{
   const VkDescriptorSetAllocateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = device->meta.gpu.descriptor_pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &device->meta.gpu.set_layout,
   };
   VkDescriptorSet set = VK_NULL_HANDLE;
   if (loongvk_AllocateDescriptorSets(loongvk_device_to_handle(device),
                                      &set_info, &set) != VK_SUCCESS)
      return VK_NULL_HANDLE;
   const VkDescriptorImageInfo image_info = {
      .sampler = sampler,
      .imageView = view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set,
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .pImageInfo = &image_info,
   };
   loongvk_UpdateDescriptorSets(loongvk_device_to_handle(device), 1, &write, 0,
                                NULL);
   return set;
}




/* All lazily created internal objects go through these wrappers, which take
 * the device lock: command buffers may be recorded from several threads. */
static VkDescriptorSet
loongvk_meta_gpu_alloc_set(struct loongvk_device *device, VkSampler sampler,
                           VkImageView view)
{
   simple_mtx_lock(&device->meta.gpu_lock);
   VkDescriptorSet set = loongvk_meta_gpu_alloc_set_unlocked(device, sampler,
                                                             view);
   simple_mtx_unlock(&device->meta.gpu_lock);
   return set;
}

static VkDescriptorSet
loongvk_meta_gpu_layer_set_unlocked(struct loongvk_device *device,
                                    struct loongvk_image *src,
                                    VkSampler sampler, uint32_t layer,
                                    VkImageView view, unsigned findex);

static VkDescriptorSet
loongvk_meta_gpu_layer_set(struct loongvk_device *device,
                           struct loongvk_image *src, VkSampler sampler,
                           uint32_t layer, VkImageView view, unsigned findex)
{
   simple_mtx_lock(&device->meta.gpu_lock);
   VkDescriptorSet set = loongvk_meta_gpu_layer_set_unlocked(
      device, src, sampler, layer, view, findex);
   simple_mtx_unlock(&device->meta.gpu_lock);
   return set;
}

/* The internal draws sample the source and render into the destination, so
 * both must be in GENERAL for the descriptor and rendering state to be
 * consistent with what the application recorded (its barriers leave them in
 * transfer layouts).  LoongVK's barrier is a sequencing point, so this costs
 * no packet; it keeps the layout model - and the validation layer - happy. */
static void
loongvk_meta_gpu_transition_to_general(struct loongvk_cmd_buffer *cmd,
                                       const struct loongvk_image *src,
                                       const struct loongvk_image *dst,
                                       const VkImageSubresourceRange *src_range,
                                       const VkImageSubresourceRange *dst_range)
{
   VkImageMemoryBarrier barriers[2];
   uint32_t count = 0;
   if (src) {
      barriers[count++] = (VkImageMemoryBarrier) {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
         .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = loongvk_image_to_handle((struct loongvk_image *)src),
         .subresourceRange = *src_range,
      };
   }
   if (dst) {
      barriers[count++] = (VkImageMemoryBarrier) {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
         .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = loongvk_image_to_handle((struct loongvk_image *)dst),
         .subresourceRange = *dst_range,
      };
   }
   if (count)
      loongvk_CmdPipelineBarrier(loongvk_cmd_buffer_to_handle(cmd),
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 0, 0, NULL, 0, NULL, count, barriers);
}

/* Descriptor set for one array layer of the source image (plus its sampler).
 * Layer 0 keeps the simple per-image cache; deeper layers use the bounded
 * per-image table, and a request beyond it declines to the host path. */
static VkDescriptorSet
loongvk_meta_gpu_layer_set_unlocked(struct loongvk_device *device,
                                    struct loongvk_image *src,
                                    VkSampler sampler, uint32_t layer,
                                    VkImageView view, unsigned findex)
{
   if (layer == 0)
      return src->gpu_sets[findex];

   VkDescriptorSet set = VK_NULL_HANDLE;
   for (unsigned i = 0; i < src->gpu_layer_set_count; i++) {
      if (src->gpu_layer_sets[i].layer == layer) {
         if (!src->gpu_layer_sets[i].set[findex]) {
            set = src->gpu_layer_sets[i].set[findex] =
               loongvk_meta_gpu_alloc_set_unlocked(device, sampler, view);
            return set;
         }
         return src->gpu_layer_sets[i].set[findex];
      }
   }
   if (src->gpu_layer_set_count >= ARRAY_SIZE(src->gpu_layer_sets))
      return VK_NULL_HANDLE;
   set = loongvk_meta_gpu_alloc_set_unlocked(device, sampler, view);
   if (!set)
      return VK_NULL_HANDLE;
   src->gpu_layer_sets[src->gpu_layer_set_count].layer = layer;
   src->gpu_layer_sets[src->gpu_layer_set_count].set[findex] = set;
   src->gpu_layer_set_count++;
   return set;
}

/* GPU 4x MSAA resolve: the same machinery as the blit, with the sampler2DMS
 * averaging shader.  The varying spans the destination viewport, so
 * ivec2(v_uv * textureSize(ms)) is the destination pixel and the push
 * constant delta (srcOffset - dstOffset) turns it into the source pixel. */
bool
loongvk_meta_gpu_resolve(struct loongvk_cmd_buffer *cmd,
                         struct loongvk_image *src, struct loongvk_image *dst,
                         const VkImageResolve2 *region)
{
   /* The GPU path records a rendering scope of its own, and a command buffer
    * can only be inside one scope at a time: loongvk_CmdBeginRendering rejects
    * a nested begin with VK_ERROR_FEATURE_NOT_PRESENT.  The resolve that
    * loongvk_CmdEndRendering performs for an MSAA attachment runs while the
    * application's scope is still open, so the GPU path has to decline there
    * and leave the deferred (host) path in charge.  Without this guard the
    * meta scope never opens, the meta's own CmdEndRendering resolves the
    * *outer* attachment again, and the two functions recurse until the stack
    * overflows. */
   if (cmd->state.render.active)
      return false;

   if (!src || !dst || !region || !src->binding.bo || !dst->binding.bo ||
       src->vk.image_type != VK_IMAGE_TYPE_2D ||
       dst->vk.image_type != VK_IMAGE_TYPE_2D ||
       src->vk.samples != VK_SAMPLE_COUNT_4_BIT ||
       dst->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       !loongvk_meta_gpu_format_supported(src->vk.format) ||
       dst->vk.format != src->vk.format ||
       /* Compare the mip-level extents (the destination is the full-size image
        * with mips) and let a non-zero destination mip through the GPU path. */
       src->vk.extent.width !=
          vk_image_mip_level_extent(&dst->vk,
                                    region->dstSubresource.mipLevel).width ||
       src->vk.extent.height !=
          vk_image_mip_level_extent(&dst->vk,
                                    region->dstSubresource.mipLevel).height ||
       /* Any array layer is supported through the per-(mip,layer) view and
        * descriptor-set caches; a request past the bounded cache declines
        * below, so the region keeps the host path.  A multiview resolve
        * names one layer per recorded call (the attachment resolve walks
        * viewMask itself and loongvk_CmdResolveImage2 splits a multi-layer
        * region), so only layerCount 1 is handled here. */
       region->srcSubresource.layerCount != 1 ||
       region->dstSubresource.layerCount != 1 ||
       region->srcSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
       !region->extent.width || !region->extent.height ||
       (uint64_t)region->srcOffset.x + region->extent.width >
          src->vk.extent.width ||
       (uint64_t)region->srcOffset.y + region->extent.height >
          src->vk.extent.height ||
       (uint64_t)region->dstOffset.x + region->extent.width >
          dst->vk.extent.width ||
       (uint64_t)region->dstOffset.y + region->extent.height >
          dst->vk.extent.height)
      return false;

   struct loongvk_device *device =
      container_of(cmd->vk.base.device, struct loongvk_device, vk);
   if (loongvk_meta_gpu_ensure(device) != VK_SUCCESS)
      return false;

   const uint32_t src_layer = region->srcSubresource.baseArrayLayer;
   const uint32_t dst_layer = region->dstSubresource.baseArrayLayer;
   VkImageView src_view = loongvk_meta_gpu_image_view_subresource(
      device, src, region->srcSubresource.mipLevel, src_layer);
   VkImageView dst_view = loongvk_meta_gpu_image_view_subresource(
      device, dst, region->dstSubresource.mipLevel, dst_layer);
   VkSampler sampler = loongvk_meta_gpu_sampler(device, VK_FILTER_NEAREST);
   if (!src_view || !dst_view || !sampler)
      return false;

   /* The source descriptor set is cached per array layer (the same table the
    * multi-layer GPU blit uses), so a resolve of layer N binds the set that
    * points at layer N's view. */
   simple_mtx_lock(&device->meta.gpu_lock);
   VkDescriptorSet src_set = loongvk_meta_gpu_layer_set_unlocked(
      device, src, sampler, src_layer, src_view, 0);
   /* The layer table only allocates for layers past 0 - layer 0's slot is the
    * blit's own per-image cache and is still empty on an image that has only
    * ever been resolved.  For a 2D image that set's view is the same
    * full-subresource view this path needs (gpu_view), so creating it here
    * cannot disturb a later blit. */
   if (!src_set && src_layer == 0)
      src_set = src->gpu_sets[0] =
         loongvk_meta_gpu_alloc_set_unlocked(device, sampler, src_view);
   simple_mtx_unlock(&device->meta.gpu_lock);
   if (!src_set)
      return false;

   simple_mtx_lock(&device->meta.gpu_lock);
   if (!dst->gpu_resolve_pipeline)
      dst->gpu_resolve_pipeline = loongvk_meta_gpu_make_pipeline(
         device, dst, device->meta.gpu.resolve_fs);
   const bool have_resolve_pipeline = dst->gpu_resolve_pipeline != VK_NULL_HANDLE;
   simple_mtx_unlock(&device->meta.gpu_lock);
   if (!have_resolve_pipeline)
      return false;
    /* The cached pipeline bakes the IMAGE extent into its static viewport; a
     * mip-level destination view is smaller, so build a viewport-correct
     * variant for it. */
   VkPipeline resolve_pipeline = dst->gpu_resolve_pipeline;
   const VkExtent3D dst_mip_extent =
      vk_image_mip_level_extent(&dst->vk, region->dstSubresource.mipLevel);
   if (dst_mip_extent.width != dst->vk.extent.width ||
       dst_mip_extent.height != dst->vk.extent.height) {
      struct loongvk_image shim = *dst;
      shim.vk.extent = dst_mip_extent;
      resolve_pipeline = loongvk_meta_gpu_make_pipeline(
         device, &shim, device->meta.gpu.resolve_fs);
      if (!resolve_pipeline)
         return false;
   }

   const int32_t delta[2] = {
      region->srcOffset.x - region->dstOffset.x,
      region->srcOffset.y - region->dstOffset.y,
   };

   VkCommandBuffer handle = loongvk_cmd_buffer_to_handle(cmd);
   const VkImageSubresourceRange src_range = {
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, src_layer, 1};
   const VkImageSubresourceRange dst_range = {
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, dst_layer, 1};
   loongvk_meta_gpu_transition_to_general(cmd, src, dst, &src_range, &dst_range);
   const VkRenderingAttachmentInfo attachment = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = dst_view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{region->dstOffset.x, region->dstOffset.y},
                     {region->extent.width, region->extent.height}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &attachment,
   };
   loongvk_CmdBeginRendering(handle, &rendering);
   vk_common_CmdBindPipeline(handle, VK_PIPELINE_BIND_POINT_GRAPHICS,
                           resolve_pipeline);
   loongvk_CmdBindDescriptorSets(handle, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                 device->meta.gpu.pipeline_layout, 0, 1,
                                 &src_set, 0, NULL);
   loongvk_CmdPushConstants(handle, device->meta.gpu.pipeline_layout,
                            VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(delta),
                            delta);
   loongvk_CmdDraw(handle, 3, 1, 0, 0);
   loongvk_CmdEndRendering(handle);
   return true;
}

/* Record a GPU blit of one region.  Returns false when the region is outside
 * the supported configuration, in which case the caller keeps the host path. */
bool
loongvk_meta_gpu_blit(struct loongvk_cmd_buffer *cmd, struct loongvk_image *src,
                      struct loongvk_image *dst, const VkImageBlit2 *region,
                      VkFilter filter)
{
   /* The GPU path records a rendering scope of its own, and a command buffer
    * can only be inside one scope at a time: loongvk_CmdBeginRendering rejects
    * a nested begin with VK_ERROR_FEATURE_NOT_PRESENT.  The resolve that
    * loongvk_CmdEndRendering performs for an MSAA attachment runs while the
    * application's scope is still open, so the GPU path has to decline there
    * and leave the deferred (host) path in charge.  Without this guard the
    * meta scope never opens, the meta's own CmdEndRendering resolves the
    * *outer* attachment again, and the two functions recurse until the stack
    * overflows. */
   if (cmd->state.render.active)
      return false;
   /* 2D and 3D images may be mixed: with maintenance8 off a 3D blit keeps both
    * subresources at layerCount 1 and the slice range in the z offsets, which
    * works in either direction.  A host-side copy of a surface must not run
    * before the flushed GFX batch that wrote it has completed
    * (loongvk_execute_commands; the XDMA path documents the same hazard).
    * LOONGVK_GPU_BLIT_MIXED=0 forces the host path. */
   if (src && dst && src->vk.image_type != dst->vk.image_type &&
       !debug_get_bool_option("LOONGVK_GPU_BLIT_MIXED", true))
      return false;
   if (!src || !dst || !region || !src->binding.bo || !dst->binding.bo ||
       (src->vk.image_type != VK_IMAGE_TYPE_2D &&
        src->vk.image_type != VK_IMAGE_TYPE_3D) ||
       (dst->vk.image_type != VK_IMAGE_TYPE_2D &&
        dst->vk.image_type != VK_IMAGE_TYPE_3D) ||
       src->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       dst->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       !loongvk_meta_gpu_format_supported(src->vk.format) ||
       dst->vk.format != src->vk.format ||
       region->srcSubresource.mipLevel >= src->vk.mip_levels ||
       region->dstSubresource.mipLevel >= dst->vk.mip_levels ||
       !region->srcSubresource.layerCount ||
       region->srcSubresource.layerCount !=
          region->dstSubresource.layerCount ||
       (filter != VK_FILTER_NEAREST && filter != VK_FILTER_LINEAR) ||
       !(src->vk.usage & VK_IMAGE_USAGE_SAMPLED_BIT) ||
       !(src->vk.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ||
       !(dst->vk.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
       !(dst->vk.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT))
      return false;

   /* A 3D blit keeps its subresource at one layer - this driver does not
    * advertise maintenance8, so VUID-vkCmdBlitImage-srcImage-00240 applies -
    * and carries the slice range in the z offsets instead, while a 2D image
    * selects its one slice through the subresource.  The GPU path draws one
    * full-screen triangle per element, so both sides must agree on how many
    * there are.  Slicing a 3D image needs
    * VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT; when the image lacks it the
    * view creation below fails and the region falls back to the host path. */
   const bool src_3d = src->vk.image_type == VK_IMAGE_TYPE_3D;
   const bool dst_3d = dst->vk.image_type == VK_IMAGE_TYPE_3D;
   uint32_t src_first, dst_first, layer_count;
   if (src_3d) {
      const int32_t z0 = region->srcOffsets[0].z, z1 = region->srcOffsets[1].z;
      if (z0 < 0 || z1 <= z0 || region->srcSubresource.baseArrayLayer ||
          region->srcSubresource.layerCount != 1 ||
          (uint32_t)z1 > src->levels[region->srcSubresource.mipLevel].depth)
         return false;
      src_first = (uint32_t)z0;
      layer_count = (uint32_t)(z1 - z0);
   } else {
      if (region->srcOffsets[0].z != 0 || region->srcOffsets[1].z != 1 ||
          region->srcSubresource.baseArrayLayer >= src->vk.array_layers ||
          region->srcSubresource.layerCount >
             src->vk.array_layers - region->srcSubresource.baseArrayLayer)
         return false;
      src_first = region->srcSubresource.baseArrayLayer;
      layer_count = region->srcSubresource.layerCount;
   }
   if (dst_3d) {
      const int32_t z0 = region->dstOffsets[0].z, z1 = region->dstOffsets[1].z;
      if (z0 < 0 || z1 <= z0 || region->dstSubresource.baseArrayLayer ||
          region->dstSubresource.layerCount != 1 ||
          (uint32_t)z1 > dst->levels[region->dstSubresource.mipLevel].depth ||
          layer_count != (uint32_t)(z1 - z0))
         return false;
      dst_first = (uint32_t)z0;
   } else {
      /* A 2D destination can only receive as many elements as its
       * subresource selects, which pins a 3D source to that same span (one
       * layer, per the 3D rule above). */
      if (region->dstOffsets[0].z != 0 || region->dstOffsets[1].z != 1 ||
          region->dstSubresource.baseArrayLayer >= dst->vk.array_layers ||
          region->dstSubresource.layerCount >
             dst->vk.array_layers - region->dstSubresource.baseArrayLayer ||
          (src_3d && region->dstSubresource.layerCount != 1) ||
          layer_count != region->dstSubresource.layerCount)
         return false;
      dst_first = region->dstSubresource.baseArrayLayer;
   }
   if (!layer_count)
      return false;

   const int32_t dx0 = region->dstOffsets[0].x;
   const int32_t dy0 = region->dstOffsets[0].y;
   const int32_t dx1 = region->dstOffsets[1].x;
   const int32_t dy1 = region->dstOffsets[1].y;
   const int32_t sx0 = region->srcOffsets[0].x;
   const int32_t sy0 = region->srcOffsets[0].y;
   const int32_t sx1 = region->srcOffsets[1].x;
   const int32_t sy1 = region->srcOffsets[1].y;
   const int32_t dw = dx1 - dx0, dh = dy1 - dy0;
   const int32_t sw = sx1 - sx0, sh = sy1 - sy0;
   if (dw <= 0 || dh <= 0 || sw <= 0 || sh <= 0 || dx0 < 0 || dy0 < 0)
      return false;
   if (region->dstSubresource.mipLevel >= dst->vk.mip_levels ||
       region->srcSubresource.mipLevel >= src->vk.mip_levels)
      return false;
   if ((uint32_t)dx1 > dst->levels[region->dstSubresource.mipLevel].width ||
       (uint32_t)dy1 > dst->levels[region->dstSubresource.mipLevel].height ||
       sx0 < 0 || sy0 < 0 ||
       (uint32_t)sx1 > src->levels[region->srcSubresource.mipLevel].width ||
       (uint32_t)sy1 > src->levels[region->srcSubresource.mipLevel].height)
      return false;

   struct loongvk_device *device =
      container_of(cmd->vk.base.device, struct loongvk_device, vk);
   if (loongvk_meta_gpu_ensure(device) != VK_SUCCESS)
      return false;

   const uint32_t src_mip = region->srcSubresource.mipLevel;
   const uint32_t dst_mip = region->dstSubresource.mipLevel;
   /* Every layer needs its own view and descriptor set; both per-image caches
    * bound how many layers one call may cover, and beyond that the host path
    * takes over.  All of them are resolved before anything is recorded, so a
    * failure here cannot leave half a blit in the command buffer for the host
    * fallback to repeat. */
   if (layer_count > LOONGVK_MAX_BLIT_LAYERS)
      return false;

   VkSampler sampler = loongvk_meta_gpu_sampler(device, filter);
   if (!sampler)
      return false;

   const unsigned findex = filter == VK_FILTER_LINEAR ? 1u : 0u;
   VkImageView src_views[LOONGVK_MAX_BLIT_LAYERS];
   VkImageView dst_views[LOONGVK_MAX_BLIT_LAYERS];
   for (uint32_t i = 0; i < layer_count; i++) {
      src_views[i] = loongvk_meta_gpu_image_view_subresource(
         device, src, src_mip, src_first + i);
      dst_views[i] = loongvk_meta_gpu_image_view_subresource(
         device, dst, dst_mip, dst_first + i);
      if (!src_views[i] || !dst_views[i])
         return false;
   }

   simple_mtx_lock(&device->meta.gpu_lock);
   if (!src->gpu_sets[findex])
      src->gpu_sets[findex] =
         loongvk_meta_gpu_alloc_set_unlocked(device, sampler, src_views[0]);
   const bool have_set = src->gpu_sets[findex] != VK_NULL_HANDLE;
   simple_mtx_unlock(&device->meta.gpu_lock);
   if (!have_set)
      return false;

   VkDescriptorSet layer_sets[LOONGVK_MAX_BLIT_LAYERS];
   for (uint32_t i = 0; i < layer_count; i++) {
      layer_sets[i] = loongvk_meta_gpu_layer_set(
         device, src, sampler, src_first + i, src_views[i], findex);
      if (!layer_sets[i])
         return false;
   }

   /* A 3D source sampled through a 2D_ARRAY view selects its slice in the
    * shader; one sampled through an EXT 2D slice view already carries the
    * slice in the view, so its push constant stays zero. */
   const bool src_array_view =
      loongvk_meta_gpu_view_type(device, src) == VK_IMAGE_VIEW_TYPE_2D_ARRAY;
   VkPipeline pipeline = loongvk_meta_gpu_blit_pipeline(device, dst,
                                                        src_array_view);
   if (!pipeline)
      return false;

   /* The VS varying spans the full destination viewport, so the shader maps
    * it onto the source region with u' = u * scale + offset where
    *   scale  = dst_extent * src_region / (dst_region * src_extent)
    *   offset = (src_origin - dst_origin * src_region / dst_region) / src_extent
    */
   /* The VS varying spans the destination pipeline viewport, which is the
    * image's base extent, while the render area (and the region offsets) live
    * in the destination mip level's coordinates; the sampled texture()
    * normalizes by the source mip level's extent. */
   const float sx_ratio = (float)sw / (float)dw;
   const float sy_ratio = (float)sh / (float)dh;
   const float src_level_w = (float)src->levels[src_mip].width;
   const float src_level_h = (float)src->levels[src_mip].height;
   const float pc[5] = {
      ((float)dst->vk.extent.width * sx_ratio) / src_level_w,
      ((float)dst->vk.extent.height * sy_ratio) / src_level_h,
      ((float)sx0 - (float)dx0 * sx_ratio) / src_level_w,
      ((float)sy0 - (float)dy0 * sy_ratio) / src_level_h,
      /* Slice index for the sampler2DArray variant; ignored (and zero) for a
       * 2D source. */
      (float)src_first,
   };

   VkCommandBuffer handle = loongvk_cmd_buffer_to_handle(cmd);
   const VkImageSubresourceRange src_range = {
      VK_IMAGE_ASPECT_COLOR_BIT, src_mip, 1, src_first, layer_count};
   const VkImageSubresourceRange dst_range = {
      VK_IMAGE_ASPECT_COLOR_BIT, dst_mip, 1, dst_first, layer_count};
   loongvk_meta_gpu_transition_to_general(cmd, src, dst, &src_range, &dst_range);
   for (uint32_t i = 0; i < layer_count; i++) {
      const VkRenderingAttachmentInfo attachment = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = dst_views[i],
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo rendering = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{dx0, dy0}, {(uint32_t)dw, (uint32_t)dh}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &attachment,
      };
      loongvk_CmdBeginRendering(handle, &rendering);
      vk_common_CmdBindPipeline(handle, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                pipeline);
      loongvk_CmdBindDescriptorSets(handle, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    device->meta.gpu.pipeline_layout, 0, 1,
                                    &layer_sets[i], 0, NULL);
      /* The 3D shader samples the slice this draw renders into, so the
       * per-draw slice index has to travel in the push constants. */
      const float pc_slice[5] = {pc[0], pc[1], pc[2], pc[3],
                                 src_array_view ? (float)(src_first + i) : 0.0f};
      loongvk_CmdPushConstants(handle, device->meta.gpu.pipeline_layout,
                               VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                               src_array_view ? sizeof(pc_slice) : 16,
                               src_array_view ? pc_slice : pc);
      loongvk_CmdDraw(handle, 3, 1, 0, 0);
      loongvk_CmdEndRendering(handle);
   }
   if (getenv("LOONGVK_GPU_BLIT_TRACE"))
      fprintf(stderr,
              "loongvk: gpu blit src=%ux%u dst=%ux%u region=%d,%d %ux%u "
              "layers=%u filter=%d\n",
              src->vk.extent.width, src->vk.extent.height,
              dst->vk.extent.width, dst->vk.extent.height, dx0, dy0,
              (unsigned)dw, (unsigned)dh, layer_count, (int)filter);
   return true;
}
static void
loongvk_meta_gpu_finish(struct loongvk_device *device)
{
   VkDevice dev = loongvk_device_to_handle(device);
   if (device->meta.gpu.resolve_pipeline)
      vk_common_DestroyPipeline(dev, device->meta.gpu.resolve_pipeline, NULL);
   if (device->meta.gpu.blit_pipeline)
      vk_common_DestroyPipeline(dev, device->meta.gpu.blit_pipeline, NULL);
   if (device->meta.gpu.descriptor_pool)
      loongvk_DestroyDescriptorPool(dev, device->meta.gpu.descriptor_pool, NULL);
   if (device->meta.gpu.pipeline_layout)
      vk_common_DestroyPipelineLayout(dev, device->meta.gpu.pipeline_layout, NULL);
   if (device->meta.gpu.set_layout)
      vk_common_DestroyDescriptorSetLayout(dev, device->meta.gpu.set_layout, NULL);
   for (unsigned i = 0; i < 2; i++) {
      if (device->meta.gpu.blit_samplers[i])
         loongvk_DestroySampler(dev, device->meta.gpu.blit_samplers[i], NULL);
   }
   if (device->meta.gpu.blit_fs)
      vk_common_DestroyShaderModule(dev, device->meta.gpu.blit_fs, NULL);
   if (device->meta.gpu.blit_fs_3d)
      vk_common_DestroyShaderModule(dev, device->meta.gpu.blit_fs_3d, NULL);
   if (device->meta.gpu.resolve_fs)
      vk_common_DestroyShaderModule(dev, device->meta.gpu.resolve_fs, NULL);
   if (device->meta.gpu.resolve_vs)
      vk_common_DestroyShaderModule(dev, device->meta.gpu.resolve_vs, NULL);
   memset(&device->meta.gpu, 0, sizeof(device->meta.gpu));
}

VkResult
loongvk_meta_init(struct loongvk_device *device)
{
   if (!device->meta.gpu_lock_ready) {
      simple_mtx_init(&device->meta.gpu_lock, mtx_plain);
      device->meta.gpu_lock_ready = true;
   }
   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   VkResult result = loongvk_meta_shader_create(
      device, loongvk_meta_build_depth_clear_vs(), &options,
      VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_1_BIT, 1,
      &device->meta.depth_clear_vs);
   if (result != VK_SUCCESS)
      return result;

   result = loongvk_meta_shader_create(
      device, loongvk_meta_build_resolve_vs(), &options, VK_FORMAT_UNDEFINED,
      VK_SAMPLE_COUNT_1_BIT, 1, &device->meta.resolve_vs);
   if (result != VK_SUCCESS)
      return result;

   const struct lco_compile_options depth_fs_options = {
      .validate_ir = true,
      .target.fragment_output_count = 1,
      .target.fragment_export_formats = {LCO_FRAGMENT_EXPORT_FLOAT16},
      .target.fragment_export_channels = {2},
   };
   result = loongvk_meta_shader_create(
      device, loongvk_meta_build_depth_clear_fs(), &depth_fs_options,
      VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_1_BIT, 1,
      &device->meta.depth_clear_fs);
   if (result == VK_SUCCESS) {
      const struct lco_compile_options msaa_options = {
         .validate_ir = true,
         .target.fragment_output_count = 1,
         .target.fragment_export_formats = {LCO_FRAGMENT_EXPORT_FLOAT16},
         .target.fragment_export_channels = {2},
         .target.multisample = true,
         .target.sample_mask = 0xf,
      };
      result = loongvk_meta_shader_create(
         device, loongvk_meta_build_depth_clear_fs(), &msaa_options,
         VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_4_BIT, 0xf,
         &device->meta.depth_clear_fs_msaa);
   }
   /* The internal GPU resolve/blit objects are built on first use (the
    * recording phase), not at device creation. */
   struct loongvk_shader_code *shader = NULL;
   if (result == VK_SUCCESS)
      result = loongvk_meta_get_clear_shader(
         device, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_4_BIT, &shader);
   if (result == VK_SUCCESS)
      result = loongvk_meta_get_resolve_shader(
         device, VK_FORMAT_R8G8B8A8_UNORM, &shader);
   if (result != VK_SUCCESS)
      loongvk_meta_finish(device);
   return result;
}

void
loongvk_meta_finish(struct loongvk_device *device)
{
   for (uint32_t i = 0; i < device->meta.color_shader_count; i++) {
      struct loongvk_meta_color_shader *shader =
         &device->meta.color_shaders[i];
      if (shader->resolve_ready)
         loongvk_meta_shader_finish(device, &shader->resolve);
      if (shader->clear_ready)
         loongvk_meta_shader_finish(device, &shader->clear);
   }
   device->meta.color_shader_count = 0;
   if (device->meta.point_gs_shader) {
      loongvk_meta_destroy_gs_shader(device,
                                     device->meta.point_gs_shader);
      device->meta.point_gs_shader = NULL;
   }
   loongvk_meta_shader_finish(device, &device->meta.depth_clear_fs);
   loongvk_meta_shader_finish(device, &device->meta.depth_clear_fs_msaa);
   loongvk_meta_shader_finish(device, &device->meta.depth_clear_vs);
   loongvk_meta_shader_finish(device, &device->meta.resolve_vs);
   /* Release the lazily built internal GPU blit/resolve objects; the helper
    * zeroes .gpu so running twice (device-creation failure) is harmless. */
   loongvk_meta_gpu_finish(device);
   /* Idempotent for the same reason: the failure path finishes meta twice. */
   if (device->meta.gpu_lock_ready) {
      device->meta.gpu_lock_ready = false;
      simple_mtx_destroy(&device->meta.gpu_lock);
   }
}

static void
loongvk_meta_image_view(struct loongvk_image_view *view,
                        struct loongvk_image *image, uint32_t mip_level,
                        uint32_t array_layer)
{
   memset(view, 0, sizeof(*view));
   view->vk.image = &image->vk;
   view->vk.view_type = VK_IMAGE_VIEW_TYPE_2D;
   view->vk.format = image->vk.format;
   view->vk.view_format = image->vk.format;
   view->vk.swizzle = (VkComponentMapping) {
      VK_COMPONENT_SWIZZLE_R,
      VK_COMPONENT_SWIZZLE_G,
      VK_COMPONENT_SWIZZLE_B,
      VK_COMPONENT_SWIZZLE_A,
   };
   view->vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   view->vk.base_mip_level = mip_level;
   view->vk.level_count = 1;
   view->vk.base_array_layer = array_layer;
   view->vk.layer_count = 1;
   view->vk.extent = vk_image_mip_level_extent(&image->vk, mip_level);
   view->vk.usage = image->vk.usage;
}

static VkResult
loongvk_meta_color_draw(struct loongvk_device *device,
                        struct loongvk_shader_code *vs,
                        struct loongvk_shader_code *fs,
                        struct loongvk_image_view *dst,
                        const struct loongvk_image_view *src,
                        const VkRect2D *rect, const void *push_constants,
                        size_t push_constant_size)
{
   struct loongvk_image *image =
      container_of(dst->vk.image, struct loongvk_image, vk);
   if (!image || !image->binding.bo || !rect || rect->offset.x < 0 ||
       rect->offset.y < 0 || !rect->extent.width || !rect->extent.height ||
       push_constant_size > LOONGVK_MAX_PUSH_CONSTANTS)
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);

   struct loongvk_draw_command draw = {
      .count = 3,
      .instance_count = 1,
      .vs = vs,
      .fs = fs,
      .meta_sampled_view = src,
      .state.render = {
         .active = true,
         .area = *rect,
         .layer_count = 1,
         .color_count = 1,
         .color[0] = {.view = dst},
      },
      .input_assembly.primitive_topology =
         VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
      .viewport = {
         .viewport_count = 1,
         .scissor_count = 1,
         .viewports[0] = {
            .x = 0.0f,
            .y = 0.0f,
            .width = dst->vk.extent.width,
            .height = dst->vk.extent.height,
            .minDepth = 0.0f,
            .maxDepth = 1.0f,
         },
         .scissors[0] = *rect,
      },
      .rasterization = {
         .polygon_mode = VK_POLYGON_MODE_FILL,
         .cull_mode = VK_CULL_MODE_NONE,
         .front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE,
         .conservative_mode =
            VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT,
         .line.width = 1.0f,
      },
      .color_blend = {
         .attachment_count = 1,
         .color_write_enables = 1,
         .attachments[0].write_mask = VK_COLOR_COMPONENT_R_BIT |
                                      VK_COLOR_COMPONENT_G_BIT |
                                      VK_COLOR_COMPONENT_B_BIT |
                                      VK_COLOR_COMPONENT_A_BIT,
      },
      .rasterization_samples = image->vk.samples,
      .sample_mask = image->vk.samples == VK_SAMPLE_COUNT_4_BIT ? 0xf : 1,
   };
   if (push_constant_size)
      memcpy(draw.state.push_constants, push_constants, push_constant_size);
   return loongvk_execute_draw(device, &draw);
}

VkResult
loongvk_meta_clear_color_image(struct loongvk_device *device,
                               struct loongvk_image *image,
                               uint32_t mip_level,
                               uint32_t base_array_layer,
                               uint32_t layer_count, const VkRect2D *rect,
                               const VkClearColorValue *color)
{
   struct loongvk_shader_code *shader = NULL;
   VkResult result = loongvk_meta_get_clear_shader(
      device, image->vk.format, image->vk.samples, &shader);
   if (result != VK_SUCCESS)
      return result;
   for (uint32_t layer = 0; layer < layer_count; layer++) {
      struct loongvk_image_view view;
      loongvk_meta_image_view(&view, image, mip_level,
                              base_array_layer + layer);
      result = loongvk_meta_color_draw(device, &device->meta.depth_clear_vs,
                                       shader, &view, NULL, rect, color,
                                       sizeof(*color));
      if (result != VK_SUCCESS)
         return result;
   }
   return VK_SUCCESS;
}

VkResult
loongvk_meta_clear_color(struct loongvk_device *device,
                         const struct loongvk_rendering_state *rendering)
{
   for (uint32_t i = 0; i < rendering->color_count; i++) {
      const struct loongvk_render_attachment *attachment =
         &rendering->color[i];
      if (!attachment->view ||
          attachment->load_op != VK_ATTACHMENT_LOAD_OP_CLEAR)
         continue;
      struct loongvk_image *image = container_of(
         attachment->view->vk.image, struct loongvk_image, vk);
      const uint32_t layer_span = loongvk_rendering_layer_span(rendering);
      for (uint32_t layer = 0; layer < layer_span; layer++) {
         if (!loongvk_rendering_layer_enabled(rendering, layer))
            continue;
         VkResult result = loongvk_meta_clear_color_image(
            device, image, attachment->view->vk.base_mip_level,
            attachment->view->vk.base_array_layer + layer, 1,
            &rendering->area, &attachment->clear_value.color);
         if (result != VK_SUCCESS)
            return result;
      }
   }
   return VK_SUCCESS;
}

/* Depth resolve (SAMPLE_ZERO): copy the 4x source's sample-0 plane into the 1x
 * depth target.  The 4x depth layout stacks four sample planes at row_pitch x
 * height strides (loongvk_image_layout_init multisample branch), so plane 0 is
 * the base region at the source row pitch.  LG200 has no MS depth fetch, so the
 * copy runs on the CPU. */
static VkResult
loongvk_meta_resolve_depth(struct loongvk_device *device,
                           struct loongvk_image *src,
                           struct loongvk_image *dst,
                           const VkImageResolve2 *region,
                           VkResolveModeFlagBits mode)
{
   if (!src || !dst || !region || !src->binding.bo || !dst->binding.bo)
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);

   const struct loongvk_image_level *src_level =
      &src->levels[region->srcSubresource.mipLevel];
   const struct loongvk_image_level *dst_level =
      &dst->levels[region->dstSubresource.mipLevel];
   if (!src_level->row_pitch || !dst_level->row_pitch)
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
   /* D16 rides the Z24 carrier: texels are 4-byte words with depth in the
    * high 24 bits, so the surface stride uses the 4-byte storage size, not
    * the 2-byte API block size. */
   struct loongvk_format_info src_format, dst_format;
   if (!loongvk_get_format_info(src->vk.format, &src_format) ||
       !loongvk_get_format_info(dst->vk.format, &dst_format))
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
   const uint32_t cpp = src_format.storage_size;
   if (!cpp || region->extent.width > UINT32_MAX / cpp)
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);

   void *src_map = NULL, *dst_map = NULL;
   if (device->ws->bo_map(src->binding.bo, &src_map) || !src_map ||
       device->ws->bo_map(dst->binding.bo, &dst_map) || !dst_map) {
      if (src_map)
         device->ws->bo_unmap(src->binding.bo);
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }
   uint64_t src_layer_offset = 0;
   if (!loongvk_image_layer_offset(src, region->srcSubresource.mipLevel,
                                   region->srcSubresource.baseArrayLayer,
                                   &src_layer_offset))
      goto depth_resolve_fail;
   const uint8_t *sbase = (const uint8_t *)src_map +
      src->binding.memory_offset + src_layer_offset;
   uint8_t *dbase = (uint8_t *)dst_map + dst->binding.memory_offset;
   /* The 4x D16 source is an eight-segment hardware surface: segments at
    * (y/4)*0x2000, 256-byte regions at (x/4)*0x100, 64 four-byte carrier words
    * per region with the 16-bit depth at bits 31..16
    * (loongvk_4x_depth_word_offset); the 1x target uses the tile-2 layout, so
    * each destination texel is written through the tiled subresource offset. */
   for (uint32_t y = 0; y < region->extent.height; y++) {
      for (uint32_t x = 0; x < region->extent.width; x++) {
         uint64_t src_offset;
         /* The carrier word's sample order is the API order (slot 0 is Vulkan
          * sample 0); the texture unit's own fetch order is permuted (see
          * lco_ms_remap_sample_index). */
         uint64_t dst_offset;
         if (!loongvk_image_subresource_offset(
                dst, region->dstSubresource.mipLevel,
                region->dstSubresource.baseArrayLayer,
                (uint32_t)region->dstOffset.x + x,
                (uint32_t)region->dstOffset.y + y, &dst_offset))
            goto depth_resolve_fail;
         if (mode == VK_RESOLVE_MODE_SAMPLE_ZERO_BIT) {
            /* Copy the sample-0 carrier word verbatim, so D16/D24S8/S8 stay
             * bit-exact. */
            if (!loongvk_4x_depth_word_offset(
                   (uint32_t)region->srcOffset.x + x,
                   (uint32_t)region->srcOffset.y + y,
                   loongvk_ms_sample_slot(0), &src_offset))
               goto depth_resolve_fail;
             /* A combined depth/stencil attachment is resolved by two separate
              * passes that both write this carrier word, so a whole-word copy
              * lets the second one overwrite the aspect the first already
              * resolved.  Keep the destination's other aspect and write only
              * ours. */
            if (cpp == sizeof(uint32_t)) {
               uint32_t src_word = 0, dst_word = 0;
               memcpy(&src_word, sbase + src_offset, sizeof(src_word));
               memcpy(&dst_word, dbase + dst_offset, sizeof(dst_word));
               const bool stencil =
                  region->srcSubresource.aspectMask ==
                  VK_IMAGE_ASPECT_STENCIL_BIT;
               const uint32_t keep =
                  stencil ? (dst_word & 0xffffff00u) : (dst_word & 0xffu);
               const uint32_t merged =
                  stencil ? (keep | (src_word & 0xffu))
                          : ((src_word & 0xffffff00u) | keep);
               memcpy(dbase + dst_offset, &merged, sizeof(merged));
            } else {
               memcpy(dbase + dst_offset, sbase + src_offset, cpp);
            }
            if (getenv("LOONGVK_DUMP_DS_WORDS") && x == 0 && y == 0) {
               uint32_t w = 0;
               memcpy(&w, sbase + src_offset, sizeof(w));
               fprintf(stderr,
                       "loongvk: ds SZ fmt=0x%x stencil=%d word=%08x\n",
                       src->vk.format,
                       (int)(region->srcSubresource.aspectMask ==
                             VK_IMAGE_ASPECT_STENCIL_BIT), w);
            }
            continue;
         }
         /* MIN/MAX/AVERAGE: gather the four carrier words in Vulkan sample
          * order and let the shared combination helper (loongvk_format.c)
          * produce the destination word. */
         if (cpp != sizeof(uint32_t))
            goto depth_resolve_fail;
         uint32_t words[4];
         bool gathered = true;
         for (unsigned sample = 0; sample < 4; sample++) {
            if (!loongvk_4x_depth_word_offset(
                   (uint32_t)region->srcOffset.x + x,
                   (uint32_t)region->srcOffset.y + y,
                   loongvk_ms_sample_slot(sample), &src_offset)) {
               gathered = false;
               break;
            }
            memcpy(&words[sample], sbase + src_offset, sizeof(uint32_t));
         }
         const bool stencil_aspect =
            region->srcSubresource.aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT;
         const uint32_t wc[4] = { words[0], words[1], words[2], words[3] };
         if (!gathered ||
             !loongvk_resolve_combine_words(mode, src->vk.format,
                                            stencil_aspect, words,
                                            &words[0]))
            goto depth_resolve_fail;
         if (cpp == sizeof(uint32_t)) {
            /* Same reason as the SAMPLE_ZERO path above: write only this
             * aspect and keep the destination's other one. */
            uint32_t dst_word = 0;
            memcpy(&dst_word, dbase + dst_offset, sizeof(dst_word));
            const uint32_t keep =
               stencil_aspect ? (dst_word & 0xffffff00u) : (dst_word & 0xffu);
            words[0] = stencil_aspect ? (keep | (words[0] & 0xffu))
                                      : ((words[0] & 0xffffff00u) | keep);
         }
         memcpy(dbase + dst_offset, &words[0], sizeof(uint32_t));
         if (getenv("LOONGVK_DUMP_DS_WORDS") && x == 0 && y == 0)
            fprintf(stderr,
                    "loongvk: ds COMB fmt=0x%x mode=%u stencil=%d"
                    " src=%08x %08x %08x %08x -> %08x\n",
                    src->vk.format, (unsigned)mode, (int)stencil_aspect,
                    wc[0], wc[1], wc[2], wc[3], words[0]);
      }
   }
   goto depth_resolve_done;
depth_resolve_fail:
   device->ws->bo_unmap(src->binding.bo);
   device->ws->bo_unmap(dst->binding.bo);
   return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
depth_resolve_done:
   if (getenv("LOONGVK_DUMP_DEPTH_RESOLVE")) {
      fprintf(stderr,
              "loongvk: depth resolve src_pitch=%u dst_pitch=%u cpp=%u"
              " w=%u h=%u layer=%u dst_tiling=%u src_tiling=%u\n",
              src_level->row_pitch, dst_level->row_pitch, cpp,
              region->extent.width, region->extent.height,
              region->srcSubresource.baseArrayLayer,
              dst->tiling_mode, src->tiling_mode);
      for (unsigned row = 0; row < 32; row += 8) {
         fprintf(stderr, "  src y=%u:", row);
         for (unsigned x = 0; x < 8; x++) {
            uint64_t s_off = 0;
            if (!loongvk_4x_depth_word_offset((uint32_t)region->srcOffset.x + x,
                                              (uint32_t)region->srcOffset.y + row,
                                              0, &s_off))
               break;
            const uint8_t *q = sbase + s_off;
            uint32_t w = q[0] | (q[1] << 8) | (q[2] << 16) |
                         ((uint32_t)q[3] << 24);
            fprintf(stderr, " %08x", w);
         }
         fprintf(stderr, "\n");
      }
      for (unsigned t = 0; t < 2; t++) {
         uint64_t tiled_off = 0;
         if (loongvk_image_subresource_offset(
                dst, region->dstSubresource.mipLevel,
                region->dstSubresource.baseArrayLayer,
                0, t ? 4u : 0u, &tiled_off)) {
            const uint8_t *dq = dbase + tiled_off;
            uint32_t dw = dq[0] | (dq[1] << 8) | (dq[2] << 16) |
                          ((uint32_t)dq[3] << 24);
            fprintf(stderr, "  dst tiled(0,%u) off=%llu word=0x%08x\n",
                    t ? 4 : 0, (unsigned long long)tiled_off, dw);
         }
      }
   }
   device->ws->bo_unmap(src->binding.bo);
   device->ws->bo_unmap(dst->binding.bo);
   return VK_SUCCESS;
}

static inline bool
loongvk_meta_dump_resolve(void)
{
   return lco_env_flag("LOONGVK_DUMP_RESOLVE");
}

VkResult
loongvk_meta_resolve_image(struct loongvk_device *device,
                           const struct loongvk_command *command)
{
   struct loongvk_image *src = command->resolve_image.src;
   struct loongvk_image *dst = command->resolve_image.dst;
   const VkImageResolve2 *region = &command->resolve_image.region;
   /* The stencil aspect rides the same carrier word as depth on every
    * depth/stencil surface this driver lays out, so the CPU sample-0 copy
    * that serves the depth aspect serves stencil too. */
   if (region->srcSubresource.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT ||
       region->srcSubresource.aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT)
      return loongvk_meta_resolve_depth(device, src, dst, region,
                                        command->resolve_image.mode);
   /* 4x colour resolves run on the GPU through the txf_ms resolve shader.  The
    * colour export slot selection (lco_select_nir.c) makes the hardware write
    * the canonical 4x layout, so the texture unit fetches every sample from the
    * right pixel. */
   if (loongvk_meta_dump_resolve() &&
       src->vk.samples == VK_SAMPLE_COUNT_4_BIT)
      fprintf(stderr, "loongvk: GPU 4x resolve w=%u h=%u\n",
              region->extent.width, region->extent.height);
   /* Debug-only: dump the 4x source surface so its layout can be compared
    * (LOONGVK_DUMP_SRC=<path>).  Read-only. */
   const char *src_dump = getenv("LOONGVK_DUMP_SRC");
   if (src_dump && src->binding.bo) {
      void *map = NULL;
      if (!device->ws->bo_map(src->binding.bo, &map) && map) {
         FILE *f = fopen(src_dump, "wb");
         if (f) {
            fwrite(map, 1, 256 * 1024, f);
            fclose(f);
         }
         device->ws->bo_unmap(src->binding.bo);
      }
   }
   struct loongvk_shader_code *shader = NULL;
   VkResult result =
      loongvk_meta_get_resolve_shader(device, dst->vk.format, &shader);
   if (result != VK_SUCCESS)
      return result;

   const VkRect2D rect = {
      .offset = {region->dstOffset.x, region->dstOffset.y},
      .extent = {region->extent.width, region->extent.height},
   };
   /* Push constants for the resolve shaders: the source-vs-destination
    * offset for the fetches plus the destination size for the VS varying
    * that carries the pixel coordinate. */
   const int32_t params[4] = {
      region->srcOffset.x - region->dstOffset.x,
      region->srcOffset.y - region->dstOffset.y,
      (int32_t)region->extent.width,
      (int32_t)region->extent.height,
   };
   for (uint32_t layer = 0; layer < region->srcSubresource.layerCount;
        layer++) {
      struct loongvk_image_view src_view, dst_view;
      loongvk_meta_image_view(
         &src_view, src, region->srcSubresource.mipLevel,
         region->srcSubresource.baseArrayLayer + layer);
      loongvk_meta_image_view(
         &dst_view, dst, region->dstSubresource.mipLevel,
         region->dstSubresource.baseArrayLayer + layer);
      result = loongvk_meta_color_draw(device, &device->meta.resolve_vs, shader,
                                       &dst_view, &src_view, &rect, params,
                                       sizeof(params));
      if (result != VK_SUCCESS)
         return result;
   }
   return VK_SUCCESS;
}

VkResult
loongvk_meta_clear_depth(struct loongvk_device *device,
                         const struct loongvk_rendering_state *rendering)
{
   const struct loongvk_render_attachment *attachment = &rendering->depth;
   if (!attachment->view ||
       (attachment->load_op != VK_ATTACHMENT_LOAD_OP_CLEAR &&
        rendering->stencil_load_op != VK_ATTACHMENT_LOAD_OP_CLEAR))
      return VK_SUCCESS;
   uint32_t first_color = rendering->color_count;
   for (uint32_t i = 0; i < rendering->color_count; i++) {
      if (rendering->color[i].view) {
         first_color = i;
         break;
      }
   }
   const bool has_color = first_color < rendering->color_count;

   struct loongvk_image *depth = container_of(
      attachment->view->vk.image, struct loongvk_image, vk);
   struct loongvk_format_info format;
   const bool depth_clear =
      attachment->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR;
   const bool stencil_clear =
      rendering->stencil_load_op == VK_ATTACHMENT_LOAD_OP_CLEAR;
   if (!depth->binding.bo ||
       !loongvk_get_format_info(attachment->view->vk.format, &format) ||
       (!format.depth && !format.stencil) ||
       (!depth_clear && !stencil_clear) ||
       rendering->area.offset.x < 0 ||
       rendering->area.offset.y < 0 || !rendering->area.extent.width ||
       !rendering->area.extent.height ||
       (uint64_t)(uint32_t)rendering->area.offset.x +
             rendering->area.extent.width > attachment->view->vk.extent.width ||
       (uint64_t)(uint32_t)rendering->area.offset.y +
             rendering->area.extent.height > attachment->view->vk.extent.height)
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);

   float clear_depth = CLAMP(attachment->clear_value.depthStencil.depth,
                             0.0f, 1.0f);
   if (attachment->view->vk.format == VK_FORMAT_D16_UNORM) {
      clear_depth = _mesa_unorm_to_float(
         _mesa_float_to_unorm(clear_depth, 16), 16);
   }

   const VkSampleCountFlagBits samples = depth->vk.samples;
   /* No CPU clear fallback: the depth meta draw handles every sample count
    * (including 1x no-color) through the native DS write path. */
   struct loongvk_shader_code *depth_clear_fs =
      samples == VK_SAMPLE_COUNT_4_BIT ? &device->meta.depth_clear_fs_msaa
                                       : &device->meta.depth_clear_fs;
   if (has_color) {
      VkResult result = loongvk_meta_get_clear_shader(
         device, rendering->color[first_color].view->vk.format, samples,
         &depth_clear_fs);
      if (result != VK_SUCCESS)
         return result;
   }

   struct loongvk_rendering_state meta_rendering = *rendering;
   memset(meta_rendering.color, 0, sizeof(meta_rendering.color));
   meta_rendering.color_count = has_color ? 1 : 0;
   if (has_color)
      meta_rendering.color[0] = rendering->color[first_color];
   struct loongvk_draw_command draw = {
      .count = 3,
      .instance_count = 1,
      .vs = &device->meta.depth_clear_vs,
      .fs = depth_clear_fs,
      .state.render = meta_rendering,
      .input_assembly = {
         .primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
      },
      .viewport = {
         .viewport_count = 1,
         .scissor_count = 1,
         .viewports[0] = {
            .x = 0.0f,
            .y = 0.0f,
            .width = attachment->view->vk.extent.width,
            .height = attachment->view->vk.extent.height,
            .minDepth = clear_depth,
            .maxDepth = clear_depth,
         },
         .scissors[0] = rendering->area,
      },
      .rasterization = {
         .polygon_mode = VK_POLYGON_MODE_FILL,
         .cull_mode = VK_CULL_MODE_NONE,
         .front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE,
         .conservative_mode =
            VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT,
         .line.width = 1.0f,
      },
      .depth_stencil = {
         .depth = {
            /* The depth test/write only applies when the attachment view
             * exposes the depth aspect; a stencil-only view of a combined
             * surface (or an S8 attachment) clears through stencil. */
            .test_enable = (attachment->view->vk.aspects &
                            VK_IMAGE_ASPECT_DEPTH_BIT) &&
                           attachment->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR,
            .write_enable = (attachment->view->vk.aspects &
                             VK_IMAGE_ASPECT_DEPTH_BIT) &&
                            attachment->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR,
            .compare_op = VK_COMPARE_OP_ALWAYS,
         },
         .stencil = {
            .test_enable =
               rendering->stencil_load_op == VK_ATTACHMENT_LOAD_OP_CLEAR,
            .write_enable =
               rendering->stencil_load_op == VK_ATTACHMENT_LOAD_OP_CLEAR,
            .front = {
               .op = {
                  .fail = VK_STENCIL_OP_REPLACE,
                  .pass = VK_STENCIL_OP_REPLACE,
                  .depth_fail = VK_STENCIL_OP_REPLACE,
                  .compare = VK_COMPARE_OP_ALWAYS,
               },
               .compare_mask = 0xff,
               .write_mask = 0xff,
               .reference = rendering->stencil_clear_value,
            },
            .back = {
               .op = {
                  .fail = VK_STENCIL_OP_REPLACE,
                  .pass = VK_STENCIL_OP_REPLACE,
                  .depth_fail = VK_STENCIL_OP_REPLACE,
                  .compare = VK_COMPARE_OP_ALWAYS,
               },
               .compare_mask = 0xff,
               .write_mask = 0xff,
               .reference = rendering->stencil_clear_value,
            },
         },
      },
      .color_blend = {
         .attachment_count = has_color ? 1 : 0,
         .attachments[0].write_mask = 0,
      },
      .rasterization_samples = samples,
      .sample_mask = samples == VK_SAMPLE_COUNT_4_BIT ? 0xf : UINT16_MAX,
   };

   /* A load-op clear covers every layer of the attachment, whereas a draw
    * without a layer-writing geometry shader only reaches layer 0
    * (loongvk_layer_replay_span returns 1 there).  Clearing just layer 0 leaves
    * the other layers holding stale data.  Mirror the colour clear, which walks
    * the layer span. */
   const uint32_t layer_span = loongvk_rendering_layer_span(rendering);
   /* Drive the per-view route: it stages each layer's surface base from
    * view_index, while a plain per-layer draw cannot - the replay wrapper
    * derives layer_index from the geometry shader and resets it to zero on a
    * draw that has none. */
   if (layer_span > 1) {
      draw.state.render.view_mask = layer_span >= 32 ? UINT32_MAX
                                                     : (1u << layer_span) - 1;
      draw.view_index = 0;
   }
   return loongvk_execute_draw(device, &draw);
}

/* Linear R8 stencil alias.
 *
 * LG200's texture unit has no stencil image data format: the image data format
 * table carries DEPTH (21) and nothing for stencil, and the Z24+stencil8
 * hardware format is an attachment format, not a sampled one.  A sampled or
 * input-attachment view whose only aspect is STENCIL therefore has to be served
 * from a byte image the driver builds itself: every stencil byte is the low
 * byte of the 4-byte Z24S8 carrier word (loongvk_merge_d24s8_clear packs depth
 * << 8), so a host copy of those bytes into a linear R8 image gives the texture
 * unit something it can read with the R8/UINT tuple.
 *
 * Scope: 1x and 4x 2D single-level single-layer combined depth/stencil images.
 * Any other shape keeps the previous behaviour instead of aliasing something
 * the copy below cannot describe. */
static bool
loongvk_stencil_alias_shape_ok(const struct loongvk_image *image)
{
   struct loongvk_format_info info;
   return image && image->binding.bo &&
          /* 1x uses the plain subresource offset; 4x reads the stencil byte out
           * of sample 0's carrier word instead. */
          (image->vk.samples == VK_SAMPLE_COUNT_1_BIT ||
           image->vk.samples == VK_SAMPLE_COUNT_4_BIT) &&
          image->vk.image_type == VK_IMAGE_TYPE_2D &&
          image->vk.mip_levels == 1 && image->vk.array_layers == 1 &&
          image->levels[0].row_pitch &&
          loongvk_get_format_info(image->vk.format, &info) &&
          /* S8_UINT rides the same four-byte Z24S8 carrier (its format info
           * carries stencil but not depth), so stencil alone is enough. */
          info.stencil;
}

static void
loongvk_stencil_alias_release(struct loongvk_device *device,
                              struct loongvk_image *image)
{
   struct loong_winsys *ws = device->ws;
   if (image->stencil_alias_bo) {
      if (image->stencil_alias_va) {
         const uint64_t size =
            ALIGN_POT((uint64_t)image->stencil_alias_pitch *
                         image->stencil_alias_height,
                      16384);
         ws->bo_va_unmap(image->stencil_alias_bo, 0, size,
                         image->stencil_alias_va);
         ws->va_free(image->stencil_alias_va);
      }
      ws->bo_destroy(image->stencil_alias_bo);
   }
   image->stencil_alias_bo = NULL;
   image->stencil_alias_va = NULL;
   image->stencil_alias_address = 0;
   image->stencil_alias_pitch = 0;
   image->stencil_alias_height = 0;
}

void
loongvk_stencil_alias_finish(struct loongvk_device *device,
                             struct loongvk_image *image)
{
   if (image)
      loongvk_stencil_alias_release(device, image);
}

static bool
loongvk_stencil_alias_refresh(struct loongvk_device *device,
                              struct loongvk_image *image)
{
   struct loong_winsys *ws = device->ws;
   const bool trace = lco_env_flag("LOONGVK_TRACE_STENCIL_ALIAS");
   const uint32_t width = image->vk.extent.width;
   const uint32_t height = image->vk.extent.height;
   if (!width || !height)
      return false;
   /* Linear images use ALIGN_POT(width, 8) rows (loongvk_resource.c). */
   const uint32_t pitch = ALIGN_POT(width, 8);
   /* The kernel's GPU page size on this build is 16 KiB, so both the BO and
    * the VA mapping must be at least one GPU page and aligned to it (a 4 KiB
    * mapping is refused with EINVAL); the descriptor only ever reads the
    * first pitch*height bytes. */
   const uint64_t size = ALIGN_POT((uint64_t)pitch * height, 16384);
   if (!size || size > UINT32_MAX)
      return false;

   if (!image->stencil_alias_bo) {
      struct loong_va *va = NULL;
      uint64_t address = 0;
      void *map = NULL;
      struct loong_bo *bo = NULL;
      bool va_mapped = false;
      const char *step = "bo_create";
      int ret = ws->bo_create(ws, size, 16384, LOONG_BO_DOMAIN_GTT,
                              LOONG_BO_CPU_ACCESS, &bo);
      if (!ret) {
         step = "va_alloc";
         ret = ws->va_alloc(ws, size, 16384, &va, &address);
      }
      if (!ret) {
         step = "bo_va_map";
         ret = ws->bo_va_map(bo, 0, size, va,
                             LOONG_VA_READ | LOONG_VA_WRITE);
      }
      va_mapped = ret == 0;
      if (!ret) {
         step = "bo_map";
         ret = ws->bo_map(bo, &map);
      }
      if (ret || !map) {
         if (trace)
            fprintf(stderr,
                    "loongvk: stencil alias create failed size=%llu ret=%d"
                    " step=%s\n",
                    (unsigned long long)size, ret, step);
         if (map)
            ws->bo_unmap(bo);
         if (va_mapped)
            ws->bo_va_unmap(bo, 0, size, va);
         if (va)
            ws->va_free(va);
         if (bo)
            ws->bo_destroy(bo);
         return false;
      }
      memset(map, 0, (size_t)size);
      ws->bo_unmap(bo);
      image->stencil_alias_bo = bo;
      image->stencil_alias_va = va;
      image->stencil_alias_address = address;
      image->stencil_alias_pitch = pitch;
      image->stencil_alias_height = height;
   }

   /* The stencil plane is written by earlier commands in this same command
    * buffer, so flush and wait before the host copy (the same order the
    * resolve path uses). */
   if (loongvk_gfx_batch_has_work(device)) {
      const VkResult flush = loongvk_flush_gfx_batch(device);
      const VkResult wait = flush == VK_SUCCESS
                               ? loongvk_wait_gfx_submissions(device)
                               : flush;
      if (wait != VK_SUCCESS) {
         if (trace)
            fprintf(stderr, "loongvk: stencil alias flush failed %d\n",
                    (int)wait);
         return false;
      }
   }

   void *src_map = NULL, *dst_map = NULL;
   if (ws->bo_map(image->binding.bo, &src_map) || !src_map) {
      if (trace)
         fprintf(stderr, "loongvk: stencil alias src map failed\n");
      return false;
   }
   if (ws->bo_map(image->stencil_alias_bo, &dst_map) || !dst_map) {
      if (trace)
         fprintf(stderr, "loongvk: stencil alias dst map failed\n");
      ws->bo_unmap(image->binding.bo);
      return false;
   }
   bool ok = true;
   const bool samples_4 = image->vk.samples == VK_SAMPLE_COUNT_4_BIT;
   uint64_t layer_offset = 0;
   if (samples_4 && !loongvk_image_layer_offset(image, 0, 0, &layer_offset))
      ok = false;
   for (uint32_t y = 0; y < height && ok; y++) {
      for (uint32_t x = 0; x < width; x++) {
         uint64_t offset;
         if (samples_4) {
            /* API sample 0 lives in hardware slot 2 of the 4x depth carrier;
             * its low byte is the stencil (loongvk_meta_resolve_depth reads
             * the same word). */
            if (!loongvk_4x_depth_word_offset(x, y, loongvk_ms_sample_slot(0),
                                              &offset)) {
               ok = false;
               break;
            }
            offset += layer_offset;
         } else if (!loongvk_image_subresource_offset(image, 0, 0, x, y,
                                                      &offset)) {
            ok = false;
            break;
         }
         const uint8_t *word = (const uint8_t *)src_map +
                               image->binding.memory_offset + offset;
         ((uint8_t *)dst_map)[(uint64_t)y * pitch + x] = word[0];
      }
   }
   ws->bo_unmap(image->stencil_alias_bo);
   ws->bo_unmap(image->binding.bo);
   if (trace)
      fprintf(stderr,
              "loongvk: stencil alias refreshed w=%u h=%u pitch=%u ok=%d\n",
              width, height, pitch, (int)ok);
   return ok;
}

bool
loongvk_ensure_stencil_aliases(
   struct loongvk_device *device,
   const struct loongvk_bound_descriptors *descriptors)
{
   if (!device || !descriptors)
      return true;
   for (uint32_t set_index = 0; set_index < LOONGVK_MAX_DESCRIPTOR_SETS;
        set_index++) {
      const struct loongvk_descriptor_set *set = descriptors->sets[set_index];
      if (!set)
         continue;
      const uint32_t count = set->layout->descriptor_count;
      for (uint32_t i = 0; i < count; i++) {
         const struct loongvk_descriptor *descriptor = &set->descriptors[i];
         if (descriptor->type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE &&
             descriptor->type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
             descriptor->type != VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT)
            continue;
         const struct loongvk_image_view *view = descriptor->image.view;
         if (!view ||
             !(view->vk.aspects & VK_IMAGE_ASPECT_STENCIL_BIT) ||
             (view->vk.aspects &
              (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_COLOR_BIT)))
            continue;
         struct loongvk_image *image =
            view->vk.image
               ? container_of(view->vk.image, struct loongvk_image, vk)
               : NULL;
         if (!loongvk_stencil_alias_shape_ok(image) ||
             (view->vk.view_type != VK_IMAGE_VIEW_TYPE_2D) ||
             view->vk.base_mip_level != 0 || view->vk.base_array_layer != 0)
            continue;
         if (!loongvk_stencil_alias_refresh(device, image))
            return false;
      }
   }
   return true;
}
