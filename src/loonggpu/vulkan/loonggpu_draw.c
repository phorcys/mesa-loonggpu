/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * Build the hardware draw state, private shader roots and descriptor tables
 * from a recorded draw. Allocation failures preserve their VkResult; state
 * that cannot be encoded returns VK_ERROR_UNKNOWN with a diagnostic. The
 * queue owns the distinction between an unaccepted allocation rejection and
 * failure after prior GPU work or CPU side effects.
 */
#include <stdio.h>
#include <string.h>

#include "lg200_cmd_pack.h"

#include "loong_pipeline_abi.h"
#include "loong_shader_abi.h"

#include "lco_abi.h"

#include "loonggpu_format.h"
#include "loonggpu_gfx_root.h"
#include "loonggpu_private.h"
#include "util/blend.h"
#include "util/u_debug.h"
#include "util/u_math.h"
#include "vk_blend.h"
#include "vk_format.h"
#include "vk_util.h"

static void
loonggpu_viewport_from_vk(const VkViewport *viewport, const VkRect2D *scissor, bool centered_z,
			  struct LG200_VIEWPORT *out)
{
   float half_width = viewport->width * 0.5f;
   float half_height = viewport->height * 0.5f;
   float min_depth = MIN2(viewport->minDepth, viewport->maxDepth);
   float max_depth = MAX2(viewport->minDepth, viewport->maxDepth);
   float z_scale = viewport->maxDepth - viewport->minDepth;
   float depth_min, depth_max;

   memcpy(&out->x_scale_bits, &half_width, sizeof(uint32_t));
   memcpy(&out->y_scale_bits, &half_height, sizeof(uint32_t));
   float x_offset = viewport->x + half_width;
   float y_offset = viewport->y + half_height;
   memcpy(&out->x_offset_bits, &x_offset, sizeof(uint32_t));
   memcpy(&out->y_offset_bits, &y_offset, sizeof(uint32_t));

   /*
    * The Z pairs and the depth range must be written, not inherited: the
    * hardware discards a fragment whose depth falls outside the programmed
    * range, and with the block left uninitialised every fragment of an
    * otherwise correct draw disappeared (real-device symptom: no pixels at
    * all). The viewport transform uses the signed difference, while the
    * depth range uses the ordered endpoints.
    */
   /*
    * A/B knob for the Z pair: the recorded draws on this part use 0.5/0.5
    * (GL's [-1,1] clip Z) in 1971 of 2998 records and never 1.0/0.0, while this
    * driver maps Vulkan's [0,1] range with scale 1.0 / offset 0.  Default keeps
    * the Vulkan form; LOONGVK_VP_Z_GL=1 selects the corpus form for a
    * single-variable hardware comparison.
    */
   if (getenv("LOONGVK_VP_Z_GL")) {
      z_scale = 0.5f;
      memcpy(&out->z_scale_bits, &z_scale, sizeof(uint32_t));
      float half = 0.5f;
      memcpy(&out->z_offset_bits, &half, sizeof(uint32_t));
   } else {
      float z_offset = viewport->minDepth;
      if (centered_z) {
         z_scale *= 0.5f;
         z_offset += z_scale;
      }
      memcpy(&out->z_scale_bits, &z_scale, sizeof(uint32_t));
      memcpy(&out->z_offset_bits, &z_offset, sizeof(uint32_t));
   }
   depth_min = min_depth;
   depth_max = max_depth;
   memcpy(&out->depth_min_bits, &depth_min, sizeof(uint32_t));
   memcpy(&out->depth_max_bits, &depth_max, sizeof(uint32_t));

   /* A Vulkan scissor can extend to INT32_MAX. The viewport fields are
    * 16 bits wide, which already covers every supported framebuffer. */
   out->scissor_min_x = MIN2(scissor->offset.x, UINT16_MAX);
   out->scissor_min_y = MIN2(scissor->offset.y, UINT16_MAX);
   out->scissor_max_x = MIN2(scissor->offset.x + scissor->extent.width, UINT16_MAX);
   out->scissor_max_y = MIN2(scissor->offset.y + scissor->extent.height, UINT16_MAX);
}

/*
 * Pack one colour buffer.  A render pass can attach up to eight and the state
 * record has a slot for each; packing only the first one left every later
 * attachment unwritten, which a multiple-render-target draw shows as a cleared
 * second target rather than as a wrong colour.
 */
static bool
loonggpu_pack_color_buffer(const struct loonggpu_image_view *view,
                           uint32_t layer, struct LG200_COLOR_BUFFER *color, char *error,
                           size_t error_size);

static enum pipe_blendfactor
loonggpu_blend_factor_without_source1(enum pipe_blendfactor factor)
{
   /* Choose zero for an unwritten secondary output. The hardware only
    * needs dual-source routing when the shader exports that output. */
   switch (factor) {
   case PIPE_BLENDFACTOR_SRC1_COLOR:
   case PIPE_BLENDFACTOR_SRC1_ALPHA:
      return PIPE_BLENDFACTOR_ZERO;
   case PIPE_BLENDFACTOR_INV_SRC1_COLOR:
   case PIPE_BLENDFACTOR_INV_SRC1_ALPHA:
      return PIPE_BLENDFACTOR_ONE;
   default:
      return factor;
   }
}

static enum pipe_blendfactor
loonggpu_a2_rgb_factor(enum pipe_blendfactor factor)
{
   if (factor == PIPE_BLENDFACTOR_SRC_ALPHA)
      return PIPE_BLENDFACTOR_SRC1_COLOR;
   if (factor == PIPE_BLENDFACTOR_INV_SRC_ALPHA)
      return PIPE_BLENDFACTOR_INV_SRC1_COLOR;
   return factor;
}

/* The native UNORM16 blend unit's product of 1.0 and a nonzero factor
 * code below 0x8000 reads back one code low. Choose the packet coefficient
 * for the nearest unit product. Constants are shared across all targets. */
static void
loonggpu_set_blend_constants(const struct loonggpu_recorded_draw *draw,
                             struct loong_blend_abi *blend)
{
   unsigned direct = 0, inverse = 0, other_formats = 0;
   memcpy(blend->constants, draw->blend_constants, sizeof(blend->constants));
   for (unsigned i = 0; i < draw->color_count; i++) {
      const struct loong_blend_rt_abi *rt = &blend->rt[i];
      const struct loonggpu_image_view *view = draw->colors[i];
      if (!view || !rt->blend_enable || !rt->color_mask)
         continue;
      const VkFormat format = view->vk.format;
      const bool unorm16 = format == VK_FORMAT_R16_UNORM ||
                           format == VK_FORMAT_R16G16_UNORM ||
                           format == VK_FORMAT_R16G16B16A16_UNORM;
      const enum pipe_blendfactor factors[] = {
         rt->rgb_source_factor, rt->rgb_destination_factor,
         rt->alpha_source_factor, rt->alpha_destination_factor,
      };
      for (unsigned j = 0; j < ARRAY_SIZE(factors); j++) {
         unsigned mask = draw->color_write_mask[i] & (j < 2 ? 0x7 : 0x8);
         switch (util_blendfactor_without_invert(factors[j])) {
         case PIPE_BLENDFACTOR_CONST_COLOR:
            break;
         case PIPE_BLENDFACTOR_CONST_ALPHA:
            mask = mask ? 0x8 : 0;
            break;
         default:
            continue;
         }
         if (!unorm16)
            other_formats |= mask;
         else if (util_blendfactor_is_inverted(factors[j]))
            inverse |= mask;
         else
            direct |= mask;
      }
   }

   u_foreach_bit(c, (direct ^ inverse) & ~other_formats) {
      const float value = blend->constants[c];
      if (!(value > 0.0f && value < 1.0f))
         continue;
      const bool complement = inverse & BITFIELD_BIT(c);
      unsigned code = float_to_ushort(complement ? 1.0f - value : value);
      /* The unit product skips 0x7fff. Its two neighbours are equidistant. */
      if (code > 0 && code < 0x7fff)
         code++;
      blend->constants[c] = ushort_to_float(complement ? UINT16_MAX - code : code);
   }
}

/* Emit one colour buffer per attachment, in the record's own order. */
static bool
loonggpu_emit_color_buffers(struct loong_cmd_draw_state *state,
                            const struct loonggpu_recorded_draw *draw,
                            bool dual_source, char *error, size_t error_size)
{
   const uint32_t logic_float_targets = draw->capture_early_depth ? 0 : draw->pipeline->logic_float_targets;
   const struct loonggpu_image_view *fallback = NULL;
   struct LG200_FRAGMENT_OUTPUT_CONFIG fragment_output = { 0 };
   for (uint32_t i = 0; i < draw->color_count; i++) {
      if (draw->colors[i]) {
         fallback = draw->colors[i];
         break;
      }
   }

   /* Color writes are masked for an unused slot. The rasterizer still
    * needs a surface extent when the render pass has no color views. */
   const struct LG200_COLOR_BUFFER null_color = {
      .width = draw->depth ? draw->depth->vk.extent.width :
               draw->render_area.offset.x + draw->render_area.extent.width,
      .height = draw->depth ? draw->depth->vk.extent.height :
                draw->render_area.offset.y + draw->render_area.extent.height,
   };
   for (uint32_t i = 0; i < MAX2(draw->color_count, 1); i++) {
      const struct loonggpu_image_view *view =
         i < draw->color_count && draw->colors[i] ? draw->colors[i] : fallback;
      struct LG200_COLOR_BUFFER color = null_color;
      if (view) {
         uint8_t output_format;
         const bool wide = draw->pipeline->blend_float_targets & BITFIELD_BIT(i);
         const VkFormat export_format = wide ? VK_FORMAT_R32G32B32A32_SFLOAT : view->vk.format;
         if (!loonggpu_format_fragment_output(export_format, &output_format)) {
            snprintf(error, error_size, "fragment output format %u is missing", i);
            return false;
         }
         /* Keep the sink's channel stride for masked attachment slots. */
         fragment_output.mrt_format |= (uint32_t)output_format << (i * 4);
         if (!loonggpu_pack_color_buffer(view, draw->layer, &color, error, error_size))
            return false;
         if (draw->deferred_colors && draw->deferred_colors[i])
            color.base = draw->deferred_colors[i]->gpu_va;
         /* Route the blend unit's G/B exchange back to stored channel order. */
         if (wide && view->vk.format == VK_FORMAT_R32G32_SFLOAT)
            color.swizzle = 0xa60;
         if (wide && view->vk.format == VK_FORMAT_B10G11R11_UFLOAT_PACK32)
            color.swizzle = 0xa50;
      }
      if (!loong_cmd_set_color_buffer(state, i, &color)) {
         snprintf(error, error_size, "colour buffer %u rejected", i);
         return false;
      }
   }
   unsigned aux = draw->color_count;
   u_foreach_bit(rt, logic_float_targets) {
      uint32_t format = (fragment_output.mrt_format >> (4 * rt)) & 0xf;
      fragment_output.mrt_format |= format << (4 * aux);
      struct LG200_COLOR_BUFFER color = null_color;
      if (draw->logic_float_bo[rt]) {
         if (!loonggpu_pack_color_buffer(draw->colors[rt], draw->layer, &color, error, error_size))
            return false;
         color.base = draw->logic_float_bo[rt]->gpu_va;
      }
      if (!loong_cmd_set_color_buffer(state, aux++, &color))
         return false;
   }
   if (draw->outline_export && !draw->pipeline->storage_depth_export) {
      const struct loonggpu_image_view *depth = draw->depth;
      const struct loonggpu_image_level *level = loonggpu_color_view_level(depth);
      const unsigned bytes = depth->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT ? 8 : 4;
      const uint32_t pitch = (level ? level->row_pitch : depth->image->row_pitch) / bytes;
      struct LG200_COLOR_BUFFER color = {
         .base = draw->outline_export->gpu_va, .type = depth->image->vk.samples == 4 ?
            LG200_SURFACE_TYPE_2D_MULTISAMPLE : LG200_SURFACE_TYPE_2D,
         .tiling_mode = 2, .pitch = pitch, .alignment = util_logbase2(pitch),
         .width = depth->vk.extent.width, .height = depth->vk.extent.height, .depth = 1,
      };
      uint8_t hw, output;
      uint16_t swizzle;
      if (!loonggpu_format_color_hardware(VK_FORMAT_R32G32B32A32_SFLOAT, &hw) ||
          !loonggpu_format_color_swizzle(VK_FORMAT_R32G32B32A32_SFLOAT, &swizzle) ||
          !loonggpu_format_fragment_output(VK_FORMAT_R32G32B32A32_SFLOAT, &output))
         return false;
      color.hardware_format = hw;
      color.swizzle = swizzle;
      unsigned rt = MAX2(draw->color_count, 1) + util_bitcount(logic_float_targets);
      fragment_output.mrt_format |= (uint32_t)output << (4 * rt);
      if (!loong_cmd_set_color_buffer(state, rt, &color))
         return false;
   }
   if (dual_source)
      fragment_output.mrt_format |= fragment_output.mrt_format << 4;
   return loong_cmd_set_fragment_output(state, &fragment_output);
}

static bool
loonggpu_pack_color_buffer(const struct loonggpu_image_view *view,
                           uint32_t layer, struct LG200_COLOR_BUFFER *color, char *error,
                           size_t error_size)
{
   struct loonggpu_image_format_info image_format;
   uint8_t hardware_format;

   if (!view->image ||
       !loonggpu_format_image_info(view->vk.format, &image_format) ||
       !loonggpu_format_color_hardware(view->vk.format, &hardware_format)) {
      snprintf(error, error_size, "colour attachment format is not implemented");
      return false;
   }
   const struct loonggpu_image *image = view->image;
   const struct loonggpu_image_level *level = loonggpu_color_view_level(view);

   memset(color, 0, sizeof(*color));
   if (layer >= view->vk.layer_count && layer != 0) {
      snprintf(error, error_size, "colour attachment layer %u is outside the view", layer);
      return false;
   }
   color->base = image->gpu_va + loonggpu_color_view_offset(view, layer);

   if (getenv("LOONGGPU_DEBUG"))
      fprintf(stderr,
              "loonggpu: colour target base=0x%llx extent=%ux%u format=%u hw=%u\n",
              (unsigned long long)color->base, view->vk.extent.width,
              view->vk.extent.height, (unsigned)view->vk.format,
              (unsigned)hardware_format);

   uint16_t color_swizzle;

   if (!loonggpu_format_color_swizzle(view->vk.format, &color_swizzle)) {
      snprintf(error, error_size, "colour swizzle for format %u is missing",
               view->vk.format);
      return false;
   }
   if (image->packed_view_shadow && loonggpu_format_is_rgba4(view->vk.format)) {
      hardware_format = LG200_COLOR_HARDWARE_FORMAT_RGBA4;
      const struct util_format_description *desc = vk_format_description(view->vk.format);
      color_swizzle = 0;
      for (unsigned c = 0; c < 4; c++)
         color_swizzle |= desc->swizzle[c] << (3 * c);
      image_format.block_size = 2;
   }
   color->swizzle = color_swizzle;
   color->hardware_format = hardware_format;
   color->type = image->vk.samples == VK_SAMPLE_COUNT_4_BIT ?
      LG200_SURFACE_TYPE_2D_MULTISAMPLE : LG200_SURFACE_TYPE_2D;
   color->tiling_mode = loonggpu_color_view_tiled(view) ? 2 : 0;
   color->width = view->vk.extent.width;
   color->height = view->vk.extent.height;
   color->depth = 1;
   /*
    * The descriptor's pitch counts the texels of one row of the surface as it is
    * laid out, which is exactly what the image's row pitch already says; every
    * captured record has pitch == width (alignment 6 for a 64-texel pitch).
    * Page-striding the pitch here described a layout the allocation does not
    * have, and for a small surface it overflowed the 14-bit field.
    */
   const uint64_t row_pitch = level ? level->row_pitch : image->row_pitch;
   color->pitch = row_pitch / image_format.block_size;
   color->last_layer = 0;
   color->last_level = 0;
   /*
    * The corpus programs this as log2(pitch in texels) (2958 of 2998 records,
    * alignment 6 for a 64-texel pitch); leaving it zero was the only colour
    * record field this driver never wrote.
    */
   {
      uint32_t pitch = color->pitch;
      uint32_t log2_pitch = 0;

      while (pitch > 1) {
         pitch >>= 1;
         log2_pitch++;
      }
      /* A/B knob: the frozen driver's single-sample path writes 0 here. */
      color->alignment = getenv("LOONGGPU_COLOR_ALIGN_ZERO") ? 0 : log2_pitch;
   }
   return true;
}

VkResult
loonggpu_draw_build_and_emit(struct loonggpu_device *device,
			     struct loonggpu_cmd_buffer *cmd,
			     const struct loonggpu_recorded_draw *draw,
			     struct loonggpu_draw_manifest *manifest,
			     uint32_t *ib, size_t ib_capacity_dwords,
			     size_t *ib_dwords,
			     struct loonggpu_vk_bo **root_bo_out,
			     struct loonggpu_vk_bo **resource_bo_out,
			     struct loonggpu_vk_bo *root_reuse,
			     struct loonggpu_vk_bo *resource_reuse,
                             const bool *packed_border_table,
			     char *error, size_t error_size)
{
   struct LG200_DRAW_INFO info;
   struct LG200_COLOR_BUFFER color;
   struct LG200_VIEWPORT viewport;
   struct loonggpu_image_view *view;
   struct loonggpu_image_format_info image_format;
   uint8_t hardware_format;

   if (!draw || !draw->pipeline || !draw->pipeline->is_graphics) {
      snprintf(error, error_size, "no graphics draw recorded");
      return VK_ERROR_UNKNOWN;
   }

   memset(&info, 0, sizeof(info));
   if (!loong_pipeline_abi_primitive_type(vk_topology_to_mesa(draw->topology),
                                          &info.primitive_type)) {
      snprintf(error, error_size, "topology %u is not implemented",
               draw->topology);
      return VK_ERROR_UNKNOWN;
   }

   info.instance_count = draw->instance_count ? draw->instance_count : 1;
   const struct lco_shader_info *gs_info = draw->geometry ?
      &draw->geometry->binary.info : NULL;
   /* PrimitiveIDIn needs a fresh ID for each draw. Enabling Primitive
    * Start Offset here also makes generated-primitive queries return zero.
    * The shader adds the base for a draw split into individual points. */
   info.reset_primitive_id = gs_info && gs_info->uses_primitive_id;
   /*
    * The interface requires 3 in this field for every draw (the prototype
    * hardcodes it and docs/gpu/graphics/draw.md says "Program 3"); leaving it
    * zero is the one Draw Info dword that differs from a working draw.
    */
   info.vertices_per_patch = 3;

   if (draw->indexed) {
      if (!draw->index_buffer) {
         snprintf(error, error_size, "indexed draw without an index buffer");
         return VK_ERROR_UNKNOWN;
      }

      const uint32_t stride =
         draw->index_type == VK_INDEX_TYPE_UINT16 ? 2 : 4;
      uint64_t needed = draw->index_offset +
         ((uint64_t)draw->first_index + draw->index_count) * stride;

      if (needed > draw->index_buffer->size) {
         snprintf(error, error_size,
                  "indexed draw needs %llu bytes but the buffer is %llu",
                  (unsigned long long)needed,
                  (unsigned long long)draw->index_buffer->size);
         return VK_ERROR_UNKNOWN;
      }

      if (draw->primitive_restart) {
         info.primitive_restart = true;
         info.restart_index = draw->restart_index;
      }

      uint64_t index_gpu_va = draw->index_buffer->gpu_va + draw->index_offset +
         (uint64_t)draw->first_index * stride;

      if (draw->index_type != VK_INDEX_TYPE_UINT16 &&
          draw->index_type != VK_INDEX_TYPE_UINT32) {
         snprintf(error, error_size, "index type %u is not implemented",
                  draw->index_type);
         return VK_ERROR_UNKNOWN;
      }

      info.index_size = draw->index_type == VK_INDEX_TYPE_UINT16 ?
         LG200_INDEX_SIZE_16_BITS : LG200_INDEX_SIZE_32_BITS;
      info.index_buffer_low = (uint32_t)index_gpu_va;
      info.index_buffer_high = (uint32_t)(index_gpu_va >> 32);
      info.count = draw->index_count;
      info.vertex_offset = (uint32_t)draw->vertex_offset;
   } else {
      info.index_size = LG200_INDEX_SIZE_NO_INDEX_BUFFER;
      info.count = draw->vertex_count;
      info.vertex_offset = draw->first_vertex;
   }

   /*
    * A depth attachment is packed below (LG200_DEPTH_BUFFER / _CONTROL); it is
    * no longer a reason to refuse the draw.  Its format still has to have a
    * hardware encoding, which the depth block checks.
    */

   for (uint32_t i = 0; i < draw->color_count && i < 8; i++) {
      if (!draw->colors[i])
         continue;
      if (draw->color_layouts[i] != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL &&
          draw->color_layouts[i] != VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL &&
          draw->color_layouts[i] != VK_IMAGE_LAYOUT_GENERAL &&
          draw->color_layouts[i] != VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT) {
         snprintf(error, error_size,
                  "colour attachment %u has unsupported layout %u",
                  i, draw->color_layouts[i]);
         return VK_ERROR_UNKNOWN;
      }
   }


   /*
    * Depth surface state.  Same shape as the colour buffer above: the hardware
    * fetches the surface, so the base is the GPU address and the pitch counts
    * texels of the depth format in one row.
    */
   struct LG200_DEPTH_BUFFER depth_buffer = { 0 };

   if (draw->depth && draw->depth->image) {
      uint8_t depth_hw_format;
      uint32_t depth_block;

      if (!loonggpu_format_depth_info(draw->depth->vk.format, &depth_hw_format,
                                      &depth_block)) {
         snprintf(error, error_size,
                  "depth attachment format %u has no hardware encoding",
                  draw->depth->vk.format);
         return VK_ERROR_UNKNOWN;
      }

      const struct loonggpu_image *image = draw->depth->image;
      const unsigned level = draw->depth->vk.base_mip_level;
      if (draw->layer >= draw->depth->vk.layer_count && draw->layer != 0) {
         snprintf(error, error_size, "depth attachment layer %u is outside the view", draw->layer);
         return VK_ERROR_UNKNOWN;
      }
      depth_buffer.base = draw->sample_pass_depth ? draw->sample_pass_depth->gpu_va :
         image->gpu_va + image->levels[level].offset +
         loonggpu_image_slice_offset(image, level, draw->depth->vk.base_array_layer + draw->layer);
      const bool float_gate = draw->signed_depth_stencil_gate && vk_format_has_float_depth(draw->depth->vk.format);
      depth_buffer.hardware_format = draw->signed_depth_stencil_gate ?
         (float_gate ? LG200_DEPTH_HARDWARE_FORMAT_Z32_FLOAT_STENCIL8 : LG200_DEPTH_HARDWARE_FORMAT_Z24_STENCIL8) :
         depth_hw_format;
      depth_buffer.type = image->vk.samples == VK_SAMPLE_COUNT_4_BIT ?
         LG200_SURFACE_TYPE_2D_MULTISAMPLE : LG200_SURFACE_TYPE_2D;
      /* The depth unit decodes its surface through the tile-2 image-data
       * class (4x4 Morton tiles), not as row-major texels.  Both working
       * implementations describe it that way - the frozen prototype
       * (loongvk_submit.c:4895-4913: tiling_mode from the resource, pitch in
       * texels, alignment 6) and the Gallium driver (loong_draw_state.c: the
       * same four fields) - and every captured depth record on this part
       * carries tiling mode 2.  Describing the row-major allocation as
       * tiling mode 0 made the depth test reject the last two texels of every
       * 16-texel group on every other row, which is the vertical dark-line
       * pattern vkcube showed.  The image layout that goes with this is the
       * tile-2 shape built in loonggpu_image.c. */
      depth_buffer.tiling_mode = 2;
      depth_buffer.power_of_two_pad = image->vk.mip_levels > 1;
      depth_buffer.width = draw->depth->vk.extent.width;
      depth_buffer.height = draw->depth->vk.extent.height;
      depth_buffer.depth = 1;
      depth_buffer.pitch =
         (uint32_t)((image->layer_stride ? image->levels[level].row_pitch :
                     image->row_pitch) / depth_block);
      {
         /* Alignment is log2(256 bytes / texel bytes): 6 for the 4-byte Z
          * carrier (Z24/Z32) and 5 for an 8-byte combined format. */
         uint32_t units = 256 / (float_gate ? 8 : depth_block);
         uint32_t alignment = 0;

         while (units > 1) {
            units >>= 1;
            alignment++;
         }
         depth_buffer.alignment = alignment;
      }
      depth_buffer.last_layer = 0;
      depth_buffer.last_level = 0;
      if (getenv("LOONGVK_TRACE_ABI"))
         fprintf(stderr,
                 "draw-depth-surface: fmt=%u block=%u row_pitch=%u pitch=%u "
                 "w=%u h=%u base=0x%llx\n",
                 (unsigned)depth_hw_format, depth_block,
                 (unsigned)draw->depth->image->row_pitch,
                 (unsigned)depth_buffer.pitch, depth_buffer.width,
                 depth_buffer.height,
                 (unsigned long long)depth_buffer.base);
   }

   if (draw->rasterizer_discard) {
      const VkRect2D *area = &draw->render_area;
      const VkViewport defaults = {
         .x = area->offset.x,
         .y = area->offset.y,
         .width = area->extent.width,
         .height = area->extent.height,
         .maxDepth = 1.0f,
      };
      loonggpu_viewport_from_vk(&defaults, area, draw->pipeline->negative_one_to_one, &viewport);
   } else {
      loonggpu_viewport_from_vk(&draw->viewport, &draw->scissor, draw->pipeline->negative_one_to_one, &viewport);
   }

   if (draw->depth_bias_translation != 0)
      viewport.z_offset_bits = fui(uif(viewport.z_offset_bits) + draw->depth_bias_translation);

   /* LG200 rejects fragments outside the programmed depth range unless
    * its clamp is enabled. Keep the viewport transform independent. */
   const bool unrestricted = device->vk.enabled_extensions.EXT_depth_range_unrestricted;
   const bool float_depth = draw->depth && vk_format_has_float_depth(draw->depth->vk.format);
   const bool unit_range = !unrestricted || !float_depth;
   const bool clamp_zero_one = !draw->depth_clamp_enable && unit_range &&
      (draw->pipeline->depth_clip_disable || device->vk.enabled_features.depthClampZeroOne);
   if (draw->depth_clamp_enable) {
      if (draw->user_depth_clamp_range) {
         viewport.depth_min_bits = fui(draw->depth_clamp_range.minDepthClamp);
         viewport.depth_max_bits = fui(draw->depth_clamp_range.maxDepthClamp);
      }
      /* Fixed-point range adjustment follows viewport or user clamping.
       * Saturating both endpoints also handles disjoint ranges. */
      if (unit_range && unrestricted && device->vk.enabled_features.depthClampZeroOne) {
         viewport.depth_min_bits = fui(SATURATE(uif(viewport.depth_min_bits)));
         viewport.depth_max_bits = fui(SATURATE(uif(viewport.depth_max_bits)));
      }
   } else if (clamp_zero_one) {
      viewport.depth_min_bits = fui(0.0f);
      viewport.depth_max_bits = fui(1.0f);
   } else if (unrestricted) {
      viewport.depth_min_bits = fui(-INFINITY);
      viewport.depth_max_bits = fui(INFINITY);
   }

   struct loong_cmd_draw_state state;

   if (draw->color_count > LOONGGPU_MAX_COLOR_ATTACHMENTS) {
      snprintf(error, error_size,
               "at most 4 colour attachments are supported");
      return VK_ERROR_UNKNOWN;
   }

   const bool dual_source = draw->pipeline->dual_source_color && draw->color_count == 1;

   /*
    * The pipe needs the enables block before it will rasterize anything: with
    * only the draw info, surface and viewport recorded, the GPIPE consumed the
    * IB and signalled the fence but wrote no pixels (real-device symptom).
    * These are the prototype's documented defaults for a cull-free, blend-less
    * single-target draw.
    */
   const bool count_vertices = loonggpu_draw_counts_vertices(draw);
   const struct lco_binary *vs_binary = count_vertices ? &draw->pipeline->query_vs_binary :
                                                         &draw->pipeline->vs_binary;
   if (draw->strip_replay)
      vs_binary = &draw->strip_replay->strip_vs_binary;
   if (draw->clip_records && !draw->geometry)
      vs_binary = &draw->pipeline->geometry.clip_binary;
   const struct loonggpu_vk_compute_pipeline *vs = loonggpu_draw_vs(draw);
   const struct lco_binary *fs_binary = draw->query_counter_bo ?
      &draw->pipeline->query_fs_binary : &draw->pipeline->fs_binary;
   if (draw->sample_pass_mask && !draw->query_counter_bo)
      fs_binary = &draw->pipeline->sample_fs_binary;
   if (draw->outline_export)
      fs_binary = &draw->pipeline->outline_binary;
   if (draw->capture_early_depth)
      fs_binary = &draw->pipeline->depth_only_binary;
   const struct loonggpu_vk_compute_pipeline *fs = loonggpu_draw_fs(draw);
   const struct lco_shader_info *fs_info = &fs_binary->info;
   const bool flat_shade = fs_info->uses_flat_input &&
                           !(draw->geometry && draw->geometry->broadcast_flat_outputs);
   const bool msaa = draw->pipeline->samples == VK_SAMPLE_COUNT_4_BIT;
   /* Late depth testing at four stamps can drop a whole triangle. At
    * pixel rate each covered sample still gets its own depth test. */
   const bool inert_depth = loonggpu_draw_has_inert_depth_stencil(draw);
   const bool pixel_depth = !inert_depth && loonggpu_draw_has_pixel_depth_test(draw);
   const bool pixel_depth_query = pixel_depth && draw->query_counter_bo;
   const bool pixel_color = !draw->depth && draw->color_count &&
                            !draw->pipeline->sample_shading && !fs_info->uses_discard &&
                            !fs_info->exports_coverage && loonggpu_fs_has_pixel_inputs(fs_info);
   const bool storage_depth = draw->outline_export && draw->pipeline->storage_depth_export;
   const bool pixel_rate = !storage_depth && (draw->capture_early_depth || draw->sample_pass_mask ||
      pixel_depth_query || (!draw->occlusion_query_active && (pixel_depth || pixel_color)));
   /* With four stamps, late tests can lose an entire triangle's color and
    * occlusion samples after some of its fragment invocations have run.
    * With inert depth/stencil state, color writes still honor discard
    * and the shader's sample mask with early tests. An active occlusion
    * query uses the counting FS to apply its final mask to surviving lanes. */
   const bool changes_coverage = fs_info->uses_discard || fs_info->exports_coverage;
   const bool early_coverage = msaa && !pixel_rate && inert_depth &&
                               !fs_info->writes_depth &&
                               (!draw->occlusion_query_active || !changes_coverage || draw->query_counter_bo);
   /* With no fragment coverage or depth export, the early test keeps the
    * same per-sample depth, stencil, color and native query results. Exclude shader
    * memory access so rejected samples cannot lose effects or read feedback. */
   /* A capture pass runs ALWAYS and tags both faces unconditionally.
    * Moving these private tests ahead of a late shader cannot reject any
    * invocation. Four-stamp late tests can otherwise lose a triangle. */
   const bool capture_all = draw->deferred_colors && !draw->outline_occurrence;
   const bool early_attachment_tests = msaa && !pixel_rate && draw->depth &&
                                       (draw->stencil_test_enable ||
                                        (draw->pipeline->sample_shading && draw->depth_test_enable)) &&
                                       !draw->depth_bounds_test_enable &&
                                       !changes_coverage && !fs_info->writes_depth &&
                                       (capture_all || (!fs_info->uses_ssbo && !fs_info->uses_texture));
   const bool early_depth_query = pixel_depth_query &&
                                  (!draw->depth_write_enable || !changes_coverage);
   const struct lco_shader_info *vs_info = gs_info ? gs_info : &draw->pipeline->vs_binary.info;
   /* Vulkan packs cull distances immediately after the user clip distances.
    * Dedicated cull slots start at the next four-channel group. */
   const unsigned user_clip_count = vs_info->clip_plane_count - vs_info->appended_depth_planes;
   const bool merged_distances = !(vs_info->outputs_written &
                                   (VARYING_BIT_CULL_DIST0 | VARYING_BIT_CULL_DIST1));
   const unsigned cull_start = merged_distances ?
      user_clip_count : ALIGN_POT(user_clip_count, 4);
   /* The last shader tests point distances at the center. Repeating that
    * test in the rasterizer can discard a point whose distance is zero. */
   const bool point_list = gs_info ? gs_info->point_center_clip :
      draw->topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
   const bool clipped_replay = draw->strip_replay && draw->strip_replay->clip_layout;
   const bool outline = clipped_replay && draw->strip_replay->clip_layout->vertices == 3 &&
                        draw->fill_mode != LG200_FILL_MODE_FILL;
   const uint32_t depth_mask = lco_depth_plane_mask(
      vs_info->clip_distance_count - vs_info->appended_depth_planes,
      vs_info->appended_depth_planes, vs_info->reused_depth_plane_mask);
   const uint32_t cull_mask = BITFIELD_MASK(vs_info->cull_distance_count) << cull_start;
   uint32_t clip_mask = depth_mask | (point_list ? 0 : BITFIELD_MASK(user_clip_count));
   if (clipped_replay && !outline)
      clip_mask = 0;
   else if (outline && draw->strip_replay->clip_layout->outline_depth)
      clip_mask = BITFIELD_MASK(MIN2(user_clip_count + 2, 8));
   const VkCullModeFlags cull_mode = draw->pipeline->dynamic_cull_mode ?
      draw->cull_mode : draw->pipeline->cull_mode;
   const uint32_t logic_float_targets = draw->capture_early_depth ? 0 : draw->pipeline->logic_float_targets;
   const struct LG200_PIPE_ENABLES pipe = {
      /* Use the pipeline's order independently of FS qualifiers so adding a
       * flat input doesn't change the rounding of smooth inputs. */
      .flat_shade = flat_shade,
      .flat_shade_first = !draw->provoking_vertex_last,
      .front_ccw = draw->pipeline->dynamic_front_face ?
         draw->front_face == VK_FRONT_FACE_CLOCKWISE : draw->pipeline->front_ccw,
      .front_face_cull = (cull_mode & VK_CULL_MODE_FRONT_BIT) != 0,
      .back_face_cull = (cull_mode & VK_CULL_MODE_BACK_BIT) != 0,
      .early_z = draw->outline_export || draw->outline_early_stencil || fs_info->early_fragment_tests || early_coverage ||
                 early_depth_query || early_attachment_tests,
      .pipe_count = draw->rasterizer_discard,
      .bottom_edge_rule = true,
      .sprite_origin = (fs_info->varying_inputs.slots &
                        VARYING_BIT_PNTC) != 0,
      .clip_plane_enable = clip_mask,
      .cull_plane_enable = point_list || clipped_replay ? 0 : cull_mask & ~depth_mask,
      /* Raster Scan carries 1 in every one of the 2998 captured records; this
       * driver never set it at all (its semantics are UNRESOLVED, the value is
       * not).  A/B knob for the frozen driver's opposite default. */
      .raster_scan = getenv("LOONGGPU_RASTER_SCAN") ? 0 : 1,
      .fill_front = draw->fill_mode,
      .fill_back = draw->fill_mode,
      .fixed_point_size_enable = !vs_info->writes_point_size,
      .offset_point = draw->depth_bias_enable,
      .offset_line = draw->depth_bias_enable,
      .offset_fill = draw->depth_bias_enable,
      /* The field counts additional render targets: one colour attachment is
       * mrt_count 0, and two are 1.  Leaving it at 0 with no attachment would
       * look the same, so it is derived from the recorded target count. */
      .mrt_count = MAX2(draw->color_count, 1) - 1 + util_bitcount(logic_float_targets) + (draw->outline_export && !draw->pipeline->storage_depth_export),
      .msaa_enable = msaa,
      .sample_rate = msaa && !pixel_rate ? 3 : 0,
   };

   /*
    * Guardband half-extent: the reference derives it from the viewport as
    * (16383 - |offset|) / |scale|, i.e. 511 for a 64x64 viewport.  A literal
    * 1.0 places the guardband exactly on the clip volume, which is not what
    * the hardware expects.
    */
   float gb_x = 0.0f, gb_y = 0.0f;
   {
      float x_scale = viewport.x_scale_bits ?
         *(const float *)&viewport.x_scale_bits : 0.0f;
      float y_scale = viewport.y_scale_bits ?
         *(const float *)&viewport.y_scale_bits : 0.0f;
      float x_off = *(const float *)&viewport.x_offset_bits;
      float y_off = *(const float *)&viewport.y_offset_bits;

      gb_x = x_scale != 0.0f ?
         (16383.0f - fabsf(x_off)) / fabsf(x_scale) : 0.0f;
      gb_y = y_scale != 0.0f ?
         (16383.0f - fabsf(y_off)) / fabsf(y_scale) : 0.0f;
      if (!(gb_x > 0.0f))
         gb_x = 0.0f;
      if (!(gb_y > 0.0f))
         gb_y = 0.0f;
   }
   struct LG200_GUARDBAND guardband = { 0 };

   memcpy(&guardband.min_x_bits, &gb_x, sizeof(uint32_t));
   memcpy(&guardband.max_x_bits, &gb_x, sizeof(uint32_t));
   memcpy(&guardband.min_y_bits, &gb_y, sizeof(uint32_t));
   memcpy(&guardband.max_y_bits, &gb_y, sizeof(uint32_t));
   /* Round to the advertised half-pixel step, then encode quarter pixels. */
   const float line_width = CLAMP(draw->line_width, 1.0f, LOONGGPU_MAX_LINE_WIDTH);
   const uint32_t line_half_pixels = (uint32_t)(line_width * 2.0f + 0.5f);
   const struct LG200_LINE_RASTER line = {
      .point_size_quarter_pixels = 4,
      .line_width_quarter_pixels = line_half_pixels * 2,
   };
   /*
    * Depth state, from the pipeline's VkPipelineDepthStencilStateCreateInfo.
    * The compare function is mapped to the hardware enum directly (both have
    * the same eight orderings, NEVER..ALWAYS); depth testing only engages when
    * the scope actually has a depth attachment.
    */
   struct LG200_DEPTH_CONTROL depth_control = {
      .depth_clamp_near = draw->depth_clamp_enable || clamp_zero_one,
      .depth_clamp_far = draw->depth_clamp_enable || clamp_zero_one,
   };

   if (getenv("LOONGVK_TRACE_ABI"))
      fprintf(stderr, "draw-depth: pipeline=%p test=%d write=%d depth=%p image=%p\n",
              (void *)draw->pipeline,
              draw->pipeline ? (int)draw->depth_test_enable : -1,
              draw->pipeline ? (int)draw->depth_write_enable : -1,
              (void *)draw->depth,
              draw->depth ? (void *)draw->depth->image : NULL);

   /* A read-only ALWAYS test can still update a D32 surface on LG200. */
   if (draw->depth && draw->depth->image && draw->depth_test_enable &&
       (draw->depth_write_enable || draw->depth_compare_op != VK_COMPARE_OP_ALWAYS ||
        !float_depth || draw->stencil_test_enable)) {
      static const enum LG200_COMPARE_FUNCTION compare_map[] = {
         [VK_COMPARE_OP_NEVER] = LG200_COMPARE_FUNCTION_NEVER,
         [VK_COMPARE_OP_LESS] = LG200_COMPARE_FUNCTION_LESS,
         [VK_COMPARE_OP_EQUAL] = LG200_COMPARE_FUNCTION_EQUAL,
         [VK_COMPARE_OP_LESS_OR_EQUAL] = LG200_COMPARE_FUNCTION_LESS_OR_EQUAL,
         [VK_COMPARE_OP_GREATER] = LG200_COMPARE_FUNCTION_GREATER,
         [VK_COMPARE_OP_NOT_EQUAL] = LG200_COMPARE_FUNCTION_NOT_EQUAL,
         [VK_COMPARE_OP_GREATER_OR_EQUAL] = LG200_COMPARE_FUNCTION_GREATER_OR_EQUAL,
         [VK_COMPARE_OP_ALWAYS] = LG200_COMPARE_FUNCTION_ALWAYS,
      };
      VkCompareOp op = draw->depth_compare_op;

      depth_control.depth_enable = true;
      depth_control.depth_write = draw->depth_write_enable;
      depth_control.depth_function = (op <= VK_COMPARE_OP_ALWAYS) ?
         compare_map[op] : LG200_COMPARE_FUNCTION_ALWAYS;
   }
   if (draw->depth_bias_enable) {
      float units = draw->depth_bias_constant_factor;
      float slope = draw->depth_bias_slope_factor;
      const float clamp = draw->depth_bias_clamp;
      if (draw->depth && loonggpu_needs_primitive_bias(draw->depth->vk.format,
             draw->depth_bias_representation, units)) {
         /* Non-polygon primitives may omit depth bias. Triangles have
          * their format-dependent units set by primitive replay. */
         units = slope = 0;
      } else if (!float_depth && draw->depth) {
         units = ldexpf(units, loonggpu_fixed_bias_shift(draw->depth->vk.format, draw->depth_bias_representation));
      }
      memcpy(&depth_control.offset_units_bits, &units, sizeof(units));
      memcpy(&depth_control.offset_factor_bits, &slope, sizeof(slope));
      memcpy(&depth_control.offset_clamp_bits, &clamp, sizeof(clamp));
   }
   /*
    * Stencil state.  VkStencilOp and LG200_STENCIL_OPERATION agree on KEEP,
    * ZERO, REPLACE, the two clamp forms - and differ on the last three (Vulkan
    * puts INVERT before the wrap forms, the hardware after them), so the map is
    * explicit instead of a cast.
    */
   struct LG200_STENCIL_FACE_CONTROL stencil_front = { 0 },
                                     stencil_back = { 0 };

   if (draw->pipeline && draw->stencil_test_enable && draw->depth) {
      static const enum LG200_STENCIL_OPERATION stencil_op_map[] = {
         [VK_STENCIL_OP_KEEP] = LG200_STENCIL_OPERATION_KEEP,
         [VK_STENCIL_OP_ZERO] = LG200_STENCIL_OPERATION_ZERO,
         [VK_STENCIL_OP_REPLACE] = LG200_STENCIL_OPERATION_REPLACE,
         [VK_STENCIL_OP_INCREMENT_AND_CLAMP] = LG200_STENCIL_OPERATION_INCREMENT_CLAMP,
         [VK_STENCIL_OP_DECREMENT_AND_CLAMP] = LG200_STENCIL_OPERATION_DECREMENT_CLAMP,
         [VK_STENCIL_OP_INVERT] = LG200_STENCIL_OPERATION_INVERT,
         [VK_STENCIL_OP_INCREMENT_AND_WRAP] = LG200_STENCIL_OPERATION_INCREMENT_WRAP,
         [VK_STENCIL_OP_DECREMENT_AND_WRAP] = LG200_STENCIL_OPERATION_DECREMENT_WRAP,
      };
      static const enum LG200_COMPARE_FUNCTION stencil_cmp_map[] = {
         [VK_COMPARE_OP_NEVER] = LG200_COMPARE_FUNCTION_NEVER,
         [VK_COMPARE_OP_LESS] = LG200_COMPARE_FUNCTION_LESS,
         [VK_COMPARE_OP_EQUAL] = LG200_COMPARE_FUNCTION_EQUAL,
         [VK_COMPARE_OP_LESS_OR_EQUAL] = LG200_COMPARE_FUNCTION_LESS_OR_EQUAL,
         [VK_COMPARE_OP_GREATER] = LG200_COMPARE_FUNCTION_GREATER,
         [VK_COMPARE_OP_NOT_EQUAL] = LG200_COMPARE_FUNCTION_NOT_EQUAL,
         [VK_COMPARE_OP_GREATER_OR_EQUAL] = LG200_COMPARE_FUNCTION_GREATER_OR_EQUAL,
         [VK_COMPARE_OP_ALWAYS] = LG200_COMPARE_FUNCTION_ALWAYS,
      };
      stencil_front.enable = true;
      stencil_back.enable = true;
      stencil_front.fail_operation = stencil_op_map[draw->stencil_front.op.fail];
      stencil_front.depth_pass_operation = stencil_op_map[draw->stencil_front.op.pass];
      stencil_front.depth_fail_operation = stencil_op_map[draw->stencil_front.op.depth_fail];
      stencil_front.function = stencil_cmp_map[draw->stencil_front.op.compare];
      stencil_front.value_mask = draw->stencil_front.compare_mask;
      stencil_front.write_mask = draw->stencil_front.write_mask;
      stencil_back.fail_operation = stencil_op_map[draw->stencil_back.op.fail];
      stencil_back.depth_pass_operation = stencil_op_map[draw->stencil_back.op.pass];
      stencil_back.depth_fail_operation = stencil_op_map[draw->stencil_back.op.depth_fail];
      stencil_back.function = stencil_cmp_map[draw->stencil_back.op.compare];
      stencil_back.value_mask = draw->stencil_back.compare_mask;
      stencil_back.write_mask = draw->stencil_back.write_mask;
      depth_control.front_stencil_reference = draw->stencil_front.reference;
      depth_control.back_stencil_reference = draw->stencil_back.reference;
   }
   /*
    * Colour blend state goes through the shared LG200 blend ABI, which is the
    * same mapping the Gallium driver uses: the pipeline carries the factors as
    * pipe enums, and the ABI turns them into the hardware fields (or refuses a
    * combination the hardware cannot express).
    */
   /* One blend record per render target: a multi-target draw has its own
    * blend state for each attachment.  The pipeline reports the count, with a
    * floor of one so a pipeline that declared no blend state still masks all
    * channels on the single target the draw records. */
   const unsigned blend_rt_count = draw->pipeline->blend_rt_count ?
      MIN2(draw->pipeline->blend_rt_count, LOONG_MAX_RENDER_TARGETS) : 1;
   /* Internal resolve draws also use this builder, with logic ops disabled. */
   const VkLogicOp op = draw->logic_op_enabled ? draw->logic_op : VK_LOGIC_OP_COPY;
   const bool noop = op == VK_LOGIC_OP_NO_OP;
   unsigned logic_targets = 0;
   if (op != VK_LOGIC_OP_COPY) {
      for (unsigned r = 0; r < MIN2(blend_rt_count, draw->color_count); r++) {
         const struct loonggpu_image_view *view = draw->colors[r];
         if (view && !(draw->disabled_color_targets & BITFIELD_BIT(r)) &&
             draw->color_write_mask[r] &&
             !vk_format_is_float(view->vk.format) &&
             !vk_format_is_srgb(view->vk.format))
            logic_targets |= BITFIELD_BIT(r);
      }
   }
   struct loong_blend_abi blend_abi = {
      .rt_count = blend_rt_count,
      .independent_enable = blend_rt_count > 1,
      .dual_source = dual_source,
      .logic_operation_enable = logic_targets && !noop,
      .logic_operation = vk_logic_op_to_pipe(op),
   };
   struct loong_blend_hw_state blend_hw;

   for (unsigned r = 0; r < blend_rt_count; r++) {
      const struct loonggpu_image_view *view = r < draw->color_count ? draw->colors[r] : NULL;
      const bool writes = view && !(draw->disabled_color_targets & BITFIELD_BIT(r)) &&
                          !(noop && (logic_targets & BITFIELD_BIT(r)));
      const uint8_t color_mask = writes ? draw->color_write_mask[r] : 0;
      struct loong_blend_rt_abi *rt = &blend_abi.rt[r];
      if (view && (draw->blend_enables & BITFIELD_BIT(r))) {
         *rt = draw->pipeline->dynamic_blend_equation ? draw->dynamic_equations[r] : draw->pipeline->blend_rt[r];
         rt->blend_enable = true;
      }
      rt->logic_operation_bypass = color_mask && blend_abi.logic_operation_enable &&
                                   !(logic_targets & BITFIELD_BIT(r));
      rt->color_mask = color_mask;
      if (r == 0 && draw->pipeline->rounded_blend_alpha) {
         rt->rgb_source_factor = loonggpu_a2_rgb_factor(rt->rgb_source_factor);
         rt->rgb_destination_factor = loonggpu_a2_rgb_factor(rt->rgb_destination_factor);
         rt->alpha_source_factor = PIPE_BLENDFACTOR_ONE;
         rt->alpha_destination_factor = PIPE_BLENDFACTOR_SRC1_ALPHA;
      }
      if (!draw->pipeline->dual_source_color) {
         rt->rgb_source_factor = loonggpu_blend_factor_without_source1(rt->rgb_source_factor);
         rt->rgb_destination_factor = loonggpu_blend_factor_without_source1(rt->rgb_destination_factor);
         rt->alpha_source_factor = loonggpu_blend_factor_without_source1(rt->alpha_source_factor);
         rt->alpha_destination_factor = loonggpu_blend_factor_without_source1(rt->alpha_destination_factor);
      }
      if (view &&
          ((loonggpu_format_swaps_export_green_blue(view->vk.format) &&
            !blend_abi.rt[r].blend_enable && !blend_abi.rt[r].logic_operation_bypass) ||
           (blend_abi.rt[r].logic_operation_bypass &&
            (view->vk.format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
             view->vk.format == VK_FORMAT_R32G32_SFLOAT)))) {
         /* For these targets the source export and buffer swizzle cancel
          * the blend unit's G/B exchange. Opaque writes still need the
          * mask in source-channel order. R11G11B10 and RG32F need
          * the exchange on the source-only blend path used by logic ops. */
         blend_abi.rt[r].color_mask =
            (color_mask & (VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_A_BIT)) |
            ((color_mask & VK_COLOR_COMPONENT_G_BIT) << 1) |
            ((color_mask & VK_COLOR_COMPONENT_B_BIT) >> 1);
      }
   }
   u_foreach_bit(rt, logic_float_targets) {
      assert(blend_abi.rt_count < LOONG_MAX_RENDER_TARGETS);
      blend_abi.rt[blend_abi.rt_count] = blend_abi.rt[rt];
      if (!draw->logic_float_bo[rt])
         blend_abi.rt[blend_abi.rt_count].color_mask = 0;
      blend_abi.rt_count++;
   }
   if (draw->outline_export && !draw->pipeline->storage_depth_export) {
      unsigned rt = MAX2(draw->color_count, 1) + util_bitcount(logic_float_targets);
      blend_abi.rt_count = rt + 1;
      blend_abi.independent_enable = true;
      blend_abi.rt[rt] = (struct loong_blend_rt_abi){.color_mask = 0xf, .logic_operation_bypass = true};
   }
   loonggpu_set_blend_constants(draw, &blend_abi);
   if (!loong_pipeline_abi_build_blend(&blend_abi, &blend_hw)) {
      snprintf(error, error_size, "blend state has no hardware encoding");
      return VK_ERROR_UNKNOWN;
   }

   loong_cmd_draw_state_init(&state);
   /* Vulkan compares the finished block with the previous draw. */
   state.log_full = true;
   for (unsigned r = 0; r < blend_abi.rt_count; r++) {
      if (!loong_cmd_set_blend_rt(&state, r, &blend_hw.rt[r])) {
         snprintf(error, error_size, "blend record for render target %u", r);
         return VK_ERROR_UNKNOWN;
      }
   }
   if (!loong_cmd_set_draw_info(&state, &info) ||
       !loong_cmd_set_pipe_enables(&state, &pipe) ||
       !loong_cmd_set_guardband(&state, &guardband) ||
       !loong_cmd_set_line_raster(&state, &line) ||
       !loong_cmd_set_depth_control(&state, &depth_control) ||
       !loong_cmd_set_stencil_face_control(&state, false, &stencil_front) ||
       !loong_cmd_set_stencil_face_control(&state, true, &stencil_back) ||
       !loong_cmd_set_blend_control(&state, &blend_hw.control) ||
       !loong_cmd_set_blend_constants(&state, &blend_hw.constants) ||
       !loonggpu_emit_color_buffers(&state, draw, dual_source, error, error_size) ||
       !loong_cmd_set_depth_buffer(&state, &depth_buffer) ||
       !loong_cmd_set_viewport(&state, 0, &viewport)) {
      snprintf(error, error_size, "state block rejected a recorded value");
      return VK_ERROR_UNKNOWN;
   }

   {
      char link_error[192];

      if (!loong_shader_abi_validate_graphics_link(&vs_binary->info,
                                                   gs_info ? gs_info : fs_info,
                                                   link_error,
                                                   sizeof(link_error))) {
         snprintf(error, error_size, "vertex shader output link: %s", link_error);
         return VK_ERROR_UNKNOWN;
      }
      if (gs_info && !draw->rasterizer_discard && !loong_shader_abi_validate_graphics_link(
                         gs_info, fs_info, link_error, sizeof(link_error))) {
         snprintf(error, error_size, "geometry shader output link: %s", link_error);
         return VK_ERROR_UNKNOWN;
      }
   }

   /*
    * Constant root: push constants at LCO_ABI_PUSH_CONSTANT_OFFSET and the
    * draw-parameter vector at LCO_ABI_DRAW_PARAMS_OFFSET.  The resource root
    * starts with the set-pointer table; the sets' own tables are addressed
    * from it.
    */
   const uint64_t root_size = gs_info ? LOONGGPU_GFX_ROOT_SIZE_WITH_GEOMETRY :
                                       LOONGGPU_GFX_ROOT_SIZE;
   struct loonggpu_vk_bo *root_bo = NULL, *resource_bo = NULL;
   VkResult result;

   /* The queue supplies private, aligned slices of an immutable batch.
    * Standalone builders may request owned BOs by omitting both slices. */
   const bool owns_bos = !root_reuse || !resource_reuse;
   if (!owns_bos) {
      root_bo = root_reuse;
      resource_bo = resource_reuse;
   } else {
      uint32_t domain = debug_get_bool_option("LOONGGPU_GFX_BO_GTT", true) ?
         0 :
         DRM_LOONGGPU_GEM_CREATE_DEVICE_LOCAL;

      result = loonggpu_vk_bo_create(device->core, root_size, domain,
                                     &root_bo);
      if (result != VK_SUCCESS) {
         snprintf(error, error_size, "root buffer allocation failed");
         return result;
      }

      /* Only the bound sets get a table in the resource root, and each table
       * is the span of that set's layout instead of the maximum slot count. */
      const uint64_t resource_bytes = LOONGGPU_GRAPHICS_TABLE_OFFSET +
         loonggpu_descriptor_state_table_bytes(&draw->descriptors);
      result = loonggpu_vk_bo_create(device->core, resource_bytes, domain,
                                     &resource_bo);
      if (result != VK_SUCCESS) {
         loonggpu_vk_bo_destroy(device->core, root_bo);
         snprintf(error, error_size, "resource root allocation failed");
         return result;
      }
   }

   /* Only the ABI windows are read. The address space between the
    * stage root and its push/descriptor window is reserved. */
   if (gs_info) {
      memset(root_bo->map, 0, root_size);
   } else {
      const size_t window = LOONGGPU_FS_QUERY_RESULT_OFFSET;
      memset((uint8_t *)root_bo->map + window, 0,
             LOONGGPU_GFX_STAGE_ROOT_SIZE - window);
      memset((uint8_t *)root_bo->map + LOONGGPU_GFX_FRAGMENT_ROOT_OFFSET + window,
             0, LOONGGPU_GFX_STAGE_ROOT_SIZE - window);
   }

   uint32_t draw_params[LCO_ABI_DRAW_PARAMS_SIZE / sizeof(uint32_t)];
   loonggpu_get_draw_params(cmd, draw, draw_params);
   memcpy((uint8_t *)root_bo->map + LCO_ABI_DRAW_PARAMS_OFFSET, draw_params,
          sizeof(draw_params));

   if (!loonggpu_gfx_root_pack_attributes(draw, draw->pipeline, root_bo->map,
                                          root_bo->gpu_va,
                                          draw->first_instance)) {
      if (owns_bos) {
         loonggpu_vk_bo_destroy(device->core, resource_bo);
         loonggpu_vk_bo_destroy(device->core, root_bo);
      }
      snprintf(error, error_size, "attribute descriptor table pack failed");
      return VK_ERROR_UNKNOWN;
   }

   /* Each stage needs the driver-hidden draw parameters. Their application
    * push windows are independent, even for the same byte offsets. */
   memcpy((uint8_t *)root_bo->map + LOONGGPU_GFX_FRAGMENT_ROOT_OFFSET +
          LCO_ABI_DRAW_PARAMS_OFFSET, draw_params, sizeof(draw_params));
   if (draw->clip_records) {
      const struct loong_buffer_descriptor capture = {
         .address = draw->clip_records->gpu_va, .size = draw->clip_records->size,
         .data_format = LOONG_BUFFER_DATA_FORMAT_R32, .number_format = LOONG_BUFFER_NUMBER_FORMAT_UINT,
         .swizzle = {LOONG_DESCRIPTOR_CHANNEL_X, LOONG_DESCRIPTOR_CHANNEL_ZERO,
                     LOONG_DESCRIPTOR_CHANNEL_ZERO, LOONG_DESCRIPTOR_CHANNEL_ONE},
      };
      uint32_t *slot = (uint32_t *)((uint8_t *)root_bo->map + (gs_info ? LOONGGPU_GFX_GEOMETRY_ROOT_OFFSET : 0) +
                                    LCO_ABI_CLIP_RECORD_DESCRIPTOR_OFFSET);
      if (!loong_pack_buffer_descriptor(slot, &capture)) {
         if (owns_bos) {
            loonggpu_vk_bo_destroy(device->core, resource_bo);
            loonggpu_vk_bo_destroy(device->core, root_bo);
         }
         return VK_ERROR_UNKNOWN;
      }
   }
   if (gs_info) {
      memcpy((uint8_t *)root_bo->map + LOONGGPU_GFX_GEOMETRY_ROOT_OFFSET +
             LCO_ABI_DRAW_PARAMS_OFFSET, draw_params, sizeof(draw_params));
      if (draw->layer_records) {
         const struct loong_buffer_descriptor descriptor = {
            .address = draw->layer_records->gpu_va,
            .size = draw->layer_records->size,
            .data_format = LOONG_BUFFER_DATA_FORMAT_R32,
            .number_format = LOONG_BUFFER_NUMBER_FORMAT_UINT,
            .swizzle = {LOONG_DESCRIPTOR_CHANNEL_X, LOONG_DESCRIPTOR_CHANNEL_ZERO,
                        LOONG_DESCRIPTOR_CHANNEL_ZERO, LOONG_DESCRIPTOR_CHANNEL_ONE},
         };
         uint32_t *slot = (uint32_t *)((uint8_t *)root_bo->map + LOONGGPU_GFX_GEOMETRY_ROOT_OFFSET +
                                       LCO_ABI_LAYER_RECORD_DESCRIPTOR_OFFSET);
         if (!loong_pack_buffer_descriptor(slot, &descriptor)) {
            if (owns_bos) {
               loonggpu_vk_bo_destroy(device->core, resource_bo);
               loonggpu_vk_bo_destroy(device->core, root_bo);
            }
            snprintf(error, error_size, "layer record descriptor pack failed");
            return VK_ERROR_UNKNOWN;
         }
         uint32_t params[4] = {
            draw->layer_record_base, draw->instance_count,
            draw->indexed ? draw->index_count : draw->vertex_count, draw->replay_layer_records,
         };
         uint8_t *base = (uint8_t *)root_bo->map + LCO_ABI_LAYER_RECORD_PARAMS_OFFSET;
         memcpy(base, params, sizeof(params));
         memcpy(base + LOONGGPU_GFX_GEOMETRY_ROOT_OFFSET, params, sizeof(params));
      }
      /* The hardware primitive counter restarts for each split point draw. */
      memcpy((uint8_t *)root_bo->map + LOONGGPU_GFX_GEOMETRY_ROOT_OFFSET +
             LCO_ABI_GS_PRIMITIVE_ID_BASE_OFFSET, &draw->primitive_id_base,
             sizeof(draw->primitive_id_base));
   }
   const float interpolation_center = pipe.sample_rate ? 0.5f : 0.0f;
   memcpy((uint8_t *)root_bo->map + LOONGGPU_GFX_FRAGMENT_ROOT_OFFSET +
          LCO_ABI_INTERPOLATION_CENTER_OFFSET, &interpolation_center, sizeof(interpolation_center));
   if (draw->pipeline->reads_sample_mask)
      memcpy((uint8_t *)root_bo->map + LOONGGPU_GFX_FRAGMENT_ROOT_OFFSET +
             LCO_ABI_FS_SAMPLE_MASK_OFFSET, &draw->sample_mask, sizeof(draw->sample_mask));
   if (draw->sample_pass_mask)
      memcpy((uint8_t *)root_bo->map + LOONGGPU_GFX_FRAGMENT_ROOT_OFFSET +
             LCO_ABI_SAMPLE_PASS_MASK_OFFSET, &draw->sample_pass_mask, sizeof(draw->sample_pass_mask));
   if (storage_depth)
      memcpy((uint8_t *)root_bo->map + LOONGGPU_GFX_FRAGMENT_ROOT_OFFSET +
             LCO_ABI_OUTLINE_WIDTH_OFFSET, &draw->depth->vk.extent.width, sizeof(uint32_t));
   const struct {
      uint32_t offset;
      uint64_t address;
      uint32_t size;
   } descriptors[] = {
      { LCO_ABI_QUERY_DESCRIPTOR_OFFSET,
        count_vertices ? root_bo->gpu_va + LOONGGPU_VS_QUERY_RESULT_OFFSET : 0, sizeof(uint64_t) },
      { LOONGGPU_GFX_FRAGMENT_ROOT_OFFSET + LCO_ABI_QUERY_DESCRIPTOR_OFFSET,
        storage_depth ? draw->outline_export->gpu_va : (draw->query_counter_bo ? draw->query_counter_va : 0),
        storage_depth ? draw->outline_export->size : sizeof(uint64_t) },
      { LOONGGPU_GFX_FRAGMENT_ROOT_OFFSET + LCO_ABI_FS_INVOCATIONS_DESCRIPTOR_OFFSET,
        draw->fs_invocations ? root_bo->gpu_va + LOONGGPU_GFX_FRAGMENT_ROOT_OFFSET +
                               LOONGGPU_FS_QUERY_RESULT_OFFSET : 0, sizeof(uint64_t) },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(descriptors); i++) {
      if (!descriptors[i].address)
         continue;
      uint32_t *slot = (uint32_t *)((uint8_t *)root_bo->map + descriptors[i].offset);
      const struct loong_buffer_descriptor descriptor = {
         .address = descriptors[i].address,
         .size = descriptors[i].size,
         .data_format = LOONG_BUFFER_DATA_FORMAT_R32,
         .number_format = LOONG_BUFFER_NUMBER_FORMAT_UINT,
         .swizzle = {LOONG_DESCRIPTOR_CHANNEL_X, LOONG_DESCRIPTOR_CHANNEL_ZERO,
                     LOONG_DESCRIPTOR_CHANNEL_ZERO, LOONG_DESCRIPTOR_CHANNEL_ONE},
      };
      if (!loong_pack_buffer_descriptor(slot, &descriptor)) {
         if (owns_bos) {
            loonggpu_vk_bo_destroy(device->core, resource_bo);
            loonggpu_vk_bo_destroy(device->core, root_bo);
         }
         snprintf(error, error_size, "shader query descriptor pack failed");
         return VK_ERROR_UNKNOWN;
      }
   }
   const struct loonggpu_vk_compute_pipeline *programs[] = {
      vs, fs, draw->geometry ? draw->geometry->shader : NULL,
   };
   const uint32_t root_offsets[] = {
      [LOONGGPU_PUSH_VERTEX] = 0,
      [LOONGGPU_PUSH_FRAGMENT] = LOONGGPU_GFX_FRAGMENT_ROOT_OFFSET,
      [LOONGGPU_PUSH_GEOMETRY] = LOONGGPU_GFX_GEOMETRY_ROOT_OFFSET,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(programs); i++) {
      const struct loonggpu_vk_compute_pipeline *program = programs[i];
      if (!program || !program->constant_size)
         continue;
      const struct loong_buffer_descriptor constants = {
         .address = program->constants,
         .size = program->constant_size,
         .data_format = LOONG_BUFFER_DATA_FORMAT_R32,
         .number_format = LOONG_BUFFER_NUMBER_FORMAT_UINT,
         .swizzle = {LOONG_DESCRIPTOR_CHANNEL_X, LOONG_DESCRIPTOR_CHANNEL_ZERO,
                     LOONG_DESCRIPTOR_CHANNEL_ZERO, LOONG_DESCRIPTOR_CHANNEL_ONE},
      };
      uint8_t *root = root_bo->map;
      uint32_t *slot = (uint32_t *)(root + root_offsets[i] +
                                    LCO_ABI_SHADER_CONSTANTS_OFFSET);
      if (!loong_pack_buffer_descriptor(slot, &constants)) {
         if (owns_bos) {
            loonggpu_vk_bo_destroy(device->core, resource_bo);
            loonggpu_vk_bo_destroy(device->core, root_bo);
         }
         snprintf(error, error_size, "shader constant descriptor pack failed");
         return VK_ERROR_UNKNOWN;
      }
   }
   const unsigned push_stages = gs_info ? ARRAY_SIZE(root_offsets) : LOONGGPU_PUSH_GEOMETRY;
   for (uint32_t stage = 0; stage < push_stages; stage++) {
      memcpy((uint8_t *)root_bo->map + root_offsets[stage] + LCO_ABI_PUSH_CONSTANT_OFFSET,
             draw->push[stage].data, draw->push[stage].size);
   }

   bool uses_border_table = packed_border_table && *packed_border_table;
   if (!packed_border_table) {
      memset(resource_bo->map, 0, LOONGGPU_GRAPHICS_TABLE_OFFSET);
      if (!loonggpu_descriptor_state_pack_graphics(&draw->descriptors,
            (uint8_t *)resource_bo->map + LOONGGPU_GRAPHICS_TABLE_OFFSET,
            resource_bo->size - LOONGGPU_GRAPHICS_TABLE_OFFSET, &uses_border_table,
            draw->view_index)) {
         if (owns_bos) {
            loonggpu_vk_bo_destroy(device->core, resource_bo);
            loonggpu_vk_bo_destroy(device->core, root_bo);
         }
         snprintf(error, error_size, "recorded descriptor state cannot be packed");
         return VK_ERROR_UNKNOWN;
      }
      uint32_t table_offsets[LOONGGPU_DESCRIPTOR_SETS];
      loonggpu_descriptor_state_table_offsets(&draw->descriptors, table_offsets);
      for (uint32_t s = 0; s < draw->descriptors.count; s++) {
         if (!draw->descriptors.sets[s])
            continue;
         uint64_t address = resource_bo->gpu_va + LOONGGPU_GRAPHICS_TABLE_OFFSET +
            table_offsets[s];
         memcpy((uint8_t *)resource_bo->map + s * LCO_ABI_VK_DESCRIPTOR_POINTER_STRIDE,
                &address, sizeof(address));
      }
   }

   const struct loong_shader_abi_stage vs_stage = {
      .binary = vs_binary,
      .kernel_entry = vs->entry,
      .roots = {
         .rw_buffer = root_bo->gpu_va,
         .const_buffer = root_bo->gpu_va,
         .constant = root_bo->gpu_va,
         .resource_sampler_descriptors = resource_bo->gpu_va,
         .attributes = root_bo->gpu_va + LOONGGPU_ATTRIBUTE_TABLE_OFFSET,
      },
   };
   const struct loong_shader_abi_stage fs_stage = {
      .binary = draw->fs_invocations ? &draw->pipeline->counted_fs_binary[loonggpu_draw_fs_variant(draw)] : fs_binary,
      .kernel_entry = fs->entry,
      .roots = {
         .rw_buffer = root_bo->gpu_va + LOONGGPU_GFX_FRAGMENT_ROOT_OFFSET,
         .const_buffer = root_bo->gpu_va + LOONGGPU_GFX_FRAGMENT_ROOT_OFFSET,
         .constant = root_bo->gpu_va + LOONGGPU_GFX_FRAGMENT_ROOT_OFFSET,
         .resource_sampler_descriptors = resource_bo->gpu_va,
      },
   };
   struct loong_shader_abi_stage gs_stage = {0};
   if (gs_info) {
      gs_stage = (struct loong_shader_abi_stage){
         .binary = &draw->geometry->binary,
         .kernel_entry = draw->geometry->shader->entry,
         .roots = {
            .constant = root_bo->gpu_va + LOONGGPU_GFX_GEOMETRY_ROOT_OFFSET,
            .resource_sampler_descriptors = resource_bo->gpu_va | (UINT64_C(1) << 62),
         },
      };
   }
   struct loong_graphics_shader_abi shader_abi;

   if (!loong_shader_abi_build_graphics(&vs_stage, gs_info ? &gs_stage : NULL, &fs_stage, NULL, 0, 0,
                                        &shader_abi)) {
      if (owns_bos) {
         loonggpu_vk_bo_destroy(device->core, resource_bo);
         loonggpu_vk_bo_destroy(device->core, root_bo);
      }
      snprintf(error, error_size, "graphics shader ABI build failed");
      return VK_ERROR_UNKNOWN;
   }

   if (!loong_shader_abi_set_draw_state(&state, &shader_abi)) {
      if (owns_bos) {
         loonggpu_vk_bo_destroy(device->core, resource_bo);
         loonggpu_vk_bo_destroy(device->core, root_bo);
      }
      snprintf(error, error_size, "draw state rejected the shader ABI");
      return VK_ERROR_UNKNOWN;
   }

   if (!loong_cmd_emit_full_state(&state, ib, ib_capacity_dwords, ib_dwords)) {
      if (owns_bos) {
         loonggpu_vk_bo_destroy(device->core, resource_bo);
         loonggpu_vk_bo_destroy(device->core, root_bo);
      }
      snprintf(error, error_size, "state record did not fit the IB");
      return VK_ERROR_UNKNOWN;
   }

   if (uses_border_table &&
       (!device->border_table ||
        !loong_cmd_prepend_border_table_preamble(ib, ib_capacity_dwords, ib_dwords,
                                                 device->border_table->gpu_va))) {
      if (owns_bos) {
         loonggpu_vk_bo_destroy(device->core, resource_bo);
         loonggpu_vk_bo_destroy(device->core, root_bo);
      }
      snprintf(error, error_size, "border preamble did not fit the IB");
      return VK_ERROR_UNKNOWN;
   }

   if (manifest) {
      manifest->uses_border_table = uses_border_table;
      manifest->count = info.count;
      manifest->color_count = draw->color_count;
      manifest->instance_count = info.instance_count;
      manifest->index_size = (uint32_t)info.index_size;
      manifest->index_gpu_va = ((uint64_t)info.index_buffer_high << 32) |
                           info.index_buffer_low;
      manifest->index_client_va = draw->indexed ?
         draw->index_buffer->va + draw->index_offset +
         (uint64_t)draw->first_index *
            (draw->index_type == VK_INDEX_TYPE_UINT16 ? 2u : 4u) : 0;
      manifest->restart = info.primitive_restart;
      manifest->depth_enable = depth_control.depth_enable;
      manifest->depth_write = depth_control.depth_write;
      manifest->depth_format = (uint32_t)depth_buffer.hardware_format;
      manifest->depth_compare = (uint32_t)depth_control.depth_function;
      manifest->depth_base = depth_buffer.base;
   }

   *root_bo_out = root_bo;
   *resource_bo_out = resource_bo;

   return VK_SUCCESS;
}
