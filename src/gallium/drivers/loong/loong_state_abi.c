/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Descriptor and argument ABI ownership: the descriptor records the driver
 * packs for every stage table, the per-draw argument region writer that fills
 * them, and the audit that refuses a region naming an address that cannot be
 * mapped.  The border entries the sampler records index live in
 * loong_border.c.
 *
 * The compile-time assertions below are the contract between this writer and
 * the compiler's constant-root-relative offsets: each stage table must land
 * exactly where the selector looks for it, and a table written from the wrong
 * base dereferences another stage's descriptors. */

#include "loong_state.h"

#include "loong_border.h"
#include "loong_resource_format.h"

#include "loong_batch.h"
#include "loong_context.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

static void loong_state_dump_argument_region(struct loong_context *ctx, const void *map);

#include "loong_debug.h"
#include "loong_descriptor.h"
#include "lco_abi.h"
#include "loonggpu/common/loong_cmd.h"
#include "loong_program.h"
#include "loong_resource.h"
#include "loong_screen.h"
#include "util/format/u_format.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"
#include "util/u_pack_color.h"

#include <stdio.h>
#include <string.h>

/* The packed argument region and the compiler's constant-root-relative offsets
 * are one contract written down in two headers.  Every stage table must land
 * exactly where the selector looks for it: stage constant root + LCO offset ==
 * driver table offset.  This is a compile-time assertion rather than a comment
 * because nothing else checks the identity: a writer that uses offset 0 while
 * the reader uses the FS base makes a GS uniform block dereference the fragment
 * SSBO table. */
_Static_assert(LOONG_ARGUMENT_VS_CONSTANT_DESCRIPTOR_OFFSET +
                      LCO_ABI_VS_UBO_DESCRIPTOR_OFFSET ==
                   LOONG_ARGUMENT_VS_UBO_DESCRIPTOR_OFFSET,
               "VS UBO table must sit at the selector's VS offset");
_Static_assert(LOONG_ARGUMENT_FS_CONSTANT_DESCRIPTOR_OFFSET +
                      LCO_ABI_FS_UBO_DESCRIPTOR_OFFSET ==
                   LOONG_ARGUMENT_FS_UBO_DESCRIPTOR_OFFSET,
               "FS UBO table must sit at the selector's FS offset");
_Static_assert(LOONG_ARGUMENT_GS_CONSTANT_DESCRIPTOR_OFFSET +
                      LCO_ABI_GS_UBO_DESCRIPTOR_OFFSET ==
                   LOONG_ARGUMENT_GS_UBO_DESCRIPTOR_OFFSET,
               "GS UBO table must sit at the selector's GS offset");
_Static_assert(LOONG_ARGUMENT_FS_CONSTANT_DESCRIPTOR_OFFSET +
                      LCO_ABI_FS_SSBO_DESCRIPTOR_OFFSET ==
                   LOONG_ARGUMENT_FS_SSBO_DESCRIPTOR_OFFSET,
               "FS SSBO table must sit at the selector's FS offset");
_Static_assert(LOONG_ARGUMENT_VS_CONSTANT_DESCRIPTOR_OFFSET +
                      LCO_ABI_VS_SSBO_DESCRIPTOR_OFFSET ==
                   LOONG_ARGUMENT_VS_SSBO_DESCRIPTOR_OFFSET,
               "VS SSBO table must sit at the selector's VS offset");
_Static_assert(LOONG_ARGUMENT_GS_CONSTANT_DESCRIPTOR_OFFSET +
                      LCO_ABI_GS_SSBO_DESCRIPTOR_OFFSET ==
                   LOONG_ARGUMENT_GS_SSBO_DESCRIPTOR_OFFSET,
               "GS SSBO table must sit at the selector's GS offset");
_Static_assert(LOONG_ARGUMENT_GS_UBO_DESCRIPTOR_OFFSET +
                      LOONG_MAX_UBO_BINDINGS * 4 * sizeof(uint32_t) <=
                   LOONG_ARGUMENT_GS_SAFE_VS_CONSTANT_OFFSET,
               "GS UBO table must not reach the GS-safe vertex constants");

/* The vertex scratch window is the VS constant root plus the compiler's
 * constant-root-relative offset, exactly like the tables above, and it has to
 * fit every draw's argument block: the no-geometry block ends at the GS SSBO
 * table, and the scratch window sits below it. */
_Static_assert(LOONG_ARGUMENT_VS_CONSTANT_DESCRIPTOR_OFFSET +
                      LCO_ABI_VS_SCRATCH_DESCRIPTOR_OFFSET ==
                   LOONG_ARGUMENT_VS_SCRATCH_DESCRIPTOR_OFFSET,
               "VS scratch window must sit at the selector's VS offset");
_Static_assert(LOONG_ARGUMENT_VS_CONSTANT_DESCRIPTOR_OFFSET +
                      LCO_ABI_VS_SCRATCH_STRIDE_OFFSET ==
                   LOONG_ARGUMENT_VS_SCRATCH_DESCRIPTOR_OFFSET + 16u,
               "the stride quad follows the scratch descriptor");
_Static_assert(LOONG_ARGUMENT_VS_SCRATCH_DESCRIPTOR_OFFSET +
                      LOONG_ARGUMENT_VS_SCRATCH_BYTES <=
                   LOONG_ARGUMENT_GS_SSBO_DESCRIPTOR_OFFSET,
               "the scratch window must fit every draw's argument block");
_Static_assert(LOONG_ARGUMENT_VS_SCRATCH_BYTES ==
                   LCO_ABI_VS_SCRATCH_SIZE,
               "the scratch window size is the compiler's");
/* The per-draw XFB fields and the GS constant-descriptor root share the tail of
 * the pre-VS-constant window.  The record-count region is 0x1ce0..0x1d00 as a
 * conservative span, but only two dwords in it are written: the count at 0x1ce0
 * and the base at 0x1cf8.  Assert the actual field spans, so moving the GS root
 * onto a written dword fails the build instead of silently aliasing a record
 * count with a descriptor: XFB, the GS root and the GS stats record must each
 * own disjoint bytes. */
_Static_assert(LOONG_ARGUMENT_XFB_DESCRIPTOR_OFFSET +
                      4 * 4 * sizeof(uint32_t) <=
                   LOONG_ARGUMENT_XFB_RECORD_COUNT_OFFSET,
               "XFB descriptor table must end before the record count");
_Static_assert(LOONG_ARGUMENT_XFB_RECORD_COUNT_OFFSET + sizeof(uint32_t) <=
                   LOONG_ARGUMENT_GS_CONSTANT_DESCRIPTOR_OFFSET,
               "the XFB record count must not alias the GS constant root");
_Static_assert(LOONG_ARGUMENT_GS_CONSTANT_DESCRIPTOR_OFFSET +
                      4 * sizeof(uint32_t) <=
                   LOONG_ARGUMENT_XFB_RECORD_BASE_OFFSET,
               "the GS constant descriptor must end before the XFB record base");
_Static_assert(LOONG_ARGUMENT_XFB_RECORD_BASE_OFFSET + sizeof(uint32_t) <=
                   LOONG_ARGUMENT_VS_CONSTANT_OFFSET,
               "the XFB record base must end before the VS constants");
/* The GS stats descriptor is a 4-dword record at the GS root; it must not
 * reach the GS UBO table and must stay below the GS-safe VS constant window
 * that a GS draw repoints the VS root to. */
_Static_assert(LOONG_ARGUMENT_GS_CONSTANT_DESCRIPTOR_OFFSET +
                      LCO_ABI_GS_STATS_DESCRIPTOR_OFFSET +
                      4 * sizeof(uint32_t) <=
                   LOONG_ARGUMENT_GS_SAFE_VS_CONSTANT_OFFSET,
               "the GS stats record must stay below the GS-safe constants");
_Static_assert(LCO_ABI_GS_STATS_DESCRIPTOR_OFFSET + 4 * sizeof(uint32_t) <=
                   LCO_ABI_GS_UBO_DESCRIPTOR_OFFSET,
               "the GS stats record must end before the GS UBO table");


/* Descriptor for a texture unit the shader samples while nothing is bound to
 * it (an unbound unit, or a texture-buffer object with no buffer attached).  A
 * descriptor for an absent resource still has to be well formed: both shapes
 * point at the zeroed null scratch so any load lands in mapped memory and
 * reads zeros.  The variant decides the shape - a samplerBuffer is read
 * through the 16-byte buffer descriptor, an image sampler through the 32-byte
 * image descriptor - because the two layouts overlap and a buffer load would
 * take the image fields for a base/stride pair and dereference them.
 *
 * A descriptor whose GPU address is 0 makes the MMU fault at VA 0 for every
 * thread that reads or writes it, and the kernel then quarantines the pipe.
 * The driver routes absent UBO/SSBO slots at null_buffer; this reports any
 * path that still packs address 0, with the stage and slot that packed it. */
static void
loong_report_va0_descriptor(const char *kind, unsigned stage, unsigned slot,
                            uint64_t address)
{
   char what[64];
   if (address != 0)
      return;
   snprintf(what, sizeof what, "%s stage=%u slot=%u", kind, stage, slot);
   loong_report_null_address(what, address);
}

static bool
loong_pack_absent_texture(struct loong_context *ctx,
                          enum mesa_shader_stage stage, unsigned slot,
                          uint8_t *root)
{
   memset(root, 0, LOONG_DESCRIPTOR_SLOT_SIZE);
   if (loong_program_get_texture_buffer_mask(ctx, stage) & (1u << slot)) {
      struct loong_format_info format;
      if (!loong_resource_get_format_info(PIPE_FORMAT_R32_FLOAT, &format))
         return false;
      struct loong_buffer_descriptor buffer = {
         .address = ctx->null_buffer_address,
         .stride = 4,
         .size = (uint32_t)ctx->null_buffer_size,
         .data_format = format.image_data_format,
         .number_format = format.image_number_format,
         .swizzle = { 0, 1, 2, 3 },
      };
      /* The mirrored texel count is read by textureSize(samplerBuffer). */
      *(uint32_t *)(root + 4 * sizeof(uint32_t)) = buffer.size / 4;
      return loong_pack_buffer_descriptor((uint32_t *)root, &buffer);
   }

   struct loong_format_info format;
   if (!loong_resource_get_format_info(PIPE_FORMAT_R8G8B8A8_UNORM, &format))
      return false;
   struct loong_image_descriptor image = {
      .address = ctx->argument_base,
      .width = 1,
      .height = 1,
      .depth = 1,
      .pitch = 4,
      .data_format = format.image_data_format,
      .number_format = format.image_number_format,
      .tiling_index = 0,
      .type = LG200_IMAGE_TYPE_2D,
   };
   return loong_pack_image_descriptor((uint32_t *)root, &image);
}

/* Identity of a packed texture descriptor: the view, the sampler, the resource
 * it names (base header plus its device address).  Every input loong_pack_*
 * reads is inside one of these, and all three are immutable, so equal identity
 * means equal descriptor. */
static uint64_t
loong_tex_desc_hash(const struct pipe_sampler_view *view,
                    const struct pipe_sampler_state *sampler,
                    const struct loong_resource *resource)
{
   uint64_t h = UINT64_C(0xcbf29ce484222325);
   const void *parts[] = { view, sampler, &resource->base };
   const size_t sizes[] = { sizeof(*view), sizeof(*sampler),
                            sizeof(resource->base) };
   for (unsigned p = 0; p < ARRAY_SIZE(parts); ++p) {
      const uint8_t *b = (const uint8_t *)parts[p];
      size_t j = 0;
      /* A texture-buffer view packs through its buffer descriptor alone and
       * can arrive with no sampler state bound, so a NULL part contributes a
       * constant instead of being dereferenced.  That is also the right
       * identity: for this path the descriptor does not depend on the sampler
       * at all. */
      if (!b) {
         h = (h ^ UINT64_C(0)) * UINT64_C(0x100000001b3);
         continue;
      }
      for (; j + sizeof(uint64_t) <= sizes[p]; j += sizeof(uint64_t)) {
         uint64_t word;
         memcpy(&word, b + j, sizeof(word));
         h = (h ^ word) * UINT64_C(0x100000001b3);
      }
      for (; j < sizes[p]; ++j)
         h = (h ^ b[j]) * UINT64_C(0x100000001b3);
   }
   h = (h ^ resource->gpu_address) * UINT64_C(0x100000001b3);
   h = (h ^ resource->offset) * UINT64_C(0x100000001b3);
   return h;
}

static bool
loong_pack_bound_texture(struct loong_context *ctx,
                         enum mesa_shader_stage stage, unsigned slot,
                         const struct pipe_sampler_view *view,
                         const struct pipe_sampler_state *sampler,
                         uint8_t *root, struct loong_border_table *borders)
{
   if (!view || !view->texture)
      return false;

   struct loong_resource *resource = loong_resource(view->texture);
   struct loong_texture_desc_cache *desc_cache = &ctx->tex_desc[stage][slot];
   const uint64_t desc_id = loong_tex_desc_hash(view, sampler, resource);
   const unsigned border_count_before = borders->count;
   /* The packing inputs are immutable; a slot that needed a border-table entry
    * is never cached because that entry is a side effect. */
   if (LOONG_DBG_VALUE(tex_desc_cache, 1) &&
       desc_cache->view == view && desc_cache->sampler == sampler &&
       desc_cache->hash == desc_id) {
      memcpy(root, desc_cache->words, sizeof(desc_cache->words));
      return true;
   }
   struct loong_format_info format;
   const unsigned block_size = util_format_get_blocksize(view->format);
   if (view->texture->target == PIPE_BUFFER) {
      const struct util_format_description *description =
         util_format_description(view->format);
      if (!loong_resource_get_format_info(view->format, &format) ||
          !format.sampled || !block_size || !view->u.buf.size ||
          view->u.buf.size % block_size)
         return false;
      /* GL clamps a texture buffer view to GL_MAX_TEXTURE_BUFFER_SIZE even
       * when the bound buffer is larger, and every size query reads the
       * clamped value.  Both the descriptor byte range and the mirrored texel
       * count must use it or a fetch and a size query would disagree. */
      const uint64_t max_texels =
         ctx->base.screen ? ctx->base.screen->caps.max_texel_buffer_elements
                          : UINT64_MAX;
      const uint32_t buffer_size =
         (uint32_t)MIN2((uint64_t)view->u.buf.size,
                        max_texels * (uint64_t)block_size);
      /* The view must name a mapped range of a real buffer object.  A texture
       * buffer with no buffer attached still reaches this branch with a
       * placeholder resource, and then gpu_address + offset is whatever small
       * number the placeholder carries, so fall back to the zeroed null scratch
       * for the descriptor instead. */
      const uint64_t view_address =
         resource->gpu_address + resource->offset + view->u.buf.offset;
      const bool addressable =
         resource->bo && resource->gpu_address &&
         view->u.buf.offset <= resource->base.width0 &&
         view->u.buf.size <= resource->base.width0 - view->u.buf.offset &&
         loong_descriptor_address_usable(resource, view_address,
                                         buffer_size);
      if (!addressable)
         loong_report_unusable_descriptor("texel-buffer", resource,
                                          view_address, buffer_size);
      const uint32_t descriptor_size =
         addressable ? buffer_size
                     : (uint32_t)MIN2((uint64_t)buffer_size,
                                      ctx->null_buffer_size);
      if (LOONG_DBG(LOONG_DBG_DUMP_CB))
         fprintf(stderr,
                 "loong: tbo view=%p bo=%p gpu=%#llx off=%llu voff=%llu"
                 " vsize=%llu width0=%u size=%u addressable=%d\n",
                 (void *)view, (void *)resource->bo,
                 (unsigned long long)resource->gpu_address,
                 (unsigned long long)resource->offset,
                 (unsigned long long)view->u.buf.offset,
                 (unsigned long long)view->u.buf.size, resource->base.width0,
                 descriptor_size, (int)addressable);
      struct loong_buffer_descriptor buffer = {
         .address = addressable
                       ? resource->gpu_address + resource->offset +
                            view->u.buf.offset
                       : ctx->null_buffer_address,
         .stride = block_size,
         .size = descriptor_size,
         .data_format = format.image_data_format,
         .number_format = format.image_number_format,
      };
      const uint8_t view_swizzle[4] = {
         view->swizzle_r, view->swizzle_g, view->swizzle_b, view->swizzle_a,
      };
      uint8_t swizzle[4];
      util_format_compose_swizzles(description->swizzle, view_swizzle,
                                   swizzle);
      for (unsigned i = 0; i < ARRAY_SIZE(swizzle); ++i) {
         if (!loong_pipe_swizzle(swizzle[i], &buffer.swizzle[i]))
            return false;
      }
      memset(root, 0, LOONG_DESCRIPTOR_SLOT_SIZE);
      /* Descriptor dword 4 (slot offset 0x10, between the 4-dword buffer
       * descriptor and the sampler at 0x30) mirrors the view's texel count
       * for GLSL textureSize(samplerBuffer).  The buffer descriptor carries
       * only byte_size and the shader has no integer divide, so the count
       * is stored directly. */
      *(uint32_t *)(root + 4 * sizeof(uint32_t)) =
         descriptor_size / block_size;
      return loong_pack_buffer_descriptor((uint32_t *)root, &buffer);
   }
   if (!sampler || sampler->unnormalized_coords !=
                      (view->texture->target == PIPE_TEXTURE_RECT))
      return false;
   const bool array = view->texture->target == PIPE_TEXTURE_1D_ARRAY ||
                      view->texture->target == PIPE_TEXTURE_2D_ARRAY;
   const bool msaa_array = view->texture->target == PIPE_TEXTURE_2D_ARRAY &&
                           view->texture->nr_samples == 4;
   const bool cube = view->texture->target == PIPE_TEXTURE_CUBE;
   /* The image pitch counts texels of the *storage* layout, the same unit the
    * sampler's decode uses: D16 has no 16-bit carrier and lives on the 4-byte
    * Z32_FLOAT one, so it decodes as R32/FLOAT (see
    * loong_resource_get_format_info) and the depth attachment already divides
    * the level stride by the carrier pixel size (loong_draw.c
    * loong_build_draw_state).  Dividing by the exposed 16-bit size doubles the
    * pitch and stretches every sampled D16 image along y. */
   const unsigned storage_block_size =
      util_format_get_blocksize(loong_storage_format(view->format));
   if (!loong_resource_get_format_info(view->format, &format) ||
       !format.sampled || !block_size || !storage_block_size ||
       resource->stride % storage_block_size)
      return false;

   const uint64_t image_address =
      resource->gpu_address + resource->offset +
      ((array || cube) ? 0 : resource->levels[view->u.tex.first_level].offset);
   if (!loong_descriptor_address_usable(resource, image_address,
                                        resource->alloc_size)) {
      loong_report_unusable_descriptor("texture image", resource,
                                       image_address, resource->alloc_size);
      return false;
   }
   /* Extent audit (LOONG_TEX_EXTENT_AUDIT=1): the address check above only
    * proves the descriptor's base is inside the mapping, not that the chain the
    * descriptor describes is.  A layout whose last level (or last array layer)
    * ends past the allocation makes the sampler compute addresses outside the
    * BO, which the hardware reports as a VM_CONTEXT1_PROTECTION_FAULT at a
    * mapping it never had.  Log rather than refuse: the audit says whether the
    * layout or the fetch is at fault. */
   if (getenv("LOONG_TEX_EXTENT_AUDIT")) {
      const unsigned target_layers =
         loong_layered_target(resource->base.target)
            ? loong_resource_level_layers(&resource->base,
                                          view->u.tex.first_level)
            : 1;
      for (unsigned l = view->u.tex.first_level; l <= view->u.tex.last_level;
           ++l) {
         const struct loong_resource_level *lv = &resource->levels[l];
         const uint64_t end = lv->offset +
            (uint64_t)resource->array_stride * target_layers;
         const uint64_t plane_end = lv->offset + lv->size;
         if (plane_end > resource->alloc_size || end > resource->alloc_size)
            fprintf(stderr,
                    "loong: tex extent audit: %s target=%u level %u "
                    "off=0x%llx size=0x%llx array_stride=0x%llx layers=%u "
                    "end=0x%llx alloc=0x%llx\n",
                    util_format_name(view->format), resource->base.target, l,
                    (unsigned long long)lv->offset,
                    (unsigned long long)lv->size,
                    (unsigned long long)resource->array_stride, target_layers,
                    (unsigned long long)MAX2(end, plane_end),
                    (unsigned long long)resource->alloc_size);
      }
   }
   struct loong_image_descriptor image = {
      .address = image_address,
      .width = array || cube ? view->texture->width0
                     : u_minify(view->texture->width0,
                                view->u.tex.first_level),
      .height = array || cube ? view->texture->height0
                      : u_minify(view->texture->height0,
                                 view->u.tex.first_level),
      /* A cube resource reports depth0 == 1 while its six faces are layers;
       * LOONG_CUBE_FACE_DEPTH (loong_debug.h) describes the arm that fills this
       * field with the layer count instead.  For the array targets the field
       * names the layer count: the hardware derives the layer stride from
       * base/last_array and ignores depth there, while the driver's texel-fetch
       * clamp reads depth as the third bound and needs the layer count to keep
       * an out-of-range layer from computing an address past the mapping. */
      .depth = cube && loong_dbg.cube_face_depth
                  ? view->texture->array_size
                  : u_minify(view->texture->depth0, view->u.tex.first_level),
      .pitch = ((array || cube) ? resource->stride
                      : resource->levels[view->u.tex.first_level].stride) /
               storage_block_size *
               util_format_get_blockwidth(loong_storage_format(view->format)),
      .data_format = format.image_data_format,
      .number_format = format.image_number_format,
      .tiling_index = resource->tiling_mode,
      .base_level = array || cube ? view->u.tex.first_level : 0,
      /* The 2 is the multisample layout's own level count, not a mip range: a
       * 4x resource stores its samples in that shape, and sampling with 0 here
       * makes every multisample texelFetch read the wrong level. */
      .last_level = view->texture->nr_samples == 4
                       ? 2
                       : array || cube ? view->texture->last_level
                               : view->u.tex.last_level -
                                    view->u.tex.first_level,
      /* A CUBE descriptor names the face range the same way the array form
       * does; 0/0 describes a single face.  LOONG_CUBE_FACE_RANGE
       * (loong_debug.h) selects between the two shapes. */
      .base_array = cube && !loong_dbg.cube_face_range ? 0
                                                       : view->u.tex.first_layer,
      .last_array = cube && !loong_dbg.cube_face_range ? 0
                                                       : view->u.tex.last_layer,
      .type = cube && loong_dbg.cube_face_range >= 2
                 ? LG200_IMAGE_TYPE_2D_ARRAY
                 : view->texture->target == PIPE_TEXTURE_1D
                 ? LG200_IMAGE_TYPE_1D                 : view->texture->target == PIPE_TEXTURE_1D_ARRAY
                      ? LG200_IMAGE_TYPE_1D_ARRAY
                 : view->texture->target == PIPE_TEXTURE_2D_ARRAY
                      ? msaa_array ? LG200_IMAGE_TYPE_2D_MULTISAMPLE_ARRAY
                                   : LG200_IMAGE_TYPE_2D_ARRAY
                 : view->texture->target == PIPE_TEXTURE_3D
                      ? LG200_IMAGE_TYPE_3D
                 : cube ? LG200_IMAGE_TYPE_CUBE
                      : view->texture->nr_samples == 4
                           ? LG200_IMAGE_TYPE_2D_MULTISAMPLE
                           : LG200_IMAGE_TYPE_2D,
      .power_of_two_pad = resource->power_of_two_pad,
   };
   /* LOONG_DUMP_TEXDESC: one line per bound texture descriptor, release
    * visible.  Cube views need it: several cube descriptor shapes produce
    * byte-identical sampling, which is only possible if the descriptor the
    * sampler reads is not this one. */
   if (loong_dbg.dump_texdesc) {
      fprintf(stderr,
              "loong: texdesc slot=%u target=%u addr=%llx w=%u h=%u d=%u "
              "pitch=%u base=%u last=%u lvl=%u..%u type=%u alloc=%llu "
              "stride=%llu pow2=%u tiled=%u\n",
              slot, (unsigned)view->texture->target,
              (unsigned long long)image.address, image.width, image.height,
              image.depth, image.pitch, image.base_array, image.last_array,
              image.base_level, image.last_level, image.type,
              (unsigned long long)resource->alloc_size,
              (unsigned long long)resource->array_stride,
              resource->power_of_two_pad, resource->tiled);
      /* The per-level offsets are what the sampler's own mip walk has to
       * reproduce: a fetch that lands outside the allocation means the two
       * models disagree, and the size of the disagreement is the diagnosis. */
      if (image.width == 513) {
         uint32_t packed[LOONG_IMAGE_DESCRIPTOR_DWORDS];
         if (loong_pack_image_descriptor(packed, &image)) {
            fprintf(stderr, "loong: imgdesc513");
            for (unsigned i = 0; i < ARRAY_SIZE(packed); ++i)
               fprintf(stderr, " %08x", packed[i]);
            fprintf(stderr, "\n");
         }
         fprintf(stderr, "loong: texlevels w0=%u h0=%u last=%u alloc=%llu",
                 resource->base.width0, resource->base.height0,
                 resource->base.last_level,
                 (unsigned long long)resource->alloc_size);
         for (unsigned l = 0; l <= resource->base.last_level; ++l)
            fprintf(stderr, " %u:0x%llx+0x%llx", l,
                    (unsigned long long)resource->levels[l].offset,
                    (unsigned long long)resource->levels[l].size);
         fprintf(stderr, "\n");
      }
   }
   if (LOONG_DBG(LOONG_DBG_DUMP_CB))
      fprintf(stderr,
              "loong: texdesc slot=%u addr=%llx w=%u h=%u pitch=%u type=%u pow2=%u tiling=%u\n",
              slot, (unsigned long long)image.address, image.width,
              image.height, image.pitch, image.type, image.power_of_two_pad,
              resource->tiling_mode);
   if (LOONG_DBG(LOONG_DBG_DUMP_CB) && image.type >= 14 && image.type <= 15) {
      uint32_t packed[LOONG_IMAGE_DESCRIPTOR_DWORDS];
      if (loong_pack_image_descriptor(packed, &image)) {
         fprintf(stderr, "loong: imgdesc");
         for (unsigned i = 0; i < ARRAY_SIZE(packed); ++i)
            fprintf(stderr, " %08x", packed[i]);
         fprintf(stderr, "\n");
      }
   }
   const struct util_format_description *description =
      util_format_description(view->format);
   const uint8_t depth_swizzle[4] = {
      PIPE_SWIZZLE_X,
      PIPE_SWIZZLE_0,
      PIPE_SWIZZLE_0,
      PIPE_SWIZZLE_1,
   };
   const uint8_t view_swizzle[4] = {
      view->swizzle_r,
      view->swizzle_g,
      view->swizzle_b,
      view->swizzle_a,
   };
   uint8_t swizzle[4];
   const uint8_t *format_swizzle =
      format.depth ? depth_swizzle : description->swizzle;
   /* 4x MSAA views need no channel rotation: the colour export slot fix in the
    * LCO compiler (lco_select_nir.c) makes the hardware store samples in the
    * same channel order as a 1x surface, so a plain fetch returns RGBA. */
   util_format_compose_swizzles(format_swizzle, view_swizzle, swizzle);
   for (unsigned i = 0; i < ARRAY_SIZE(swizzle); ++i) {
      if (!loong_pipe_swizzle(swizzle[i], &image.swizzle[i]))
         return false;
   }
   /* LOONG_DBG_IMGDESC: the packed image descriptor words for this view.
    * Reached through a plain getenv so a release build can print it too; the
    * texdesc summary does not show data_format/number_format/swizzle, which is
    * where a packed-format sample goes wrong. */
   if (getenv("LOONG_DBG_IMGDESC")) {
      uint32_t packed[LOONG_IMAGE_DESCRIPTOR_DWORDS];
      if (loong_pack_image_descriptor(packed, &image)) {
         fprintf(stderr, "loong: imgdesc slot=%u fmt=%s df=%u nf=%u",
                 slot, util_format_short_name(view->format),
                 (unsigned)image.data_format, (unsigned)image.number_format);
         for (unsigned i = 0; i < ARRAY_SIZE(packed); ++i)
            fprintf(stderr, " %08x", packed[i]);
         fprintf(stderr, "\n");
      }
   }

   /* The LG200 mip selector computes
    *   level = clamp(LOD + bias, BaseLevel + minlod, BaseLevel + maxlod)
    * where BaseLevel is the image descriptor's raw mip index.  GL uses the same
    * formula: LOD is an absolute level and TEXTURE_MIN/MAX_LOD are
    * base-relative offsets, so the LOD bias passes through *unshifted*.  For
    * 1D/2D/3D/rect the descriptor is pre-rebased to the view's first level
    * (address, level-0 dimensions and BaseLevel = 0), so the raw GL values
    * already agree.  Array
    * and cube descriptors keep the full level-0 dimensions and put the view's
    * first level in BaseLevel, which the selector adds to the min/max window
    * itself while the sampled level is the selector value.  Folding
    * -first_level into the bias instead moves every baselevel > 0 combination
    * one level too low.  The min/max fields stay view-relative and are only
    * pinned to the view's level window. */
   const bool lod_domain_is_offset =
      view->texture->target == PIPE_TEXTURE_1D_ARRAY ||
      view->texture->target == PIPE_TEXTURE_2D_ARRAY ||
      view->texture->target == PIPE_TEXTURE_CUBE ||
      view->texture->target == PIPE_TEXTURE_CUBE_ARRAY;
   const float lod_window_rel =
      (float)(view->u.tex.last_level - view->u.tex.first_level);
   const float lod_bias_state = sampler->lod_bias;
   /* The view-relative clamp keeps the mipmate selector inside the bound view's
    * level window.  It must not apply to the non-mipmap GL min filters
    * (mip_filter = NONE), because there the LOD window has no level-selection
    * role: the hardware reads it only to decide whether the footprint is in the
    * magnification or the minification region.  A single-level cube view has
    * last_level == first_level, so clamping collapses max_lod to 0 and every
    * fragment - however minified - takes the MAG filter. */
   const bool lod_window_applies =
      lod_domain_is_offset &&
      sampler->min_mip_filter != PIPE_TEX_MIPFILTER_NONE;
   const float lod_bound_min =
      lod_window_applies
         ? CLAMP(sampler->min_lod, 0.0f, lod_window_rel)
         : sampler->min_lod;
   const float lod_bound_max =
      lod_window_applies
         ? CLAMP(sampler->max_lod, 0.0f, lod_window_rel)
         : sampler->max_lod;
   /* GL_NEAREST / GL_LINEAR are non-mipmap min filters: the sampled level is
    * always the base level and TEXTURE_MIN/MAX_LOD are ignored.  The hardware
    * expresses exactly that with mip_filter = NONE, which also makes the
    * sampler pick the image filter from the minification/magnification region
    * without consulting the LOD window.  Packing NEAREST with max_lod = 0
    * instead pins every LOD to the base level, so the hardware always takes
    * the magnification path and applies the MAG filter even when the footprint
    * is minified, and every min != mag combination samples with the wrong
    * filter. */
   struct loong_sampler_descriptor sampler_descriptor = {
      .compare_function = LG200_COMPARE_FUNCTION_NEVER,
      .lod_bias = lod_bias_state,
      .min_lod = lod_bound_min,
      .max_lod = lod_bound_max,
      .min_linear = sampler->min_img_filter == PIPE_TEX_FILTER_LINEAR,
      .mag_linear = sampler->mag_img_filter == PIPE_TEX_FILTER_LINEAR,
      .mip_filter = sampler->min_mip_filter == PIPE_TEX_MIPFILTER_NONE
                       ? LOONG_SAMPLER_MIP_FILTER_NONE
                    : sampler->min_mip_filter == PIPE_TEX_MIPFILTER_LINEAR
                       ? LOONG_SAMPLER_MIP_FILTER_LINEAR
                       : LOONG_SAMPLER_MIP_FILTER_NEAREST,
      .seamless_cube_map = sampler->seamless_cube_map,
   };
   /* LOONG_DBG_SEAMLESS: what the seamless-cube-map test needs to know - does
    * the state tracker's GL_TEXTURE_CUBE_MAP_SEAMLESS reach the descriptor? */
   if (getenv("LOONG_DBG_SEAMLESS") &&
       view->texture->target == PIPE_TEXTURE_CUBE)
      fprintf(stderr, "loong: seamless tgt=%d seamless=%d disable_cube_wrap=%d\n",
              (int)view->texture->target,
              (int)sampler_descriptor.seamless_cube_map,
              (int)!sampler_descriptor.seamless_cube_map);
   /* LOONG_KEY_TRACE: dump the sampler descriptor and the bound view. */
   if (LOONG_DBG(LOONG_DBG_KEY_TRACE))
      fprintf(stderr,
              "loong: sampdesc tgt=%d fmt=%d lv=%u..%u size=%ux%ux%u bias=%g"
              " min=%g max=%g minlin=%d maglin=%d mip=%d seamless=%d\n",
              (int)view->texture->target, (int)view->format,
              view->u.tex.first_level, view->u.tex.last_level,
              view->texture->width0, view->texture->height0,
              view->texture->depth0, (double)lod_bias_state,
              (double)lod_bound_min, (double)lod_bound_max,
              (int)sampler_descriptor.min_linear,
              (int)sampler_descriptor.mag_linear,
              (int)sampler_descriptor.mip_filter,
              (int)sampler_descriptor.seamless_cube_map);
   /* Anisotropy: the LG200 sampler carries a 3-bit ratio (log2) plus the
    * override enable, but the ratio is inert on this hardware (isotropic
    * samples).  The screen does not advertise anisotropic_filter, so the
    * frontend clamps max_anisotropy to 1.0 and never exposes the extension; the
    * packing stays so a footprint test can drive it. */
   if (sampler->max_anisotropy > 1) {
      sampler_descriptor.anisotropy_override = true;
      sampler_descriptor.max_anisotropy_ratio =
         (uint8_t)util_logbase2(MIN2(sampler->max_anisotropy, 16u));
   }
   if (sampler->compare_mode == PIPE_TEX_COMPARE_R_TO_TEXTURE &&
       !loong_sampler_compare_function(sampler->compare_func,
                                       &sampler_descriptor.compare_function))
      return false;
   sampler_descriptor.max_lod =
      MAX2(sampler_descriptor.max_lod, sampler_descriptor.min_lod);
   const unsigned dimensions =
      (view->texture->target == PIPE_TEXTURE_1D ||
       view->texture->target == PIPE_TEXTURE_1D_ARRAY)
                                  ? 1
                                  : view->texture->target == PIPE_TEXTURE_3D
                                       ? 3 : 2;
   const unsigned wraps[] = {sampler->wrap_s, sampler->wrap_t,
                             sampler->wrap_r};
   for (unsigned i = 0; i < ARRAY_SIZE(wraps); ++i) {
      if (i >= dimensions)
         sampler_descriptor.clamp[i] = LOONG_SAMPLER_CLAMP_REPEAT;
      else if (!loong_pipe_wrap(wraps[i], &sampler_descriptor.clamp[i]))
         return false;
   }

   /* LOONG_DBG_TEXWRAP: what an integer-sampled view programs at draw time. */
   if (getenv("LOONG_DBG_TEXWRAP") &&
       loong_integer_sampled_format(view->format))
      fprintf(stderr,
              "loong: texwrap slot=%u fmt=%s num=%u wrap=%u/%u/%u clamp=%u/%u "
              "filter=%u max_lod=%g w=%u h=%u pow2=%u tiled=%u\n",
              slot, util_format_short_name(view->format),
              image.number_format, sampler->wrap_s, sampler->wrap_t,
              sampler->wrap_r, sampler_descriptor.clamp[0],
              sampler_descriptor.clamp[1], sampler->min_img_filter,
              (double)sampler_descriptor.max_lod, image.width, image.height,
              resource->power_of_two_pad, resource->tiled);
   /* The whole union, not .f: an integer border colour lives in .i/.ui and
    * util_format_write_4 picks the matching packer from the view format. */
   const float *border = sampler->border_color.f;
   const bool uses_border =
      sampler_descriptor.clamp[0] == LOONG_SAMPLER_CLAMP_BORDER ||
      sampler_descriptor.clamp[1] == LOONG_SAMPLER_CLAMP_BORDER ||
      sampler_descriptor.clamp[2] == LOONG_SAMPLER_CLAMP_BORDER;
   sampler_descriptor.border_table_resident =
      ctx->base.screen && loong_screen(ctx->base.screen)->border_color_bo;
   if (uses_border &&
       (border[0] != 0.0f || border[1] != 0.0f || border[2] != 0.0f ||
        border[3] != 0.0f)) {
      const int entry = loong_border_table_index(borders, view, border);
      if (entry < 0)
         return false;
      sampler_descriptor.border_color_pointer =
         (uint16_t)(LOONG_BORDER_COLOR_POINTER +
                    entry * LOONG_BORDER_ENTRY_INDEX_STEP);

   }

   /* Descriptor table layout: the 8-dword image descriptor at root+0x00, the
    * 4-dword sampler at root+0x30.  The samp instruction takes the image as its
    * first SGPR group. */
   const bool packed =
      loong_pack_image_descriptor((uint32_t *)root, &image) &&
      loong_pack_sampler_descriptor(
         (uint32_t *)(root + LOONG_DESCRIPTOR_SAMPLER_OFFSET),
         &sampler_descriptor);
   if (LOONG_DBG(LOONG_DBG_DUMP_VB))
      fprintf(stderr, "loong: packtex stage=%d slot=%u ok=%d base=%08x %08x w=%u h=%u pitch=%u\n",
              (int)stage, slot, (int)packed, ((uint32_t *)root)[0],
              ((uint32_t *)root)[1], image.width, image.height, image.pitch);
   if (packed && borders->count == border_count_before) {
      memcpy(desc_cache->words, root, sizeof(desc_cache->words));
      desc_cache->view = view;
      desc_cache->sampler = sampler;
      desc_cache->hash = desc_id;
   } else {
      desc_cache->view = NULL;
   }
   return packed;
}

/* Argument-region windows the driver can leave unwritten between draws.
 * Zeroing only these keeps a bound-then-unbound descriptor slot reading
 * zeros without clearing the whole 15 KiB region every draw.  The constant
 * data windows are handled separately: a stage that is unbound exposes a
 * descriptor with size 16, so only their first 16 bytes must be zero. */
static const struct {
   unsigned offset;
   unsigned size;
} argument_zero_windows[] = {
   /* Only windows a draw can leave with no writer at all.  Three classes are
    * deliberately absent because the packing below writes every byte of them,
    * so zeroing them first is a memset whose result is overwritten:
    *   - the two UBO tables and the three SSBO tables: every slot receives
    *     either a bound descriptor or the absent-slot record;
    *   - the VS/FS/GS resource tables: every *reachable* slot is packed, and
    *     the shader's texture mask is what defines reachable, so an unmasked
    *     slot is never named by any fetch;
    *   - the transform-feedback windows: only a draw with streamout or an
    *     indexed-XFB expansion can read them (gated below). */
#define LOONG_DESCRIPTOR_BYTES (4 * sizeof(uint32_t))
   { LOONG_ARGUMENT_SLOT2_OFFSET, LOONG_DESCRIPTOR_BYTES },
   { LOONG_ARGUMENT_VS_CONSTANT_DESCRIPTOR_OFFSET, LOONG_DESCRIPTOR_BYTES },
   { LOONG_ARGUMENT_FS_CONSTANT_DESCRIPTOR_OFFSET, LOONG_DESCRIPTOR_BYTES },
   { LOONG_ARGUMENT_ATTRIBUTE_DESCRIPTOR_OFFSET,
     LOONG_MAX_VERTEX_ELEMENTS * LOONG_DESCRIPTOR_BYTES },
   { LOONG_ARGUMENT_XFB_INDEX_DESCRIPTOR_OFFSET, LOONG_DESCRIPTOR_BYTES },
};
/* Windows only a streamout draw (or an indexed-XFB expansion) can read. */
static const struct {
   unsigned offset;
   unsigned size;
} argument_zero_windows_xfb[] = {
   { LOONG_ARGUMENT_XFB_DESCRIPTOR_OFFSET, 4 * LOONG_DESCRIPTOR_BYTES },
   { LOONG_ARGUMENT_XFB_RECORD_COUNT_OFFSET, 2 * LOONG_DESCRIPTOR_BYTES },
   { LOONG_ARGUMENT_XFB_PAYLOAD_OFFSET, LOONG_ARGUMENT_XFB_PAYLOAD_SIZE },
   { LOONG_ARGUMENT_XFB_CONTROL_OFFSET, 2 * sizeof(uint32_t) },
};
#undef LOONG_DESCRIPTOR_BYTES
static const unsigned argument_constant_offsets[] = {
   LOONG_ARGUMENT_VS_CONSTANT_OFFSET,
   LOONG_ARGUMENT_GS_SAFE_VS_CONSTANT_OFFSET,
   LOONG_ARGUMENT_FS_CONSTANT_OFFSET,
   LOONG_ARGUMENT_GS_CONSTANT_OFFSET,
};
#define LOONG_UNBOUND_CONSTANT_BYTES 16

/* True when a stage of the draw being packed can execute a buffer store
 * (SSBO or SSBO atomic).  That is the only way a store can land in the shared
 * null_buffer scratch, so it is the condition for re-zeroing it; see
 * loong_state_write_draw_arguments.  A NULL prepared stage cannot store. */
static bool
loong_state_draw_can_store_to_buffers(const struct loong_context *ctx)
{
   return (ctx->prepared_vs && ctx->prepared_vs->binary.info.uses_ssbo) ||
          (ctx->prepared_fs && ctx->prepared_fs->binary.info.uses_ssbo) ||
          (ctx->prepared_gs && ctx->prepared_gs->binary.info.uses_ssbo);
}

/* Pack the descriptor of an absent UBO/SSBO binding.  A descriptor for an
 * absent resource still has to be well formed: the hardware dereferences the
 * base address, so an all-zero descriptor is a load from GPU address 0 - a
 * protection fault that wedges the device.  Point the base at the zeroed
 * null_buffer and keep the shape of a bound buffer descriptor, so unbound
 * reads return zero and discarded writes land in the scratch. */
static bool
loong_state_pack_absent_buffer_descriptor(struct loong_context *ctx,
                                          uint32_t *dst)
{
   if (!ctx->null_buffer_bo || !ctx->null_buffer_map ||
       !ctx->null_buffer_address || !ctx->null_buffer_size) {
      /* Never emit an all-zero record.  The hardware dereferences the base
       * address, so an all-zero descriptor is a load or store at GPU address 0
       * plus whatever byte offset the shader computes - the protection fault
       * and device wedge this helper exists to avoid.  Refusing the draw costs
       * one case; emitting it costs a reboot. */
      return false;
   }
   ctx->null_buffer_dirty = true;
   /* The record is a pure function of the (context-constant) scratch address
    * and size, and a draw packs it into 84 slots, so the packer runs once and
    * every slot copies the result.  A pack failure is not cached: the next slot
    * retries and the draw is refused if it fails again. */
   if (!ctx->null_descriptor_valid) {
      if (!loong_pack_null_buffer_descriptor(ctx->null_descriptor,
                                             ctx->null_buffer_address,
                                             (uint32_t)ctx->null_buffer_size))
         return false;
      ctx->null_descriptor_valid = true;
   }
   memcpy(dst, ctx->null_descriptor, sizeof(ctx->null_descriptor));
   return true;
}

/* One descriptor table the hardware can dereference, in the argument region.
 * @image marks the per-stage resource tables, whose records are either a
 * 16-byte buffer descriptor (a samplerBuffer unit) or a 32-byte image
 * descriptor followed by a 16-byte gap and a 16-byte sampler; only the record
 * at the slot base carries an address.
 * @gs marks a record only the geometry stage dereferences.  Those records are
 * packed at the geometry constant root (0x1ce4) plus a compiler ABI offset, and
 * that span lands inside the vertex constant data window (0x1d00..0x2e00): with
 * no GS bound nothing writes them, so the slot still holds a vertex constant (a
 * float bit pattern such as 0x41a00000) and the audit must not read it as an
 * address - doing so refuses every dynamically indexed vertex array. */
static const struct {
   const char *name;
   unsigned offset;
   unsigned slots;
   unsigned stride;
   bool image;
   bool gs;
} argument_descriptor_tables[] = {
   { "fs-resource", LOONG_ARGUMENT_RESOURCE_DESCRIPTOR_OFFSET,
     LOONG_ARGUMENT_RESOURCE_DESCRIPTOR_SLOTS, LOONG_DESCRIPTOR_SLOT_SIZE,
     true },
   { "vs-resource", LOONG_ARGUMENT_VS_RESOURCE_DESCRIPTOR_OFFSET,
     LOONG_ARGUMENT_RESOURCE_DESCRIPTOR_SLOTS, LOONG_DESCRIPTOR_SLOT_SIZE,
     true },
   { "gs-resource", LOONG_ARGUMENT_GS_RESOURCE_DESCRIPTOR_OFFSET,
     LOONG_ARGUMENT_RESOURCE_DESCRIPTOR_SLOTS, LOONG_DESCRIPTOR_SLOT_SIZE,
     true, true },
   { "attributes", LOONG_ARGUMENT_ATTRIBUTE_DESCRIPTOR_OFFSET,
     LOONG_MAX_VERTEX_ELEMENTS, 4 * sizeof(uint32_t), false },
   { "xfb", LOONG_ARGUMENT_XFB_DESCRIPTOR_OFFSET, 4, 4 * sizeof(uint32_t),
     false },
   { "vs-ubo", LOONG_ARGUMENT_VS_UBO_DESCRIPTOR_OFFSET,
     LOONG_MAX_UBO_BINDINGS, 4 * sizeof(uint32_t), false },
   { "fs-ubo", LOONG_ARGUMENT_FS_UBO_DESCRIPTOR_OFFSET,
     LOONG_MAX_UBO_BINDINGS, 4 * sizeof(uint32_t), false },
   { "fs-ssbo", LOONG_ARGUMENT_FS_SSBO_DESCRIPTOR_OFFSET,
     LOONG_MAX_SHADER_BUFFERS, 4 * sizeof(uint32_t), false },
   { "vs-ssbo", LOONG_ARGUMENT_VS_SSBO_DESCRIPTOR_OFFSET,
     LOONG_MAX_SHADER_BUFFERS, 4 * sizeof(uint32_t), false },
   { "gs-ssbo", LOONG_ARGUMENT_GS_SSBO_DESCRIPTOR_OFFSET,
     LOONG_MAX_SHADER_BUFFERS, 4 * sizeof(uint32_t), false, true },
   { "xfb-index", LOONG_ARGUMENT_XFB_INDEX_DESCRIPTOR_OFFSET, 1,
     4 * sizeof(uint32_t), false },
   { "vs-constant", LOONG_ARGUMENT_VS_CONSTANT_DESCRIPTOR_OFFSET, 1,
     4 * sizeof(uint32_t), false },
   { "fs-constant", LOONG_ARGUMENT_FS_CONSTANT_DESCRIPTOR_OFFSET, 1,
     4 * sizeof(uint32_t), false },
   { "gs-constant", LOONG_ARGUMENT_GS_CONSTANT_DESCRIPTOR_OFFSET, 1,
     4 * sizeof(uint32_t), false, true },
   { "gs-stats", LOONG_ARGUMENT_GS_CONSTANT_DESCRIPTOR_OFFSET +
                    LCO_ABI_GS_STATS_DESCRIPTOR_OFFSET, 1, 4 * sizeof(uint32_t),
     false, true },
};

/* LOONG_POISON_ARG (see loong_debug.h): overwrite every address field of
 * @region with @value.
 *
 * The table above is exactly the set of records a shader dereferences, and
 * each record carries its base address in its first two dwords, so this makes
 * any read of the region - by any stage, through any of these tables - land on
 * @value.  Used by LOONG_POISON_ARG: if the hardware reads a retired
 * submission's region, the fault names the value this driver chose instead of
 * 0. */
void
loong_state_poison_addresses(uint8_t *region, uint64_t value)
{
   const uint32_t lo = (uint32_t)value;
   const uint32_t hi = (uint32_t)(value >> 32);

   for (unsigned t = 0; t < ARRAY_SIZE(argument_descriptor_tables); ++t) {
      const unsigned slots = argument_descriptor_tables[t].slots;
      const unsigned stride = argument_descriptor_tables[t].stride;
      uint8_t *base = region + argument_descriptor_tables[t].offset;

      for (unsigned s = 0; s < slots; ++s) {
         uint32_t *record = (uint32_t *)(base + (size_t)s * stride);

         record[0] = lo;
         record[1] = hi;
      }
   }
}

/* Post-pack audits inspect the bytes the GPU consumes. Zero-table checking
 * knows which slots the shader uses; address checking receives the caller's
 * explicit VM. Image slots also admit the 40-bit address interpretation (bits
 * 40..47 carry LOD), instead of treating those metadata bits as address bits. */
unsigned
loong_state_audit_zero_tables(const void *map, unsigned active_mask,
                               bool xfb_active, const unsigned *used_resources)
{
   unsigned bad = 0;

   if (!map)
      return 0;
   for (unsigned t = 0; t < ARRAY_SIZE(argument_descriptor_tables); ++t) {
      const char *name = argument_descriptor_tables[t].name;
      const unsigned base = argument_descriptor_tables[t].offset;
      const unsigned slots = argument_descriptor_tables[t].slots;
      const unsigned stride = argument_descriptor_tables[t].stride;
      unsigned need;

      /*
       * Only the tables the packer fills *densely*: the UBO and SSBO tables
       * write every slot for a stage that is in the draw (an unbound binding
       * points at the null buffer), and the constant descriptors are always
       * written - so a zero there means the table was never packed.  The
       * resource tables are sparse (only the slots the sampler mask names are
       * written) and the attribute table follows the element count, so a zero
       * slot in those is a legal "nothing bound"; auditing them would report
       * every draw.
       */
      const size_t name_len = strlen(name);
      const bool dense =
         (name_len > 4 && !strcmp(name + name_len - 4, "-ubo")) ||
         (name_len > 5 && !strcmp(name + name_len - 5, "-ssbo")) ||
         (name_len > 9 && !strcmp(name + name_len - 9, "-constant"));

      /* The transform-feedback tables are dense while the draw captures: one
       * record per active stream, filled from the buffer bindings.  A zero
       * there is a write target at VA 0 - a fault, not a discarded store. */
      const bool xfb_table = !strcmp(name, "xfb") || !strcmp(name, "xfb-index");
      /*
       * The resource tables are the one sparse family whose holes a shader can
       * still index: the compiler compacts the units a stage samples into
       * slots 0..n-1 (loong_lower_texture() counts the mask bits below the
       * unit) and the packer writes them in that same order, so slots below
       * the count are ones the shader will fetch and a zero there is a fetch
       * at VA 0.  Slots at or above it are never named, so they stay legal.
       */
      const size_t rname_len = strlen(name);
      const bool resource_table =
         rname_len > 9 && !strcmp(name + rname_len - 9, "-resource");
      unsigned used = 0;

      if (resource_table) {
         if (!strncmp(name, "vs-", 3))
            used = used_resources ? used_resources[0] : 0;
         else if (!strncmp(name, "fs-", 3))
            used = used_resources ? used_resources[1] : 0;
         else
            used = used_resources ? used_resources[2] : 0;
         if (!used)
            continue;
      } else if (xfb_table) {
         if (!xfb_active)
            continue;
         need = 1u << 3;
      } else {
         if (!dense)
            continue;
         if (!strncmp(name, "vs-", 3))
            need = 1u << 0;
         else if (!strncmp(name, "fs-", 3))
            need = 1u << 1;
         else
            need = 1u << 2;
         if (!(need & active_mask))
            continue;
      }
      if ((uint64_t)base + (uint64_t)slots * stride > LOONG_ARGUMENT_REQUIRED_SIZE)
         continue;
      const unsigned limit = resource_table ? MIN2(used, slots) : slots;

      for (unsigned slot = 0; slot < limit; ++slot) {
         const uint32_t *record =
            (const uint32_t *)((const uint8_t *)map + base + slot * stride);

         if (!record[0] && !record[1]) {
            fprintf(stderr,
                    "loong: AUDIT %s[%u] is an all-zero record for a stage this "
                    "draw runs\n", name, slot);
            if (++bad >= 8)
               return bad;
            continue;
         }

         /*
          * A record whose base is zero but whose other fields are not.
          *
          * loong_state_verify_argument_region() treats a zero base as "nothing
          * bound" and lets the draw through, which is right for a slot the
          * shader never names - but in these tables every slot a stage runs
          * with is packed, and an unbound one names the null buffer, so a zero
          * base here means the packer wrote everything except the address.
          * That is a fetch at VA 0, the one address a client VM never maps.
          */
         {
            const uint64_t base48 =
               record[0] | ((uint64_t)(record[1] & 0xffffu) << 32);

            if (base48 == 0) {
               /* Report a handful per process, not per submission: the point is
                * to name the table and slot, and a false positive must not turn
                * into a flood. */
               static unsigned reported;

               if (reported++ < 8)
                  fprintf(stderr,
                          "loong: AUDIT %s[%u] has fields but no base address: "
                          "0x%08x 0x%08x (a fetch at VA 0)\n",
                          name, slot, record[0], record[1]);
               bad++;
            }
         }
      }
   }
   return bad;
}

bool
loong_state_verify_argument_region(const void *map, bool gs_active,
                                   struct loong_address_space space,
                                   char *error, size_t error_size)
{
   if (!map)
      return true;

   for (unsigned t = 0; t < ARRAY_SIZE(argument_descriptor_tables); ++t) {
      if (argument_descriptor_tables[t].gs && !gs_active)
         continue;
      const unsigned base = argument_descriptor_tables[t].offset;
      const unsigned slots = argument_descriptor_tables[t].slots;
      const unsigned stride = argument_descriptor_tables[t].stride;

      if ((uint64_t)base + (uint64_t)slots * stride >
          LOONG_ARGUMENT_REQUIRED_SIZE)
         continue;

      for (unsigned slot = 0; slot < slots; ++slot) {
         const uint32_t *record =
            (const uint32_t *)((const uint8_t *)map + base + slot * stride);
         const uint64_t base48 =
            record[0] | ((uint64_t)(record[1] & 0xffffu) << 32);
         const uint64_t base40 =
            record[0] | ((uint64_t)(record[1] & 0xffu) << 32);
         const bool bad_buffer = base48 != 0 && !loong_address_contains(space, base48, 1);
         const bool bad_image = base40 != 0 && !loong_address_contains(space, base40, 1);

         if (!bad_buffer ||
             (argument_descriptor_tables[t].image && !bad_image))
            continue;
         if (error && error_size)
            snprintf(error, error_size,
                     "draw argument region: %s[%u] base=0x%llx outside this VM",
                     argument_descriptor_tables[t].name, slot,
                     (unsigned long long)base48);
         return false;
      }
   }
   return true;
}


/* The prepared variant of a stage, or NULL when the stage is not part of this
 * draw.  The descriptor tables below are per stage and a stage that cannot
 * execute an instruction of a given class never reads its table, so packing
 * that table is pure work. */
static const struct loong_shader_variant *
loong_state_stage_variant(struct loong_context *ctx, mesa_shader_stage stage)
{
   switch (stage) {
   case MESA_SHADER_VERTEX:
      return ctx->prepared_vs;
   case MESA_SHADER_GEOMETRY:
      return ctx->prepared_gs;
   case MESA_SHADER_FRAGMENT:
      return ctx->prepared_fs;
   default:
      return NULL;
   }
}


/* Vertex-stage scratch (lco_abi.h LCO_ABI_VS_SCRATCH_*).
 *
 * A vertex shader whose live values exceed the register file parks them in a
 * driver-allocated buffer; the compiled per-invocation size is
 * lco_shader_info::scratch_size.  The shader addresses
 *
 *   vertex_id * scratch_size + instance_id * instance_stride + slot
 *
 * so the driver stages a packed buffer descriptor of the draw's region plus
 * the per-instance byte stride (the draw's vertex span times the
 * per-invocation size - only the driver knows it).
 *
 * The region is bump-allocated from an arena and belongs to this draw alone:
 * the id-derived addressing means two in-flight draws sharing a region would
 * overwrite each other's slots.  A draw that does not fit starts a new arena;
 * the old one is retired and freed only at context teardown, because a queued
 * submission may still name it (see loong_draw_fini).
 */
static bool
loong_state_scratch_start_arena(struct loong_context *ctx, uint64_t bytes,
                                struct loong_scratch_arena *arena, char *error,
                                size_t error_size)
{
   struct loong_winsys *ws = loong_screen(ctx->base.screen)->ws;
   const struct loong_winsys_info *info = ws->get_info(ws);
   const uint64_t alignment = MAX2((uint64_t)info->min_alignment,
                                   (uint64_t)LOONG_SCRATCH_ALIGN);
   const uint64_t size = align64(MAX2(bytes, (uint64_t)LOONG_SCRATCH_ARENA_BYTES),
                                 alignment);
   memset(arena, 0, sizeof(*arena));
   if (ws->bo_create(ws, size, alignment, LOONG_BO_DOMAIN_GTT, 0, &arena->bo))
      return loong_state_error(
         error, error_size,
         "the driver could not allocate a vertex scratch arena");
   loong_bo_alloc_trace("vs-scratch", size, arena->bo);
   if (ws->va_alloc(ws, size, alignment, &arena->va, &arena->address)) {
      ws->bo_destroy(arena->bo);
      memset(arena, 0, sizeof(*arena));
      return loong_state_error(
         error, error_size, "the vertex scratch arena has no VA");
   }
   if (ws->bo_va_map(arena->bo, 0, size, arena->va,
                     LOONG_VA_READ | LOONG_VA_WRITE)) {
      ws->va_free(arena->va);
      ws->bo_destroy(arena->bo);
      memset(arena, 0, sizeof(*arena));
      return loong_state_error(
         error, error_size, "the vertex scratch arena could not be mapped");
   }
   arena->size = size;
   return true;
}

/* Free the arenas this context retired, leaving the current one alone.  The
 * caller must have waited for every submission: a retired arena is memory a
 * queued draw may still name. */
static void
loong_state_scratch_release_retired(struct loong_context *ctx)
{
   struct loong_winsys *ws = loong_screen(ctx->base.screen)->ws;
   for (unsigned i = 0; i < ctx->scratch_retired_count; ++i) {
      struct loong_scratch_arena *arena = &ctx->scratch_retired[i];
      if (arena->va) {
         ws->bo_va_unmap(arena->bo, 0, arena->size, arena->va);
         ws->va_free(arena->va);
      }
      ws->bo_destroy(arena->bo);
      memset(arena, 0, sizeof(*arena));
   }
   ctx->scratch_retired_count = 0;
}

/* Stage the draw's scratch region: bump it out of the arena and write the two
 * handles the shader reads (descriptor at +0x1700, instance stride at +0x1710).
 * A draw whose ids the region cannot cover is refused - an out-of-range buffer
 * store is a device fault, not a wrong pixel. */
static bool
loong_state_write_vertex_scratch(struct loong_context *ctx, void *map,
                                 uint64_t vertices, uint64_t instances,
                                 char *error, size_t error_size)
{
   if (!ctx->prepared_vs)
      return true;
   const uint64_t per_invocation = ctx->prepared_vs->binary.info.scratch_size;
   if (!per_invocation)
      return true;
   if (!vertices || !instances)
      return loong_state_error(
         error, error_size,
         "the vertex shader spills and the draw's vertex or instance span is"
         " not known, so the scratch region cannot be sized");
   if (vertices > UINT64_MAX / instances ||
       vertices * instances > LOONG_SCRATCH_MAX_PER_DRAW / per_invocation)
      return loong_state_error(
         error, error_size,
         "the vertex scratch this draw needs exceeds the driver's cap");
   const uint64_t bytes = vertices * instances * per_invocation;
   const uint64_t instance_stride = vertices * per_invocation;
   if (instance_stride > UINT32_MAX)
      return loong_state_error(
         error, error_size,
         "the vertex scratch instance stride exceeds the descriptor field");
   const uint64_t span = align64(bytes, (uint64_t)LOONG_SCRATCH_ALIGN);
   if (!ctx->scratch_arena.bo ||
       ctx->scratch_arena.used + span > ctx->scratch_arena.size) {
      if (ctx->scratch_arena.bo) {
         if (ctx->scratch_retired_count >= LOONG_SCRATCH_MAX_ARENAS) {
            /* The chain is bounded in bytes, not in draws: a vertex shader
             * that spills and a draw with a large vertex span burns several
             * arenas per draw, so the eighth retirement can arrive after a few
             * dozen draws.  Refusing then would break rendering for exactly the
             * workload the scratch region exists for, so wait the batch out and
             * start the chain over - the stall is the price of the pathological
             * case, and it stays bounded by the same 32 MiB.
             *
             * The current batch has to be submitted first: wait_all() only
             * retires what is already in flight, and the draws sitting in the
             * pending batch name the retired arenas through their argument
             * blocks.  Freeing the VA before those draws are submitted is a
             * page-table change while they run, which the LG200 answers with a
             * protection fault and a reset. */
            if (!loong_batch_flush_sync(ctx) || !loong_batch_wait_all(ctx))
               return loong_state_error(
                  error, error_size,
                  "the vertex scratch of this draw needs another arena, the"
                  " context retired the maximum, and the batch did not retire");
            loong_state_scratch_release_retired(ctx);
         }
         /* Retire, never free: a queued submission may still name it. */
         ctx->scratch_retired[ctx->scratch_retired_count++] =
            ctx->scratch_arena;
         memset(&ctx->scratch_arena, 0, sizeof(ctx->scratch_arena));
      }
      if (!loong_state_scratch_start_arena(ctx, span, &ctx->scratch_arena,
                                           error, error_size))
         return false;
   }
   const uint64_t offset = ctx->scratch_arena.used;
   ctx->scratch_arena.used += span;
   const struct loong_buffer_descriptor descriptor = {
      .address = ctx->scratch_arena.address + offset,
      .size = (uint32_t)bytes,
      .data_format = LOONG_BUFFER_DATA_FORMAT_R32,
      /* The spill slots are raw 32-bit words: the R32/FLOAT shape with the
       * identity swizzle is the record the storage path packs, and a raw
       * buffer store preserves the bits whatever the number format says. */
      .number_format = LOONG_BUFFER_NUMBER_FORMAT_FLOAT,
      .swizzle = {
         LOONG_DESCRIPTOR_CHANNEL_X,
         LOONG_DESCRIPTOR_CHANNEL_Y,
         LOONG_DESCRIPTOR_CHANNEL_Z,
         LOONG_DESCRIPTOR_CHANNEL_W,
      },
   };
   uint32_t *window =
      (uint32_t *)((uint8_t *)map + LOONG_ARGUMENT_VS_SCRATCH_DESCRIPTOR_OFFSET);
   if (!loong_pack_buffer_descriptor(window, &descriptor))
      return loong_state_error(error, error_size,
                               "the vertex scratch descriptor could not be"
                               " packed");
   /* The stride quad follows the descriptor (lco_abi.h
    * LCO_ABI_VS_SCRATCH_STRIDE_OFFSET); only its first dword is read. */
   window[4] = (uint32_t)instance_stride;
   window[5] = 0;
   window[6] = 0;
   window[7] = 0;
   return true;
}

/* Release every vertex scratch arena.  See loong_state_write_vertex_scratch for
 * why retired arenas exist; the caller (loong_draw_fini) has waited for the
 * batch, so no submission can name them any more and the usual order applies:
 * unmap the VA, free the VA, then destroy the BO. */
void
loong_state_scratch_fini(struct loong_context *ctx)
{
   if (!ctx || !ctx->base.screen)
      return;
   struct loong_winsys *ws = loong_screen(ctx->base.screen)->ws;
   struct loong_scratch_arena *arenas[LOONG_SCRATCH_MAX_ARENAS + 1];
   unsigned count = 0;
   if (ctx->scratch_arena.bo)
      arenas[count++] = &ctx->scratch_arena;
   for (unsigned i = 0; i < ctx->scratch_retired_count; ++i)
      arenas[count++] = &ctx->scratch_retired[i];
   for (unsigned i = 0; i < count; ++i) {
      struct loong_scratch_arena *arena = arenas[i];
      if (arena->va) {
         ws->bo_va_unmap(arena->bo, 0, arena->size, arena->va);
         ws->va_free(arena->va);
      }
      ws->bo_destroy(arena->bo);
      memset(arena, 0, sizeof(*arena));
   }
   ctx->scratch_retired_count = 0;
}
bool
loong_state_write_draw_arguments(struct loong_context *ctx,
                                 uint32_t xfb_record_count,
                                 uint32_t xfb_stride_bytes,
                                 uint64_t scratch_vertices,
                                 uint64_t scratch_instances, char *error,
                                 size_t error_size)
{
   /* Start from an empty message so the generic fallback below can tell
    * whether a specific check already described the refusal. */
   /* This writer has exactly one caller (loong_draw_build_state,
    * which loong_draw_vbo calls after loong_batch_alloc_argument reserved the
    * block).  A second caller that skipped the reservation would write into
    * whatever block the cursor still names - after a submission that is a
    * block the GPU may be reading (arena 1..N are their own BO, so the write
    * lands in live memory).  LOONG_VERIFY_ARGS turns the invariant into a
    * check instead of a comment. */
   if (LOONG_DBG(LOONG_DBG_VERIFY_ARGS) && ctx->argument_arena &&
       ctx->argument_arena->used !=
          ctx->current_argument_offset + align64(ctx->argument_extent, 256)) {
      static unsigned unreserved;

      if (unreserved++ < 8)
         fprintf(stderr,
                 "loong: argument write into an unreserved block (arena %u, "
                 "offset %llu, used %llu)\n",
                 ctx->argument_arena->id,
                 (unsigned long long)ctx->current_argument_offset,
                 (unsigned long long)ctx->argument_arena->used);
   }
   if (error && error_size)
      error[0] = 0;
   if (!ctx || !ctx->argument_bo ||
       ctx->argument_size < LOONG_ARGUMENT_REQUIRED_SIZE)
      return loong_state_error(error, error_size,
                               "draw argument BO is unavailable");

   /* The argument BO carries a persistent CPU mapping (mapped once at
    * context init): a bo_map/bo_unmap per draw costs a GEM_MMAP ioctl
    * plus mmap/munmap syscalls each time libdrm drops its reference. */
   void *map = ctx->argument_map;
   if (!map)
      return loong_state_error(error, error_size,
                               "draw argument BO is not mapped");

   /* The current draw's block inside the current argument arena
    * (loong_batch_alloc_argument reserved it; consecutive state blocks in a
    * batch use distinct blocks).  The block is a full argument layout:
    * constants, descriptor roots and the resource tables live at fixed offsets
    * inside it. */
   map = (uint8_t *)map + ctx->current_argument_offset;
   /* A vertex shader that spilled needs its region and the two staged handles
    * written into this draw's block; a shader that did not spill never reads
    * the window, so it is left alone. */
   if (!loong_state_write_vertex_scratch(ctx, map, scratch_vertices,
                                         scratch_instances, error, error_size))
      return false;
   /* Zero only the windows the driver can leave unwritten between draws:
    * the constant data is fully overwritten by the memcpy below, and the
    * other offsets are written by the descriptor packing that follows.  The
    * previous full-region memset cost 15,136 bytes per draw; glmark2 ideas
    * issues ~950 draws per frame, so that was ~14 MiB of memset per frame
    * and the largest single libgallium item in that scene's profile. */
   for (unsigned w = 0; w < ARRAY_SIZE(argument_zero_windows); ++w) {
      const unsigned offset = argument_zero_windows[w].offset;
      const unsigned size = argument_zero_windows[w].size;
      if (offset + size <= LOONG_ARGUMENT_REQUIRED_SIZE)
         memset(map + offset, 0, size);
   }
   if (ctx->so_target_count || ctx->xfb_index_active) {
      for (unsigned w = 0; w < ARRAY_SIZE(argument_zero_windows_xfb); ++w) {
         const unsigned offset = argument_zero_windows_xfb[w].offset;
         const unsigned size = argument_zero_windows_xfb[w].size;
         if (offset + size <= LOONG_ARGUMENT_REQUIRED_SIZE)
            memset(map + offset, 0, size);
      }
   }
   /* An unbound stage's descriptor declares size 16, so only that much of each
    * constant window has to read zero.
    *
    * The GS-safe vertex window is skipped unless a geometry stage is bound:
    * its only reader is a draw whose vertex constant descriptor points there,
    * and it is the one window above the end of the no-geometry block (0x3c20),
    * so zeroing it unconditionally would write past the block this draw
    * reserved - over the first bytes of the next draw's block (see
    * loong_batch_argument_used). */
   for (unsigned w = 0; w < ARRAY_SIZE(argument_constant_offsets); ++w) {
      const unsigned offset = argument_constant_offsets[w];

      /* Both geometry-only windows sit above the end of the no-geometry block
       * (the GS SSBO table, 0x3c20): the GS-safe vertex window, and the GS
       * constant data window since it moved to the tail of the layout to meet
       * the GLSL 1.50 minimum. */
      if (!ctx->prepared_gs &&
          (offset == LOONG_ARGUMENT_GS_SAFE_VS_CONSTANT_OFFSET ||
           offset == LOONG_ARGUMENT_GS_CONSTANT_OFFSET))
         continue;
      if (offset + LOONG_UNBOUND_CONSTANT_BYTES <= LOONG_ARGUMENT_REQUIRED_SIZE)
         memset(map + offset, 0, LOONG_UNBOUND_CONSTANT_BYTES);
   }
   /* Descriptors of absent UBO/SSBO slots point at null_buffer instead of
    * address 0 (see loong_state_pack_absent_buffer_descriptor).  A store into
    * that scratch is discarded by the GL contract, but it would be visible to
    * a later unbound read, so re-zero the range before handing it out again.
    *
    * The scratch is shared by every absent slot of every draw, so the only
    * writers are shaders that execute a buffer store, and a draw whose stages
    * declare no SSBO access cannot dirty it.  Gating the memset on that keeps
    * the common draw from re-zeroing four device pages it never touched.
    * `uses_ssbo` is set for reads as well as stores, which is the conservative
    * direction: it can only make the scratch be re-zeroed more often, never
    * less.
    *
    * The flag is cleared only when the memset actually ran.  Clearing it on a
    * draw that skipped the memset would let a store from an older draw leak
    * into the next draw that reads the scratch. */
   if (ctx->null_buffer_dirty && ctx->null_buffer_map &&
       loong_state_draw_can_store_to_buffers(ctx)) {
      memset(ctx->null_buffer_map, 0, ctx->null_buffer_size);
      ctx->stats.null_buffer_zero_bytes += ctx->null_buffer_size;
      ctx->stats.null_buffer_zero_count++;
      ctx->null_buffer_dirty = false;
   }
   ctx->argument_base = ctx->argument_address + ctx->current_argument_offset;
   const bool write_gs_mirrors = ctx->prepared_gs != NULL;
   bool valid = true;
   const mesa_shader_stage constant_stages[] = {
      MESA_SHADER_VERTEX,
      MESA_SHADER_FRAGMENT,
      MESA_SHADER_GEOMETRY,
   };
   /* A GS draw packs the geometry mirrors (xfb count/base, primitive-id
    * fixup, gs-stats) into 0x1e44..0x1e94, which is inside the default vertex
    * constant window; use the dedicated window for those draws so the mirrors
    * cannot overwrite vertex constants (see
    * LOONG_ARGUMENT_GS_SAFE_VS_CONSTANT_OFFSET). */
   const uint32_t constant_offsets[] = {
      ctx->prepared_gs ? LOONG_ARGUMENT_GS_SAFE_VS_CONSTANT_OFFSET
                       : LOONG_ARGUMENT_VS_CONSTANT_OFFSET,
      LOONG_ARGUMENT_FS_CONSTANT_OFFSET,
      LOONG_ARGUMENT_GS_CONSTANT_OFFSET,
   };
   const uint32_t descriptor_offsets[] = {
      LOONG_ARGUMENT_VS_CONSTANT_DESCRIPTOR_OFFSET,
      LOONG_ARGUMENT_FS_CONSTANT_DESCRIPTOR_OFFSET,
      LOONG_ARGUMENT_GS_CONSTANT_DESCRIPTOR_OFFSET,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(constant_stages); ++i) {
      const mesa_shader_stage stage = constant_stages[i];
      const unsigned size = ctx->constant_data_size[stage];
      if (size)
         memcpy((uint8_t *)map + constant_offsets[i],
                ctx->constant_data[stage], size);
      if (LOONG_DBG(LOONG_DBG_DUMP_CB) && size)
         fprintf(stderr, "loong: const stage=%u size=%u words=%08x %08x %08x %08x\n",
                 (unsigned)stage, size,
                 size >= 4 ? ((const uint32_t *)ctx->constant_data[stage])[0] : 0,
                 size >= 8 ? ((const uint32_t *)ctx->constant_data[stage])[1] : 0,
                 size >= 12 ? ((const uint32_t *)ctx->constant_data[stage])[2] : 0,
                 size >= 16 ? ((const uint32_t *)ctx->constant_data[stage])[3] : 0);
      if (LOONG_DBG(LOONG_DBG_DUMP_CB) && size && stage == MESA_SHADER_VERTEX)
         for (unsigned o = 240; o < 416 && o + 16 <= size; o += 16)
            fprintf(stderr, "loong: const vs[%3u] %08x %08x %08x %08x\n", o,
                    ((const uint32_t *)ctx->constant_data[stage])[o / 4],
                    ((const uint32_t *)ctx->constant_data[stage])[o / 4 + 1],
                    ((const uint32_t *)ctx->constant_data[stage])[o / 4 + 2],
                    ((const uint32_t *)ctx->constant_data[stage])[o / 4 + 3]);
      /* The LCO constant load is unconditional: the shader fetches its
       * constant block through the descriptor at the stage const root
       * even when the state tracker bound no constant buffer (fixed-
       * function texenv programs read the tracked color through it).
       * An unbound stage must still pack a descriptor - a zeroed slot
       * makes load_s_buff dereference base address 0, which MMU-faults
       * every fragment invocation ([fault-storm] blend-func storm).  The
       * region is zero-filled, so an unbound stage points the descriptor
       * at its (zero) constant area with a minimal size: unbound reads
       * return zeros, the GL contract for an unbound constant buffer. */
      const struct loong_buffer_descriptor constant = {
         .address = ctx->argument_base + constant_offsets[i],
         .size = size ? size : 16,
         .data_format = LOONG_BUFFER_DATA_FORMAT_R32,
         .number_format = LOONG_BUFFER_NUMBER_FORMAT_FLOAT,
         .swizzle = {
            LOONG_DESCRIPTOR_CHANNEL_X,
            LOONG_DESCRIPTOR_CHANNEL_Y,
            LOONG_DESCRIPTOR_CHANNEL_Z,
            LOONG_DESCRIPTOR_CHANNEL_W,
         },
      };
      loong_report_va0_descriptor("constant", stage, i, constant.address);
      if (!loong_pack_buffer_descriptor(
             (uint32_t *)((uint8_t *)map + descriptor_offsets[i]),
             &constant)) {
         valid = false;
         if (LOONG_DBG(LOONG_DBG_DUMP_VB))
            fprintf(stderr, "loong: const pack fail stage=%u size=%u addr=%llx\n",
                    stage, size,
                    (unsigned long long)ctx->argument_base);
      }
   }

   /* UBO descriptor tables: slots 1..12 of the Gallium constant-buffer
    * namespace point straight into the bound buffer BOs.  The compiler
    * translates descriptor index n to const_root + stage_base +
    * (n - 1) * 0x10. */
   {
      const uint32_t ubo_offsets[MESA_SHADER_STAGES] = {
         [MESA_SHADER_VERTEX] = LOONG_ARGUMENT_VS_UBO_DESCRIPTOR_OFFSET,
         [MESA_SHADER_FRAGMENT] = LOONG_ARGUMENT_FS_UBO_DESCRIPTOR_OFFSET,
         [MESA_SHADER_GEOMETRY] = LOONG_ARGUMENT_GS_UBO_DESCRIPTOR_OFFSET,
      };
      for (unsigned i = 0; i < ARRAY_SIZE(constant_stages); ++i) {
         const mesa_shader_stage stage = constant_stages[i];
         const struct loong_shader_variant *variant =
            loong_state_stage_variant(ctx, stage);
         /* Skip only the table nothing can reach *and* nothing describes: no
          * variant that loads a uniform block, and not one binding.  A bound
          * buffer is still described even for a stage that does not use it, so
          * the table stays a faithful picture of the bindings. */
         /* A stage that is not part of this draw has no reader for its table at
          * all.  Every other stage keeps its table fully maintained, including
          * the absent-slot records, because the table is the picture of the
          * bindings that the argument audit checks. */
         if (!variant)
            continue;
         for (unsigned slot = 0; slot < LOONG_MAX_UBO_BINDINGS; ++slot) {
            uint32_t *dst =
               (uint32_t *)((uint8_t *)map + ubo_offsets[stage] +
                            slot * 4 * sizeof(uint32_t));
            const struct loong_ubo_binding *binding =
               &ctx->ubo_bindings[stage][slot];
            if (binding->buffer) {
               struct loong_resource *resource =
                  loong_resource(binding->buffer);
               const uint64_t ubo_address =
                  resource->gpu_address + resource->offset + binding->offset;
               if (!loong_descriptor_address_usable(resource, ubo_address,
                                                    binding->size)) {
                  loong_report_unusable_descriptor("uniform buffer", resource,
                                                   ubo_address, binding->size);
                  if (!loong_state_pack_absent_buffer_descriptor(ctx, dst))
                     valid = false;
               } else {
                  const struct loong_buffer_descriptor ubo = {
                     .address = ubo_address,
                     .size = binding->size,
                     .data_format = LOONG_BUFFER_DATA_FORMAT_R32,
                     .number_format = LOONG_BUFFER_NUMBER_FORMAT_FLOAT,
                     .swizzle = {
                        LOONG_DESCRIPTOR_CHANNEL_X,
                        LOONG_DESCRIPTOR_CHANNEL_Y,
                        LOONG_DESCRIPTOR_CHANNEL_Z,
                        LOONG_DESCRIPTOR_CHANNEL_W,
                     },
                  };
                  if (!loong_pack_buffer_descriptor(dst, &ubo))
                     valid = false;
               }
            } else if (!loong_state_pack_absent_buffer_descriptor(ctx, dst)) {
               valid = false;
            }
         }
      }
   }

   /* Per-stage SSBO descriptor tables: binding slots map directly to the
    * const-root byte offsets used by lco_get_ssbo_address when Gallium's
    * slot mode is enabled.  Each stage reads its own table. */
   {
      const uint32_t ssbo_offsets[MESA_SHADER_STAGES] = {
         [MESA_SHADER_VERTEX] = LOONG_ARGUMENT_VS_SSBO_DESCRIPTOR_OFFSET,
         [MESA_SHADER_GEOMETRY] = LOONG_ARGUMENT_GS_SSBO_DESCRIPTOR_OFFSET,
         [MESA_SHADER_FRAGMENT] = LOONG_ARGUMENT_FS_SSBO_DESCRIPTOR_OFFSET,
      };
      const mesa_shader_stage ssbo_stages[] = {
         MESA_SHADER_VERTEX,
         MESA_SHADER_GEOMETRY,
         MESA_SHADER_FRAGMENT,
      };
      for (unsigned s = 0; s < ARRAY_SIZE(ssbo_stages); ++s) {
         const mesa_shader_stage stage = ssbo_stages[s];
         const struct loong_shader_variant *variant =
            loong_state_stage_variant(ctx, stage);
         if (!variant)
            continue;
         for (unsigned slot = 0; slot < LOONG_MAX_SHADER_BUFFERS; ++slot) {
            uint32_t *dst =
               (uint32_t *)((uint8_t *)map + ssbo_offsets[stage] +
                            slot * 4 * sizeof(uint32_t));
            const struct loong_ubo_binding *binding =
               &ctx->ssbo_bindings[stage][slot];
            if (!binding->buffer) {
               if (!loong_state_pack_absent_buffer_descriptor(ctx, dst))
                  valid = false;
               continue;
            }
            struct loong_resource *resource =
               loong_resource(binding->buffer);
            const uint64_t ssbo_address =
               resource->gpu_address + resource->offset + binding->offset;
            if (!loong_descriptor_address_usable(resource, ssbo_address,
                                                 binding->size)) {
               loong_report_unusable_descriptor("shader storage", resource,
                                                ssbo_address, binding->size);
               if (!loong_state_pack_absent_buffer_descriptor(ctx, dst))
                  valid = false;
               continue;
            }
            const struct loong_buffer_descriptor ssbo = {
               .address = ssbo_address,
               .size = binding->size,
               .data_format = LOONG_BUFFER_DATA_FORMAT_R32,
               /* Native raw SSBO descriptors use R32/FLOAT even for uint
                * payloads; raw buffer operations preserve the 32-bit bits. */
               .number_format = LOONG_BUFFER_NUMBER_FORMAT_FLOAT,
               .swizzle = {
                  LOONG_DESCRIPTOR_CHANNEL_X,
                  LOONG_DESCRIPTOR_CHANNEL_Y,
                  LOONG_DESCRIPTOR_CHANNEL_Z,
                  LOONG_DESCRIPTOR_CHANNEL_W,
               },
            };
            if (LOONG_DBG(LOONG_DBG_DUMP_CB))
               fprintf(stderr,
                       "loong: ssbo stage=%u slot=%u addr=%llx size=%u offset=%u bo_size=%u\n",
                       (unsigned)stage, slot,
                       (unsigned long long)ssbo.address, ssbo.size,
                       binding->offset, resource->base.width0);
            if (!loong_pack_buffer_descriptor(dst, &ssbo))
               valid = false;
            else if (LOONG_DBG(LOONG_DBG_DUMP_CB))
               fprintf(stderr, "loong: ssbo raw=%08x %08x %08x %08x\n",
                       dst[0], dst[1], dst[2], dst[3]);
         }
      }
   }

   /* Doc 74 C.3.3: slot-2 transform-feedback descriptor at rw root +0x20
    * (the SS kernel loads it with load_s_flat_w4); the descriptor byte
    * size carries the target size per doc 23.  The payload region stays
    * zeroed (the vertex stage writes it during the draw). */
   if (ctx->so_target_count) {
      const struct pipe_stream_output_target *target = ctx->so_targets[0];
      if (target && target->buffer) {
         struct loong_resource *resource = loong_resource(target->buffer);
         const struct loong_buffer_descriptor xfb = {
            .address = resource->gpu_address + target->buffer_offset,
            .size = target->buffer_size,
            .data_format = LOONG_BUFFER_DATA_FORMAT_R32,
            .number_format = LOONG_BUFFER_NUMBER_FORMAT_FLOAT,
            .swizzle = {
               LOONG_DESCRIPTOR_CHANNEL_X,
               LOONG_DESCRIPTOR_CHANNEL_Y,
               LOONG_DESCRIPTOR_CHANNEL_Z,
               LOONG_DESCRIPTOR_CHANNEL_W,
            },
         };
         if (!loong_pack_buffer_descriptor(
                (uint32_t *)((uint8_t *)map + LOONG_ARGUMENT_SLOT2_OFFSET),
                &xfb)) {
            valid = false;
            if (LOONG_DBG(LOONG_DBG_DUMP_VB))
               fprintf(stderr, "loong: xfb descriptor pack fail\n");
         }
      }
   }

   /* Doc 74 C.3 VS-direct xfb: the transform-feedback target descriptors
    * at LOONG_ARGUMENT_XFB_DESCRIPTOR_OFFSET (the vertex stage stores the
    * records straight into the targets).  Packed unconditionally; zeroed
    * when no target is bound (the stores then drop harmlessly). */
   {
      /* Per-buffer VS-direct xfb descriptors, four dwords apart (the isel
       * loads the slot for each output's buffer via
       * LCO_ABI_XFB_DESCRIPTOR_STRIDE).  The SEPARATE_ATTRIBS mode
       * captures each attrib into its own target. */
      for (unsigned b = 0; b < 4; ++b) {
         /* An unbound buffer must not name address 0: the slot is loaded and
          * stored through unconditionally, and a store to VA 0 in a client
          * VMID does not fault - it aliases whatever the kernel mapped there.
          * Name the driver's null page instead (the same one the SSBO/UBO null
          * path uses), with a zero size so the bound still rejects every
          * store.  The GS budget is zeroed in the same case (loong_draw.c),
          * so this is the second net under the same bug. */
         struct loong_buffer_descriptor xfb_target = {
            .address = ctx->null_buffer_address,
            .size = 0,
            .data_format = LOONG_BUFFER_DATA_FORMAT_R32,
            .number_format = LOONG_BUFFER_NUMBER_FORMAT_FLOAT,
            .swizzle = {
               LOONG_DESCRIPTOR_CHANNEL_X,
               LOONG_DESCRIPTOR_CHANNEL_Y,
               LOONG_DESCRIPTOR_CHANNEL_Z,
               LOONG_DESCRIPTOR_CHANNEL_W,
            },
         };
         if (b < ctx->so_target_count) {
            const struct pipe_stream_output_target *target =
               ctx->so_targets[b];
            if (target && target->buffer) {
               struct loong_resource *resource =
                  loong_resource(target->buffer);
               /* The write offset rebases the stores past the previous
                * draws' records; buffer_size is the write allowance from the
                * current offset (p_state.h: pipe_stream_output_target).  The
                * descriptor size gates the VS-direct stores: an offset inside
                * the size lands, an offset past it drops. */
               xfb_target.address =
                  resource->gpu_address + target->buffer_offset;
               xfb_target.size = target->buffer_size;
               /* Never hand the hardware a store range that is not inside the
                * target's own mapping.  The offset is advanced by the draw path
                * (loong_draw.c) and the size is the remaining allowance, so a
                * bookkeeping slip here becomes an XFB store past the BO, which
                * the MMU reports as a protection fault on an address nothing
                * maps - that quarantines the pipe and resets the device.  The
                * clamp keeps such a slip a wrong-pixels bug instead of a device
                * reset and names the field that produced it. */
               const uint64_t bo_end =
                  (uint64_t)resource->gpu_address + resource->base.width0;
               if (xfb_target.size &&
                   (xfb_target.address < resource->gpu_address ||
                    (uint64_t)xfb_target.address + xfb_target.size > bo_end ||
                    !loong_address_contains(loong_screen(ctx->base.screen)->ws->address_space, xfb_target.address,
                                            xfb_target.size))) {
                  static unsigned reported;
                  if (reported++ < 8)
                     loong_loge("xfb target %u: range 0x%llx+%u is outside its "
                                "buffer 0x%llx+%u (offset %u) - clamped",
                                b, (unsigned long long)xfb_target.address,
                                xfb_target.size,
                                (unsigned long long)resource->gpu_address,
                                resource->base.width0, target->buffer_offset);
                  if (xfb_target.address < resource->gpu_address ||
                      (uint64_t)xfb_target.address >= bo_end)
                     xfb_target.size = 0;
                  else
                     xfb_target.size =
                        (uint32_t)MIN2((uint64_t)xfb_target.size,
                                       bo_end - xfb_target.address);
               }
            }
         }
         uint32_t *dst =
            (uint32_t *)((uint8_t *)map +
                         LOONG_ARGUMENT_XFB_DESCRIPTOR_OFFSET +
                         b * 4 * sizeof(uint32_t));
         if (xfb_target.size) {
            if (xfb_target.address == 0)
               loong_report_va0_descriptor("xfb_target", 0, b,
                                           xfb_target.address);
            if (!loong_pack_buffer_descriptor(dst, &xfb_target))
               valid = false;
         } else {
            /* No target bound (query-flush draws, draws after
             * glEndTransformFeedback, and every draw inside a paused transform
             * feedback): the stores of a bound xfb program must drop instead
             * of writing through the previous draw's descriptor.
             *
             * A zero-size descriptor does not reliably gate the store on this
             * hardware: handing the shader an address of 0 makes the GPU take
             * a protection fault at VA 0x0, which quarantines CPIPE and resets
             * the device.  Point the descriptor at the null scratch instead,
             * the same rule the texture-buffer path follows, so a store that
             * the record-count guard does not drop lands in known memory. */
            const struct loong_buffer_descriptor null_target = {
               .address = ctx->null_buffer_address,
               /* The packer refuses a zero size, and a zero size was the
                * mechanism this was supposed to rely on - so give the scratch
                * its real size and let the record-count guard drop the
                * stores.  Anything the guard misses lands in the scratch. */
               .size = (uint32_t)ctx->null_buffer_size,
               .data_format = LOONG_BUFFER_DATA_FORMAT_R32,
               .number_format = LOONG_BUFFER_NUMBER_FORMAT_FLOAT,
               .swizzle = {
                  LOONG_DESCRIPTOR_CHANNEL_X,
                  LOONG_DESCRIPTOR_CHANNEL_Y,
                  LOONG_DESCRIPTOR_CHANNEL_Z,
                  LOONG_DESCRIPTOR_CHANNEL_W,
               },
            };
            if (!loong_pack_buffer_descriptor(dst, &null_target))
               valid = false;
         }
         /* The GS-direct xfb path loads the same descriptor table from
          * the GS constant root (SGPR4/5), whose relative offsets are
          * empty in the closed record.  The GS root lives inside the VS
          * constant data span, so only write its mirrors when a GS is
          * actually bound; unconditional zeroing corrupted VS uniforms
          * (loong_gallium_tests textured draw). */
         if (write_gs_mirrors)
            memcpy((uint32_t *)((uint8_t *)map +
                                LOONG_ARGUMENT_GS_CONSTANT_DESCRIPTOR_OFFSET +
                                LCO_ABI_XFB_PAYLOAD_DESCRIPTOR_OFFSET +
                                b * LCO_ABI_XFB_DESCRIPTOR_STRIDE),
                   dst, 4 * sizeof(uint32_t));
      }
   }

   /* Original index upload for an indexed XFB draw rewritten to
    * non-indexed: the vertex stage reads gl_VertexID from it.  Zeroed
    * when inactive so a reused variant cannot fetch a stale descriptor. */
   {
      uint32_t *dst = (uint32_t *)((uint8_t *)map +
                                   LOONG_ARGUMENT_XFB_INDEX_DESCRIPTOR_OFFSET);
      if (ctx->xfb_index_active && ctx->xfb_index_resource &&
          ctx->xfb_index_size) {
         struct loong_buffer_descriptor index = {
            .address = ctx->xfb_index_address,
            .size = ctx->xfb_index_size,
            .data_format = LOONG_BUFFER_DATA_FORMAT_R32,
            .number_format = LOONG_BUFFER_NUMBER_FORMAT_UINT,
            .swizzle = {
               LOONG_DESCRIPTOR_CHANNEL_X,
               LOONG_DESCRIPTOR_CHANNEL_Y,
               LOONG_DESCRIPTOR_CHANNEL_Z,
               LOONG_DESCRIPTOR_CHANNEL_W,
            },
         };
         loong_report_va0_descriptor("xfb_index", 0, 0, index.address);
         if (!loong_pack_buffer_descriptor(dst, &index))
            valid = false;
      } else {
         /* Same reason as the target descriptors above: a paused or absent
          * index upload must not name address 0. */
         const struct loong_buffer_descriptor null_index = {
            .address = ctx->null_buffer_address,
            .size = (uint32_t)ctx->null_buffer_size,
            .data_format = LOONG_BUFFER_DATA_FORMAT_R32,
            .number_format = LOONG_BUFFER_NUMBER_FORMAT_UINT,
            .swizzle = {
               LOONG_DESCRIPTOR_CHANNEL_X,
               LOONG_DESCRIPTOR_CHANNEL_Y,
               LOONG_DESCRIPTOR_CHANNEL_Z,
               LOONG_DESCRIPTOR_CHANNEL_W,
            },
         };
         if (!loong_pack_buffer_descriptor(dst, &null_index))
            valid = false;
      }
   }

   /* Per-draw record span for the compiled VS-direct store guard: the
    * vertex stage loads this from const_root + 0x160 and redirects the
    * padded wave's out-of-range lanes to a safe address ([HW]
    * max-varyings protection fault). */
   *(uint32_t *)((uint8_t *)map +
                 LOONG_ARGUMENT_XFB_RECORD_COUNT_OFFSET) =
      ctx->xfb_record_count;
   *(uint32_t *)((uint8_t *)map +
                 LOONG_ARGUMENT_XFB_RECORD_BASE_OFFSET) =
      ctx->xfb_record_base;
   /* GS-direct xfb mirror at the GS constant root (see the VS constant
    * span note above; only with a bound GS). */
   if (write_gs_mirrors) {
      *(uint32_t *)((uint8_t *)map +
                    LOONG_ARGUMENT_GS_CONSTANT_DESCRIPTOR_OFFSET +
                    LCO_ABI_XFB_RECORD_COUNT_OFFSET) =
         ctx->xfb_store_budget;
      *(uint32_t *)((uint8_t *)map +
                    LOONG_ARGUMENT_GS_CONSTANT_DESCRIPTOR_OFFSET +
                    LCO_ABI_XFB_RECORD_BASE_OFFSET) =
         ctx->xfb_record_base;
      *(uint32_t *)((uint8_t *)map +
                    LOONG_ARGUMENT_GS_CONSTANT_DESCRIPTOR_OFFSET +
                    LCO_ABI_GS_PRIMITIVE_ID_FIXUP_OFFSET) =
         ctx->primitive_id_fixup;
      if (ctx->gs_stats_bo) {
         struct loong_buffer_descriptor gs_stats = {
            .address = ctx->gs_stats_address,
            .size = 64,
         };
         uint32_t *stats_dst =
            (uint32_t *)((uint8_t *)map +
                         LOONG_ARGUMENT_GS_CONSTANT_DESCRIPTOR_OFFSET +
                         LCO_ABI_GS_STATS_DESCRIPTOR_OFFSET);
         loong_report_va0_descriptor("gs_stats", 1, 0, gs_stats.address);
         if (!loong_pack_buffer_descriptor(stats_dst, &gs_stats))
            valid = false;
      }
   }

   /* Doc 74 C.3 memory-payload xfb control dwords: the SS kernel's record loop
    * reads {count, stride} here.  This count also gates the vertex fetch (a
    * budget below the draw's own vertex count makes the surplus vertices fetch
    * clamped data and the trailing triangles degenerate), so it cannot double
    * as the store bound - that is what xfb_store_budget and the compiled store
    * guard are for. */
   if (xfb_record_count) {
      uint32_t *control =
         (uint32_t *)((uint8_t *)map + LOONG_ARGUMENT_XFB_CONTROL_OFFSET);
      control[0] = xfb_record_count;
      control[1] = xfb_stride_bytes;
   }

   /* Border colours of both stages share one per-draw table. */
   struct loong_border_table borders = {0};
   if (ctx->prepared_fs->binary.info.uses_texture) {
      const uint32_t mask = ctx->prepared_fs->texture_sampler_mask;
      if (LOONG_DBG(LOONG_DBG_DUMP_VB))
         fprintf(stderr, "loong: tex mask=%02x fsviews=%u\n", mask,
                 ctx->fs_sampler_view_count);
      valid &= mask != 0;
      unsigned physical_slot = 0;
      for (unsigned logical_slot = 0;
           logical_slot < LOONG_MAX_TEXTURE_BINDINGS; ++logical_slot) {
         if (!(mask & (1u << logical_slot)))
            continue;
         uint8_t *root =
            (uint8_t *)map + LOONG_ARGUMENT_RESOURCE_DESCRIPTOR_OFFSET +
            physical_slot * LOONG_DESCRIPTOR_SLOT_SIZE;
         const struct pipe_sampler_view *view;
         const struct pipe_sampler_state *sampler;
         if (!loong_program_get_texture_binding(ctx, MESA_SHADER_FRAGMENT,
                                                logical_slot, &view,
                                                &sampler) ||
             !view || !view->texture) {
            /* Unbound texture unit (the meta paths can leave one while a
             * sampling shader is still bound): pack a 1x1 zero-filled
             * image at the argument BO start so the shader samples
             * black instead of rejecting the draw. */
            if (LOONG_DBG(LOONG_DBG_DUMP_VB))
               fprintf(stderr, "loong: fs fallback slot=%u view=%p tex=%p\n",
                       logical_slot, (void *)view,
                       view ? (void *)view->texture : NULL);
            valid &= loong_pack_absent_texture(ctx, MESA_SHADER_FRAGMENT,
                                               logical_slot, root);
         } else {
            valid &= loong_pack_bound_texture(ctx, MESA_SHADER_FRAGMENT,
                                              logical_slot, view, sampler,
                                              root, &borders);
         }
         physical_slot++;
      }
      if (LOONG_DBG(LOONG_DBG_DUMP_CB)) {
         physical_slot = 0;
         for (unsigned logical_slot = 0;
              logical_slot < LOONG_MAX_TEXTURE_BINDINGS; ++logical_slot) {
            if (!(mask & (1u << logical_slot)))
               continue;
            const uint32_t *d =
               (const uint32_t *)((const uint8_t *)map +
                  LOONG_ARGUMENT_RESOURCE_DESCRIPTOR_OFFSET +
                  physical_slot * LOONG_DESCRIPTOR_SLOT_SIZE);
            fprintf(stderr, "loong: argdesc logical=%u physical=%u image=%08x %08x %08x %08x %08x %08x %08x %08x sampler=%08x %08x %08x %08x\n",
                    logical_slot, physical_slot, d[0], d[1], d[2], d[3],
                    d[4], d[5], d[6], d[7], d[12], d[13], d[14], d[15]);
            physical_slot++;
         }
      }
   }
   if (ctx->prepared_vs->binary.info.uses_texture) {
      const uint32_t mask = ctx->prepared_vs->texture_sampler_mask;
      if (LOONG_DBG(LOONG_DBG_DUMP_VB))
         fprintf(stderr, "loong: vs tex mask=%x vsviews=%u\n", mask,
                 ctx->vs_sampler_count);
      valid &= mask != 0;
      unsigned physical_slot = 0;
      for (unsigned logical_slot = 0;
           logical_slot < LOONG_MAX_TEXTURE_BINDINGS; ++logical_slot) {
         if (!(mask & (1u << logical_slot)))
            continue;
         uint8_t *root =
            (uint8_t *)map + LOONG_ARGUMENT_VS_RESOURCE_DESCRIPTOR_OFFSET +
            physical_slot * LOONG_DESCRIPTOR_SLOT_SIZE;
         const struct pipe_sampler_view *view;
         const struct pipe_sampler_state *sampler;
         if (LOONG_DBG(LOONG_DBG_DUMP_VB))
            fprintf(stderr, "loong: vsbind logical=%u view=%p sampler=%p\n",
                    logical_slot, (void *)ctx->vs_sampler_views[logical_slot],
                    (void *)ctx->vs_samplers[logical_slot]);
         if (!loong_program_get_texture_binding(ctx, MESA_SHADER_VERTEX,
                                                logical_slot, &view,
                                                &sampler) ||
             !view || !view->texture) {
            if (LOONG_DBG(LOONG_DBG_DUMP_VB))
               fprintf(stderr, "loong: vs fallback slot=%u view=%p tex=%p\n",
                       logical_slot, (void *)view,
                       view ? (void *)view->texture : NULL);
            valid &= loong_pack_absent_texture(ctx, MESA_SHADER_VERTEX,
                                               logical_slot, root);
         } else {
            valid &= loong_pack_bound_texture(ctx, MESA_SHADER_VERTEX,
                                              logical_slot, view, sampler,
                                              root, &borders);
         }
         physical_slot++;
      }
      if (LOONG_DBG(LOONG_DBG_DUMP_VB)) {
         physical_slot = 0;
         for (unsigned logical_slot = 0;
              logical_slot < LOONG_MAX_TEXTURE_BINDINGS; ++logical_slot) {
            if (!(mask & (1u << logical_slot)))
               continue;
            const uint32_t *d =
               (const uint32_t *)((const uint8_t *)map +
                  LOONG_ARGUMENT_VS_RESOURCE_DESCRIPTOR_OFFSET +
                  physical_slot * LOONG_DESCRIPTOR_SLOT_SIZE);
            fprintf(stderr, "loong: vsdesc logical=%u image=%08x %08x %08x %08x %08x %08x %08x %08x sampler=%08x %08x %08x %08x\n",
                    logical_slot, d[0], d[1], d[2], d[3], d[4], d[5],
                    d[6], d[7], d[12], d[13], d[14], d[15]);
            physical_slot++;
         }
      }
   }
   if (ctx->prepared_gs && ctx->prepared_gs->binary.info.uses_texture) {
      const uint32_t mask = ctx->prepared_gs->texture_sampler_mask;
      if (LOONG_DBG(LOONG_DBG_DUMP_VB))
         fprintf(stderr, "loong: gs tex mask=%x gsviews=%u\n", mask,
                 ctx->gs_sampler_view_count);
      valid &= mask != 0;
      unsigned physical_slot = 0;
      for (unsigned logical_slot = 0;
           logical_slot < LOONG_MAX_TEXTURE_BINDINGS; ++logical_slot) {
         if (!(mask & (1u << logical_slot)))
            continue;
         uint8_t *root =
            (uint8_t *)map + LOONG_ARGUMENT_GS_RESOURCE_DESCRIPTOR_OFFSET +
            physical_slot * LOONG_DESCRIPTOR_SLOT_SIZE;
         const struct pipe_sampler_view *view;
         const struct pipe_sampler_state *sampler;
         if (!loong_program_get_texture_binding(ctx, MESA_SHADER_GEOMETRY,
                                                logical_slot, &view,
                                                &sampler) ||
             !view || !view->texture) {
            /* Same zero-filled fallback the other stages use. */
            valid &= loong_pack_absent_texture(ctx, MESA_SHADER_GEOMETRY,
                                               logical_slot, root);
         } else {
            valid &= loong_pack_bound_texture(ctx, MESA_SHADER_GEOMETRY,
                                              logical_slot, view, sampler,
                                              root, &borders);
         }
         physical_slot++;
      }
   }
   /* One write pass for every border entry this draw needs.
    *
    * The write is fenced before the lock drops: the entry index is
    * per-draw-local - loong_border_table_index() numbers this draw's distinct
    * colours from LOONG_BORDER_COLOR_POINTER - so the next border draw
    * rewrites the same entries.  Every in-flight draw that samples a border
    * entry would then read the new colour, which is why the border draw is
    * forced onto the synchronous path: the lock is held across its submission
    * and released only after the fence, so no entry is rewritten while a draw
    * that references it can still execute.  The protocol may only be relaxed
    * by making an entry immutable for the lifetime of every in-flight draw
    * that references it.  The ISA constraints for that are: the table is a
    * fixed 0x10000 bytes at 0x8001a8000, the sampler's border pointer is a
    * 12-bit index in the table's addressing unit, and the preamble is emitted
    * once per command context, so nothing here is bounded by the table's
    * capacity (the driver's step of LOONG_BORDER_ENTRY_INDEX_STEP keeps at
    * least 1024 entries addressable while a draw uses at most
    * LOONG_MAX_BORDER_ENTRIES).  The addressing unit is not documented; this
    * driver uses pointer * 16 bytes. */
   if (valid && borders.count) {
      struct loong_screen *screen = loong_screen(ctx->base.screen);
      const bool lock_here = !ctx->border_color_lock_held;
      if (lock_here)
         simple_mtx_lock(screen->border_color_lock);
      valid = loong_border_table_write(screen, &borders);
      if (lock_here)
         simple_mtx_unlock(screen->border_color_lock);
      if (valid)
         ctx->stats.border_entry_writes += borders.count;
   }
   if (ctx->prepared_vs->binary.info.uses_vertex_inputs) {
      if (!ctx->vertex_elements || !ctx->vertex_elements->count ||
          !ctx->vertex_buffer_count) {
         valid = false;
      } else {
         for (unsigned i = 0;
              ctx->vertex_elements && i < ctx->vertex_elements->count; ++i) {
            const struct pipe_vertex_element *element =
               &ctx->vertex_elements->elements[i];
            if (element->vertex_buffer_index >= ctx->vertex_buffer_count) {
               valid = false;
               break;
            }
            struct loong_buffer_descriptor attribute;
            if (i < ctx->xfb_expand_count) {
               /* Indexed xfb draws fetch the invocation-order expansion; the
                * upload suballocation is already reordered per the index
                * list. */
               attribute = (struct loong_buffer_descriptor) {
                  .address = ctx->xfb_expand_addresses[i],
                  .stride = ctx->xfb_expand_strides[i],
                  .size = ctx->xfb_expand_sizes[i],
               };
            } else if (i < ctx->tight_expand_count &&
                       (element->src_format == PIPE_FORMAT_R8G8B8_UINT ||
                        element->src_format == PIPE_FORMAT_R8G8B8_SINT ||
                        element->src_format ==
                           PIPE_FORMAT_R16G16B16_UINT ||
                        element->src_format ==
                           PIPE_FORMAT_R16G16B16_SINT)) {
               attribute = (struct loong_buffer_descriptor) {
                  .address = ctx->tight_expand_addresses[i],
                  .stride = ctx->tight_expand_strides[i],
                  .size = ctx->tight_expand_sizes[i],
               };
               if (LOONG_DBG(LOONG_DBG_DUMP_VB))
                  fprintf(stderr, "loong: tight desc i=%u addr=%llx stride=%u\n",
                          i, (unsigned long long)attribute.address,
                          attribute.stride);
            } else {
               const struct pipe_vertex_buffer *vertex_buffer =
                  &ctx->vertex_buffers[element->vertex_buffer_index];
               if (vertex_buffer->is_user_buffer ||
                   !vertex_buffer->buffer.resource ||
                   vertex_buffer->buffer.resource->target != PIPE_BUFFER) {
                  valid = false;
                  break;
               }
               struct pipe_resource *pres = vertex_buffer->buffer.resource;
               struct loong_resource *resource = loong_resource(pres);
               const uint64_t offset =
                  (uint64_t)vertex_buffer->buffer_offset +
                  element->src_offset;
               if (offset >= pres->width0 ||
                   element->src_stride > UINT16_MAX ||
                   pres->width0 - offset > UINT32_MAX) {
                  valid = false;
                  break;
               }
               const uint64_t attribute_address =
                  resource->gpu_address + resource->offset + offset;
               if (!loong_descriptor_address_usable(resource, attribute_address,
                                                    pres->width0 - offset)) {
                  loong_report_unusable_descriptor("vertex attribute", resource,
                                                   attribute_address,
                                                   pres->width0 - offset);
                  valid = false;
                  break;
               }
               attribute = (struct loong_buffer_descriptor) {
                  .address = attribute_address,
                  .stride = element->src_stride,
                  .size = pres->width0 - offset,
               };
            }
            if (LOONG_DBG(LOONG_DBG_DUMP_VB))
               fprintf(stderr,
                       "loong: vbdesc i=%u fmt=%s buf=%u stride=%u\n", i,
                       util_format_short_name(element->src_format),
                       element->vertex_buffer_index, element->src_stride);
            if (getenv("LOONG_DUMP_VB"))
               fprintf(stderr,
                       "loong: vbdesc i=%u fmt=%s buf=%u stride=%u "
                       "addr=%llx size=%u\n",
                       i, util_format_short_name(element->src_format),
                       element->vertex_buffer_index, element->src_stride,
                       (unsigned long long)attribute.address,
                       (unsigned)attribute.size);
            if (LOONG_DBG(LOONG_DBG_DUMP_VB)) {
               const uint32_t *dbg =
                  (const uint32_t *)((uint8_t *)map +
                                LOONG_ARGUMENT_ATTRIBUTE_DESCRIPTOR_OFFSET) +
                  i * LOONG_BUFFER_DESCRIPTOR_DWORDS;
               fprintf(stderr, "loong: attrdesc[%u] fmt=%s addr=%llx stride=%u size=%u\n",
                       i, util_format_short_name(element->src_format),
                       (unsigned long long)attribute.address,
                       attribute.stride, (unsigned)attribute.size);
            }
            struct loong_attribute_cache *cached = &ctx->attributes[i];
            uint32_t *dst = (uint32_t *)((uint8_t *)map +
               LOONG_ARGUMENT_ATTRIBUTE_DESCRIPTOR_OFFSET) +
               i * LOONG_BUFFER_DESCRIPTOR_DWORDS;
            if (cached->format == element->src_format && cached->size &&
                cached->address == attribute.address && cached->size == attribute.size &&
                cached->stride == attribute.stride) {
               memcpy(dst, cached->words, sizeof(cached->words));
               continue;
            }
            const enum lco_vertex_input_packed packed_format =
               loong_vertex_packed_format(element->src_format);
            if (packed_format != LCO_VERTEX_INPUT_DEFAULT) {
               /* LG200 has no RGB10A2 buffer tuple: fetch the packed word
                * as R32_UINT and unpack it in the vertex stage. */
               attribute.data_format = LOONG_BUFFER_DATA_FORMAT_R32;
               attribute.number_format = LOONG_BUFFER_NUMBER_FORMAT_UINT;
               attribute.swizzle[0] = LOONG_DESCRIPTOR_CHANNEL_X;
               attribute.swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_ZERO;
               attribute.swizzle[2] = LOONG_DESCRIPTOR_CHANNEL_ZERO;
               attribute.swizzle[3] = LOONG_DESCRIPTOR_CHANNEL_ONE;
            } else if (!loong_vertex_buffer_descriptor(element->src_format,
                                                       &attribute)) {
               valid = false;
               break;
            }
            if (!loong_pack_buffer_descriptor(dst, &attribute)) {
               if (LOONG_DBG(LOONG_DBG_DUMP_VB))
                  fprintf(stderr,
                          "loong: vb pack fail: addr=%llx size=%llu stride=%u\n",
                          (unsigned long long)attribute.address,
                          (unsigned long long)attribute.size,
                          attribute.stride);
               valid = false;
               break;
            }
            cached->format = element->src_format;
            cached->address = attribute.address;
            cached->stride = attribute.stride;
            cached->size = attribute.size;
            memcpy(cached->words, dst, sizeof(cached->words));
         }
      }
   }

   /* Audit the packed bytes, not the emitters: every record the hardware can
    * dereference is unpacked here, so no emitter can be missed. */
   loong_state_dump_argument_region(ctx, map);

   if (valid && LOONG_DBG(LOONG_DBG_VERIFY_ARGS))
      valid = loong_state_verify_argument_region(map, ctx->prepared_gs != NULL,
                                                  loong_screen(ctx->base.screen)->ws->address_space,
                                                  error, error_size);

   /*
    * The check above rejects a record whose base is a non-zero address below
    * the VA base; an *all-zero* record is the other half, and it is the shape
    * a shader faults on at VA 0.  Every slot of a table that belongs to a stage
    * this draw runs is packed - an absent binding points at the null buffer -
    * so a zero slot means the table was never written, which is a driver bug
    * and not a legal state.  The region audit above only runs in a debug
    * build; this one is what a release build can carry.
    */
   if (valid && loong_dbg.audit_sample && !ctx->stats.audit_batch_done) {
      static unsigned reported;
      const unsigned active_mask = (1u << 0) | (1u << 1) |
                                   (ctx->prepared_gs ? (1u << 2) : 0);
      const bool xfb_active = ctx->so_target_count > 0 || ctx->xfb_index_active;
      /* Slots a stage can index: the compiler compacts the units it samples
       * into 0..n-1, so n is the number of set bits. */
      const unsigned used_resources[3] = {
         ctx->prepared_vs ?
            (unsigned)util_bitcount(ctx->prepared_vs->texture_sampler_mask) : 0,
         ctx->prepared_fs ?
            (unsigned)util_bitcount(ctx->prepared_fs->texture_sampler_mask) : 0,
         ctx->prepared_gs ?
            (unsigned)util_bitcount(ctx->prepared_gs->texture_sampler_mask) : 0,
      };
      unsigned zeros = loong_state_audit_zero_tables(map, active_mask,
                                                     xfb_active,
                                                     used_resources);

      if (zeros && reported++ < 16)
         fprintf(stderr,
                 "loong: argument region has %u all-zero descriptor records "
                 "for stages this draw runs (vs=%d gs=%d fs=%d xfb=%d)\n",
                 zeros, ctx->prepared_vs != NULL, ctx->prepared_gs != NULL,
                 ctx->prepared_fs != NULL, (int)xfb_active);
      ctx->stats.audit_batch_done = true;
   }

   if (!valid) {
      if (LOONG_DBG(LOONG_DBG_DUMP_VB)) {
         fprintf(stderr, "loong: vbcount=%u velemcount=%u uses_vtx=%d\n",
                 ctx->vertex_buffer_count,
                 ctx->vertex_elements ? ctx->vertex_elements->count : 0,
                 ctx->prepared_vs->binary.info.uses_vertex_inputs);
         for (unsigned slot = 0; slot < LOONG_MAX_TEXTURE_BINDINGS;
              ++slot) {
            const struct pipe_sampler_view *view;
            const struct pipe_sampler_state *sampler;
            if (!loong_program_get_texture_binding(ctx, MESA_SHADER_FRAGMENT,
                                                   slot, &view,
                                                   &sampler))
               continue;
            fprintf(stderr, "loong: texbind slot=%u view=%p tex=%p target=%u fmt=%s sampler=%p\n",
                    slot, (void *)view, (void *)(view ? view->texture : NULL),
                    view && view->texture ? view->texture->target : 0,
                    view ? util_format_name(view->format) : "-",
                    (void *)sampler);
         }
         for (unsigned i = 0;
              ctx->vertex_elements && i < ctx->vertex_elements->count; ++i) {
            const struct pipe_vertex_element *e =
               &ctx->vertex_elements->elements[i];
            const struct pipe_vertex_buffer *vb =
               &ctx->vertex_buffers[e->vertex_buffer_index];
            fprintf(stderr,
                    "loong: velem %u buf=%u user=%d res=%p target=%u width0=%llu stride=%u off=%u bufoff=%u totaloff=%llu src=%s\n",
                    i, e->vertex_buffer_index, vb->is_user_buffer,
                    (void *)vb->buffer.resource, vb->buffer.resource
                       ? vb->buffer.resource->target : 0,
                    vb->buffer.resource
                       ? (unsigned long long)vb->buffer.resource->width0 : 0,
                    e->src_stride, e->src_offset, vb->buffer_offset,
                    (unsigned long long)vb->buffer_offset + e->src_offset,
                    util_format_name(e->src_format));
         }
      }
      /* Keep the specific message a check already produced: the argument
       * region audit names the record and the offending base, while the
       * per-element checks below only decide valid/invalid.  Overwriting it
       * here is why a refused draw used to report nothing actionable. */
      if (!error || !error[0])
         loong_state_error(error, error_size,
                           "draw resources are outside the supported "
                           "descriptor contract");
      /* The block is dead (this draw will not be submitted), so give the
       * reservation back: the next draw's block starts where this one would
       * have ended, and nothing can read the bytes it did not write. */
      loong_batch_argument_used(ctx, loong_arg_block_extent(write_gs_mirrors));
      return false;
   }
   if (LOONG_DBG(LOONG_DBG_DUMP_ARGS)) {
      /* Every non-zero GPU-visible dword of this draw's region, as offsets from
       * the region base.  This is what makes the audit verdict above
       * actionable, and it is also the only way to see the state a draw hands
       * the hardware when LOONG_DBG_NO_SUBMIT keeps it off the GPU. */
      const uint32_t *words = map;
      fprintf(stderr, "loong: args region base=0x%llx\n",
              (unsigned long long)ctx->argument_base);
      for (unsigned o = 0; o < LOONG_ARGUMENT_REQUIRED_SIZE / 4; ++o) {
         if (!words[o])
            continue;
         fprintf(stderr, "loong: args +0x%04x = %08x\n", o * 4, words[o]);
      }
   }
   if (error && error_size)
      error[0] = '\0';
   /* Hand the unused part of the reservation back to the pool: a draw with no
    * geometry stage writes 15 392 bytes of the 21 760 it reserved, and the next
    * block starts right behind them.  This is what makes a block a size per
    * draw instead of a fixed stride. */
   loong_batch_argument_used(ctx, loong_arg_block_extent(write_gs_mirrors));
   return true;
}

/*
 * Append the argument region to a pre-mapped ring file.
 *
 * The bytes the driver writes into the command stream have been decoded three
 * times and are clean; the descriptor tables a shader *indexes* are the one
 * area no instrument covers, and a table entry holding zero is exactly how a
 * well-formed submission makes the GPU access address zero.  One memcpy per
 * submission, no syscalls after the first: a per-submission fopen changed the
 * submission rhythm enough that a reproducer run stopped hitting.
 *
 * Entry layout: magic, seconds, microseconds, sequence, then 256 dwords of the
 * resource descriptor table (byte offset 0x1300 of the region).
 */
#define LOONG_ARG_ENTRIES 8192
#define LOONG_ARG_DWORDS  256

static void
loong_state_dump_argument_region(struct loong_context *ctx, const void *map)
{
   static int fd = -2;
   static uint32_t *ring;
   static unsigned long cursor;
   const size_t stride = (4 + LOONG_ARG_DWORDS + 40) * sizeof(uint32_t);

   if (!loong_dbg.dump_args || !map)
      return;

   /* One entry in 64: the packing path runs about 40,000 times a second, and a
    * ring that covers 0.2 s can never hold the moment a fault is reported
    * seconds later.  1/64 covers about 13 s of a run, which is the window that
    * matters here. */
   {
      static unsigned long seen;

      if ((seen++ & 63) != 0)
         return;
   }

   if (fd == -2) {
      fd = open(loong_dbg.dump_args, O_RDWR | O_CREAT | O_TRUNC, 0644);
      if (fd < 0)
         return;
      if (ftruncate(fd, (off_t)(LOONG_ARG_ENTRIES * stride)) != 0)
         return;
      ring = mmap(NULL, LOONG_ARG_ENTRIES * stride, PROT_READ | PROT_WRITE,
                  MAP_SHARED, fd, 0);
      if (ring == MAP_FAILED) {
         ring = NULL;
         return;
      }
   }
   if (!ring)
      return;

   {
      struct timespec now;
      uint32_t *e = (uint32_t *)((char *)ring + (cursor % LOONG_ARG_ENTRIES) * stride);

      clock_gettime(CLOCK_MONOTONIC, &now);
      __atomic_store_n(&e[0], 0u, __ATOMIC_RELAXED);
      e[1] = (uint32_t)now.tv_sec;
      e[2] = (uint32_t)(now.tv_nsec / 1000);
      e[3] = (uint32_t)cursor;
      memcpy(&e[4], (const uint32_t *)map + 0x4c0, LOONG_ARG_DWORDS * sizeof(uint32_t));
      /* Which bindings the shaders actually have, so a zero descriptor can be
       * told apart from an unbound one: a bound slot whose entry is all zero is
       * exactly how a well-formed submission makes the GPU read address 0. */
      {
         /* Texture bindings, not UBO/SSBO: the ideas scene binds none of the
          * latter, and textures are what its fragment shader indexes.  The VA
          * of each bound view is recorded so a zero descriptor can be told
          * apart from an unbound slot. */
         static const enum mesa_shader_stage st[2] = {
            MESA_SHADER_VERTEX, MESA_SHADER_FRAGMENT };

         for (unsigned k = 0; k < 2; ++k) {
            for (unsigned s2 = 0; s2 < 8; ++s2) {
               const struct pipe_sampler_view *view = NULL;
               const struct pipe_sampler_state *sampler = NULL;
               uint32_t va = 0;

               if (loong_program_get_texture_binding(ctx, st[k], s2, &view,
                                                      &sampler) &&
                   view && view->texture)
                  va = (uint32_t)(uintptr_t)view->texture;
               e[4 + LOONG_ARG_DWORDS + 16 + k * 8 + s2] = va;
            }
         }
         e[4 + LOONG_ARG_DWORDS + 0] = ctx->batch_draw_count;
         /* The compiled mask and the stage flags, so an empty binding list can
          * be told apart from a snapshot taken before the bindings are set. */
         e[4 + LOONG_ARG_DWORDS + 1] =
            ctx->prepared_fs ? ctx->prepared_fs->texture_sampler_mask : 0;
         /* The render targets, from the same block the GPU receives, so a
          * capture covers both the argument tables and the state block. */
         e[4 + LOONG_ARG_DWORDS + 3] = (uint32_t)ctx->draw_state.words[0x0dc];
         e[4 + LOONG_ARG_DWORDS + 4] = (uint32_t)ctx->draw_state.words[0x0dd];
         e[4 + LOONG_ARG_DWORDS + 5] = (uint32_t)ctx->draw_state.words[0x11c];
         e[4 + LOONG_ARG_DWORDS + 6] = (uint32_t)ctx->draw_state.words[0x11d];
         /* The index stream the draw will fetch through, and how many
          * indices it was told to read: the last inputs no capture covered. */
         e[4 + LOONG_ARG_DWORDS + 32] = ctx->draw_state.words[6];
         e[4 + LOONG_ARG_DWORDS + 33] = ctx->draw_state.words[7];
         e[4 + LOONG_ARG_DWORDS + 34] = ctx->draw_state.words[1];
         e[4 + LOONG_ARG_DWORDS + 2] =
            (ctx->prepared_fs && ctx->prepared_fs->binary.info.uses_texture ? 1u : 0u) |
            (ctx->prepared_vs && ctx->prepared_vs->binary.info.uses_texture ? 2u : 0u) |
            (ctx->prepared_fs && ctx->prepared_fs->binary.info.uses_ubo ? 4u : 0u) |
            (ctx->prepared_fs && ctx->prepared_fs->binary.info.uses_ssbo ? 8u : 0u);
      }
      __atomic_store_n(&e[0], 0x41475253u, __ATOMIC_RELEASE);
      cursor++;
   }
}
