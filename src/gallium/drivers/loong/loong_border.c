/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Border-colour table and sampler address policy: the fixed per-VM table the
 * sampler records index, the entry packing (the hardware samples the entry as
 * one texel of the view format and applies the composed swizzle itself, so the
 * colour must not be pre-swizzled), the per-draw dedup that numbers the
 * entries, the write that installs them, and the wrap/swizzle/address policy
 * the descriptor packer shares with it.
 *
 * Entry indices are numbered per draw from LOONG_BORDER_COLOR_POINTER, so the
 * next border draw rewrites the same entries.  The caller holds the screen
 * lock across the submission and its fence, so no entry is rewritten while a
 * draw that references it can still execute. */

#include "loong_border.h"

#include "loong_batch.h"
#include "loong_context.h"
#include "loong_debug.h"
#include "loong_descriptor.h"
#include "loong_program.h"
#include "loong_resource.h"
#include "loong_screen.h"
#include "loong_state.h"

#include "lco_abi.h"
#include "loonggpu/common/loong_cmd.h"
#include "util/format/u_format.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"
#include "util/u_pack_color.h"

#include <stdio.h>
#include <string.h>

/* The packed argument region and the compiler's constant-root-relative
 * offsets are one contract written down in two headers.  Every stage table
 * must land exactly where the selector looks for it: stage constant root +
 * LCO offset == driver table offset.  A mismatch makes one stage's descriptor
 * table alias another's. */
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

bool
loong_pipe_swizzle(unsigned swizzle, uint8_t *selector)
{
   switch (swizzle) {
   case PIPE_SWIZZLE_X: *selector = LOONG_DESCRIPTOR_CHANNEL_X; return true;
   case PIPE_SWIZZLE_Y: *selector = LOONG_DESCRIPTOR_CHANNEL_Y; return true;
   case PIPE_SWIZZLE_Z: *selector = LOONG_DESCRIPTOR_CHANNEL_Z; return true;
   case PIPE_SWIZZLE_W: *selector = LOONG_DESCRIPTOR_CHANNEL_W; return true;
   case PIPE_SWIZZLE_0: *selector = LOONG_DESCRIPTOR_CHANNEL_ZERO; return true;
   case PIPE_SWIZZLE_1: *selector = LOONG_DESCRIPTOR_CHANNEL_ONE; return true;
   default: return false;
   }
}

bool
loong_pipe_wrap(unsigned wrap, uint8_t *clamp)
{
   switch (wrap) {
   case PIPE_TEX_WRAP_REPEAT: *clamp = LOONG_SAMPLER_CLAMP_REPEAT; return true;
   case PIPE_TEX_WRAP_MIRROR_REPEAT:
      *clamp = LOONG_SAMPLER_CLAMP_MIRROR_REPEAT;
      return true;
   case PIPE_TEX_WRAP_CLAMP_TO_EDGE:
      *clamp = LOONG_SAMPLER_CLAMP_EDGE;
      return true;
   case PIPE_TEX_WRAP_MIRROR_CLAMP_TO_EDGE:
      *clamp = LOONG_SAMPLER_CLAMP_MIRROR_EDGE;
      return true;
   case PIPE_TEX_WRAP_CLAMP_TO_BORDER:
      *clamp = LOONG_SAMPLER_CLAMP_BORDER;
      return true;
   /* The create path accepts these three, so this packer must accept them
    * too: a sampler that is created but cannot be packed fails the whole
    * draw.  The state tracker lowers GL_CLAMP/GL_MIRROR_CLAMP before the
    * driver sees them (lower_gl_clamp: to CLAMP_TO_BORDER when both filters
    * are non-nearest, to the edge form otherwise) because the driver
    * reports caps->gl_clamp=false, and GL_MIRROR_CLAMP_TO_BORDER needs
    * EXT_texture_mirror_clamp, which is not advertised - so these cases are
    * defensive, and each maps to the closest clamp the hardware encodes. */
   case PIPE_TEX_WRAP_CLAMP:
      *clamp = LOONG_SAMPLER_CLAMP_EDGE;
      return true;
   case PIPE_TEX_WRAP_MIRROR_CLAMP:
      *clamp = LOONG_SAMPLER_CLAMP_MIRROR_EDGE;
      return true;
   case PIPE_TEX_WRAP_MIRROR_CLAMP_TO_BORDER:
      *clamp = LOONG_SAMPLER_CLAMP_BORDER;
      return true;
   default: return false;
   }
}

static bool
loong_wrap_uses_border(unsigned wrap, bool linear_filter)
{
   return wrap == PIPE_TEX_WRAP_CLAMP_TO_BORDER ||
          wrap == PIPE_TEX_WRAP_MIRROR_CLAMP_TO_BORDER ||
          (linear_filter && (wrap == PIPE_TEX_WRAP_CLAMP ||
                             wrap == PIPE_TEX_WRAP_MIRROR_CLAMP));
}

bool
loong_state_bound_sampler_uses_border(const struct loong_context *ctx)
{
   if (!ctx)
      return false;
   /* The border table is screen-global and a batched draw reads it when it
    * executes, so every stage's samplers decide whether this draw has to
    * wait for the table to be current: a VS or GS border sampler needs the
    * same guarantee as a fragment one. */
   struct pipe_sampler_state *const *const stages[] = {
      ctx->fs_samplers,
      ctx->vs_samplers,
      ctx->gs_samplers,
   };
   const unsigned counts[] = {
      ctx->fs_sampler_count,
      ctx->vs_sampler_count,
      ctx->gs_sampler_count,
   };
   for (unsigned stage = 0; stage < ARRAY_SIZE(stages); ++stage) {
      for (unsigned slot = 0; slot < counts[stage]; ++slot) {
         const struct pipe_sampler_state *sampler = stages[stage][slot];
         if (!sampler)
            continue;
         const bool linear =
            sampler->min_img_filter == PIPE_TEX_FILTER_LINEAR ||
            sampler->mag_img_filter == PIPE_TEX_FILTER_LINEAR;
         if (loong_wrap_uses_border(sampler->wrap_s, linear) ||
             loong_wrap_uses_border(sampler->wrap_t, linear) ||
             loong_wrap_uses_border(sampler->wrap_r, linear))
            return true;
      }
   }
   return false;
}

/* The hardware samples the border table entry as one texel of the sampled
 * image format and then applies the composed format/view channel swizzle:
 * the float4 at +0 of the entry is never read, and the texel area at +16 is
 * decoded with the view's format, in its storage order.  Pack the logical
 * border colour into the view's storage.  The descriptor already carries the
 * composed format and application swizzle, and the hardware applies it to the
 * border texel just like to a fetched texel, so the colour must NOT be
 * pre-swizzled here. */
static bool
loong_pack_border_entry(const struct pipe_sampler_view *view,
                        const float color[4], uint8_t *entry,
                        unsigned *entry_size)
{
   if (!view || !color || !entry || !entry_size)
      return false;
   const unsigned block_size = util_format_get_blocksize(view->format);
   if (!block_size || block_size > LOONG_BORDER_ENTRY_TEXEL_BYTES)
      return false;

   memset(entry, 0, LOONG_BORDER_ENTRY_TEXEL_BYTES);
   if (util_format_is_depth_or_stencil(view->format)) {
      /* Depth/stencil formats have no RGBA packer: util_format_write_4
       * would call a NULL pack_rgba_float.  The border texel a depth sampler
       * reads is the depth value itself, and GL clamps the border depth into
       * [0, 1], so pack the value in the view's own carrier. */
      const double z = MIN2(MAX2(color[0], 0.0f), 1.0f);
      /* The border texel is read with the view's *storage* layout, the same
       * unit the sampler decode and the pitch use, so it has to be packed in
       * the carrier loong_storage_format() selects. */
      const enum pipe_format storage = loong_storage_format(view->format);
      const unsigned storage_block_size =
         util_format_get_blocksize(storage);
      uint32_t lo = 0;
      uint32_t hi = 0;
      switch (storage) {
      case PIPE_FORMAT_Z16_UNORM:
         lo = (uint32_t)(z * 65535.0 + 0.5);
         break;
      case PIPE_FORMAT_Z32_FLOAT:
         { const float fz = (float)z; memcpy(&lo, &fz, sizeof(lo)); }
         break;
      case PIPE_FORMAT_S8_UINT_Z24_UNORM:
      case PIPE_FORMAT_X8Z24_UNORM:
         /* s8 in bits 0..7, z24 in bits 8..31 */
         lo = ((uint32_t)(z * 16777215.0 + 0.5) << 8);
         break;
      case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT:
         { const float fz = (float)z; memcpy(&lo, &fz, sizeof(lo)); }
         break;
      default:
         /* An unpacked depth carrier we have no layout for: refuse the draw
          * (the caller turns this into a rejected draw) rather than calling
          * through a NULL packer. */
         return false;
      }
      memcpy(entry, &lo, MIN2(storage_block_size, sizeof(lo)));
      if (storage_block_size > sizeof(lo))
         memcpy(entry + sizeof(lo), &hi,
                MIN2(storage_block_size - sizeof(lo), sizeof(hi)));
      *entry_size = storage_block_size;
      return true;
   }
   if (util_format_is_compressed(view->format)) {
      /* A block-compressed packer reads a full block.width x block.height
       * source tile, but the caller has a single float4.  Calling
       * util_format_write_4() with width=height=1 would read past the border
       * colour (the RGTC/LATC pack_rgba_float loops to bw/bh=4 regardless of
       * the requested width), so synthesize the tile from the one colour: an
       * entire block of the same value is what a clamped border texel of a
       * single-colour reduction compresses to. */
      float tile[16][4];
      for (unsigned i = 0; i < ARRAY_SIZE(tile); ++i)
         memcpy(tile[i], color, sizeof(tile[i]));
      util_format_write_4(view->format, &tile[0][0], sizeof(tile[0]), entry,
                          0, 0, 0, 4, 4);
      *entry_size = block_size;
      return true;
   }
   util_format_write_4(view->format, color, 0, entry, 0, 0, 0, 1, 1);
   *entry_size = block_size;
   if (getenv("LOONG_DUMP_BORDER")) {
      const int32_t *as_int = (const int32_t *)color;
      fprintf(stderr, "loong: border %s block=%u in_f=%g,%g,%g,%g in_i=%d,%d,%d,%d bytes=",
              util_format_name(view->format), block_size,
              color[0], color[1], color[2], color[3],
              as_int[0], as_int[1], as_int[2], as_int[3]);
      for (unsigned b = 0; b < block_size; ++b)
         fprintf(stderr, "%02x%s", entry[b], b + 1 == block_size ? "\n" : " ");
   }
   return true;
}

/* Index of the entry holding this border colour and view format, adding it
 * (with its packed texel) when it is new; -1 when the table is full or the
 * texel cannot be packed. */
int
loong_border_table_index(struct loong_border_table *table,
                         const struct pipe_sampler_view *view,
                         const float color[4])
{
   /* Fail closed on a malformed request rather than dereferencing it: the
    * dedup loop below compares view->format and color before the packing
    * helper would get a chance to validate them. */
   if (!table || !view || !color)
      return -1;
   for (unsigned i = 0; i < table->count; ++i) {
      if (table->format[i] == view->format &&
          memcmp(table->color[i], color, sizeof(float) * 4) == 0)
         return (int)i;
   }
   if (table->count >= LOONG_MAX_BORDER_ENTRIES)
      return -1;
   const unsigned i = table->count;
   memcpy(table->color[i], color, sizeof(float) * 4);
   table->format[i] = view->format;
   if (!loong_pack_border_entry(view, color, table->texel[i],
                                &table->texel_size[i]))
      return -1;
   table->count = i + 1;
   return (int)i;
}

bool
loong_border_table_write(struct loong_screen *screen,
                         const struct loong_border_table *table)
{
   for (unsigned i = 0; i < table->count; ++i) {
      const unsigned entry = LOONG_BORDER_COLOR_POINTER +
                             i * LOONG_BORDER_ENTRY_INDEX_STEP;
      /* Only the format-typed texel area: the hardware samples it as the
       * border texel, and the float4 at the entry base is never consulted.
       * Writing that float4 as well clobbers a neighbouring entry:
       * loong_pack_border_color_table also stores a unorm8 at
       * pointer * 8 + 16, which for entry 2j lands exactly on entry j's
       * texel area. */
      if (!loong_screen_write_border_entry(screen, entry, table->texel[i],
                                           table->texel_size[i]))
         return false;
   }
   return true;
}

/* Every resource descriptor is derived from a live resource, so its address
 * can never fall below that resource's own mapping.  When it does, the
 * resource or view the descriptor was built from is stale or torn (a
 * use-after-free or a sub-allocation underflow) and submitting it makes the
 * hardware fault at that small address, quarantine the pipe and cost a
 * reboot.  Report it and refuse the descriptor instead. */
bool
loong_descriptor_address_usable(const struct loong_resource *resource,
                                uint64_t address, uint64_t size)
{
   (void)size;
   if (!resource || !resource->bo || !resource->gpu_address)
      return false;
   /*
    * Two independent conditions, because a torn resource fails either one:
    *  - the address stays inside the resource's own mapping (guards a
    *    sub-allocation wrap), and
    *  - it is a real GPU address at all.  A resource whose own gpu_address is
    *    garbage (freed struct, unmapped BO) passes the first test trivially
    *    and the hardware then faults on a small address that no DRM VM can
    *    resolve.
    * The descriptor *size* is deliberately not checked: the state tracker
    * legitimately binds UBO/SSBO ranges that reach past the resource's
    * width0.
    */
   return address >= LOONG_VA_BASE && address >= resource->gpu_address;
}

/* See loong_border.h.  A live record whose address word is 0 is not a
 * "slightly wrong" descriptor: the GPU faults on it before the next frame and
 * the kernel's only recovery is a full reset.  There is deliberately no debug
 * knob - the run that needs the line is the user's own, with no environment. */
void
loong_report_null_address(const char *what, uint64_t address)
{
   static unsigned reported;
   if (address != 0 || reported++ >= 16)
      return;
   fprintf(stderr,
           "loong: NULL address in a live record: %s (VA 0 is unmapped; the "
           "GPU faults and the kernel resets the pipe)\n",
           what ? what : "?");
}

void
loong_report_unusable_descriptor(const char *what,
                                 const struct loong_resource *resource,
                                 uint64_t address, uint64_t size)
{
   static unsigned reported;
   if (reported++ >= 8)
      return;
   fprintf(stderr,
           "loong: unusable %s descriptor addr=%#llx size=%llu: resource "
           "gpu=%#llx off=%llu alloc=%llu width0=%u bo=%p (stale or torn)\n",
           what, (unsigned long long)address, (unsigned long long)size,
           resource ? (unsigned long long)resource->gpu_address : 0,
           resource ? (unsigned long long)resource->offset : 0,
           resource ? (unsigned long long)resource->alloc_size : 0,
           resource ? resource->base.width0 : 0,
           resource ? (void *)resource->bo : NULL);
}
