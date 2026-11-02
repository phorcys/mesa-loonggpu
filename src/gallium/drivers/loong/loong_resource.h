/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONG_RESOURCE_H
#define LOONG_RESOURCE_H

#include "lco_compile.h"
#include "pipe/p_context.h"
#include "pipe/p_state.h"

#include <stdbool.h>

struct loong_bo;
struct loong_va;
struct loong_screen;
struct loong_fence;
struct loong_cpu_lease;
/* File-scope so the declarations below do not introduce prototype-scope tags
 * (C11 6.2.1p7), which would be different types from the real definitions. */
struct loong_context;

#define LOONG_MAX_MIP_LEVELS 16

/* 3D image cap.  loong_screen.c advertises max_texture_3d_levels = 9, that
 * is GL 3.0's 3D size of 256; the allocation gate has to accept everything
 * the capability claim admits. */
#define LOONG_MAX_TEXTURE_3D_SIZE 256

struct loong_format_info {
   uint8_t hardware_format;
   uint8_t tiling_mode;
   uint8_t image_data_format;
   uint8_t image_number_format;
   uint16_t swizzle;
   uint32_t fragment_output_format;
   enum lco_fragment_export_format fragment_export_format;
   uint8_t fragment_export_channels;
   bool color;
   bool depth;
   bool sampled;
};

struct loong_resource_level {
   uint64_t offset;
   uint64_t size;
   uint32_t stride;
   uint32_t width;
   uint32_t height;
};

/* BO/VA pair replaced by a write-discard rename.  The old pair must stay
 * mapped until every submission that references its address has retired,
 * because already-built command streams still name it; the fences below are
 * the tracker's records for the old BO at rename time, one reference each.
 * One fence per context that still touches the old BO (the tracker keeps one
 * per context), with headroom. */
#define LOONG_RETIRED_FENCE_MAX 8

struct loong_retired_alloc {
   struct loong_bo *bo;
   struct loong_va *va;
   uint64_t gpu_address;
   uint64_t size;
   struct loong_fence *fence[LOONG_RETIRED_FENCE_MAX];
   unsigned fence_count;
   struct loong_retired_alloc *next;
};

struct loong_resource {
   struct pipe_resource base;
   struct loong_bo *bo;
   struct loong_va *va;
   uint64_t gpu_address;
   uint64_t alloc_size;
   /* Alignment the BO/VA pair was created with, so a rename reproduces it. */
   uint64_t alloc_alignment;
   /* Open transfer mappings on the current BO.  A rename is refused while one
    * is open: the map/unmap pair names the BO it was taken on. */
   unsigned map_count;
   /* Imported from a handle: the app's fd names this BO, so it must not be
    * replaced (the export path has the same constraint and is refused too). */
   bool imported;
   /* See struct loong_retired_alloc. */
   struct loong_retired_alloc *retired;
   uint64_t modifier;
   uint64_t offset;
   uint64_t layout_size;
   uint64_t array_stride;
   uint32_t stride;
   uint8_t tiling_mode;
   bool power_of_two_pad;
   bool tiled;
   struct loong_resource_level levels[LOONG_MAX_MIP_LEVELS];
   /* Persistent-coherent CPU mapping cache (PIPE_BUFFER users such as
    * the u_upload stream uploader map/unmap per draw; without this cache
    * every map/unmap pair becomes a GEM_MMAP ioctl + mmap/munmap because
    * libdrm drops its reference at unmap).  Owned by the resource. */
   void *persistent_map;
   unsigned persistent_map_refs;
   /* Deferred destruction: a queued or in-flight draw may still fetch this
    * buffer, so the free is parked on the screen and released once the
    * context can show that nothing references the BO (see
    * loong_resource_destroy and loong_screen_drain_pending_destroy). */
   struct loong_resource *pending_destroy_next;
   /* loong_screen.submit_seq at the moment this resource was parked.  The
    * drain releases the resource once the retirement clock has moved
    * LOONG_ARG_GRACE submissions past it, so a submission named before the
    * park has provably left the graphics pipe (see
    * loong_screen_drain_pending_destroy). */
   uint64_t park_seq;
};

/* Free every resource whose destruction was parked (declared here because
 * the list, the free path and the resource type all live together). */
void loong_screen_drain_pending_destroy(struct loong_screen *screen);

/* Park a BO/VA pair whose owner is already gone, so it is released only once
 * no submission can still name it (same retirement clock as a parked
 * resource). */
void loong_screen_park_alloc(struct loong_screen *screen, struct loong_bo *bo,
                             struct loong_va *va, uint64_t size);

/* Release every parked resource and parked BO/VA pair without waiting for the
 * retirement grace.  Only valid when no submission can exist any more: the last
 * context leaving the screen, and the screen destroy after it. */
void loong_screen_release_parked(struct loong_screen *screen);

struct loong_transfer {
   struct pipe_transfer base;
   void *map;
   void *cpu_staging;
   /* Carrier-shaped staging for formats stored on a wider carrier (D16 on
    * Z24): the CPU staging holds the exposed-format pixels, this holds the
    * carrier tiles between the detile pass and the width conversion. */
   void *carrier;
   struct pipe_resource *staging;
   struct loong_cpu_lease *cpu_access;
   bool persistent_cached;
};

static inline struct loong_resource *
loong_resource(struct pipe_resource *resource)
{
   return (struct loong_resource *)resource;
}

enum pipe_format loong_storage_format(enum pipe_format format);

void loong_resource_screen_init(struct pipe_screen *screen);
void loong_resource_context_init(struct pipe_context *pctx);
bool loong_resource_is_format_supported(enum pipe_format format,
                                        enum pipe_texture_target target,
                                        unsigned sample_count,
                                        unsigned storage_sample_count,
                                        unsigned bindings);
bool loong_vertex_format_supported(enum pipe_format format);
bool loong_vertex_element_format_supported(enum pipe_format format);
bool loong_resource_get_format_info(enum pipe_format format,
                                    struct loong_format_info *info);
bool loong_resource_get_framebuffer_format_info(
   enum pipe_format format, bool mixed_integer_normalized,
   struct loong_format_info *info);
bool loong_resource_view_format_compatible(enum pipe_format resource_format,
                                           enum pipe_format view_format);
bool loong_resource_tile2_offset(const struct loong_resource *resource,
                                 unsigned level, unsigned x, unsigned y,
                                 uint64_t *offset);
/* Give a discarded buffer resource a fresh BO/VA pair so the CPU write does not
 * have to wait for any in-flight reader or writer.  The old pair is pinned on
 * the resource until the fences that reference it signal.  Returns false when
 * the resource cannot be renamed (not a buffer, imported/shared, an open
 * mapping, a persistent map) or an allocation failed; the caller must then
 * fall back to waiting. */
bool loong_resource_rename_bo(struct loong_context *ctx,
                              struct loong_resource *resource);
/* Release retired BO/VA pairs whose fences have all signalled.  @wait also
 * waits for the ones still in flight (bounded by the submission timeout). */
void loong_resource_retired_drain(struct loong_screen *screen,
                                  struct loong_resource *resource, bool wait);

/* Hardware address of sample \p sample of pixel (x, y) on a 4x surface,
 * relative to the level: the map loong_msaa_transfer_copy walks (Morton 4x4
 * tiles with four sample dwords per texel).  Only 4-byte carriers are
 * described, exactly like that path. */
bool loong_resource_msaa_sample_offset(const struct loong_resource *resource,
                                       unsigned level, unsigned x, unsigned y,
                                       unsigned sample, uint64_t *offset);
bool loong_resource_layer_offset(const struct loong_resource *resource,
                                 unsigned level, unsigned layer,
                                 uint64_t *offset);

/* Geometry of a 4x -> 4x depth/stencil copy.  The ordinary staging map
 * cannot express it: a read stages sample 0 and a write stores one value in
 * all four sample words, which is the resolve (4x -> 1x) and expand
 * (1x -> 4x) contract, not a same-count copy. */
struct loong_msaa_sample_copy {
   struct pipe_resource *dst;
   unsigned dst_level;
   struct pipe_box dst_box;
   struct pipe_resource *src;
   unsigned src_level;
   /* Source origin (already adjusted for a negative box width/height) plus
    * the full positive extent the flips apply to. */
   struct pipe_box src_box;
   /* Destination column/row 0 in the source's unflipped frame. */
   unsigned logical_x;
   unsigned logical_y;
   bool flip_x;
   bool flip_y;
   /* Words kept from the destination on a packed Z+S carrier; UINT32_MAX
    * copies the whole word. */
   uint32_t aspect_mask;
};

bool loong_msaa_depth_copy_samples(struct pipe_context *pctx,
                                   const struct loong_msaa_sample_copy *copy);

/* Debug dump: with LOONG_DUMP_BO set, append a header line plus the first
 * `bytes` bytes of the resource's BO as raw little-endian dwords.  No effect
 * unless the environment variable is set. */
void loong_dump_bo(struct loong_screen *screen,
                   struct loong_resource *resource, const char *why,
                   uint64_t bytes);

#endif
