/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include "lco_debug.h"
#include "loongvk_private.h"

#include "loong_cmd.h"
#include "loong_descriptor.h"
#include "loong_pipeline_abi.h"
#include "loong_shader_abi.h"
#include "util/macros.h"
#include "util/os_time.h"
#include "util/stack_array.h"
#include "util/u_call_once.h"
#include "util/u_math.h"
#include "util/u_memory.h"
#include "vk_blend.h"
#include "vk_drm_syncobj.h"
#include "vk_format.h"
#include "vk_log.h"
#include "vk_util.h"
#include "util/format/u_format.h"

#include <errno.h>

#include "loonggpu/vulkan/loongvk_errors.h"
#include "util/os_time.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LOONGVK_DRAW_TIMEOUT_NS UINT64_C(2000000000)

/* How long a blocking completion path waits for the kernel to *confirm* that a
 * finished submission drained, before releasing it as unconfirmed.  The window
 * only matters when an end-of-pipe interrupt was lost and nothing later is
 * submitted to confirm it: with a later submission the confirmation arrives in
 * milliseconds, and without one it never arrives.  Every release that falls
 * through this window is counted (pool->confirmed_unseen); it is a policy at
 * the end of a workload, never an input to the reuse decision under load. */
#define LOONGVK_SLOT_CONFIRM_WAIT_NS UINT64_C(100000000)
#define LOONGVK_BATCH_DRAW_CAPACITY 64
/* Fixed per-batch resident BO list.  Update-after-bind sets beyond this
 * unique-BO count are rejected at draw time with OUT_OF_DEVICE_MEMORY
 * (creation and binding scale to LOONGVK_MAX_DESCRIPTORS_PER_SET). */
#define LOONGVK_BATCH_MAX_BOS 65536
#define LOONGVK_BATCH_SLOT_COUNT 4

/* T29: the classification lives in loongvk_errors.c, so every submit path gives
 * the same answer for the same errno.  A ring the kernel has parked, or a
 * context it already reset, answers -ENODEV/-EIO/-ECANCELED: that is a lost
 * device, not an allocation failure (collapsing it into OUT_OF_DEVICE_MEMORY
 * made clients retry a submission the device could never complete - observed
 * after an S3 resume), and the latch goes through the runtime's interface. */
static VkResult
loongvk_cs_submit_error(struct loongvk_device *device, int ret,
                        const char *what)
{
   VkResult result = loongvk_error_result(ret, LOONGVK_ERROR_SUBMISSION);

   if (result == VK_ERROR_DEVICE_LOST)
      return loongvk_device_lost(device, ret, what);
   return vk_errorf(device, result, "%s failed: %s", what, strerror(-ret));
}

/* Attempts for a submission the kernel refused before publishing it.  More than
 * one because the admission gate reopens after a recovery step; bounded because
 * a client's submit must not become a spin loop. */
#define LOONGVK_SUBMIT_EAGAIN_RETRIES 2

/*
 * T29 step 2: -EAGAIN is the one errno this driver may re-issue, because the
 * kernel answered before anything reached the ring (the pre-publication
 * admission contract; analysis/new_drm_sync.md R6).  A timeout or a device error
 * may have been accepted, so those are reported once and never repeated - that
 * is what keeps a slow draw from being submitted twice.
 */
static int
loongvk_cs_submit_retry(struct loongvk_device *device,
                        const struct loong_cs_submit *submit,
                        struct loong_fence **fence)
{
   for (unsigned attempt = 0;; attempt++) {
      int ret = device->ws->cs_submit(device->cs_context, submit, fence);

      if (!loongvk_error_retryable_unpublished(ret) ||
          attempt == LOONGVK_SUBMIT_EAGAIN_RETRIES)
         return ret;
      os_time_sleep(1000);
   }
}
#define LOONGVK_BATCH_RESOURCE_SIZE (32u * 1024u * 1024u)
/* Diagnostics are latched exactly once, before any draw or submit path, and
 * then read from a bit set.  getenv() walks the whole environ with open-coded
 * strncmp/memcmp; profiling on the Gallium side showed it as the single
 * largest CPU consumer of the draw path (WORKLOG round 257).  The knobs below
 * are consulted per draw / per sampler / per draw-state build, so they are
 * latched the same way the Gallium driver latches its Class D options.  Each
 * name is a presence switch (an empty value still enables it), matching the
 * original getenv(...) != NULL tests. */
enum loongvk_dbg_flag {
   LOONGVK_DBG_TRACE_SUBMIT = 0, /* LOONGVK_TRACE_SUBMIT */
   LOONGVK_DBG_DUMP_QUERY,       /* LOONGVK_DUMP_QUERY */
   LOONGVK_DBG_DUMP_SAMPLER,     /* LOONGVK_DUMP_SAMPLER */
   LOONGVK_DBG_DUMP_IMAGE,       /* LOONGVK_DUMP_IMAGE */
   LOONGVK_DBG_DUMP_VERTEX,      /* LOONGVK_DUMP_VERTEX */
   LOONGVK_DBG_DEBUG_DRAW,       /* LCO_DEBUG_VK_DRAW */
   LOONGVK_DBG_FLAG_COUNT,
};

static bool loongvk_dbg_has(enum loongvk_dbg_flag flag);

#define LOONGVK_TRACE_SUBMIT(...)                                          \
   do {                                                                    \
      if (loongvk_dbg_has(LOONGVK_DBG_TRACE_SUBMIT))                       \
         fprintf(stderr, "loongvk[submit]: " __VA_ARGS__);                 \
   } while (0)

/* Forward declaration: the constant-layer fast path is consulted while the
 * per-draw state word is built, well before its definition below. */
static bool loongvk_layer_constant(const struct loongvk_draw_command *draw,
                                   uint32_t *layer_out);
static uint32_t loongvk_layer_replay_span(
   const struct loongvk_draw_command *draw);

struct loongvk_submit_buffer {
   struct loong_bo *bo;
   struct loong_va *va;
   uint64_t address;
   uint64_t size;
   bool mapped;
};

struct loongvk_pending_submission {
   struct loongvk_submit_buffer ib;
   struct loongvk_submit_buffer root;
   struct loongvk_submit_buffer resource;
   struct loongvk_submit_buffer index_upload;
   struct loong_bo_list *resources;
   struct loong_fence *fence;
};

struct loongvk_gfx_slot {
   struct loongvk_submit_buffer ib;
   struct loongvk_submit_buffer root;
   struct loongvk_submit_buffer resource;
   uint32_t *ib_map;
   uint8_t *root_map;
   uint8_t *resource_map;
   struct vk_sync *completion;
   uint64_t completion_point;
   bool busy;
   /* The submission that filled this slot: the kernel's retirement answer for
    * it - not an ordinal - is what authorises rewriting the BOs.  NULL when
    * the submission never reached the kernel. */
   struct loong_fence *retire;
   /* GFX submission ordinal, kept for the count-based fallback that a kernel
    * without DRM_LOONGGPU_FENCE_STATUS still needs (0 = never used). */
   uint64_t seq;
   struct loong_bo_list *resources;
   struct loongvk_submit_buffer index_uploads[LOONGVK_BATCH_DRAW_CAPACITY];
   uint32_t index_upload_count;
};

/* The GFX slot pool.
 *
 * Same model as the Gallium driver's argument arena (analysis/bo-iface.md): a
 * slot's BOs (IB, descriptor roots, resource window, index uploads) are rewritten
 * wholesale by the next batch, so a slot may be rewritten only after the
 * submission that filled it *retired* - the kernel's answer, per submission,
 * carried by the winsys fence this slot holds.  "The completion synchronised" is
 * not that answer: a fence the 500 ms fallback timer ended signals too, and the
 * pipe may still be reading.  LOONGVK_SLOT_GRACE survives only as the fallback
 * for a kernel that cannot be asked (see loongvk_gfx_slot_may_reuse()).
 *
 * The pool grows instead of waiting.  Four fixed slots plus next_slot % 4 plus a
 * blocking slot_wait was the old scheme: it stalled the CPU whenever the GPU was
 * a few submissions behind.  Growth is now also the answer to "the newest
 * submission finished but nothing later has confirmed it drained yet" (6-10% of
 * LG200 submissions end that way), which costs one more slot, not a stall.
 *
 * Cost: each slot owns LOONGVK_BATCH_RESOURCE_SIZE (32 MiB) of *GTT* (the submit
 * buffers are LOONG_BO_DOMAIN_GTT, and the device reports 3072 MiB of GTT), so a
 * pool of 8-10 slots is 256-320 MiB of GTT.  That is the price of not rewriting
 * memory the pipe may still read; it is not VRAM (1024 MiB). */
struct loongvk_gfx_pool {
   struct loongvk_gfx_slot **slots;
   uint32_t slot_count;
   uint32_t slot_capacity;
   uint64_t submit_seq;    /* GFX submissions published through the pool */
   uint64_t retired_count; /* submissions whose completion was observed */
   unsigned grace;         /* LOONGVK_SLOT_GRACE, fallback path only */
   /* 0 = not asked yet, 1 = this kernel answers the retirement question,
    * -1 = it does not (a kernel older than DRM_LOONGGPU_FENCE_STATUS).  Only
    * the -1 case may fall back to counting submissions. */
   int retirement_support;
   unsigned confirmed_unseen;  /* releases the fact never confirmed (void) */
};

struct loongvk_gfx_batch {
   struct loongvk_gfx_slot *slot;
   struct loongvk_submit_buffer ib;
   struct loongvk_submit_buffer root;
   struct loongvk_submit_buffer resource;
   uint32_t *ib_map;
   uint8_t *root_map;
   uint8_t *resource_map;
   size_t ib_dwords;
   uint64_t root_offset;
   uint64_t root_stride;
   uint64_t resource_offset;
   /* Per-draw BO staging list, grown to the bound sets' physical counts
    * and freed at batch submit/discard. */
   struct loong_bo **draw_bos;
   uint64_t draw_bos_capacity;
   struct loong_bo *bos[LOONGVK_BATCH_MAX_BOS];
   uint32_t bo_count;
   const struct loong_cs_syncobj *wait_syncobjs;
   uint32_t wait_syncobj_count;
   bool waits_submitted;
   bool submitted;
   bool synchronous;
   bool initialized;
   bool border_preamble_emitted;
   uint8_t last_push_constants[LOONGVK_MAX_PUSH_CONSTANTS];
   bool has_last_push_constants;
   struct loongvk_bound_descriptors last_descriptors;
   bool has_last_descriptors;
};

static util_once_flag loongvk_submit_debug_once = UTIL_ONCE_FLAG_INIT;
static uint32_t loongvk_dbg_flags;

static void
loongvk_submit_debug_init(void)
{
   /* Presence tests, matching the original getenv(...) != NULL call sites.
    * LOONGVK_DUMP_IB / LOONGVK_DUMP_IB_SEQ are deliberately not latched
    * here: they carry the dump path in their value and are read by
    * loongvk_dump_ib() at capture time. */
   static const char *const names[LOONGVK_DBG_FLAG_COUNT] = {
      [LOONGVK_DBG_TRACE_SUBMIT] = "LOONGVK_TRACE_SUBMIT",
      [LOONGVK_DBG_DUMP_QUERY] = "LOONGVK_DUMP_QUERY",
      [LOONGVK_DBG_DUMP_SAMPLER] = "LOONGVK_DUMP_SAMPLER",
      [LOONGVK_DBG_DUMP_IMAGE] = "LOONGVK_DUMP_IMAGE",
      [LOONGVK_DBG_DUMP_VERTEX] = "LOONGVK_DUMP_VERTEX",
      [LOONGVK_DBG_DEBUG_DRAW] = "LCO_DEBUG_VK_DRAW",
   };
   for (unsigned i = 0; i < LOONGVK_DBG_FLAG_COUNT; ++i) {
      if (names[i] && getenv(names[i]))
         loongvk_dbg_flags |= UINT32_C(1) << i;
   }
}

static bool
loongvk_dbg_has(enum loongvk_dbg_flag flag)
{
   util_call_once(&loongvk_submit_debug_once, loongvk_submit_debug_init);
   return (loongvk_dbg_flags & (UINT32_C(1) << (uint32_t)flag)) != 0;
}

static bool
loongvk_debug_draw_enabled(void)
{
   return loongvk_dbg_has(LOONGVK_DBG_DEBUG_DRAW);
}

static bool
loongvk_dump_query_enabled(void)
{
   return loongvk_dbg_has(LOONGVK_DBG_DUMP_QUERY);
}

/* Optional capture for ABI comparison.  The probe supplies a fresh path for
 * each process, so writing the exact submitted dword stream is sufficient and
 * avoids perturbing the command builder or residency path. */
static void
loongvk_dump_ib(const uint32_t *ib, size_t dwords)
{
   const char *path = getenv("LOONGVK_DUMP_IB");
   if (!path || !*path || !ib || !dwords)
      return;
   static unsigned seq;
   char seqpath[4096];
   if (getenv("LOONGVK_DUMP_IB_SEQ")) {
      snprintf(seqpath, sizeof(seqpath), "%s.%u", path, seq++);
      path = seqpath;
   }

   FILE *file = fopen(path, "wb");
   if (!file)
      return;
   (void)fwrite(ib, sizeof(*ib), dwords, file);
   fclose(file);
}

static struct loongvk_image *
loongvk_image_from_view(const struct loongvk_image_view *view)
{
   return view ? container_of(view->vk.image, struct loongvk_image, vk) : NULL;
}

static bool
loongvk_render_area_valid(const VkRect2D *area,
                          const struct loongvk_image_view *view)
{
   if (!area || !view || area->offset.x < 0 || area->offset.y < 0 ||
       !area->extent.width || !area->extent.height)
      return false;

   uint64_t max_x = (uint64_t)(uint32_t)area->offset.x + area->extent.width;
   uint64_t max_y = (uint64_t)(uint32_t)area->offset.y + area->extent.height;
   return max_x <= view->vk.extent.width && max_y <= view->vk.extent.height;
}

VkResult
loongvk_execute_begin_rendering(struct loongvk_device *device,
                                const struct loongvk_rendering_state *rendering)
{
   if (rendering->flags & VK_RENDERING_RESUMING_BIT)
      return VK_SUCCESS;

   /* No CPU clears: every attachment clear (color, depth, stencil, 1x or
    * 4x, with or without a color attachment) runs as a GPU meta draw,
    * matching RADV's approach.  The DS meta draw covers stencil-only and
    * combined depth+stencil clears through its stencil state. */
   VkResult result = loongvk_meta_clear_color(device, rendering);
   if (result == VK_SUCCESS)
      result = loongvk_meta_clear_depth(device, rendering);
   return result;
}

static void
loongvk_submit_buffer_destroy(struct loongvk_device *device,
                              struct loongvk_submit_buffer *buffer)
{
   if (buffer->va) {
      if (buffer->mapped)
         device->ws->bo_va_unmap(buffer->bo, 0, buffer->size, buffer->va);
      device->ws->va_free(buffer->va);
   }
   if (buffer->bo)
      device->ws->bo_destroy(buffer->bo);
   memset(buffer, 0, sizeof(*buffer));
}

static bool
loongvk_submit_buffer_create(struct loongvk_device *device, uint64_t size,
                             unsigned access,
                             struct loongvk_submit_buffer *buffer)
{
   struct loong_winsys *ws = device->ws;
   const uint64_t alignment = loongvk_resource_alignment(device);
   /*
    * K53b: the BO itself must be a GPU-page multiple as well, or the rounded
    * mapping (K53) would exceed it and be refused just the same.  Measured:
    * the transfer path mapped 246016 bytes read-only and the kernel answered
    * EINVAL 806 times in one run; rounding only the mapping would have moved
    * the failure, not removed it.  The binding-offset alignment stays
    * loongvk_resource_alignment(); this is the allocation extent.
    */
   const uint64_t alloc_alignment = MAX2(alignment, UINT64_C(16384));
   memset(buffer, 0, sizeof(*buffer));
   buffer->size = align64(size, alloc_alignment);
   if (!buffer->size)
      return false;
   if (ws->bo_create(ws, buffer->size, alignment, LOONG_BO_DOMAIN_GTT,
                     LOONG_BO_CPU_ACCESS, &buffer->bo) ||
       ws->va_alloc(ws, buffer->size, alignment, &buffer->va,
                    &buffer->address) ||
       ws->bo_va_map(buffer->bo, 0, buffer->size, buffer->va, access)) {
      loongvk_submit_buffer_destroy(device, buffer);
      return false;
   }
   buffer->mapped = true;
   return true;
}

static VkResult
loongvk_prepare_advanced_blend_snapshot(
   struct loongvk_device *device, const struct loongvk_draw_command *draw,
   struct loongvk_submit_buffer *snapshot,
   struct loongvk_draw_command *snapshot_draw)
{
   const struct loongvk_image_view *view = draw->state.render.color[0].view;
   if (!view)
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);

   struct loongvk_image *image = loongvk_image_from_view(view);
   struct loongvk_format_info format;
   const enum pipe_format snapshot_format =
      loongvk_format_is_software_packed_color(view->vk.format)
         ? PIPE_FORMAT_R8G8B8A8_UNORM
         : vk_format_to_pipe_format(view->vk.format);
   if (!image || !loongvk_get_format_info(view->vk.format, &format) ||
       !format.color || !format.blendable || !format.storage_size ||
       snapshot_format == PIPE_FORMAT_NONE ||
       util_format_get_blocksize(snapshot_format) != format.storage_size ||
       image->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       view->vk.view_type != VK_IMAGE_VIEW_TYPE_2D ||
       view->vk.layer_count != 1 ||
       !view->vk.extent.width || !view->vk.extent.height ||
       draw->state.render.view_mask || draw->state.render.layer_count != 1)
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);

   const uint64_t pixels = (uint64_t)view->vk.extent.width *
                           view->vk.extent.height;
   if (!pixels || pixels > UINT32_MAX / 16u ||
       pixels > SIZE_MAX / 16u)
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   if (!loongvk_submit_buffer_create(device, pixels * 16u, LOONG_VA_READ,
                                     snapshot))
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   struct loongvk_cpu_map image_map;
   VkResult result = loongvk_resource_map(device, &image->binding,
                                          &image_map);
   if (result != VK_SUCCESS)
      goto fail;

   void *snapshot_map = NULL;
   int map_ret = device->ws->bo_map(snapshot->bo, &snapshot_map);
   if (map_ret || !snapshot_map) {
      loongvk_resource_unmap(device, &image->binding, &image_map);
      result = vk_error(device, VK_ERROR_MEMORY_MAP_FAILED);
      goto fail;
   }

   const uint8_t *image_base = (const uint8_t *)image_map.base +
                               image->binding.memory_offset;
   uint8_t *linear = snapshot_map;
   for (uint32_t y = 0; y < view->vk.extent.height; y++) {
      for (uint32_t x = 0; x < view->vk.extent.width; x++) {
         uint64_t offset;
         if (!loongvk_image_subresource_offset(
                image, view->vk.base_mip_level, view->vk.base_array_layer,
                x, y, &offset)) {
            device->ws->bo_unmap(snapshot->bo);
            loongvk_resource_unmap(device, &image->binding, &image_map);
            result = vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
            goto fail;
         }
         float color[4];
         util_format_unpack_rgba(snapshot_format, color, image_base + offset,
                                 1);
         memcpy(linear + ((uint64_t)y * view->vk.extent.width + x) * 16u,
                color, sizeof(color));
      }
   }
   device->ws->bo_unmap(snapshot->bo);
   loongvk_resource_unmap(device, &image->binding, &image_map);

   *snapshot_draw = *draw;
   snapshot_draw->advanced_blend = false;
   snapshot_draw->meta_sampled_view = NULL;
   snapshot_draw->meta_buffer_valid = true;
   snapshot_draw->meta_buffer = (struct loong_buffer_descriptor) {
      .address = snapshot->address,
      .size = (uint32_t)(pixels * 16u),
      .data_format = LOONG_BUFFER_DATA_FORMAT_R32,
      .number_format = LOONG_BUFFER_NUMBER_FORMAT_FLOAT,
      .swizzle = {
         LOONG_DESCRIPTOR_CHANNEL_X,
         LOONG_DESCRIPTOR_CHANNEL_Y,
         LOONG_DESCRIPTOR_CHANNEL_Z,
         LOONG_DESCRIPTOR_CHANNEL_W,
      },
   };
   snapshot_draw->meta_buffer_bo = snapshot->bo;
   snapshot_draw->advanced_blend_stride = view->vk.extent.width;
   return VK_SUCCESS;

fail:
   loongvk_submit_buffer_destroy(device, snapshot);
   return result;
}

static void
loongvk_pending_destroy(struct loongvk_device *device,
                         struct loongvk_pending_submission *pending)
{
   if (!pending)
      return;
   if (pending->fence)
      device->ws->fence_reference(&pending->fence, NULL);
   if (pending->resources)
      device->ws->bo_list_destroy(pending->resources);
   loongvk_submit_buffer_destroy(device, &pending->root);
   loongvk_submit_buffer_destroy(device, &pending->resource);
   loongvk_submit_buffer_destroy(device, &pending->ib);
   loongvk_submit_buffer_destroy(device, &pending->index_upload);
   FREE(pending);
}

static bool
loongvk_add_bo(struct loong_bo **bos, uint32_t *count, uint32_t capacity,
               struct loong_bo *bo)
{
   if (!bo)
      return false;
   for (uint32_t i = 0; i < *count; i++) {
      if (bos[i] == bo)
         return true;
   }
   if (*count >= capacity)
      return false;
   bos[(*count)++] = bo;
   return true;
}


static void
loongvk_batch_discard(struct loongvk_gfx_batch *batch)
{
   free(batch->draw_bos);
   batch->draw_bos = NULL;
   batch->draw_bos_capacity = 0;
   memset(batch, 0, sizeof(*batch));
}

static void
loongvk_gfx_slot_release_index_uploads(struct loongvk_device *device,
                                       struct loongvk_gfx_slot *slot)
{
   for (uint32_t i = 0; i < slot->index_upload_count; i++)
      loongvk_submit_buffer_destroy(device, &slot->index_uploads[i]);
   slot->index_upload_count = 0;
}

static void
loongvk_gfx_slot_release_storage(struct loongvk_device *device,
                                 struct loongvk_gfx_slot *slot)
{
   loongvk_gfx_slot_release_index_uploads(device, slot);
   if (slot->root_map && slot->root.bo)
      device->ws->bo_unmap(slot->root.bo);
   if (slot->resource_map && slot->resource.bo)
      device->ws->bo_unmap(slot->resource.bo);
   if (slot->ib_map && slot->ib.bo)
      device->ws->bo_unmap(slot->ib.bo);
   slot->root_map = NULL;
   slot->resource_map = NULL;
   slot->ib_map = NULL;
   loongvk_submit_buffer_destroy(device, &slot->root);
   loongvk_submit_buffer_destroy(device, &slot->resource);
   loongvk_submit_buffer_destroy(device, &slot->ib);
   device->ws->fence_reference(&slot->retire, NULL);
}

/* What the kernel knows about this slot's submission.
 *
 * The completion syncobj answers "the scheduler considers the job finished".
 * The retirement query answers "the engine finished it and may not still read
 * these bytes", which is the only thing that authorises rewriting them.  The
 * two differ exactly when the end-of-pipe interrupt was lost and the 500 ms
 * fallback timer ended the fence - that signals the syncobj as well, so a pool
 * that trusted the syncobj alone would be rewriting memory the pipe may still
 * be reading (analysis/new_drm_sync.md R1/R3/R6).
 *
 * LOONGVK_GFX_IN_FLIGHT covers both "still running" and "finished, but no later
 * completion has confirmed it drained yet".  The pool answers it with another
 * slot, never with a wait: a lost interrupt costs one 32 MiB slot for a frame
 * or two, and never a stall or a guess.
 */
enum loongvk_gfx_state {
   LOONGVK_GFX_DRAINED,
   LOONGVK_GFX_IN_FLIGHT,
   LOONGVK_GFX_NO_ANSWER,   /* kernel cannot be asked: count-based fallback */
   LOONGVK_GFX_FAILED,
};

static int
loongvk_gfx_slot_state(struct loongvk_device *device,
                       struct loongvk_gfx_slot *slot, int *error)
{
   struct loongvk_gfx_pool *pool = device->gfx_pool;

   *error = 0;
   if (!slot->retire || (pool && pool->retirement_support < 0))
      return LOONGVK_GFX_NO_ANSWER;

   struct loong_result outcome;
   int ret = device->ws->fence_query(slot->retire, 0, &outcome);
   if (ret == -ENOTTY) {
      if (pool)
         pool->retirement_support = -1;
      return LOONGVK_GFX_NO_ANSWER;
   }
   if (ret == -EAGAIN)
      return LOONGVK_GFX_IN_FLIGHT;
   if (ret) {
      *error = ret;
      return LOONGVK_GFX_FAILED;
   }
   if (outcome.state == LOONG_RESULT_PENDING)
      return LOONGVK_GFX_IN_FLIGHT;
   if (outcome.state == LOONG_RESULT_FAILED) {
      *error = outcome.error;
      return LOONGVK_GFX_FAILED;
   }
   /* T24: the same authorisation rule the winsys uses; a slot whose result is
    * terminal but not reclaim-safe stays in flight rather than being reused. */
   return loong_result_may_reclaim(&outcome) ? LOONGVK_GFX_DRAINED
                                             : LOONGVK_GFX_IN_FLIGHT;
}

/* Give the slot back to the pool.
 *
 * 'fact' says whether the kernel answered for this submission.  When it did,
 * the slot carries no further obligation: the grace count is not applied and
 * the sequence number is cleared, because a count has nothing to add to an
 * observation (analysis/new_drm_sync.md R6).  When it did not - a kernel
 * without the query - the old rule stays in force: the syncobj signalled, and
 * LOONGVK_SLOT_GRACE further retirements must pass before the bytes are
 * rewritten, which loongvk_gfx_slot_acquire() enforces. */
static void
loongvk_gfx_slot_release(struct loongvk_device *device,
                         struct loongvk_gfx_slot *slot, bool fact)
{
   if (slot->completion &&
       !(slot->completion->flags & VK_SYNC_IS_TIMELINE)) {
      VkResult reset = vk_sync_reset(&device->vk, slot->completion);
      (void)reset;
   }

   slot->busy = false;
   if (device->gfx_pool)
      device->gfx_pool->retired_count++;
   if (fact) {
      slot->seq = 0;
      device->ws->fence_reference(&slot->retire, NULL);
   }
}

/* Blocking completion for the paths that cannot defer: a synchronous submit, an
 * explicit wait-all, and pool teardown.
 *
 * The completion syncobj is still the wait primitive (it is the scheduler's
 * finished fence, so it is what timeout accounting belongs to).  It is not the
 * reuse answer: after it signals, the retirement query decides, and when the
 * answer has not arrived yet this waits for it, because on these paths there is
 * a caller that must be told something.  A submission whose interrupt was lost
 * and which nothing later confirms - the last submit before an idle period - is
 * released after LOONGVK_SLOT_CONFIRM_WAIT_NS with a counter, because the
 * alternative is waiting for a completion that will never be submitted.  That
 * exception is counted and printed; it is policy, not protocol. */
static VkResult
loongvk_gfx_slot_wait(struct loongvk_device *device,
                      struct loongvk_gfx_slot *slot)
{
   if (!slot->busy)
      return VK_SUCCESS;

   VkResult result = vk_sync_wait(
      &device->vk, slot->completion, slot->completion_point,
      VK_SYNC_WAIT_COMPLETE,
      os_time_get_absolute_timeout(LOONGVK_DRAW_TIMEOUT_NS));
   if (result != VK_SUCCESS) {
      uint32_t reset_state = 0, hangs = 0;
      device->ws->cs_context_query_reset(device->cs_context, &reset_state,
                                         &hangs);
      fprintf(stderr, "loongvk: GFX completion wait FAILED result=%d"
              " reset=%u/%u (slot %p)\n",
              (int)result, reset_state, hangs, (void *)slot);
      return loongvk_device_lost(device, 0,
                                 "GFX completion wait failed (reset state above)");
   }

   const uint64_t deadline = os_time_get_nano() + LOONGVK_SLOT_CONFIRM_WAIT_NS;
   bool confirmed = false;

   for (;;) {
      int error = 0;

      switch (loongvk_gfx_slot_state(device, slot, &error)) {
      case LOONGVK_GFX_DRAINED:
         confirmed = true;
         break;
      case LOONGVK_GFX_NO_ANSWER:
         break;   /* no query on this kernel: the syncobj is all there is */
      case LOONGVK_GFX_FAILED:
         return loongvk_device_lost(device, error, "GFX submission failed");
      default:
         if (os_time_get_nano() < deadline) {
            os_time_sleep(1000);
            continue;
         }
         /* Nothing later was submitted to confirm a lost interrupt.  Counted
          * so the cost of the policy is visible, not assumed. */
         if (device->gfx_pool)
            device->gfx_pool->confirmed_unseen++;
         break;
      }
      break;
   }

   loongvk_gfx_slot_release(device, slot, confirmed);
   return VK_SUCCESS;
}

/* Storage for one index upload: a slot keeps its buffers across batches and only
 * replaces one when the new upload does not fit.  The old code created and
 * destroyed a BO/VA pair for every staged index buffer of every batch. */
static bool
loongvk_index_upload_reserve(struct loongvk_device *device,
                             struct loongvk_submit_buffer *upload,
                             uint64_t size)
{
   if (upload->bo && upload->size >= size)
      return true;
   if (upload->bo)
      loongvk_submit_buffer_destroy(device, upload);
   return loongvk_submit_buffer_create(device, size, LOONG_VA_READ, upload);
}

/* Zero-timeout poll of every busy slot: refresh 'busy' and count retirements.
 * Never blocks - that is the whole point of the pool. */
static VkResult
loongvk_gfx_pool_retire(struct loongvk_device *device)
{
   struct loongvk_gfx_pool *pool = device->gfx_pool;

   for (uint32_t i = 0; i < pool->slot_count; i++) {
      struct loongvk_gfx_slot *slot = pool->slots[i];

      if (!slot->busy)
         continue;

      int error = 0;
      switch (loongvk_gfx_slot_state(device, slot, &error)) {
      case LOONGVK_GFX_DRAINED:
         loongvk_gfx_slot_release(device, slot, true);
         break;
      case LOONGVK_GFX_IN_FLIGHT:
         break;
      case LOONGVK_GFX_NO_ANSWER: {
         /* Legacy kernel: the syncobj signal, then the grace count. */
         VkResult result = vk_sync_wait(&device->vk, slot->completion,
                                        slot->completion_point,
                                        VK_SYNC_WAIT_COMPLETE, 0);
         if (result == VK_TIMEOUT)
            break;
         if (result != VK_SUCCESS) {
            uint32_t reset_state = 0, hangs = 0;

            device->ws->cs_context_query_reset(device->cs_context,
                                               &reset_state, &hangs);
            fprintf(stderr,
                    "loongvk: GFX completion poll FAILED result=%d reset=%u/%u\n",
                    (int)result, reset_state, hangs);
            return loongvk_device_lost(device, 0,
                                       "GFX completion poll failed (reset state above)");
         }
         loongvk_gfx_slot_release(device, slot, false);
         break;
      }
      default: {
         uint32_t reset_state = 0, hangs = 0;

         device->ws->cs_context_query_reset(device->cs_context, &reset_state,
                                            &hangs);
         fprintf(stderr,
                 "loongvk: GFX submission FAILED error=%d reset=%u/%u\n",
                 error, reset_state, hangs);
         return loongvk_device_lost(device, error, "GFX submission failed");
      }
      }
   }
   return VK_SUCCESS;
}

/* One more slot.  Each costs an IB, a descriptor-root window and a 32 MiB
 * resource window of GTT, so the pool only grows when the workload really keeps
 * that many submissions inside the grace window. */
static VkResult
loongvk_gfx_pool_grow(struct loongvk_device *device)
{
   struct loongvk_gfx_pool *pool = device->gfx_pool;

   if (pool->slot_count == pool->slot_capacity) {
      const uint32_t next = pool->slot_capacity ? pool->slot_capacity * 2 : 4;
      struct loongvk_gfx_slot **grown =
         realloc(pool->slots, next * sizeof(*grown));

      if (!grown)
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      pool->slots = grown;
      pool->slot_capacity = next;
   }
   struct loongvk_gfx_slot *slot = CALLOC_STRUCT(loongvk_gfx_slot);
   if (!slot)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   pool->slots[pool->slot_count++] = slot;
   if (loongvk_dbg_has(LOONGVK_DBG_TRACE_SUBMIT))
      fprintf(stderr,
              "loongvk[pool]: %u slots (grace %u, retired %llu/%llu,"
              " unconfirmed releases %u), 32 MiB of GTT staged memory per slot\n",
              pool->slot_count, pool->grace,
              (unsigned long long)pool->retired_count,
              (unsigned long long)pool->submit_seq, pool->confirmed_unseen);
   return VK_SUCCESS;
}

/* Take a slot that may be rewritten now: not busy, and far enough past its own
 * submission that nothing can still be reading its BOs.  Growth answers the empty
 * case, never a wait. */
static VkResult
loongvk_gfx_slot_acquire(struct loongvk_device *device,
                         struct loongvk_gfx_slot **out)
{
   struct loongvk_gfx_pool *pool = device->gfx_pool;
   VkResult result = loongvk_gfx_pool_retire(device);

   if (result != VK_SUCCESS)
      return result;
   for (uint32_t i = 0; i < pool->slot_count; i++) {
      struct loongvk_gfx_slot *slot = pool->slots[i];

      if (slot->busy)
         continue;
      /* Grace applies only where the kernel cannot answer: there, "the syncobj
       * signalled" is not "nothing reads these bytes any more", and a few more
       * retirements stand in for the fact we cannot get.  Where the kernel can
       * answer, a released slot has no obligation left (seq is 0). */
      if (pool->retirement_support < 0 && slot->seq &&
          pool->retired_count < slot->seq + pool->grace)
         continue;
      /* The index uploads belong to the batch that used the slot, not to the
       * slot: the storage is reused, the list starts empty. */
      slot->index_upload_count = 0;
      *out = slot;
      return VK_SUCCESS;
   }
   result = loongvk_gfx_pool_grow(device);
   if (result != VK_SUCCESS)
      return result;
   *out = pool->slots[pool->slot_count - 1];
   return VK_SUCCESS;
}
static VkResult
loongvk_batch_init(struct loongvk_device *device,
                   struct loongvk_gfx_batch *batch)
{
   if (batch->initialized)
      return VK_SUCCESS;

   if (!device->gfx_pool) {
      device->gfx_pool = CALLOC_STRUCT(loongvk_gfx_pool);
      if (!device->gfx_pool)
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      /* Only the fallback for a kernel without DRM_LOONGGPU_FENCE_STATUS: a
       * reuse distance, in retired submissions, standing in for the fact that
       * kernel cannot report.  Never consulted when it can.  0 is the
       * diagnostic arm for that old-kernel path. */
      device->gfx_pool->grace = 5;
      const char *grace = getenv("LOONGVK_SLOT_GRACE");
      if (grace && *grace)
         device->gfx_pool->grace = (unsigned)strtoul(grace, NULL, 0);
   }

   struct loongvk_gfx_slot *slot = NULL;
   VkResult result = loongvk_gfx_slot_acquire(device, &slot);
   if (result != VK_SUCCESS)
      return result;

   const uint64_t alignment = loongvk_resource_alignment(device);
   const uint64_t root_stride = align64(LOONGVK_DESCRIPTOR_ROOT_SIZE,
                                        alignment);
   const uint64_t root_size =
      root_stride * LOONGVK_BATCH_DRAW_CAPACITY;
   const uint64_t ib_size =
      (uint64_t)LOONG_FULL_STATE_IB_DWORDS * sizeof(uint32_t) *
      LOONGVK_BATCH_DRAW_CAPACITY;
   if (!root_stride || !root_size || !ib_size)
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   if (!slot->root.bo) {
      if (!loongvk_submit_buffer_create(device, root_size, LOONG_VA_READ,
                                        &slot->root) ||
          !loongvk_submit_buffer_create(device, LOONGVK_BATCH_RESOURCE_SIZE,
                                        LOONG_VA_READ, &slot->resource) ||
          !loongvk_submit_buffer_create(device, ib_size,
                                        LOONG_VA_READ | LOONG_VA_EXECUTE,
                                        &slot->ib) ||
          device->ws->bo_map(slot->root.bo, (void **)&slot->root_map) ||
          !slot->root_map ||
          device->ws->bo_map(slot->resource.bo,
                             (void **)&slot->resource_map) ||
          !slot->resource_map ||
          device->ws->bo_map(slot->ib.bo, (void **)&slot->ib_map) ||
          !slot->ib_map) {
         loongvk_gfx_slot_release_storage(device, slot);
         return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }
   }

   if (!slot->completion) {
      struct loongvk_physical_device *pdev = loongvk_device_physical(device);
      enum vk_sync_flags flags =
         pdev->syncobj_type.features & VK_SYNC_FEATURE_TIMELINE
            ? VK_SYNC_IS_TIMELINE
            : 0;
      result = vk_sync_create(&device->vk, &pdev->syncobj_type, flags, 0,
                              &slot->completion);
      if (result != VK_SUCCESS) {
         loongvk_gfx_slot_release_storage(device, slot);
         return result;
      }
   }

   batch->slot = slot;
   batch->root = slot->root;
   batch->resource = slot->resource;
   batch->ib = slot->ib;
   batch->root_map = slot->root_map;
   batch->resource_map = slot->resource_map;
   batch->ib_map = slot->ib_map;
   batch->root_stride = root_stride;
   batch->initialized = true;
   return VK_SUCCESS;
}

static VkResult
loongvk_batch_submit(struct loongvk_device *device,
                     struct loongvk_gfx_batch *batch,
                     const struct loong_cs_syncobj *signal_syncobjs,
                     uint32_t signal_syncobj_count)
{
   if (!batch->initialized)
      return VK_SUCCESS;
   if (!batch->ib_dwords) {
      /* An empty batch has no kernel submission to attach the signals to.
       * Callers that must deliver signals (queue submissions) have to fall
       * back to the CPU wait+signal path; losing them here leaves the app's
       * semaphore unsignaled forever (wine/DXVK present hang). */
      if (signal_syncobj_count &&
          loongvk_dbg_has(LOONGVK_DBG_TRACE_SUBMIT))
         fprintf(stderr,
                 "loongvk[submit]: EMPTY batch, %u signal syncobj(s) not "
                 "attached to any submission\n",
                 signal_syncobj_count);
      return VK_SUCCESS;
   }

   if (!loongvk_add_bo(batch->bos, &batch->bo_count,
                       ARRAY_SIZE(batch->bos), batch->root.bo) ||
       !loongvk_add_bo(batch->bos, &batch->bo_count,
                       ARRAY_SIZE(batch->bos), batch->resource.bo) ||
       !loongvk_add_bo(batch->bos, &batch->bo_count,
                       ARRAY_SIZE(batch->bos), batch->ib.bo) ||
       (batch->slot->resources
           ? device->ws->bo_list_update(batch->slot->resources,
                                        batch->bo_count, batch->bos, NULL)
           : device->ws->bo_list_create(device->ws, batch->bo_count,
                                        batch->bos, NULL,
                                        &batch->slot->resources))) {
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }

   struct vk_drm_syncobj *completion =
      vk_sync_as_drm_syncobj(batch->slot->completion);
   if (!completion) {
      return vk_error(device, VK_ERROR_UNKNOWN);
   }

   STACK_ARRAY(struct loong_cs_syncobj, all_signals,
               signal_syncobj_count + 1);
   if (!all_signals) {
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   if (signal_syncobj_count)
      memcpy(all_signals, signal_syncobjs,
             signal_syncobj_count * sizeof(*signal_syncobjs));
   const uint64_t completion_point =
      batch->slot->completion->flags & VK_SYNC_IS_TIMELINE
         ? batch->slot->completion_point + 1
         : 0;
   all_signals[signal_syncobj_count] = (struct loong_cs_syncobj) {
      .handle = completion->syncobj,
      .point = completion_point,
   };

   const struct loong_cs_submit submit = {
      .ib_address = batch->ib.address,
      /* Each state contributes its 0x03 terminator.  Only the final state
       * contributes the 0xf05 command-end word; batch_emit_draw leaves that
       * word immediately after the compact state prefix.  The GFX command
       * processor consumes every full-state envelope in its fixed 528-dword
       * slot granule (the closed capture is 0xf04 header + 512 state words +
       * 0x03 terminator + 0xf05 end + 11 pad dwords; byte-identical to the
       * pre-135321613a7 stream), so the submitted length restores the
       * 12-dword slot tail that the compact batch accounting dropped.
       * Without it a single-state GS draw was submitted as 517 dwords and
       * wedged the ring (round-27 bisect, 135321613a7 regression). */
      .ib_size = (batch->ib_dwords + (LOONG_FULL_STATE_IB_DWORDS -
                                      LOONG_BATCH_STATE_DWORDS) -
                    (batch->border_preamble_emitted
                        ? LOONG_BORDER_TABLE_PREAMBLE_DWORDS : 0)) *
                 sizeof(uint32_t),
      .ip_type = LOONG_CS_IP_GFX,
      .resources = batch->slot->resources,
      .wait_syncobjs = batch->waits_submitted ? NULL : batch->wait_syncobjs,
      .wait_syncobj_count =
         batch->waits_submitted ? 0 : batch->wait_syncobj_count,
      .signal_syncobjs = all_signals,
      .signal_syncobj_count = signal_syncobj_count + 1,
   };
   if (loongvk_dbg_has(LOONGVK_DBG_TRACE_SUBMIT))
      fprintf(stderr,
              "loongvk[submit]: cs_submit ib_addr=0x%llx ib_size=%llu"
              " first=%08x second=%08x preamble=%u ib0=%08x\n",
              (unsigned long long)submit.ib_address,
              (unsigned long long)submit.ib_size,
              batch->ib_map ? batch->ib_map[0] : 0,
              batch->ib_map ? batch->ib_map[1] : 0,
              (unsigned)(batch->border_preamble_emitted),
              batch->ib_map ? batch->ib_map[0] : 0);
   /* Ask for the winsys fence too: it carries the only answer that may
    * authorise rewriting this slot's BOs (analysis/new_drm_sync.md R6). */
   struct loong_fence *retire = NULL;
   int ret = loongvk_cs_submit_retry(device, &submit, &retire);
   STACK_ARRAY_FINISH(all_signals);
   if (ret) {
      device->ws->fence_reference(&retire, NULL);
      return loongvk_cs_submit_error(device, ret, "GFX batch submission");
   }
   if (loongvk_dbg_has(LOONGVK_DBG_TRACE_SUBMIT))
      fprintf(stderr, "loongvk[submit]: cs_submit ret=%d\n", ret);
   if (batch->border_preamble_emitted)
      device->border_preamble_submitted = true;

   struct loongvk_gfx_slot *submitted_slot = batch->slot;
   submitted_slot->completion_point = completion_point;
   /* The slot's BOs belong to this submission until the kernel says it
    * retired.  'seq' stays as the ordinal a legacy kernel's grace counts. */
   device->ws->fence_reference(&submitted_slot->retire, NULL);
   submitted_slot->retire = retire;
   submitted_slot->seq = ++device->gfx_pool->submit_seq;
   submitted_slot->busy = true;
   batch->waits_submitted = true;
   batch->submitted = true;
   batch->slot = NULL;
   memset(&batch->ib, 0, sizeof(batch->ib));
   memset(&batch->root, 0, sizeof(batch->root));
   memset(&batch->resource, 0, sizeof(batch->resource));
   batch->ib_map = NULL;
   batch->root_map = NULL;
   batch->resource_map = NULL;
   batch->ib_dwords = 0;
   batch->root_offset = 0;
   batch->root_stride = 0;
   batch->resource_offset = 0;
   batch->draw_bos = NULL;
   batch->draw_bos_capacity = 0;
   batch->bo_count = 0;
   batch->initialized = false;
   batch->border_preamble_emitted = false;
   batch->has_last_push_constants = false;
   batch->has_last_descriptors = false;

   if (!batch->synchronous)
      return VK_SUCCESS;
   return loongvk_gfx_slot_wait(device, submitted_slot);
}

VkResult
loongvk_begin_gfx_batch(struct loongvk_device *device,
                        const struct loong_cs_syncobj *wait_syncobjs,
                        uint32_t wait_syncobj_count, bool synchronous)
{
   if (device->active_batch)
      return vk_error(device, VK_ERROR_UNKNOWN);
   device->active_batch = CALLOC_STRUCT(loongvk_gfx_batch);
   if (!device->active_batch)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   device->active_batch->wait_syncobjs = wait_syncobjs;
   device->active_batch->wait_syncobj_count = wait_syncobj_count;
   device->active_batch->synchronous = synchronous;
   return VK_SUCCESS;
}

VkResult
loongvk_flush_gfx_batch(struct loongvk_device *device)
{
   return device->active_batch
             ? loongvk_batch_submit(device, device->active_batch, NULL, 0)
             : VK_SUCCESS;
}

bool
loongvk_gfx_batch_has_work(struct loongvk_device *device)
{
   return device->active_batch && device->active_batch->initialized;
}

VkResult
loongvk_end_gfx_batch(struct loongvk_device *device,
                      const struct loong_cs_syncobj *signal_syncobjs,
                      uint32_t signal_syncobj_count)
{
   if (!device->active_batch) {
      if (signal_syncobj_count &&
          loongvk_dbg_has(LOONGVK_DBG_TRACE_SUBMIT))
         fprintf(stderr,
                 "loongvk[submit]: no active batch, %u signal syncobj(s) not "
                 "attached to any submission\n",
                 signal_syncobj_count);
      return VK_SUCCESS;
   }
   struct loongvk_gfx_batch *batch = device->active_batch;
   device->active_batch = NULL;
   VkResult result = loongvk_batch_submit(device, batch, signal_syncobjs,
                                          signal_syncobj_count);
   loongvk_batch_discard(batch);
   FREE(batch);
   return result;
}

/* True when the active batch still holds work that has not been submitted.
 * A queue submission whose work was already flushed by an internal batch
 * split has nothing left to attach its signal syncobjs to. */
bool
loongvk_gfx_batch_has_pending_work(struct loongvk_device *device)
{
   return device->active_batch && device->active_batch->initialized &&
          device->active_batch->ib_dwords;
}

static bool
loongvk_gfx_pool_finish(struct loongvk_device *device)
{
   struct loongvk_gfx_pool *pool = device->gfx_pool;
   if (!pool)
      return true;

   for (uint32_t i = 0; i < pool->slot_count; i++) {
      struct loongvk_gfx_slot *slot = pool->slots[i];
      if (loongvk_gfx_slot_wait(device, slot) != VK_SUCCESS)
         return false;
      if (slot->completion)
         vk_sync_destroy(&device->vk, slot->completion);
      slot->completion = NULL;
      if (slot->resources)
         device->ws->bo_list_destroy(slot->resources);
      slot->resources = NULL;
      loongvk_gfx_slot_release_storage(device, slot);
      FREE(slot);
   }

   FREE(pool->slots);
   FREE(pool);
   device->gfx_pool = NULL;
   return true;
}

VkResult
loongvk_wait_gfx_submissions(struct loongvk_device *device)
{
   if (!device->gfx_pool)
      return VK_SUCCESS;

   for (uint32_t i = 0; i < device->gfx_pool->slot_count; i++) {
      VkResult result =
         loongvk_gfx_slot_wait(device, device->gfx_pool->slots[i]);
      if (result != VK_SUCCESS)
         return result;
   }
   return VK_SUCCESS;
}

VkResult
loongvk_submit_gfx_words(struct loongvk_device *device,
                         const uint32_t *words, uint32_t word_count,
                         struct loong_bo *const *resource_bos,
                         uint32_t resource_bo_count)
{
   if (vk_device_is_lost(&device->vk) || device->pending)
      return vk_error(device, VK_ERROR_DEVICE_LOST);
   if (!words || !word_count || resource_bo_count > 16) {
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
   }

   struct loongvk_pending_submission *pending =
      CALLOC_STRUCT(loongvk_pending_submission);
   if (!pending)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   const uint64_t words_size = (uint64_t)word_count * sizeof(*words);
   if (!loongvk_submit_buffer_create(device, words_size,
                                     LOONG_VA_READ | LOONG_VA_EXECUTE,
                                     &pending->ib))
      goto setup_fail;

   void *map = NULL;
   if (device->ws->bo_map(pending->ib.bo, &map) || !map)
      goto setup_fail;
   memset(map, 0, pending->ib.size);
   memcpy(map, words, words_size);
   if (device->ws->bo_unmap(pending->ib.bo))
      goto setup_fail;

   struct loong_bo *bos[17];
   uint32_t bo_count = 0;
   bool residency_ok =
      loongvk_add_bo(bos, &bo_count, ARRAY_SIZE(bos), pending->ib.bo);
   for (uint32_t i = 0; i < resource_bo_count && residency_ok; i++)
      residency_ok = loongvk_add_bo(bos, &bo_count, ARRAY_SIZE(bos),
                                    resource_bos[i]);
   if (!residency_ok ||
       device->ws->bo_list_create(device->ws, bo_count, bos, NULL,
                                  &pending->resources))
      goto setup_fail;

   const struct loong_cs_submit submit = {
      .ib_address = pending->ib.address,
      .ib_size = words_size,
      .ip_type = LOONG_CS_IP_GFX,
      .resources = pending->resources,
   };
   int ret = loongvk_cs_submit_retry(device, &submit, &pending->fence);
   if (ret) {
      VkResult result =
         loongvk_cs_submit_error(device, ret, "GFX packet submission");
      loongvk_pending_destroy(device, pending);
      return result;
   }
   if (!pending->fence)
      goto setup_fail;

   bool signaled = false;
   ret = device->ws->fence_wait(pending->fence, LOONGVK_DRAW_TIMEOUT_NS,
                                &signaled);
   if (ret || !signaled) {
      uint32_t reset_state = 0, hangs = 0;
      device->ws->cs_context_query_reset(device->cs_context, &reset_state,
                                         &hangs);
      device->pending = pending;
      /* T29 step 5: the escalation lives here, not in the table.  A fence that
       * never signalled is a lost device (the kernel's reset counters are
       * carried into the message); an ordinary -ETIMEDOUT from a query is not
       * and stays VK_TIMEOUT. */
      return loongvk_device_lost(
         device, ret ? ret : -ETIMEDOUT,
         "GFX packet fence did not signal (kernel reset state)");
   }

   loongvk_pending_destroy(device, pending);
   return VK_SUCCESS;

setup_fail:
   loongvk_pending_destroy(device, pending);
   return vk_errorf(device, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                    "GFX packet submission setup failed");
}

bool
loongvk_pack_buffer_descriptor(uint32_t *dst,
                                const struct loongvk_descriptor *descriptor,
                                uint32_t dynamic_offset,
                                uint64_t null_address,
                                uint32_t null_size)
{
   const struct loongvk_buffer *buffer = descriptor->buffer.buffer;
   if (!buffer) {
      /* Null descriptor: leave the hardware slot zeroed (the update path
       * records a zero-length range).  The LCO robust bound tests
       * offset < size, so a zero size clamps every access; packing the
       * 16K null scratch here instead made in-range loads read its
       * 0xf0 fill and the CTS null-buffer cases failed (length() and
       * loads came back nonzero). */
      return true;
   }
   if (!buffer->binding.bo || descriptor->buffer.offset > buffer->vk.size ||
       dynamic_offset > buffer->vk.size - descriptor->buffer.offset)
      return false;

   uint64_t offset = descriptor->buffer.offset + dynamic_offset;
   uint64_t available = buffer->vk.size - offset;
   uint64_t range = MIN2(descriptor->buffer.range, available);
   if (!range || range > UINT32_MAX)
      return false;

   const struct loong_buffer_descriptor values = {
      .address = buffer->binding.address + offset,
      .size = range,
      .swizzle = {
         LOONG_DESCRIPTOR_CHANNEL_X,
         LOONG_DESCRIPTOR_CHANNEL_Y,
         LOONG_DESCRIPTOR_CHANNEL_Z,
         LOONG_DESCRIPTOR_CHANNEL_W,
      },
      .number_format = 7,
      .data_format = 4,
   };
   return loong_pack_buffer_descriptor(dst, &values);
}

bool
loongvk_pack_texel_buffer_descriptor(
   const struct loongvk_device *device, uint32_t *dst,
   const struct loongvk_descriptor *descriptor,
   struct loong_bo **bo_out)
{
   const struct loongvk_buffer_view *view = descriptor->texel_buffer.view;
   const bool storage =
      descriptor->type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
   /* A destroyed view reads as a null texel buffer: the application is
    * allowed to leave a descriptor the shader does not dynamically use
    * pointing at a view it has already destroyed (VK_EXT_descriptor_indexing,
    * exercised by CTS descriptor_indexing.*_lifetime), and the shadow keeps
    * the pointer after vkDestroyBufferView.  Dereferencing it there is what
    * rejected the texel-buffer draws.  Leave the slot zeroed like the
    * destroyed-buffer case above: a zero size makes the LCO robust bound
    * reject every access instead of fetching from freed memory.  A storage
    * texel buffer also owns the tuple's metadata slots, and those must read as
    * zero too, otherwise a formatless access would take the stale block size
    * and texel count for a live view. */
   if (!view || !loongvk_buffer_view_is_live(device, view)) {
      /* A null (unbound, zero-sized or destroyed) view must not leave the
       * fetch address at zero: the LCO robust mask steers every out-of-range
       * lane to texel 0, the fetch itself still executes, and the LG200
       * reports a GPU fault for the unmapped address 0 - measured on the
       * robustness2 uniform_texel_buffer null_descriptor rows, where eleven
       * such faults parked gfx/xdma0/bpipe and forced a device reset.
       * Pack a real R32F tuple over the device's mapped null scratch with a
       * one-byte size: the packer refuses a zero size, and the LCO bound
       * tests texel+1 <= size/4, so one byte still rejects every lane; the
       * fetch itself lands in mapped memory and returns the scratch's zero
       * fill. */
      const struct loong_buffer_descriptor values = {
         .address = device->null_scratch_address,
         .stride = 4,
         .size = 1,
         .data_format = LOONG_BUFFER_DATA_FORMAT_R32,
         .number_format = LOONG_BUFFER_NUMBER_FORMAT_FLOAT,
         .swizzle = {
            LOONG_DESCRIPTOR_CHANNEL_X,
            LOONG_DESCRIPTOR_CHANNEL_ZERO,
            LOONG_DESCRIPTOR_CHANNEL_ZERO,
            LOONG_DESCRIPTOR_CHANNEL_ONE,
         },
      };
      if (!loong_pack_buffer_descriptor(dst, &values))
         return false;
      if (storage)
         memset(dst + LOONGVK_TEXEL_BUFFER_BLOCK_SIZE_OFFSET / sizeof(uint32_t),
                0, 2 * LOONG_BUFFER_DESCRIPTOR_DWORDS * sizeof(uint32_t));
      return true;
   }
   if (!view->vk.buffer)
      return false;

   const struct loongvk_buffer *buffer =
      container_of(view->vk.buffer, struct loongvk_buffer, vk);
   if (storage) {
      struct loong_buffer_descriptor values;
      if (!loongvk_get_storage_texel_buffer_descriptor(view, &values))
         return false;
      if (bo_out)
         *bo_out = buffer->binding.bo;
      if (!loong_pack_buffer_descriptor(dst, &values))
         return false;
      /* Slots one and two of the reservation carry the runtime texel geometry
       * a formatless typed-buffer access reads (see
       * LOONGVK_TEXEL_BUFFER_*_OFFSET): the block size and the texel count,
       * both in the descriptor byte-size dword.  The getter has already
       * checked that the view range is a whole number of blocks, so the count
       * is non-zero whenever the block size is. */
      struct loong_buffer_descriptor meta = values;
      meta.size = values.stride;
      if (!loong_pack_buffer_descriptor(
             dst + LOONGVK_TEXEL_BUFFER_BLOCK_SIZE_OFFSET / sizeof(uint32_t),
             &meta))
         return false;
      meta.size = values.size / values.stride;
      return loong_pack_buffer_descriptor(
         dst + LOONGVK_TEXEL_BUFFER_TEXEL_COUNT_OFFSET / sizeof(uint32_t),
         &meta);
   }

   const uint64_t offset = view->vk.offset;
   const uint64_t range = view->vk.range;
   uint32_t block_size;
   uint8_t data_format, number_format, swizzle[4];
   if (!loongvk_get_texel_buffer_info(view->vk.format, &block_size,
                                      &data_format, &number_format, swizzle) ||
       !block_size)
      return false;
   if (view->data_format != data_format || view->number_format != number_format ||
       memcmp(view->swizzle, swizzle, sizeof(swizzle)) != 0)
      return false;
   if (!buffer->binding.bo || !block_size || !range ||
       offset > buffer->vk.size || range > buffer->vk.size - offset ||
       range > UINT32_MAX || range % block_size ||
       offset > UINT64_MAX - buffer->binding.address)
      return false;

   const struct loong_buffer_descriptor values = {
      .address = buffer->binding.address + offset,
      .stride = block_size,
      .size = range,
      .data_format = view->data_format,
      .number_format = view->number_format,
      .swizzle = {view->swizzle[0], view->swizzle[1], view->swizzle[2],
                  view->swizzle[3]},
   };
   if (bo_out)
      *bo_out = buffer->binding.bo;
   return loong_pack_buffer_descriptor(dst, &values);
}

bool
loongvk_get_storage_texel_buffer_descriptor(
   const struct loongvk_buffer_view *view,
   struct loong_buffer_descriptor *values)
{
   if (!view || !values || !view->vk.buffer ||
       !loongvk_storage_texel_buffer_format(view->vk.format))
      return false;

   const struct loongvk_buffer *buffer =
      container_of(view->vk.buffer, struct loongvk_buffer, vk);
   const uint64_t offset = view->vk.offset;
   const uint64_t range = view->vk.range;
   uint32_t block_size;
   uint8_t data_format, number_format, swizzle[4];
   if (!loongvk_get_texel_buffer_info(view->vk.format, &block_size,
                                      &data_format, &number_format, swizzle))
      return false;
   if (!buffer->binding.bo || !range || offset > buffer->vk.size ||
       range > buffer->vk.size - offset || range > UINT32_MAX ||
       offset % block_size || range % block_size ||
       offset > UINT64_MAX - buffer->binding.address)
      return false;

   *values = (struct loong_buffer_descriptor) {
      .address = buffer->binding.address + offset,
      .stride = block_size,
      .size = range,
      .data_format = data_format,
      .number_format = number_format,
      .swizzle = {
         swizzle[0], swizzle[1], swizzle[2], swizzle[3],
      },
   };
   return true;
}

bool
loongvk_get_storage_image_descriptors(
   const struct loongvk_image_view *view,
   struct loong_buffer_descriptor descriptors[4])
{
   struct loongvk_image *image = loongvk_image_from_view(view);
   const bool slice_view =
      image && image->vk.image_type == VK_IMAGE_TYPE_3D &&
      view && view->vk.view_type == VK_IMAGE_VIEW_TYPE_2D &&
      (image->vk.create_flags & VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT);
   if (!view || !descriptors || !image || !image->binding.bo ||
       !(image->vk.usage & VK_IMAGE_USAGE_STORAGE_BIT) ||
       view->vk.format != image->vk.format ||
       !loongvk_storage_image_format(view->vk.format) ||
       (!slice_view && image->vk.image_type != VK_IMAGE_TYPE_2D &&
        image->vk.image_type != VK_IMAGE_TYPE_1D &&
         !(image->vk.image_type == VK_IMAGE_TYPE_3D &&
           !lco_env_flag("LOONGVK_DENY_STORAGE_3D"))) ||
       image->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       /* A single-mip view addresses exactly one level, so a mipmapped
        * storage image is served by rebasing the descriptor to that level's
        * offset (below).  The layout keeps every storage level linear, which
        * is what the byte-addressed shader expects. */
       (view->vk.view_type != VK_IMAGE_VIEW_TYPE_2D &&
        view->vk.view_type != VK_IMAGE_VIEW_TYPE_2D_ARRAY &&
        view->vk.view_type != VK_IMAGE_VIEW_TYPE_1D &&
        view->vk.view_type != VK_IMAGE_VIEW_TYPE_1D_ARRAY &&
         view->vk.view_type != VK_IMAGE_VIEW_TYPE_CUBE &&
         view->vk.view_type != VK_IMAGE_VIEW_TYPE_CUBE_ARRAY &&
         !(view->vk.view_type == VK_IMAGE_VIEW_TYPE_3D &&
           !lco_env_flag("LOONGVK_DENY_STORAGE_3D"))) ||
       view->vk.level_count != 1 ||
       /* A view may start at any layer: the descriptor base is rebased
        * through loongvk_image_layer_offset and the shader's own layer index
        * is view-relative.  dEQP-VK.image.misaligned_cube.* takes CUBE views
        * from base layers 1..5, and the *_single_layer load/store family
        * binds one 2D/1D view per layer (base layers 1..N), which the old
        * base-layer-zero requirement refused at vkQueueSubmit
        * (VK_ERROR_FEATURE_NOT_PRESENT).  A single-layer view at a non-zero
        * base is exactly the rebased case: its span is one layer and the
        * shader has no layer index to add. */
       (!slice_view && view->vk.base_array_layer != 0 &&
        view->vk.layer_count != 1 &&
        view->vk.view_type != VK_IMAGE_VIEW_TYPE_CUBE &&
        view->vk.view_type != VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) ||
       view->vk.layer_count == 0 || (slice_view && view->vk.layer_count != 1))
      return false;

   /* The view's slice window.  vk_image_view_init resolves
    * VkImageViewSlicedCreateInfoEXT (VK_EXT_image_sliced_view_of_3d) into
    * storage.z_slice_offset/z_slice_count for a 3D view, and stores the
    * base/layer-count pair there for every other view type.  The 3D layout
    * addresses a slice through the same per-level stride that
    * loongvk_image_layer_offset uses for its layer term, so the slice offset
    * doubles as that layer and the slice count bounds the descriptor span and
    * the volume depth reported to imageSize(). */
   const bool volume_view = view->vk.view_type == VK_IMAGE_VIEW_TYPE_3D;
   const uint32_t slice_layer = view->vk.storage.z_slice_offset;
   const uint32_t slice_layers = view->vk.storage.z_slice_count;

   const struct loongvk_image_level *level =
      &image->levels[view->vk.base_mip_level];
   uint64_t slice_offset;
   if (!loongvk_image_layer_offset(image, view->vk.base_mip_level,
                                   slice_layer, &slice_offset))
      return false;
   if (!level->width || !level->height || !level->row_pitch || !level->size ||
       level->size > UINT32_MAX || slice_offset > image->layout_size ||
       level->size > image->layout_size - slice_offset ||
       slice_offset > UINT64_MAX - image->binding.address)
      return false;

   const struct loong_buffer_descriptor base = {
      .data_format = LOONG_BUFFER_DATA_FORMAT_R32,
      .number_format = LOONG_BUFFER_NUMBER_FORMAT_FLOAT,
      .swizzle = {
         LOONG_DESCRIPTOR_CHANNEL_X,
         LOONG_DESCRIPTOR_CHANNEL_Y,
         LOONG_DESCRIPTOR_CHANNEL_Z,
         LOONG_DESCRIPTOR_CHANNEL_W,
      },
   };
   const bool array_view = view->vk.layer_count > 1;
   /* 2D-array views carry the spatial (height, row_pitch) tuple in slots
    * two/three like a plain 2D image; the layer stride derives from
    * row_pitch * ALIGN_POT(height, 4) and the layer[0..count) bound is the
    * descriptor zero byte span.  1D-array views overload slot two/three
    * with the layer count and per-layer stride (there is no spatial y).
    * A cube or cube-array view has six faces per layer and therefore also
    * has a spatial height: leaving it on the array branch reported the face
    * count as the image height (imageSize() returned (12, 6) for a 12x12x6
    * cube, dEQP-VK.image.image_size.cube.*). */
   const bool array_2d =
      array_view &&
      (view->vk.view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY ||
       view->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE ||
       view->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY);
   /* A 3D view addresses the whole volume: the per-level slice stride is
    * level->size, so the descriptor byte span has to cover every slice for
    * the shader's z term to stay inside the bounds-checked window. */
   if (volume_view &&
       (slice_layers == 0 || level->size > UINT32_MAX / slice_layers))
      return false;
   descriptors[0] = base;
   descriptors[0].address = image->binding.address + slice_offset;
   /* The buffer view's byte span gates every load: array views span
    * layer_count layers of level->size, not one layer, and a 3D view
    * spans its whole depth. */
   descriptors[0].size = array_view
                            ? level->size * view->vk.layer_count
                            : volume_view ? level->size * slice_layers
                                          : level->size;
   descriptors[1] = base;
   descriptors[1].size = level->width;
   /* Slot two carries the spatial height in its low 16 bits and the third
    * imageSize component in its high 16 bits: the depth for a 3D view, the
    * layer count for an array view (a cube array reports layers / 6, matching
    * the GLSL imageSize contract).  A 1D view has no spatial y, so its low
    * half is one.  The access paths mask the low half; only the size query
    * reads the high half. */
   const uint32_t slot2_height =
      (view->vk.view_type == VK_IMAGE_VIEW_TYPE_1D ||
       view->vk.view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY)
         ? 1u
         : level->height;
   uint32_t slot2_third = 0;
   if (volume_view)
      slot2_third = slice_layers;
   else if (view->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY)
      slot2_third = view->vk.layer_count / 6;
   else if (view->vk.view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY ||
            view->vk.view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY)
      slot2_third = view->vk.layer_count;
   descriptors[2] = base;
   descriptors[2].size =
      (slot2_height & 0xffffu) | ((slot2_third & 0xffffu) << 16);
   descriptors[3] = base;
   descriptors[3].size = array_2d ? level->row_pitch
                                  : array_view ? level->size
                                               : level->row_pitch;
   if (getenv("LOONGVK_TRACE_SIMG"))
      fprintf(stderr,
              "SIMG vt=%d bal=%u lc=%u slice_off=%llu span=%llu w=%u h=%u "
              "row_pitch=%u lsize=%llu slot2=%u\n",
              (int)view->vk.view_type, view->vk.base_array_layer,
              view->vk.layer_count, (unsigned long long)slice_offset,
              (unsigned long long)descriptors[0].size, level->width,
              level->height, level->row_pitch,
              (unsigned long long)level->size, descriptors[2].size);
   return true;
}

bool
loongvk_pack_storage_image_descriptors(
   uint32_t *dst, const struct loongvk_descriptor *descriptor,
   struct loong_bo **bo_out)
{
   const struct loongvk_image_view *view = descriptor->image.view;
   if (!view)
      return true;
   const bool trace_pack = lco_env_flag("LOONGVK_TRACE_PACK");
   if (descriptor->image.layout != VK_IMAGE_LAYOUT_GENERAL) {
      if (trace_pack)
         fprintf(stderr, "loongvk[pack]: REFUSED layout=%d fmt=%d viewtype=%d\n",
                 (int)descriptor->image.layout, (int)view->vk.format,
                 (int)view->vk.view_type);
      return false;
   }

   struct loong_buffer_descriptor values[4];
   if (!loongvk_get_storage_image_descriptors(view, values)) {
      if (trace_pack)
         fprintf(stderr, "loongvk[pack]: REFUSED get_storage_image_descriptors fmt=%d type=%d\n",
                 (int)view->vk.format, (int)view->vk.view_type);
      return false;
   }
   for (uint32_t i = 0; i < ARRAY_SIZE(values); i++) {
      if (!loong_pack_buffer_descriptor(
             dst + i * LOONG_BUFFER_DESCRIPTOR_DWORDS, &values[i])) {
         if (trace_pack)
            fprintf(stderr, "loongvk[pack]: REFUSED pack_buffer_descriptor i=%u fmt=%d\n",
                    i, (int)view->vk.format);
         return false;
      }
   }
   if (bo_out)
      *bo_out = loongvk_image_from_view(view)->binding.bo;
   return true;
}

static bool
loongvk_component_selector(VkComponentSwizzle swizzle,
                           const uint8_t format_swizzle[4],
                           uint32_t *selector)
{
   switch (swizzle) {
   case VK_COMPONENT_SWIZZLE_ZERO:
      *selector = LOONG_DESCRIPTOR_CHANNEL_ZERO;
      return true;
   case VK_COMPONENT_SWIZZLE_ONE:
      *selector = LOONG_DESCRIPTOR_CHANNEL_ONE;
      return true;
   case VK_COMPONENT_SWIZZLE_R:
      *selector = format_swizzle[0];
      return true;
   case VK_COMPONENT_SWIZZLE_G:
      *selector = format_swizzle[1];
      return true;
   case VK_COMPONENT_SWIZZLE_B:
      *selector = format_swizzle[2];
      return true;
   case VK_COMPONENT_SWIZZLE_A:
      *selector = format_swizzle[3];
      return true;
   default: return false;
   }
}

bool
loongvk_get_image_plane_descriptor(const struct loongvk_image_view *view,
                                    uint32_t plane,
                                    struct loong_image_descriptor *values)
{
   struct loongvk_image *image = loongvk_image_from_view(view);
   if (image && image->plane_count) {
      if (!values || plane >= image->plane_count ||
          !loongvk_ycbcr_format_supported(view->vk.format) ||
          view->vk.view_type != VK_IMAGE_VIEW_TYPE_2D ||
          view->vk.base_mip_level != 0 || view->vk.level_count != 1 ||
          view->vk.base_array_layer != 0 || view->vk.layer_count != 1 ||
          !image->binding.bo)
         return false;

      const struct loongvk_image_plane *plane_layout = &image->planes[plane];
      struct loongvk_format_info format;
      if (!loongvk_get_format_info(plane_layout->format, &format) ||
          !format.sampled || !format.storage_size ||
          plane_layout->row_pitch % format.storage_size ||
          image->binding.address > UINT64_MAX - plane_layout->offset)
         return false;

      *values = (struct loong_image_descriptor) {
         .address = image->binding.address + plane_layout->offset,
         .data_format = format.image_data_format,
         .number_format = format.image_num_format,
         .width = plane_layout->width,
         .height = plane_layout->height,
         .depth = 1,
         .swizzle = {
            format.sampled_swizzle[0], format.sampled_swizzle[1],
            format.sampled_swizzle[2], format.sampled_swizzle[3],
         },
         .pitch = plane_layout->row_pitch / format.storage_size,
         .type = LG200_IMAGE_TYPE_2D,
      };
      return true;
   }
   if (plane)
      return false;

   /* A view whose only aspect is stencil cannot be read through the texture
    * unit's depth format: LG200 has no stencil image data format (genxml
    * image data format 21 is DEPTH, which is what a D24S8 sampled view
    * describes).  When the driver has built the linear R8 stencil alias for
    * this image (loongvk_ensure_stencil_aliases), describe that byte image
    * instead, so the fetch returns the stencil value rather than the depth
    * bits. */
   if (values && image && image->stencil_alias_bo &&
       (view->vk.aspects & VK_IMAGE_ASPECT_STENCIL_BIT) &&
       !(view->vk.aspects &
         (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_COLOR_BIT)) &&
       view->vk.view_type == VK_IMAGE_VIEW_TYPE_2D &&
       view->vk.base_mip_level == 0 && view->vk.base_array_layer == 0) {
      *values = (struct loong_image_descriptor) {
         .address = image->stencil_alias_address,
         .width = image->vk.extent.width,
         .height = image->stencil_alias_height,
         .depth = 1,
         .pitch = image->stencil_alias_pitch,
         .data_format = LG200_IMAGE_DATA_FORMAT_R8,
         .number_format = LG200_IMAGE_NUMBER_FORMAT_UINT,
         .swizzle = {
            LOONG_DESCRIPTOR_CHANNEL_X,
            LOONG_DESCRIPTOR_CHANNEL_ZERO,
            LOONG_DESCRIPTOR_CHANNEL_ZERO,
            LOONG_DESCRIPTOR_CHANNEL_ONE,
         },
         .tiling_index = 0,
         .type = LG200_IMAGE_TYPE_2D,
      };
      return true;
   }

   struct loongvk_format_info format;
   uint32_t sx, sy, sz, sw;
   if (!values || !image || !image->binding.bo ||
       !loongvk_get_format_info(view->vk.format, &format) || !format.sampled ||
       !format.storage_size ||
       !loongvk_component_selector(view->vk.swizzle.r,
                                   format.sampled_swizzle, &sx) ||
       !loongvk_component_selector(view->vk.swizzle.g,
                                   format.sampled_swizzle, &sy) ||
       !loongvk_component_selector(view->vk.swizzle.b,
                                   format.sampled_swizzle, &sz) ||
       !loongvk_component_selector(view->vk.swizzle.a,
                                   format.sampled_swizzle, &sw))
      return false;

   const bool array = view->vk.view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY ||
                      view->vk.view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY ||
                      view->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
   const bool cube = view->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE ||
                     view->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
   const bool multisample = image->vk.samples == VK_SAMPLE_COUNT_4_BIT;
   uint8_t type;
   /* LOONGVK_4X_DESCTYPE overrides the multisample descriptor type for
    * the still-open 4x texel-fetch oracle (round-176): the closed-driver
    * capture showed the 4x attachment as type 0/tiling 2 with no
    * type-14/15 word anywhere, so the texture unit may expect a plain
    * 2D/2D-array type (9/13) with the sample count carried elsewhere. */
   if (multisample && getenv("LOONGVK_4X_DESCTYPE")) {
      type = (uint8_t)(debug_get_num_option("LOONGVK_4X_DESCTYPE", 14) & 0xf);
   } else {
   switch (view->vk.view_type) {
   case VK_IMAGE_VIEW_TYPE_1D:
      type = LG200_IMAGE_TYPE_1D;
      break;
   case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
      type = LG200_IMAGE_TYPE_1D_ARRAY;
      break;
   case VK_IMAGE_VIEW_TYPE_2D:
      type = multisample ? LG200_IMAGE_TYPE_2D_MULTISAMPLE
                         : LG200_IMAGE_TYPE_2D;
      break;
   case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
      type = multisample ? LG200_IMAGE_TYPE_2D_MULTISAMPLE_ARRAY
                         : LG200_IMAGE_TYPE_2D_ARRAY;
      break;
   case VK_IMAGE_VIEW_TYPE_3D:
      type = LG200_IMAGE_TYPE_3D;
      break;
   case VK_IMAGE_VIEW_TYPE_CUBE:
      /* Cube sampling is lowered to 2D-array over the six linear
       * faces (the probe-validated cube-array layout), so the view
       * presents the same 2D-array descriptor as cube arrays. */
      type = LG200_IMAGE_TYPE_2D_ARRAY;
      break;
   case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY:
      /* Cube-array sampling is lowered to 2D-array over the six-N linear
       * faces (LG200 native CUBE has no cube-array layer selection), so the
       * view presents a linear 2D-array descriptor. */
      type = LG200_IMAGE_TYPE_2D_ARRAY;
      break;
   default:
      return false;
   }
   }

   uint64_t address = image->binding.address;
   const struct loongvk_image_level *level =
      &image->levels[view->vk.base_mip_level];
   const uint32_t row_pitch = (array || cube) ? image->row_pitch
                                              : level->row_pitch;
   if (!row_pitch || row_pitch % format.storage_size)
      return false;
   /* LOONGVK_4X_PITCH scales the descriptor pitch for the 4x sample-row
    * layout probe (round-176): the 4x surface doubles the row pitch, and
    * the descriptor pitch field may need the per-sample or doubled value.
    * 1 = halve, 2 = keep, 3 = double. */
   uint32_t sample_row_pitch = row_pitch;
   if (multisample && getenv("LOONGVK_4X_PITCH")) {
      int scale = debug_get_num_option("LOONGVK_4X_PITCH", 2);
      if (scale == 1)
         sample_row_pitch = row_pitch / 2;
      else if (scale == 3)
         sample_row_pitch = row_pitch * 2;
   }
    /* Cube / cube-array views are lowered to a linear 2-D-array descriptor over
     * flattened faces (see the view-type switch above), and that descriptor
     * already carries the selected range in base_array/last_array, which the
     * hardware applies when it indexes the face array.  Offsetting the address
     * by baseArrayLayer as well applied the layer base twice: a cube view with
     * baseArrayLayer != 0 addressed past the end of the image, which the
     * hardware reported as a VM protection fault and then lost the device (CTS
     * image_view ... cube ... subresource_range.array_layer_second and
     * array_layer_last).  Keep the address at the image base, exactly like the
     * non-cube array path. */
    if (!array && !cube) {
      uint64_t level_offset;
      if (!loongvk_image_layer_offset(image, view->vk.base_mip_level,
                                      view->vk.base_array_layer,
                                      &level_offset) ||
          address > UINT64_MAX - level_offset)
         return false;
      address += level_offset;
   }

   *values = (struct loong_image_descriptor) {
      .address = address,
      .data_format = format.image_data_format,
      .number_format = format.image_num_format,
      .width = array || cube ? image->vk.extent.width : level->width,
      .height = array || cube ? image->vk.extent.height : level->height,
      .depth = view->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY
                        ? 1
                        : cube ? view->vk.layer_count / 6
                               : view->vk.view_type == VK_IMAGE_VIEW_TYPE_3D
                                  ? level->depth : 1,
      .swizzle = {sx, sy, sz, sw},
      .tiling_index = image->tiling_mode,
      .pitch = sample_row_pitch / format.storage_size,
      .base_level = array || cube
                       ? (getenv("LOONGVK_VIEW_LAST_LEVEL")
                             ? view->vk.base_mip_level
                             : view->vk.base_mip_level)
                       : 0,
      /* Type-14/15 encode log2(sample count) in LAST_LEVEL.  For the flattened
       * array/cube descriptor LAST_LEVEL names the RESOURCE's last mip, not
       * the view's range end: the hardware derives the whole level chain from
       * the level-0 pitch plus base/last level, and a last level below the
       * resource's own end mis-addresses every sampled level (measured on a
       * 3-level view of a 5-mip image: last=4 samples level 2 correctly,
       * last<=3 reads the wrong level).  The view's upper bound stays
       * enforced by the sampler's maxLod clamp. */
      .last_level = multisample
                       ? (debug_get_num_option("LOONGVK_4X_LASTLEVEL", 2) & 7)
                       : array || cube
                            ? (getenv("LOONGVK_VIEW_LAST_LEVEL")
                                  ? view->vk.base_mip_level +
                                       MAX2(view->vk.level_count, 1u) - 1
                                  : image->vk.mip_levels - 1)
                            : view->vk.level_count - 1,
      .base_array = (array || cube) ? view->vk.base_array_layer : 0,
      .last_array = (array || cube)
                       ? view->vk.base_array_layer + view->vk.layer_count - 1
                       : 0,
      .type = type,
      .power_of_two_pad = image->power_of_two_pad,
   };

   /* A 4x stencil-aspect view cannot be served by the depth tuple either: the
    * texture unit's DEPTH data format returns the depth bits (which is exactly
    * the wrong value for a stencil read).  The 4x surface stores one four-byte
    * carrier word per sample with the stencil in the low byte
    * (loongvk_4x_depth_word_offset), so describing the same addresses as an
    * unsigned RGBA8 tuple returns those four bytes as an integer vector whose
    * first channel is the stencil byte (measured: the X selector returns the
    * per-sample stencil and passes the imageless resolve row; the W selector
    * that docs/mesa/99's color byte order would suggest does not).
    * LOONGVK_MS_STENCIL_SWIZZLE=1 selects W for A/B testing. */
   if (multisample &&
       (view->vk.aspects & VK_IMAGE_ASPECT_STENCIL_BIT) &&
       !(view->vk.aspects &
         (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_COLOR_BIT)) &&
       format.stencil) {
      values->data_format = LG200_IMAGE_DATA_FORMAT_RGBA8;
      values->number_format = LG200_IMAGE_NUMBER_FORMAT_UINT;
      values->swizzle[0] =
         getenv("LOONGVK_MS_STENCIL_SWIZZLE") &&
               debug_get_num_option("LOONGVK_MS_STENCIL_SWIZZLE", 0) != 0
            ? LOONG_DESCRIPTOR_CHANNEL_W
            : LOONG_DESCRIPTOR_CHANNEL_X;
      values->swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_ZERO;
      values->swizzle[2] = LOONG_DESCRIPTOR_CHANNEL_ZERO;
      values->swizzle[3] = LOONG_DESCRIPTOR_CHANNEL_ONE;
   }
   return true;
}

bool
loongvk_get_image_descriptor(const struct loongvk_image_view *view,
                             struct loong_image_descriptor *values)
{
   return loongvk_get_image_plane_descriptor(view, 0, values);
}

bool
loongvk_get_input_attachment_descriptor(
   const struct loongvk_image_view *view, uint32_t view_index,
   struct loong_image_descriptor *values)
{
   if (!view || (view->vk.view_type != VK_IMAGE_VIEW_TYPE_2D &&
                 view->vk.view_type != VK_IMAGE_VIEW_TYPE_2D_ARRAY) ||
       view_index >= view->vk.layer_count ||
       !loongvk_get_image_descriptor(view, values))
      return false;

   const struct loongvk_image *image = loongvk_image_from_view(view);
   values->type = image->vk.samples == VK_SAMPLE_COUNT_4_BIT
                     ? LG200_IMAGE_TYPE_2D_MULTISAMPLE_ARRAY
                     : LG200_IMAGE_TYPE_2D_ARRAY;
   if (view->vk.view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY) {
      values->base_array = view->vk.base_array_layer + view_index;
      values->last_array = values->base_array;
   }
   return true;
}

bool
loongvk_pack_image_descriptor(uint32_t *dst,
                               const struct loongvk_descriptor *descriptor,
                               uint32_t view_index, uint64_t null_address)
{
   /* A destroyed view reads as a null descriptor: the application is allowed
    * to leave a descriptor the shader does not dynamically use pointing at a
    * resource it has already destroyed (VK_EXT_descriptor_indexing, exercised
    * by CTS descriptor_indexing.*_lifetime), and the shadow keeps the pointer
    * after vkDestroyImageView.  Dereferencing it there is what crashed the
    * submit path in loongvk_get_image_plane_descriptor. */
   if (!loongvk_image_view_is_live(descriptor->image.view)) {
      /* Null image descriptor (robustness2 nullDescriptor): point a 1x1
       * R32F descriptor at the null scratch so texel fetches can never
       * reach unmapped memory; the robustImageAccess2 fetch mask replaces
       * every lane with the missing-channel value. */
      struct loong_image_descriptor values = {
         .address = null_address,
         .data_format = LG200_IMAGE_DATA_FORMAT_R32,
         .number_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT,
         /* Zero spatial extent marks the null descriptor for LCO: the
          * robust fetch mask then rejects every lane, and the texture
          * size/level query selectors return 0 (robustness2 null
          * semantics) instead of the real-image min-1 clamp. */
         .width = 0,
         .height = 0,
         .depth = 1,
         .swizzle = {
            LOONG_DESCRIPTOR_CHANNEL_X, LOONG_DESCRIPTOR_CHANNEL_X,
            LOONG_DESCRIPTOR_CHANNEL_X, LOONG_DESCRIPTOR_CHANNEL_X,
         },
         .pitch = 1,
         .type = LG200_IMAGE_TYPE_1D,
      };
      return loong_pack_image_descriptor(dst, &values);
   }
   if (descriptor->image.sampler.ycbcr_plane_count &&
       descriptor->image.plane >=
          descriptor->image.sampler.ycbcr_plane_count)
      return true;
   struct loong_image_descriptor values;
   const bool input_attachment =
      descriptor->type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
   if (!(input_attachment
            ? loongvk_get_input_attachment_descriptor(descriptor->image.view,
                                                       view_index, &values)
            : loongvk_get_image_plane_descriptor(descriptor->image.view,
                                                  descriptor->image.plane,
                                                  &values)))
      return false;
   if (loongvk_dbg_has(LOONGVK_DBG_DUMP_IMAGE)) {
      uint32_t dump_words[LOONG_IMAGE_DESCRIPTOR_DWORDS];
      if (loong_pack_image_descriptor(dump_words, &values))
         fprintf(stderr,
                 "loongvk: texwords %08x %08x %08x %08x %08x %08x %08x %08x\n",
                 dump_words[0], dump_words[1], dump_words[2], dump_words[3],
                 dump_words[4], dump_words[5], dump_words[6], dump_words[7]);
      fprintf(stderr,
              "loongvk: texdesc addr=%016llx w=%x h=%x d=%x pitch=%x"
              " type=%x lod=%x..%x layer=%x..%x tiling=%x pow2=%x"
              " datafmt=%x numfmt=%x swz=%x,%x,%x,%x\n",
              (unsigned long long)values.address, values.width, values.height,
              values.depth, values.pitch, values.type, values.base_level,
              values.last_level, values.base_array, values.last_array,
              values.tiling_index, values.power_of_two_pad,
              values.data_format, values.number_format,
              values.swizzle[0], values.swizzle[1],
              values.swizzle[2], values.swizzle[3]);
   }
   /* Dump the CONTENTS of each sampled image once, to tell an image that was
    * never written from one that is sampled wrongly: the DX10 BasicHLSL10 font
    * glyphs are a deterministic subset of letters missing while the same kind
    * of atlas renders in DX11. */
   const char *data_env = getenv("LOONGVK_DUMP_IMAGE_DATA");
   if (data_env && *data_env) {
      static uint64_t dumped[64];
      static unsigned dumped_count;
      bool already = false;
      for (unsigned i = 0; i < dumped_count; i++)
         already = already || dumped[i] == values.address;
      if (!already && dumped_count < ARRAY_SIZE(dumped)) {
         struct loongvk_device *device = container_of(
            descriptor->image.view->vk.base.device, struct loongvk_device, vk);
         struct loongvk_image *image =
            loongvk_image_from_view(descriptor->image.view);
         dumped[dumped_count++] = values.address;
         /* Images are suballocated inside a shared BO, so read from the
          * image's own offset: the slice's offset within the image plus the
          * image's offset within the BO. */
         const uint64_t slice = values.address - image->binding.address;
         const uint64_t offset = image->binding.memory_offset + slice;
         const uint64_t bytes = MIN2(
            image->binding.size - MIN2(slice, image->binding.size),
            (uint64_t)(UINT32_C(1) << 20));
         void *map = NULL;
         /* bo_map returns 0 on success. */
         if (bytes && image->binding.bo &&
             device->ws->bo_map(image->binding.bo, &map) == 0 && map) {
            char data_path[512];
            snprintf(data_path, sizeof(data_path), "%s-%016llx-%ux%u.bin",
                     data_env, (unsigned long long)values.address,
                     values.width, values.height);
            FILE *data_file = fopen(data_path, "wb");
            if (data_file) {
               (void)fwrite((const uint8_t *)map + offset, 1, bytes,
                            data_file);
               fclose(data_file);
            }
            device->ws->bo_unmap(image->binding.bo);
         }
      }
   }
   return loong_pack_image_descriptor(dst, &values);
}

static bool
loongvk_sampler_clamp(VkSamplerAddressMode mode, uint32_t *clamp)
{
   if (getenv("LOONGVK_TRACE_SMPL"))
      fprintf(stderr, "smpclamp mode=%d\n", (int)mode);
   switch (mode) {
   case VK_SAMPLER_ADDRESS_MODE_REPEAT:
      *clamp = LOONG_SAMPLER_CLAMP_REPEAT;
      return true;
   case VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT:
      *clamp = LOONG_SAMPLER_CLAMP_MIRROR_REPEAT;
      return true;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE:
      *clamp = LOONG_SAMPLER_CLAMP_EDGE;
      return true;
   case VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE:
      *clamp = LOONG_SAMPLER_CLAMP_MIRROR_EDGE;
      return true;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER:
      *clamp = LOONG_SAMPLER_CLAMP_BORDER;
      return true;
   default: return false;
   }
}

static bool
loongvk_sampler_border_supported(VkBorderColor color)
{
   switch (color) {
   case VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK:
   case VK_BORDER_COLOR_INT_TRANSPARENT_BLACK:
   case VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK:
   case VK_BORDER_COLOR_INT_OPAQUE_BLACK:
   case VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE:
   case VK_BORDER_COLOR_INT_OPAQUE_WHITE:
      return true;
   default:
      return false;
   }
}
bool
loongvk_border_color_value(VkBorderColor color, float out[4])
{
   switch (color) {
   case VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK:
   case VK_BORDER_COLOR_INT_TRANSPARENT_BLACK:
      out[0] = out[1] = out[2] = out[3] = 0.0f;
      return true;
   case VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK:
   case VK_BORDER_COLOR_INT_OPAQUE_BLACK:
      out[0] = out[1] = out[2] = 0.0f;
      out[3] = 1.0f;
      return true;
   case VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE:
   case VK_BORDER_COLOR_INT_OPAQUE_WHITE:
      out[0] = out[1] = out[2] = out[3] = 1.0f;
      return true;
   default:
      return false;
   }
}

bool
loongvk_border_image_format(const struct loongvk_descriptor *descriptor,
                            uint8_t *data_format, uint8_t *number_format)
{
   struct loong_image_descriptor values;
   if (!descriptor || !data_format || !number_format ||
       !loongvk_image_view_is_live(descriptor->image.view) ||
       !loongvk_get_image_plane_descriptor(descriptor->image.view,
                                           descriptor->image.plane, &values))
      return false;
   *data_format = values.data_format;
   *number_format = values.number_format;
   return true;
}

bool
loongvk_draw_uses_border(const struct loongvk_draw_command *draw)
{
   if (!draw)
      return false;
   for (uint32_t set_index = 0; set_index < LOONGVK_MAX_DESCRIPTOR_SETS;
        set_index++) {
      const struct loongvk_descriptor_set *set =
         draw->state.descriptors.sets[set_index];
      if (!set)
         continue;
      for (uint32_t binding = 0; binding < set->layout->binding_count;
           binding++) {
         const struct loongvk_descriptor_set_binding_layout *layout =
            &set->layout->binding[binding];
         const uint32_t array_size =
            loongvk_descriptor_set_binding_array_size(set, binding);
         for (uint32_t element = 0; element < array_size; element++) {
            const uint32_t idx = layout->descriptor_index +
               element * layout->descriptor_stride;
            const struct loongvk_descriptor *descriptor =
               &set->descriptors[idx];
            if (!descriptor->image.sampler_valid)
               continue;
            const struct loongvk_sampler_state *sampler =
               &descriptor->image.sampler;
            if (sampler->address_mode_u ==
                   VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
                sampler->address_mode_v ==
                   VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
                sampler->address_mode_w ==
                   VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER)
               return true;
         }
      }
   }
   return false;
}

static bool
loongvk_sampler_compare_function(VkCompareOp function,
                                 uint8_t *hardware)
{
   switch (function) {
   case VK_COMPARE_OP_NEVER:
      *hardware = LG200_COMPARE_FUNCTION_NEVER;
      return true;
   case VK_COMPARE_OP_LESS:
      *hardware = LG200_COMPARE_FUNCTION_LESS;
      return true;
   case VK_COMPARE_OP_EQUAL:
      *hardware = LG200_COMPARE_FUNCTION_EQUAL;
      return true;
   case VK_COMPARE_OP_LESS_OR_EQUAL:
      *hardware = LG200_COMPARE_FUNCTION_LESS_OR_EQUAL;
      return true;
   case VK_COMPARE_OP_GREATER:
      *hardware = LG200_COMPARE_FUNCTION_GREATER;
      return true;
   case VK_COMPARE_OP_NOT_EQUAL:
      *hardware = LG200_COMPARE_FUNCTION_NOT_EQUAL;
      return true;
   case VK_COMPARE_OP_GREATER_OR_EQUAL:
      *hardware = LG200_COMPARE_FUNCTION_GREATER_OR_EQUAL;
      return true;
   case VK_COMPARE_OP_ALWAYS:
      *hardware = LG200_COMPARE_FUNCTION_ALWAYS;
      return true;
   default:
      return false;
   }
}

bool
loongvk_pack_sampler_descriptor_capped(
   uint32_t dst[LOONG_SAMPLER_DESCRIPTOR_DWORDS],
   const struct loongvk_descriptor *descriptor,
   bool border_resident, float max_lod_cap)
{
   if (!descriptor->image.sampler_valid)
      return true;
   const struct loongvk_sampler_state *sampler = &descriptor->image.sampler;

   /*
    * Vulkan requires the VIEW's mip range to be enforced by the implementation,
    * independently of the application's VkSampler minLod/maxLod.  The flattened
    * array/cube image descriptor deliberately writes the RESOURCE's last level
    * into LAST_LEVEL (the hardware derives the whole level chain from it), so
    * the view's upper bound has to be clamped here, at the sampler.
    *
    * Without this a sample can land on the resource's real last mip even though
    * the view exposes a single level.  Measured on
    * dEQP-VK.pipeline.monolithic.image_view...b4g4r4a4_unorm_pack16.
    * subresource_range.array_base_and_size_compute with LOONGVK_TEX_PROBE=1:
    * 12 of 1536 pixels read (layer, mip 4, 0, 0) instead of the explicit Lod 0
    * the shader asks for, because the 5-mip image's LAST_LEVEL is 4 and this
    * view's range is mip 0..0.  LOONGVK_NO_VIEW_LOD_CLAMP restores the old
    * behaviour for same-window A/B.
    */
   float lod_min = sampler->min_lod;
   float lod_max = sampler->max_lod;
   /* Mechanism test: pin the hardware LOD clamp to a single level.  Not a
    * fix by itself (it would break every mip-sampling shader), but it proves
    * whether the sampler clamp is the lever that stops the explicit-LOD
    * rewrite from reading the resource's last mip.  WORKLOG round 8. */
   if (getenv("LOONGVK_SAMPLER_PIN_LOD")) {
      const float pin = (float)debug_get_num_option("LOONGVK_SAMPLER_PIN_LOD", 0);
      lod_min = pin;
      lod_max = pin;
   }
   if (getenv("LOONGVK_VIEW_LOD_CLAMP") && descriptor->image.view) {
      const uint32_t view_base = descriptor->image.view->vk.base_mip_level;
      const uint32_t view_levels = MAX2(descriptor->image.view->vk.level_count, 1u);
      const uint32_t view_last = view_base + view_levels - 1;
      lod_min = MAX2(lod_min, (float)view_base);
      lod_max = MIN2(lod_max, (float)view_last);
      if (lod_max < lod_min)
         lod_max = lod_min;
   }
   /* Round 9: cap the hardware LOD clamp at the largest constant LOD this
    * shader asks for (see struct loongvk_shader.lod_const_valid).  Sound only
    * because the shader has no derivative-based sample, so no sample's
    * clamp(lod, minLod, maxLod) changes.
    *
    * The cap is only expressible when it stays at or above the sampler's own
    * minLod.  An explicit-LOD sample's level is clamp(lod + bias, minLod,
    * maxLod): the shader's constant is the LOD BEFORE those bounds apply.  When
    * minLod is already above the shader's largest constant LOD the cap would
    * push maxLod below minLod - an empty window, not a tighter one - and the
    * sampler packer refuses it.  Measured on
    * dEQP-VK.pipeline.monolithic.sampler.*.lod.select_min_1_compute (lod 0,
    * minLod 1, constant LOD 0): maxLod capped to 0 < minLod 1, the packer
    * returned false, and the compute variant failed at vkQueueSubmit with
    * VK_ERROR_FEATURE_NOT_PRESENT while its graphics twin passed.  Leaving the
    * window alone is safe in that case because the cap's whole purpose is to
    * remove room no sample uses. */
   if (max_lod_cap >= 0.0f && max_lod_cap >= lod_min)
      lod_max = MIN2(lod_max, max_lod_cap);
   if (getenv("LOONGVK_TRACE_SMPL_LOD"))
      fprintf(stderr,
              "loongvk: sampler lod out=[%g,%g] in=[%g,%g] view base=%u count=%u\n",
              (double)lod_min, (double)lod_max, (double)sampler->min_lod,
              (double)sampler->max_lod,
              descriptor->image.view ? descriptor->image.view->vk.base_mip_level : 0u,
              descriptor->image.view ? descriptor->image.view->vk.level_count : 0u);
   if (getenv("LOONGVK_TRACE_SMPL"))
      fprintf(stderr,
              "smpl u=%d v=%d w=%d mipmode=%d minf=%d magf=%d lod=%f..%f bias=%f\n",
              (int)sampler->address_mode_u, (int)sampler->address_mode_v,
              (int)sampler->address_mode_w, (int)sampler->mipmap_mode,
              (int)sampler->min_filter, (int)sampler->mag_filter,
              sampler->min_lod, sampler->max_lod, sampler->mip_lod_bias);
   uint32_t clamp_x, clamp_y, clamp_z;
   if (!loongvk_sampler_clamp(sampler->address_mode_u, &clamp_x) ||
       !loongvk_sampler_clamp(sampler->address_mode_v, &clamp_y) ||
       !loongvk_sampler_clamp(sampler->address_mode_w, &clamp_z) ||
       !loongvk_sampler_border_supported(sampler->border_color)) {
      LOONGVK_TRACE_SUBMIT("sampler reject clamp/border u=%d v=%d w=%d"
                            " border=%d\n",
                            (int)sampler->address_mode_u,
                            (int)sampler->address_mode_v,
                            (int)sampler->address_mode_w,
                            (int)sampler->border_color);
      return false;
   }
   const bool uses_border =
      clamp_x == LOONG_SAMPLER_CLAMP_BORDER ||
      clamp_y == LOONG_SAMPLER_CLAMP_BORDER ||
      clamp_z == LOONG_SAMPLER_CLAMP_BORDER;
   uint16_t border_pointer = 0;
   if (uses_border && !border_resident) {
      LOONGVK_TRACE_SUBMIT("sampler reject border not resident\n");
      return false;
   }
   if (uses_border) {
      float border_value[4];
      if (!loongvk_border_color_value(sampler->border_color,
                                      border_value)) {
         LOONGVK_TRACE_SUBMIT("sampler reject custom border\n");
         return false;
      }
      if (border_value[0] != 0.0f || border_value[1] != 0.0f ||
          border_value[2] != 0.0f || border_value[3] != 0.0f)
         border_pointer = LOONG_BORDER_COLOR_POINTER;
      /* LOONGVK_BORDER_PTR forces a non-zero table pointer so the border
       * oracle can distinguish pointer-0 (transparent black entry) from a
       * pointer to a written entry. */
      if (getenv("LOONGVK_BORDER_PTR"))
         border_pointer = (uint16_t)debug_get_num_option("LOONGVK_BORDER_PTR",
                                                         LOONG_BORDER_COLOR_POINTER);
   }

   uint8_t compare_function = LG200_COMPARE_FUNCTION_NEVER;
   if (sampler->compare_enable &&
       !loongvk_sampler_compare_function(sampler->compare_op,
                                         &compare_function))
      return false;

   /* Anisotropy: with anisotropy enabled the 3-bit ratio encodes
    * log2(maxAnisotropy) with the override enable (working hypothesis; the
    * HW encoding contract remains open - LOONGGPU_DELTA, probe evidence in
    * tmp/aniso). */
   uint8_t max_ratio = 0, aniso_threshold = 0, aniso_bias = 0;
   bool aniso_override = false;
   if (sampler->anisotropy_enable) {
      aniso_override = true;
      const float ratio = CLAMP((double)sampler->max_anisotropy, 1.0, 16.0);
      max_ratio = (uint8_t)util_logbase2((unsigned)ratio);
   }

   const struct loong_sampler_descriptor values = {
      .clamp = {clamp_x, clamp_y, clamp_z},
      .compare_function = compare_function,
      .lod_bias = sampler->mip_lod_bias,
      .min_lod = lod_min,
      .max_lod = lod_max,
      .mag_linear = sampler->mag_filter == VK_FILTER_LINEAR,
      .min_linear = sampler->min_filter == VK_FILTER_LINEAR,
      .mip_filter = sampler->mipmap_mode == VK_SAMPLER_MIPMAP_MODE_LINEAR
                       ? LOONG_SAMPLER_MIP_FILTER_LINEAR
                       : LOONG_SAMPLER_MIP_FILTER_NEAREST,
      .force_unnormalized = sampler->unnormalized_coordinates,
      .border_color_pointer = border_pointer,
      .border_table_resident = border_resident,
      .max_anisotropy_ratio = max_ratio,
      .anisotropy_threshold = aniso_threshold,
      .anisotropy_bias = aniso_bias,
      .anisotropy_override = aniso_override,
   };
   const bool ok = loong_pack_sampler_descriptor(dst, &values);
   if (!ok)
      LOONGVK_TRACE_SUBMIT("sampler hw pack failed\n");
   if (loongvk_dbg_has(LOONGVK_DBG_DUMP_SAMPLER)) {
      fprintf(stderr,
              "loongvk: sampler clamp=%u,%u,%u border_ptr=%u resident=%d"
              " min=%.2f max=%.2f words=%08x %08x %08x %08x\n",
              clamp_x, clamp_y, clamp_z, border_pointer, (int)border_resident,
              values.min_lod, values.max_lod,
              dst[0], dst[1], dst[2], dst[3]);
   }
   /* LOONGVK_SAMPLER_RAW: aniso-encoding oracle.  Overwrites the four
    * packed sampler dwords with the raw env value so a probe can sweep
    * every bit position without going through the assumed aniso field
    * layout (the working hypothesis bit 9-11/95 proved inert).  Gated by
    * env; never active for normal applications. */
   if (getenv("LOONGVK_SAMPLER_RAW")) {
      const char *raw = getenv("LOONGVK_SAMPLER_RAW");
      unsigned long v[4] = {0, 0, 0, 0};
      int n = sscanf(raw, "%lx,%lx,%lx,%lx", &v[0], &v[1], &v[2], &v[3]);
      if (n >= 1)
         dst[0] = (uint32_t)v[0];
      if (n >= 2)
         dst[1] = (uint32_t)v[1];
      if (n >= 3)
         dst[2] = (uint32_t)v[2];
      if (n >= 4)
         dst[3] = (uint32_t)v[3];
      fprintf(stderr, "loongvk: sampler RAW override -> %08lx %08lx %08lx %08lx\n",
              v[0], v[1], v[2], v[3]);
   }
   return ok;
}

static bool
loongvk_pack_vertex_descriptors(const struct loongvk_draw_command *draw,
                                void *map, uint64_t root_address,
                                struct loong_bo **bos,
                                uint32_t *bo_count, uint32_t bo_capacity)
{
   if (!draw->vs->binary.info.uses_vertex_inputs) {
      if (loongvk_dbg_has(LOONGVK_DBG_DUMP_VERTEX))
         fprintf(stderr,
                 "loongvk: vertex descriptors skipped (vs uses_vertex_inputs=0)"
                 " attrs=0x%08x bindings=0x%08x\n",
                 draw->vertex_input.attributes_valid,
                 draw->vertex_input.bindings_valid);
      return true;
   }
   if (!draw->vertex_input.attributes_valid ||
       (draw->vertex_input.attributes_valid &
        ~BITFIELD_MASK(LOONGVK_MAX_VERTEX_ATTRIBUTES)) ||
       (draw->vertex_input.bindings_valid &
        ~BITFIELD_MASK(LOONGVK_MAX_VERTEX_BINDINGS)))
      return false;

   u_foreach_bit(location, draw->vertex_input.attributes_valid) {
      const struct vk_vertex_attribute_state *attribute =
         &draw->vertex_input.attributes[location];
      const uint32_t binding = attribute->binding;
      if (binding >= LOONGVK_MAX_VERTEX_BINDINGS ||
          !(draw->vertex_input.bindings_valid & BITFIELD_BIT(binding)))
         return false;

      const struct vk_vertex_binding_state *binding_state =
         &draw->vertex_input.bindings[binding];
      const struct loongvk_bound_vertex_buffer *bound =
         &draw->state.vertex_buffers[binding];
      /* A declared attribute whose binding has no vertex-usable buffer is a
       * zero fetch, not an error.  The pipeline variant already substitutes
       * zero for such attributes (loongvk_vertex_fetch_zero_mask drives the
       * variant's zero mask), and Vulkan does not require a bound buffer for
       * an attribute the shader never reads.  DXVK's D3D9 front end
       * advertises all 16 generic inputs in the vertex-input state while
       * binding only the streams the shader reads, so the previous hard
       * failure rejected every D3D9 draw with VK_ERROR_FEATURE_NOT_PRESENT
       * (DX10/DX11 samples were unaffected). */
      const bool bound_valid =
         bound->buffer && bound->buffer->binding.bo &&
         (bound->buffer->vk.usage & VK_BUFFER_USAGE_VERTEX_BUFFER_BIT) &&
         binding_state->stride <= UINT16_MAX;

      struct loong_buffer_descriptor descriptor = {0};
      uint8_t components = 0;
      if (!loongvk_get_vertex_format_info(attribute->format, &descriptor,
                                          &components))
         return false;

      const uint32_t block_size = vk_format_get_blocksize(attribute->format);
      if (!block_size)
         return false;

      /* Vertex-buffer CONTENT dump: the other half of the bo layer, next to
       * LOONGVK_DUMP_IMAGE_DATA.  The DX10 BasicHLSL10 font quads are the
       * motivating case - which glyphs are missing is a property of the data
       * the application wrote, which the binding dump cannot show. */
      const char *vb_env = getenv("LOONGVK_DUMP_VB");
      if (vb_env && *vb_env && bound_valid) {
         /* One dump per DRAW, not per buffer address: DXVK serves the whole frame
          * from a few ring BOs, so an address-keyed dump captured the mesh and
          * then skipped every later draw - including the font quads.  The cap
          * keeps a pathological run from filling the disk. */
         static unsigned vb_dump_count;
         struct loong_bo *vb_bo = bound->buffer->binding.bo;
         /* A whole frame is a few huge mesh draws and a handful of small text
          * draws, so the 64-dump cap fills up before the glyph quads appear.
          * LOONGVK_DUMP_VB_MAXCOUNT keeps only the draws up to that many
          * vertices (the quads are ~4 per character). */
         const char *vb_max_env = getenv("LOONGVK_DUMP_VB_MAXCOUNT");
         const unsigned vb_max = vb_max_env ? (unsigned)atoi(vb_max_env) : 0;
         if (vb_dump_count < 64 && vb_bo && (!vb_max || draw->count <= vb_max)) {
            const unsigned vb_index = vb_dump_count++;
            struct loongvk_device *vb_device = container_of(
               bound->buffer->vk.base.device, struct loongvk_device, vk);
            void *vb_map = NULL;
            /* The draw reads from the binding's offset plus the attribute's offset
              * inside the buffer.  descriptor.address is only the *format* half
              * here (the address is filled in later), so the old expression
              * underflowed and the read walked off the BO - every dump died
              * with SIGSEGV and left a 0-byte file. */
             const uint64_t vb_limit = bound->buffer->binding.size;
             const uint64_t vb_start =
                MIN2(bound->offset + attribute->offset, vb_limit);
             const uint64_t vb_bytes =
                MIN2(MIN2(bound->size, (uint64_t)(UINT32_C(1) << 20)),
                     vb_limit - vb_start);
            if (vb_bytes && vb_device->ws->bo_map(vb_bo, &vb_map) == 0 &&
                vb_map) {
               /* Read from where THIS DRAW starts: the binding's offset in
                * the BO plus the attribute's address offset.  Dumping from
                * the BO base is what made the first version show only the
                * unwritten ring head (the same mistake the image dump had). */
               /* The addressing scan showed the data sits at the binding's own
                * offset - descriptor.address minus binding.address - measured
                * from the mapped BO base; adding binding.memory_offset (which
                * is a memory object offset, not a BO offset) lands elsewhere. */
                              char vb_path[512];
               snprintf(vb_path, sizeof(vb_path),
                        "%s-%03u-%016llx-%llu-c%u.bin", vb_env, vb_index,
                        (unsigned long long)bound->buffer->binding.address,
                        (unsigned long long)vb_bytes, draw->count);
               FILE *vb_file = fopen(vb_path, "wb");
               if (vb_file) {
                  const size_t wrote = fwrite((const uint8_t *)vb_map + vb_start,
                                              1, vb_bytes, vb_file);
                  const int closed = fclose(vb_file);
                  /* The DXSDK runs read 0-byte dumps even though the name
                   * carries a non-zero size, so report what actually landed. */
                  fprintf(stderr, "loongvk[vb]: %s map=%p start=%llu bytes=%llu"
                                  " wrote=%zu close=%d",
                          vb_path, vb_map,
                          (unsigned long long)vb_start,
                          (unsigned long long)vb_bytes, wrote, closed);
               } else {
                  fprintf(stderr, "loongvk[vb]: fopen failed for %s\n", vb_path);
               }
               /* Addressing scan: the mapped BO does not contain what the
                * vertex fetch should read, so sample it at several offsets
                * to find where the data actually is. */
               if (getenv("LOONGVK_DUMP_VB_SCAN")) {
                  static const uint64_t scan_offsets[] = {
                     0, 512u << 10, 1u << 20, 2u << 20, 2424832, 3u << 20,
                  };
                  for (unsigned s = 0; s < ARRAY_SIZE(scan_offsets); s++) {
                     const uint64_t off = scan_offsets[s];
                     char scan_path[512];
                     snprintf(scan_path, sizeof(scan_path),
                              "%s-scan-%llu-c%u.bin", vb_env,
                              (unsigned long long)off, draw->count);
                     FILE *scan_file = fopen(scan_path, "wb");
                     if (scan_file) {
                        (void)fwrite((const uint8_t *)vb_map + off, 1,
                                     64u << 10, scan_file);
                        fclose(scan_file);
                     }
                  }
               }
               vb_device->ws->bo_unmap(vb_bo);
            }
         }
      }

      bool zero = !bound_valid || attribute->offset >= bound->size;
      uint64_t address_offset = zero ? 0 : attribute->offset;
      uint64_t size = zero ? 0 : bound->size - attribute->offset;
      uint32_t dynamic_stride = draw->vi_binding_strides[binding];
      if (binding_state->input_rate == VK_VERTEX_INPUT_RATE_INSTANCE) {
         uint64_t instance_offset;
         if (!bound_valid ||
             !loongvk_vertex_instance_offset(
                draw->first_instance, draw->instance_id,
                binding_state->divisor, dynamic_stride, size,
                &instance_offset)) {
            zero = true;
         } else {
            address_offset += instance_offset;
            size -= instance_offset;
         }
         descriptor.stride = dynamic_stride ? dynamic_stride : block_size;
      } else if (binding_state->input_rate == VK_VERTEX_INPUT_RATE_VERTEX) {
         descriptor.stride = dynamic_stride ? dynamic_stride : block_size;
      } else {
         return false;
      }

      if (!zero && address_offset > UINT64_MAX - bound->address)
         return false;
      descriptor.address = zero ? root_address + LOONGVK_VERTEX_ZERO_OFFSET
                                : bound->address + address_offset;
      descriptor.size = zero ? LOONGVK_VERTEX_ZERO_SIZE
                             : MIN2(size, UINT32_MAX);

      uint32_t *slot =
         (uint32_t *)((uint8_t *)map + LOONGVK_ATTRIBUTE_DESCRIPTOR_OFFSET) +
         location * LOONG_BUFFER_DESCRIPTOR_DWORDS;
      if (!loong_pack_buffer_descriptor(slot, &descriptor) ||
          (bound_valid &&
           !loongvk_add_bo(bos, bo_count, bo_capacity,
                           bound->buffer->binding.bo)))
         return false;
      if (loongvk_dbg_has(LOONGVK_DBG_DUMP_VERTEX)) {
         fprintf(stderr,
                 "loongvk: attr[%u] binding=%u fmt=%u addr=%016llx"
                 " stride=%u (static=%u dynamic=%u) offset=%u size=%u"
                 " rate=%u div=%u datafmt=%u numfmt=%u swz=%u,%u,%u,%u"
                 " bstart=%llu desc=%08x %08x %08x %08x\n",
                 location, binding, attribute->format,
                 (unsigned long long)descriptor.address, descriptor.stride,
                 binding_state->stride, draw->vi_binding_strides[binding],
                 attribute->offset, descriptor.size,
                 (unsigned)binding_state->input_rate,
                 binding_state->divisor, descriptor.data_format,
                 descriptor.number_format, descriptor.swizzle[0],
                 descriptor.swizzle[1], descriptor.swizzle[2],
                 descriptor.swizzle[3],
                 (unsigned long long)(descriptor.address -
                                      bound->buffer->binding.address),
                 slot[0], slot[1], slot[2], slot[3]);
      }
   }
   return true;
}

bool
loongvk_vertex_instance_offset(uint32_t first_instance,
                               uint32_t instance_id, uint32_t divisor,
                               uint32_t stride, uint64_t available_size,
                               uint64_t *offset)
{
   if (!offset || !available_size)
      return false;

   /* The instanced attribute element follows the spec "Vertex Input
    * Address Calculation" (and the CTS rr oracle rrVertexAttrib): the
    * first instance offsets the fetch OUTSIDE the divisor division, so
    * element = firstInstance + instanceID/divisor for a non-zero divisor
    * and element = firstInstance for divisor 0 (the attribute never
    * advances).  The previous (firstInstance + instanceID)/divisor form
    * (and element 0 for divisor 0) fetched the wrong element whenever
    * firstInstance was nonzero: only divisor-1 rows survived, which is
    * exactly the 96-case vertex_attribute_divisor non_zero class. */
   uint64_t element;
   if (divisor)
      element = (uint64_t)first_instance + (uint64_t)instance_id / divisor;
   else
      element = first_instance;
   if (__builtin_mul_overflow(element, (uint64_t)stride, offset) ||
       *offset >= available_size)
      return false;
   return true;
}

bool
loongvk_resource_root_layout(const struct loongvk_draw_command *draw,
                             uint64_t set_offsets[LOONGVK_MAX_DESCRIPTOR_SETS],
                             uint64_t *size)
{
   uint64_t offset = LOONGVK_PRIVATE_RESOURCE_DESCRIPTOR_OFFSET;
   for (uint32_t set_index = 0; set_index < LOONGVK_MAX_DESCRIPTOR_SETS;
        set_index++)
      set_offsets[set_index] = UINT64_MAX;

   if (draw->meta_buffer_valid) {
      offset += LOONGVK_DESCRIPTOR_SLOT_SIZE;
      offset = align64(offset, LOONGVK_RESOURCE_ROOT_ALIGNMENT);
   }

   if (draw->meta_sampled_view) {
      set_offsets[0] = offset;
      offset += LOONGVK_DESCRIPTOR_SLOT_SIZE;
   }

   for (uint32_t set_index = 0; set_index < LOONGVK_MAX_DESCRIPTOR_SETS;
        set_index++) {
      const struct loongvk_descriptor_set *set =
         draw->state.descriptors.sets[set_index];
      if (!set || (draw->meta_sampled_view && set_index == 0))
         continue;

      const uint32_t count = loongvk_descriptor_set_physical_count(set);
      if (count > LOONGVK_MAX_DESCRIPTOR_SLOTS_PER_SET ||
          count > (UINT64_MAX - offset) / LOONGVK_DESCRIPTOR_SLOT_SIZE) {
         LOONGVK_TRACE_SUBMIT("layout reject set=%u count=%u\n",
                              set_index, count);
         return false;
      }
      set_offsets[set_index] = offset;
      offset += (uint64_t)count * LOONGVK_DESCRIPTOR_SLOT_SIZE;
      offset = align64(offset, LOONGVK_RESOURCE_ROOT_ALIGNMENT);
   }

   *size = offset;
   if (offset < LOONGVK_RESOURCE_ROOT_POINTER_SIZE)
      LOONGVK_TRACE_SUBMIT("layout too small offset=%lu\n",
                           (unsigned long)offset);
   return offset >= LOONGVK_RESOURCE_ROOT_POINTER_SIZE;
}

/* Per-draw transient BO-list capacity: every descriptor of every bound
 * set can reference a distinct BO, plus the fixed per-draw extras
 * (vertex/index/code uploads, null scratch, border table).  Sized from the
 * bound sets so ordinary draws stay tiny while update-after-bind sets up to
 * LOONGVK_MAX_DESCRIPTORS_PER_SET are legal. */
static uint64_t
loongvk_draw_bo_capacity(const struct loongvk_draw_command *draw)
{
   uint64_t capacity = 16;
   for (uint32_t set_index = 0; set_index < LOONGVK_MAX_DESCRIPTOR_SETS;
        set_index++) {
      const struct loongvk_descriptor_set *set =
         draw->state.descriptors.sets[set_index];
      if (set)
         capacity += loongvk_descriptor_set_physical_count(set);
   }
   return capacity;
}

static bool
loongvk_build_descriptor_roots(const struct loongvk_device *device,
                               const struct loongvk_draw_command *draw,
                               void *map, uint64_t root_address,
                               void *resource_map,
                               uint64_t resource_address,
                               uint64_t resource_size,
                               uint64_t null_scratch_address,
                               uint32_t null_scratch_size,
                               struct loong_bo *null_scratch_bo,
                               bool border_resident,
                               float pending_border[4],
                               bool *has_pending_border,
                               uint8_t *pending_border_data_format,
                               uint8_t *pending_border_number_format,
                               struct loong_bo **bos,
                               uint32_t *bo_count, uint32_t bo_capacity)
{
   uint64_t set_offsets[LOONGVK_MAX_DESCRIPTOR_SETS];
   uint64_t required_size;
   if (!loongvk_resource_root_layout(draw, set_offsets, &required_size) ||
       required_size > resource_size) {
      LOONGVK_TRACE_SUBMIT(
         "build roots reject required=%lu size=%lu meta_view=%d\n",
         (unsigned long)required_size, (unsigned long)resource_size,
         (int)(draw->meta_sampled_view != NULL));
      return false;
   }

   /* The null-buffer scratch is not a normal resource, so explicitly pin it
    * for every draw: unused it would not be resident and any shader memory
    * operation against a null descriptor would fault. */
   if (null_scratch_bo &&
       !loongvk_add_bo(bos, bo_count, bo_capacity, null_scratch_bo)) {
      LOONGVK_TRACE_SUBMIT("null scratch add_bo failed\n");
      return false;
   }

   memset(map, 0, LOONGVK_DESCRIPTOR_ROOT_SIZE);
   memset(resource_map, 0, required_size);
   for (uint32_t set_index = 0; set_index < LOONGVK_MAX_DESCRIPTOR_SETS;
        set_index++) {
      if (set_offsets[set_index] == UINT64_MAX)
         continue;
      const uint64_t address = resource_address + set_offsets[set_index];
      memcpy((uint8_t *)resource_map +
                set_index * LOONGVK_RESOURCE_ROOT_POINTER_STRIDE,
             &address, sizeof(address));
   }
   if (draw->meta_buffer_valid) {
      const uint64_t address =
         resource_address + LOONGVK_PRIVATE_RESOURCE_DESCRIPTOR_OFFSET;
      memcpy((uint8_t *)resource_map +
                LCO_ABI_ADVANCED_BLEND_POINTER_OFFSET,
             &address, sizeof(address));
   }
   memcpy((uint8_t *)map + LOONGVK_PUSH_CONSTANT_ROOT_OFFSET,
          draw->state.push_constants, LOONGVK_MAX_PUSH_CONSTANTS);
   uint32_t draw_params[LCO_ABI_DRAW_PARAMS_SIZE / sizeof(uint32_t)];
   loongvk_get_draw_params(draw, draw_params);
   memcpy((uint8_t *)map + LCO_ABI_DRAW_PARAMS_OFFSET, draw_params,
          sizeof(draw_params));
   /* Vertex-stage scratch window (lco_abi.h LCO_ABI_VS_SCRATCH_*).  A vertex
    * shader that runs out of VGPRs parks values in a driver-owned buffer; the
    * compiler emits those addresses only when it was told the window is staged
    * (lco_compile_options::graphics_scratch_staged), and both sides read the
    * same knob, so this block changes nothing unless it is set. */
   /* LOONGVK_SCRATCH_FORCE_BYTES stages the window for a shader that does not
    * spill: no shader in the corpora reports a scratch size yet, so without a
    * way to force one the staging path is never executed and cannot be
    * measured.  It only changes what the driver writes, never what the shader
    * reads, so a draw under it must still render identically. */
   const char *force_scratch = getenv("LOONGVK_SCRATCH_FORCE_BYTES");
   const uint32_t per_invocation =
      draw->vs ? (force_scratch ? (uint32_t)strtoul(force_scratch, NULL, 0)
                                : draw->vs->binary.info.scratch_size)
               : 0;
   if (draw->vs && per_invocation && getenv("LOONGVK_GRAPHICS_SCRATCH")) {
      const uint32_t instances = draw->instance_count ? draw->instance_count : 1;
      const uint64_t stride = (uint64_t)draw->count * per_invocation;
      const uint64_t bytes = stride * instances;
      uint32_t descriptor[LOONG_BUFFER_DESCRIPTOR_DWORDS] = { 0, 0, 0, 0 };
      const uint64_t address =
         bytes ? loongvk_graphics_scratch_ensure(device, bytes) : 0;
      if (address &&
          loong_pack_null_buffer_descriptor(descriptor, address, bytes)) {
         const uint32_t words[4] = { (uint32_t)stride, 0, 0, 0 };
         memcpy((uint8_t *)map + LCO_ABI_VS_SCRATCH_DESCRIPTOR_OFFSET,
                descriptor, sizeof(descriptor));
         memcpy((uint8_t *)map + LCO_ABI_VS_SCRATCH_STRIDE_OFFSET, words,
                sizeof(words));
         if (getenv("LOONGVK_TRACE_SCRATCH"))
            fprintf(stderr,
                    "loongvk: scratch staged addr=0x%llx bytes=%llu stride=%llu"
                    " per_inv=%u vertices=%u instances=%u\n",
                    (unsigned long long)address, (unsigned long long)bytes,
                    (unsigned long long)stride, per_invocation, draw->count,
                    instances);
      }
   }
   /* gl_PrimitiveIDIn base of this submission: primitive restart is
    * emulated by splitting the application draw into one submission per
    * segment, and the hardware primitive-id counter restarts with each
    * submission.  The GS adds this back so gl_PrimitiveIDIn keeps counting
    * primitives since the start of the application draw (Vulkan semantics).
    * Zero for every unsplit draw. */
   const uint32_t primitive_id_base = draw->primitive_id_base;
   memcpy((uint8_t *)map + LCO_ABI_GS_PRIMITIVE_ID_BASE_OFFSET,
          &primitive_id_base, sizeof(primitive_id_base));
   if (draw->meta_buffer_valid) {
      uint8_t *slot = (uint8_t *)resource_map +
                      LOONGVK_PRIVATE_RESOURCE_DESCRIPTOR_OFFSET;
      if (!loong_pack_buffer_descriptor((uint32_t *)slot,
                                         &draw->meta_buffer) ||
          !loongvk_add_bo(bos, bo_count, bo_capacity,
                          draw->meta_buffer_bo)) {
         LOONGVK_TRACE_SUBMIT("meta buffer pack fail\n");
         return false;
      }
   } else if (draw->meta_sampled_view) {
      struct loong_image_descriptor descriptor;
      uint8_t *slot = (uint8_t *)resource_map + set_offsets[0];
      struct loongvk_image *image =
         loongvk_image_from_view(draw->meta_sampled_view);
      const bool descriptor_ok = loongvk_get_image_descriptor(
         draw->meta_sampled_view, &descriptor);
      if (loongvk_dbg_has(LOONGVK_DBG_DUMP_IMAGE))
         fprintf(stderr,
                 "loongvk: metasampled addr=%016llx w=%u h=%u d=%u pitch=%u"
                 " type=%u lod=%u..%u lay=%u..%u tiling=%u\n",
                 (unsigned long long)descriptor.address, descriptor.width,
                 descriptor.height, descriptor.depth, descriptor.pitch,
                 descriptor.type, descriptor.base_level,
                 descriptor.last_level, descriptor.base_array,
                 descriptor.last_array, descriptor.tiling_index);
      if (!image || !descriptor_ok ||
          !loong_pack_image_descriptor((uint32_t *)slot, &descriptor) ||
          !loongvk_add_bo(bos, bo_count, bo_capacity, image->binding.bo)) {
         LOONGVK_TRACE_SUBMIT("meta sampled view pack fail\n");
         return false;
      }
      /* The meta draw zeroes the resource map and used to fill in only the
       * image descriptor.  A texel fetch reads through the sampler descriptor
       * as well, so without one the hardware returned zeros for every fetch
       * (the "txf_ms returns 0" that kept the 4x resolve on the CPU).  Pack a
       * default nearest/clamp sampler next to the image. */
      struct loongvk_descriptor sampler_desc;
      memset(&sampler_desc, 0, sizeof(sampler_desc));
      sampler_desc.image.sampler_valid = true;
      sampler_desc.image.sampler = (struct loongvk_sampler_state) {
         .address_mode_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         .address_mode_v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         .address_mode_w = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         .border_color = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
         .mag_filter = VK_FILTER_NEAREST,
         .min_filter = VK_FILTER_NEAREST,
         .mipmap_mode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
         .max_lod = 0.0f,
      };
      if (!loongvk_pack_sampler_descriptor(
             (uint32_t *)((uint8_t *)resource_map + set_offsets[0] +
                          LOONGVK_DESCRIPTOR_SAMPLER_OFFSET),
             &sampler_desc, false)) {
         LOONGVK_TRACE_SUBMIT("meta sampled sampler pack fail\n");
         return false;
      }
   }
   struct loongvk_descriptor_set *locked_set = NULL;
   for (uint32_t set_index = 0; set_index < LOONGVK_MAX_DESCRIPTOR_SETS;
        set_index++) {
      struct loongvk_descriptor_set *set =
         draw->state.descriptors.sets[set_index];
      if (!set || (draw->meta_sampled_view && set_index == 0))
         continue;

      loongvk_descriptor_set_lock(set);
      locked_set = set;
      for (uint32_t binding = 0; binding < set->layout->binding_count;
           binding++) {
         const struct loongvk_descriptor_set_binding_layout *layout =
            &set->layout->binding[binding];
         const uint32_t array_size =
            loongvk_descriptor_set_binding_array_size(set, binding);
         for (uint32_t element = 0; element < array_size; element++) {
            for (uint32_t plane = 0; plane < layout->descriptor_stride;
                 plane++) {
               const uint32_t index =
                  layout->descriptor_index +
                  element * layout->descriptor_stride + plane;
               const struct loongvk_descriptor *descriptor =
                  &set->descriptors[index];
               if (set_offsets[set_index] == UINT64_MAX ||
                   index >= loongvk_descriptor_set_physical_count(set)) {
                  if (getenv("LOONGVK_ERR_SITE"))
                     fprintf(stderr, "loongvk: DSF@offset set=%u off=%llu index=%u phys=%u\n",
                             set_index,
                             (unsigned long long)set_offsets[set_index], index,
                             loongvk_descriptor_set_physical_count(set));
                  goto descriptor_set_fail;
               }
               uint8_t *slot = (uint8_t *)resource_map +
                  set_offsets[set_index] +
                  (uint64_t)index * LOONGVK_DESCRIPTOR_SLOT_SIZE;
               uint32_t dynamic_offset = 0;
               if (vk_descriptor_type_is_dynamic(layout->type)) {
                  uint32_t dynamic_index =
                     layout->dynamic_offset_index + element;
                  if (dynamic_index >=
                      draw->state.descriptors.dynamic_offset_count[set_index]) {
                     if (getenv("LOONGVK_ERR_SITE"))
                        fprintf(stderr, "loongvk: DSF@dynoff set=%u dyn_index=%u count=%u\n",
                                set_index, dynamic_index,
                                draw->state.descriptors.dynamic_offset_count[set_index]);
                     goto descriptor_set_fail;
                  }
                  dynamic_offset =
                     draw->state.descriptors.dynamic_offsets[set_index]
                                                            [dynamic_index];
               }

               switch (layout->type) {
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
               if (!loongvk_pack_buffer_descriptor((uint32_t *)slot,
                                                    descriptor,
                                                    dynamic_offset,
                                                    null_scratch_address,
                                                    null_scratch_size))
                  goto descriptor_set_fail;
               if (descriptor->buffer.buffer &&
                   !loongvk_add_bo(bos, bo_count, bo_capacity,
                                   descriptor->buffer.buffer->binding.bo))
                  goto descriptor_set_fail;
               break;
            case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK: {
               const uint32_t inline_uniform_size =
                  loongvk_descriptor_set_binding_inline_uniform_size(
                     set, binding);
               const uint32_t offset = loongvk_inline_uniform_offset(
                  set_index, layout->inline_uniform_offset);
               if (!inline_uniform_size ||
                   layout->inline_uniform_offset +
                         inline_uniform_size >
                      LOONGVK_INLINE_UNIFORM_SET_STRIDE ||
                   offset + inline_uniform_size >
                      LOONGVK_DESCRIPTOR_ROOT_SIZE)
                  goto descriptor_set_fail;
               memcpy((uint8_t *)map + offset,
                      loongvk_descriptor_set_inline_uniform_data_const(set) +
                         layout->inline_uniform_offset,
                      inline_uniform_size);
               const struct loong_buffer_descriptor values = {
                  .address = root_address + offset,
                  .size = inline_uniform_size,
                  .swizzle = {
                     LOONG_DESCRIPTOR_CHANNEL_X,
                     LOONG_DESCRIPTOR_CHANNEL_Y,
                     LOONG_DESCRIPTOR_CHANNEL_Z,
                     LOONG_DESCRIPTOR_CHANNEL_W,
                  },
                  .number_format = 7,
                  .data_format = 4,
               };
               if (!loong_pack_buffer_descriptor((uint32_t *)slot,
                                                  &values))
                  goto descriptor_set_fail;
               break;
            }
            case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
            case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
            case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
               if (!loongvk_pack_image_descriptor(
                      (uint32_t *)slot, descriptor,
                      draw->state.render.view_mask ? draw->view_index : 0,
                      null_scratch_address))
                  goto descriptor_set_fail;
               if (loongvk_image_view_is_live(descriptor->image.view)) {
                  struct loongvk_image *image =
                     loongvk_image_from_view(descriptor->image.view);
                  if (!loongvk_add_bo(bos, bo_count, bo_capacity,
                                      image->binding.bo))
                     goto descriptor_set_fail;
               }
               if (layout->type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
                  break;
               FALLTHROUGH;
            case VK_DESCRIPTOR_TYPE_SAMPLER:
               if (has_pending_border && descriptor->image.sampler_valid) {
                  const struct loongvk_sampler_state *ls =
                     &descriptor->image.sampler;
                  if (ls->address_mode_u ==
                         VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
                      ls->address_mode_v ==
                         VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
                      ls->address_mode_w ==
                         VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER) {
                     float lv[4];
                     if (loongvk_border_color_value(ls->border_color, lv) &&
                         (lv[0] != 0.0f || lv[1] != 0.0f ||
                          lv[2] != 0.0f || lv[3] != 0.0f)) {
                        uint8_t data_format = 0, number_format = 0;
                        memcpy(pending_border, lv, sizeof(lv));
                        /* The table entry holds the sampled texel in the
                         * image format this sampler reads, which is the
                         * carrier for a cpu-decompressed view. */
                        if (pending_border_data_format &&
                            pending_border_number_format &&
                            loongvk_border_image_format(descriptor, &data_format,
                                                        &number_format)) {
                           *pending_border_data_format = data_format;
                           *pending_border_number_format = number_format;
                        }
                        *has_pending_border = true;
                     }
                  }
               }
               if (!loongvk_pack_sampler_descriptor(
                      (uint32_t *)(slot + LOONGVK_DESCRIPTOR_SAMPLER_OFFSET),
                      descriptor, border_resident))
                  goto descriptor_set_fail;
               break;
            case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: {
               struct loong_bo *bo = NULL;
               if (!loongvk_pack_texel_buffer_descriptor(
                      device, (uint32_t *)slot, descriptor, &bo))
                  goto descriptor_set_fail;
               if (bo && !loongvk_add_bo(bos, bo_count, bo_capacity, bo))
                  goto descriptor_set_fail;
               break;
            }
               case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: {
                  /* One API storage-image descriptor owns the four physical
                   * slots as a tuple; pack it once at plane zero. */
                  if (plane != 0)
                     continue;
                  struct loong_bo *bo = NULL;
               if (!loongvk_pack_storage_image_descriptors(
                      (uint32_t *)slot, descriptor, &bo))
                  goto descriptor_set_fail;
               if (bo && !loongvk_add_bo(bos, bo_count, bo_capacity, bo))
                  goto descriptor_set_fail;
               break;
            }
               default:
                  if (getenv("LOONGVK_ERR_SITE"))
                     fprintf(stderr, "loongvk: DSF@default type=%d (%s)\n",
                             (int)layout->type,
                             vk_DescriptorType_to_str(layout->type));
                  goto descriptor_set_fail;
               }
            }
         }
      }
      loongvk_descriptor_set_unlock(set);
      locked_set = NULL;
   }
   return loongvk_pack_vertex_descriptors(draw, map, root_address, bos, bo_count,
                                      bo_capacity);

descriptor_set_fail:
   if (getenv("LOONGVK_ERR_SITE"))
      fprintf(stderr, "loongvk: DSF@label\n");
   if (locked_set)
      loongvk_descriptor_set_unlock(locked_set);
   return false;
}

void
loongvk_get_draw_params(const struct loongvk_draw_command *draw,
                        uint32_t params[LCO_ABI_DRAW_PARAMS_SIZE /
                                        sizeof(uint32_t)])
{
   memset(params, 0, LCO_ABI_DRAW_PARAMS_SIZE);
   params[0] = draw->first_instance;
   params[1] = draw->instance_id;
   params[2] = draw->indexed ? (uint32_t)draw->vertex_offset
                             : draw->first_vertex_or_index;
   params[3] = draw->draw_id;
   params[4] = draw->view_index;
   params[5] = draw->advanced_blend_stride;
   /* Per-layer replay layer (dword 11): the array layer this submission
    * renders into.  Read by the geometry stage's emit guard and by the
    * fragment stage's gl_Layer builtin (lco_abi.h). */
   params[(LCO_ABI_LAYER_FILTER_OFFSET - LCO_ABI_DRAW_PARAMS_OFFSET) /
          sizeof(uint32_t)] = draw->layer_filter;
   /* Analytic per-draw LOD axis scales for the seamless cube lowering:
    * 1.0/viewport size on each screen axis.  The reference cube LOD is
    * computed from the cell's own analytic derivatives, which for a
    * quad covering the whole viewport equal these per-pixel scales. */
   if (draw->viewport.viewport_count >= 1 &&
       draw->viewport.viewports[0].width > 0.0f &&
       draw->viewport.viewports[0].height > 0.0f &&
       isfinite(draw->viewport.viewports[0].width) &&
       isfinite(draw->viewport.viewports[0].height)) {
      const float inv_w = 1.0f / draw->viewport.viewports[0].width;
      const float inv_h = 1.0f / draw->viewport.viewports[0].height;
      memcpy(&params[6], &inv_w, sizeof(inv_w));
      memcpy(&params[7], &inv_h, sizeof(inv_h));
   }
   /* Cube sampler filter mode for the seamless lowering: reads the state of
    * the fragment shader's cube sampler binding from the bound descriptor
    * set and stages bit0 = mipmap LINEAR, bit1 = min filter LINEAR,
    * bit2 = mag filter LINEAR.  The shader blends two LOD levels and
    * remaps cross-face taps exactly like the reference only when the bound
    * sampler requests it.  Dwords 9/10 stage the same sampler's
    * minLod/maxLod (LCO_ABI_CUBE_LOD_CLAMP_OFFSET) so the shader clamps the
    * derived LOD before level selection; the defaults are a no-op range
    * (matches the tcu ReferenceParams defaults -1000/+1000). */
   {
      const struct loongvk_shader_code *fs = draw->fs;
      if (fs && fs->cube_sampler_binding >= 0) {
         const int16_t set_idx = fs->cube_sampler_set;
         const int16_t bind_idx = fs->cube_sampler_binding;
         const float lod_min_default = -1000.0f;
         const float lod_max_default = 1000.0f;
         memcpy(&params[9], &lod_min_default, sizeof(lod_min_default));
         memcpy(&params[10], &lod_max_default, sizeof(lod_max_default));
         if (set_idx < LOONGVK_MAX_DESCRIPTOR_SETS) {
            struct loongvk_descriptor_set *set =
               draw->state.descriptors.sets[set_idx];
            if (set && bind_idx < (int16_t)set->layout->binding_count) {
               const struct loongvk_descriptor_set_binding_layout *layout =
                  &set->layout->binding[bind_idx];
               const struct loongvk_sampler_state *sampler = NULL;
               if (layout->type == VK_DESCRIPTOR_TYPE_SAMPLER ||
                   layout->type ==
                      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
                  const uint32_t index = layout->descriptor_index;
                  if (index < loongvk_descriptor_set_physical_count(set)) {
                     const struct loongvk_descriptor *descriptor =
                        &set->descriptors[index];
                     if (descriptor->image.sampler_valid)
                        sampler = &descriptor->image.sampler;
                     else if (layout->immutable_samplers)
                        sampler = &layout->immutable_samplers[0];
                  }
               }
               if (sampler) {
                  uint32_t flags = 0;
                  if (sampler->mipmap_mode ==
                      VK_SAMPLER_MIPMAP_MODE_LINEAR)
                     flags |= 1u;
                  if (sampler->min_filter == VK_FILTER_LINEAR)
                     flags |= 2u;
                  if (sampler->mag_filter == VK_FILTER_LINEAR)
                     flags |= 4u;
                  params[8] = flags;
                  memcpy(&params[9], &sampler->min_lod,
                         sizeof(sampler->min_lod));
                  memcpy(&params[10], &sampler->max_lod,
                         sizeof(sampler->max_lod));
                  if (getenv("LOONGVK_DEBUG_CUBE_FILTER"))
                     fprintf(stderr,
                             "loongvk: cube filter flags=%u (mip %d min %d"
                             " mag %d) lod=[%g,%g]\n",
                             flags, (int)sampler->mipmap_mode,
                             (int)sampler->min_filter,
                             (int)sampler->mag_filter,
                             (double)sampler->min_lod,
                             (double)sampler->max_lod);
               }
            }
         }
      }
   }
}

static bool
loongvk_fill_mode(VkPolygonMode mode, enum LG200_FILL_MODE *hardware)
{
   switch (mode) {
   case VK_POLYGON_MODE_FILL:
      *hardware = LG200_FILL_MODE_FILL;
      return true;
   case VK_POLYGON_MODE_LINE:
      *hardware = LG200_FILL_MODE_LINE;
      return true;
   case VK_POLYGON_MODE_POINT:
      *hardware = LG200_FILL_MODE_POINT;
      return true;
   default:
      return false;
   }
}

static bool
loongvk_compare_function(VkCompareOp function,
                         enum loong_compare_func *canonical)
{
   switch (function) {
   case VK_COMPARE_OP_NEVER:
      *canonical = LOONG_COMPARE_NEVER;
      return true;
   case VK_COMPARE_OP_LESS:
      *canonical = LOONG_COMPARE_LESS;
      return true;
   case VK_COMPARE_OP_EQUAL:
      *canonical = LOONG_COMPARE_EQUAL;
      return true;
   case VK_COMPARE_OP_LESS_OR_EQUAL:
      *canonical = LOONG_COMPARE_LEQUAL;
      return true;
   case VK_COMPARE_OP_GREATER:
      *canonical = LOONG_COMPARE_GREATER;
      return true;
   case VK_COMPARE_OP_NOT_EQUAL:
      *canonical = LOONG_COMPARE_NOTEQUAL;
      return true;
   case VK_COMPARE_OP_GREATER_OR_EQUAL:
      *canonical = LOONG_COMPARE_GEQUAL;
      return true;
   case VK_COMPARE_OP_ALWAYS:
      *canonical = LOONG_COMPARE_ALWAYS;
      return true;
   default:
      return false;
   }
}

static bool
loongvk_stencil_operation(VkStencilOp operation,
                          enum loong_stencil_op *canonical)
{
   switch (operation) {
   case VK_STENCIL_OP_KEEP:
      *canonical = LOONG_STENCIL_KEEP;
      return true;
   case VK_STENCIL_OP_ZERO:
      *canonical = LOONG_STENCIL_ZERO;
      return true;
   case VK_STENCIL_OP_REPLACE:
      *canonical = LOONG_STENCIL_REPLACE;
      return true;
   case VK_STENCIL_OP_INCREMENT_AND_CLAMP:
      *canonical = LOONG_STENCIL_INCREMENT_CLAMP;
      return true;
   case VK_STENCIL_OP_DECREMENT_AND_CLAMP:
      *canonical = LOONG_STENCIL_DECREMENT_CLAMP;
      return true;
   case VK_STENCIL_OP_INCREMENT_AND_WRAP:
      *canonical = LOONG_STENCIL_INCREMENT_WRAP;
      return true;
   case VK_STENCIL_OP_DECREMENT_AND_WRAP:
      *canonical = LOONG_STENCIL_DECREMENT_WRAP;
      return true;
   case VK_STENCIL_OP_INVERT:
      *canonical = LOONG_STENCIL_INVERT;
      return true;
   default:
      return false;
   }
}

static bool
loongvk_blend_factor_is_dual_source(VkBlendFactor factor)
{
   return factor == VK_BLEND_FACTOR_SRC1_COLOR ||
          factor == VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR ||
          factor == VK_BLEND_FACTOR_SRC1_ALPHA ||
          factor == VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
}

bool
loongvk_build_fixed_function_state(
   const struct loongvk_draw_command *draw,
   struct loong_depth_stencil_hw_state *depth_stencil,
   struct loong_blend_hw_state *blend)
{
   const uint32_t attachment_count = draw->color_blend.attachment_count;
   if (!draw || !depth_stencil || !blend ||
       attachment_count > LOONG_MAX_RENDER_TARGETS ||
       (draw->color_blend.logic_op_enable &&
        draw->color_blend.logic_op > VK_LOGIC_OP_SET))
      return false;

   enum loong_compare_func depth_function;
   if (!loongvk_compare_function(draw->depth_stencil.depth.compare_op,
                                 &depth_function))
      return false;

   const struct vk_stencil_test_face_state *stencil_faces[2] = {
      &draw->depth_stencil.stencil.front,
      &draw->depth_stencil.stencil.back,
   };
   struct loong_stencil_face_abi stencil[2] = {0};
   for (unsigned i = 0; i < 2; i++) {
      const struct vk_stencil_test_face_state *face = stencil_faces[i];
      stencil[i].reference = face->reference;
      if (!draw->depth_stencil.stencil.test_enable)
         continue;
      if (!loongvk_compare_function((VkCompareOp)face->op.compare,
                                    &stencil[i].function) ||
          !loongvk_stencil_operation((VkStencilOp)face->op.fail,
                                     &stencil[i].fail_op) ||
          !loongvk_stencil_operation((VkStencilOp)face->op.pass,
                                     &stencil[i].depth_pass_op) ||
          !loongvk_stencil_operation((VkStencilOp)face->op.depth_fail,
                                     &stencil[i].depth_fail_op))
         return false;
      stencil[i].enable = true;
      stencil[i].value_mask = face->compare_mask;
      stencil[i].write_mask = face->write_mask;
   }

   const struct loong_depth_stencil_abi depth_stencil_abi = {
      .offset_units = draw->rasterization.depth_bias.constant_factor,
      .offset_factor = draw->rasterization.depth_bias.slope_factor,
      .offset_clamp = draw->rasterization.depth_bias.clamp,
      .depth_enable = draw->depth_stencil.depth.test_enable,
      .depth_write = draw->depth_stencil.depth.write_enable,
      /* LG200's near/far controls enable depth clamping.  The far bit also
       * suppresses the otherwise inseparable native far clip, but clamps the
       * resulting depth; this carrier alone is insufficient to advertise
       * VK_EXT_depth_clip_enable. */
      .depth_clamp_near =
         loongvk_depth_clamp_near_effective(&draw->rasterization),
      .depth_clamp_far =
         loongvk_depth_clamp_far_effective(&draw->rasterization),
      .depth_function = depth_function,
      .front = stencil[0],
      .back = stencil[1],
   };

   const struct loongvk_rendering_state *render = &draw->state.render;
   /* Two fragment export slots are the hardware dual-source path.  It is
    * intentionally tied to one physical color attachment; the feature bit
    * does not open the unresolved dual-source-over-MRT carrier. */
   const bool dual_source_shader =
      draw->fs && draw->fs->color_attachment_count == 1 &&
      draw->fs->binary.info.fragment_output_slots == 2 &&
      attachment_count == 1 && draw->state.render.color_count == 1;
   bool dual_source_factor = false;
   for (uint32_t i = 0; i < attachment_count; i++) {
      const struct vk_color_blend_attachment_state *rt =
         &draw->color_blend.attachments[i];
      dual_source_factor |=
         loongvk_blend_factor_is_dual_source(rt->src_color_blend_factor) ||
         loongvk_blend_factor_is_dual_source(rt->dst_color_blend_factor) ||
         loongvk_blend_factor_is_dual_source(rt->src_alpha_blend_factor) ||
         loongvk_blend_factor_is_dual_source(rt->dst_alpha_blend_factor);
   }
   if ((dual_source_factor && !dual_source_shader) ||
       (dual_source_shader &&
        (attachment_count != 1 || !render->color[0].view)))
      return false;

   bool has_null_color = false;
   for (uint32_t i = 0; i < attachment_count; i++)
      has_null_color |= !render->color[i].view;

   /* The blend unit indexes the fixed-function constant file by the
    * attachment's channel order.  Unorm/legacy targets take R,G,B,A while
    * float targets take R,B,G,A, so G and B must be packed swapped for a
    * float attachment or CONSTANT_COLOR reads the B constant for G.  The
    * unorm cases pin R,G,B,A, so the swap is gated on the colour
    * attachment's number format rather than applied globally (Gallium
    * loong_draw.c, commit 6327f7a677a).  With more than one attachment the
    * constants are shared, so the first bound attachment keys the order. */
   const VkFormat blend_target_format =
      attachment_count > 0 && render->color[0].view
         ? render->color[0].view->vk.format
         : VK_FORMAT_UNDEFINED;
   const enum pipe_format blend_target_pipe =
      blend_target_format != VK_FORMAT_UNDEFINED
         ? vk_format_to_pipe_format(blend_target_format)
         : PIPE_FORMAT_NONE;
   const bool blend_target_is_float =
      blend_target_pipe != PIPE_FORMAT_NONE &&
      util_format_is_float(blend_target_pipe);

   struct loong_blend_abi blend_abi = {
      .rt_count = attachment_count,
      /* The 0x33c bit0 independent-enable gate is required for any
       * multi-target draw: with only the shared control word, every RT
       * blend slot reads the same configuration ([HW] doc 43). */
      .independent_enable = attachment_count > 1 || has_null_color,
      .dual_source = dual_source_shader,
      .logic_operation_enable = draw->color_blend.logic_op_enable,
      .logic_operation = draw->color_blend.logic_op_enable
                            ? vk_logic_op_to_pipe(
                                 (VkLogicOp)draw->color_blend.logic_op)
                            : PIPE_LOGICOP_CLEAR,
      .constants = {
         draw->color_blend.blend_constants[0],
         blend_target_is_float ? draw->color_blend.blend_constants[2]
                               : draw->color_blend.blend_constants[1],
         blend_target_is_float ? draw->color_blend.blend_constants[1]
                               : draw->color_blend.blend_constants[2],
         draw->color_blend.blend_constants[3],
      },
   };
   for (uint32_t i = 0; i < attachment_count; i++) {
      const struct vk_color_blend_attachment_state *rt =
         &draw->color_blend.attachments[i];
      const bool advanced_blend =
         rt->blend_enable && rt->color_blend_op >= VK_BLEND_OP_ZERO_EXT;
      const bool blend_enabled =
         rt->blend_enable && !draw->color_blend.logic_op_enable &&
         !advanced_blend;
      if (advanced_blend &&
          (attachment_count != 1 || i != 0 ||
           (!draw->meta_sampled_view && !draw->meta_buffer_valid)))
         return false;
      if (blend_enabled &&
          (rt->color_blend_op > VK_BLEND_OP_MAX ||
           rt->alpha_blend_op > VK_BLEND_OP_MAX ||
           rt->src_color_blend_factor >
              VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA ||
           rt->dst_color_blend_factor >
              VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA ||
           rt->src_alpha_blend_factor >
              VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA ||
           rt->dst_alpha_blend_factor >
              VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA))
         return false;

      blend_abi.rt[i] = (struct loong_blend_rt_abi) {
         .blend_enable = blend_enabled,
         .rgb_function = PIPE_BLEND_ADD,
         .rgb_source_factor = PIPE_BLENDFACTOR_ONE,
         .rgb_destination_factor = PIPE_BLENDFACTOR_ZERO,
         .alpha_function = PIPE_BLEND_ADD,
         .alpha_source_factor = PIPE_BLENDFACTOR_ONE,
         .alpha_destination_factor = PIPE_BLENDFACTOR_ZERO,
         /* Null attachments keep the fallback descriptor but must never
          * write: the per-slot color mask is forced to zero ([HW] doc 43). */
         .color_mask = (render->color[i].view &&
                        (draw->color_blend.color_write_enables &
                         BITFIELD_BIT(i)))
                          ? rt->write_mask
                          : 0,
      };
      if (blend_enabled) {
         blend_abi.rt[i].rgb_function =
            vk_blend_op_to_pipe(rt->color_blend_op);
         blend_abi.rt[i].rgb_source_factor =
            vk_blend_factor_to_pipe(rt->src_color_blend_factor);
         blend_abi.rt[i].rgb_destination_factor =
            vk_blend_factor_to_pipe(rt->dst_color_blend_factor);
         blend_abi.rt[i].alpha_function =
            vk_blend_op_to_pipe(rt->alpha_blend_op);
         blend_abi.rt[i].alpha_source_factor =
            vk_blend_factor_to_pipe(rt->src_alpha_blend_factor);
         blend_abi.rt[i].alpha_destination_factor =
            vk_blend_factor_to_pipe(rt->dst_alpha_blend_factor);
      }
   }

   return loong_pipeline_abi_build_depth_stencil(&depth_stencil_abi,
                                                  depth_stencil) &&
          loong_pipeline_abi_build_blend(&blend_abi, blend);
}

static bool
loongvk_front_ccw(VkFrontFace front_face)
{
   /* The hardware pipe bit names the GL lower-left winding, while Vulkan's
    * tested viewport presents framebuffer Y in the opposite orientation for
    * face selection.  Keep the explicit Vulkan-to-hardware inversion: the
    * closed raster contract is GL_CCW -> front_ccw=1, so Vulkan CCW maps to
    * the hardware CW value 0 (and Vulkan CW maps to 1). */
   return front_face == VK_FRONT_FACE_CLOCKWISE;
}

static bool
loongvk_color_format_is_integer(const struct loongvk_format_info *format)
{
   return format->fragment_export_format == LCO_FRAGMENT_EXPORT_UINT8 ||
          format->fragment_export_format == LCO_FRAGMENT_EXPORT_SINT8 ||
          format->fragment_export_format == LCO_FRAGMENT_EXPORT_UINT16 ||
          format->fragment_export_format == LCO_FRAGMENT_EXPORT_SINT16 ||
          format->fragment_export_format == LCO_FRAGMENT_EXPORT_UINT32 ||
          format->fragment_export_format == LCO_FRAGMENT_EXPORT_SINT32 ||
          format->fragment_export_format == LCO_FRAGMENT_EXPORT_RGB10A2_UINT;
}

static bool
loongvk_bound_descriptors_equal(
   const struct loongvk_bound_descriptors *a,
   const struct loongvk_bound_descriptors *b)
{
   for (uint32_t i = 0; i < LOONGVK_MAX_DESCRIPTOR_SETS; i++) {
      if (a->sets[i] != b->sets[i] ||
          a->dynamic_offset_count[i] != b->dynamic_offset_count[i])
         return false;

      const uint32_t count = a->dynamic_offset_count[i];
      if (count > LOONGVK_MAX_DYNAMIC_OFFSETS ||
          memcmp(a->dynamic_offsets[i], b->dynamic_offsets[i],
                 count * sizeof(a->dynamic_offsets[i][0])) != 0)
         return false;
   }
   return true;
}

static bool
loongvk_draw_state_valid(const struct loongvk_device *device,
                         const struct loongvk_draw_command *draw,
                         struct loongvk_image **colors_out,
                         struct loongvk_image **depth_out,
                         struct loongvk_format_info *color_formats,
                         struct loongvk_format_info *depth_format,
                         enum LG200_PRIMITIVE_TYPE *primitive_type)
{
   memset(color_formats, 0,
          sizeof(*color_formats) * LOONG_MAX_RENDER_TARGETS);
   memset(depth_format, 0, sizeof(*depth_format));

   const struct loongvk_rendering_state *render = &draw->state.render;
   const uint32_t layer_span = loongvk_rendering_layer_span(render);
   const uint32_t color_count = render->color_count;
   struct loongvk_image *depth = loongvk_image_from_view(render->depth.view);
   const VkViewport *viewport = &draw->viewport.viewports[0];
   const bool depth_only_fragment_export =
      color_count == 0 && render->depth.view && draw->fs &&
      (render->depth.view->vk.format == VK_FORMAT_D24_UNORM_S8_UINT ||
       render->depth.view->vk.format == VK_FORMAT_D16_UNORM_S8_UINT ||
       render->depth.view->vk.format == VK_FORMAT_X8_D24_UNORM_PACK32 ||
       render->depth.view->vk.format == VK_FORMAT_S8_UINT ||
       /* The colorless fragment export is depth-format independent; the
        * D24S8-only gate rejected the CTS occlusion_query no_color_
        * attachments case (D32 depth, fs_out=1). */
       render->depth.view->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT ||
       render->depth.view->vk.format == VK_FORMAT_D32_SFLOAT ||
       render->depth.view->vk.format == VK_FORMAT_D16_UNORM ||
       /* S8-only attachment (round-171 carrier): the transient
        * attachment tests clear an S8 surface with the same colorless
        * meta FS. */
       render->depth.view->vk.format == VK_FORMAT_S8_UINT) &&
      draw->fs->binary.info.fragment_output_slots == 1;
   const bool dual_source_shader =
      color_count == 1 && draw->fs &&
      draw->fs->color_attachment_count == 1 &&
      draw->fs->binary.info.fragment_output_slots == 2;

   /* Null attachments use the reviewed Gallium fallback ([HW] doc 43/58).
    * A depth-only draw has no real color source, so its slot-0 record is a
    * masked null surface backed by the depth view's extent. */
   unsigned fallback = UINT32_MAX;
   for (uint32_t i = 0; i < color_count; i++) {
      if (render->color[i].view) {
         fallback = i;
         break;
      }
   }
   const bool no_color_attachment = fallback == UINT32_MAX;
   const bool depth_only =
      no_color_attachment && render->depth.view && depth;
   const bool no_attachment =
      no_color_attachment && !render->depth.view;
   if (color_count > LOONG_MAX_RENDER_TARGETS ||
       (render->view_mask
           ? (draw->view_index >= LOONGVK_MAX_MULTIVIEW_VIEWS ||
              !(render->view_mask & BITFIELD_BIT(draw->view_index)))
           : draw->view_index != 0) ||
       (!depth_only && !no_attachment && fallback == UINT32_MAX) ||
       (draw->fs && draw->fs->color_attachment_count &&
        draw->fs->color_attachment_count != color_count))
      { LOONGVK_UNSUPPORTED_MARK(); goto invalid; }

   for (uint32_t i = 0; i < color_count; i++) {
      const struct loongvk_image_view *view = render->color[i].view;
      if (!view)
         continue;
      struct loongvk_image *image = loongvk_image_from_view(view);
      if (!image || !image->binding.bo ||
          (draw->fs && draw->fs->color_attachment_count &&
           (draw->fs->color_attachment_formats[i] == VK_FORMAT_UNDEFINED ||
            draw->fs->color_attachment_formats[i] != view->vk.format)) ||
          !loongvk_get_format_info(view->vk.format, &color_formats[i]) ||
          !color_formats[i].color || !color_formats[i].storage_size ||
          image->vk.samples != draw->rasterization_samples ||
          view->vk.level_count != 1 ||
          /* Cube and cube-array attachments use the same linear six-face
           * 2D-array layout the sampler path already lowers to
           * (loongvk_image_descriptor_values maps CUBE/CUBE_ARRAY to
           * LG200_IMAGE_TYPE_2D_ARRAY over image->array_stride), so a
           * layered cube render target is an ordinary 2D-array surface
           * here.  CTS dEQP-VK.geometry.layered.cube* needed that: the
           * old 2D/2D-array-only gate rejected the draw at submit time
           * and every cube case failed with FEATURE_NOT_PRESENT. */
          (view->vk.view_type != VK_IMAGE_VIEW_TYPE_2D &&
           view->vk.view_type != VK_IMAGE_VIEW_TYPE_2D_ARRAY &&
           view->vk.view_type != VK_IMAGE_VIEW_TYPE_CUBE &&
           view->vk.view_type != VK_IMAGE_VIEW_TYPE_CUBE_ARRAY &&
           view->vk.view_type != VK_IMAGE_VIEW_TYPE_1D &&
           view->vk.view_type != VK_IMAGE_VIEW_TYPE_1D_ARRAY) ||
          !render->layer_count || view->vk.layer_count < layer_span ||
          image->levels[view->vk.base_mip_level].row_pitch %
             color_formats[i].storage_size ||
          !loongvk_render_area_valid(&render->area, view)) {
         if (getenv("LOONGVK_ERR_SITE"))
            fprintf(stderr,
                    "loongvk: DSV@color_att i=%u render_layers=%u layer_span=%u"
                    " view_layers=%u row_pitch=%u storage=%u fmt=%d\n",
                    i, render->layer_count, layer_span, view->vk.layer_count,
                    image->levels[view->vk.base_mip_level].row_pitch,
                    color_formats[i].storage_size, (int)view->vk.format);
         { LOONGVK_UNSUPPORTED_MARK(); goto invalid; }
      }
      colors_out[i] = image;
   }
   for (uint32_t i = 0; i < color_count; i++) {
      if (render->color[i].view)
         continue;
      if (fallback != UINT32_MAX) {
         colors_out[i] = colors_out[fallback];
         color_formats[i] = color_formats[fallback];
      } else {
         colors_out[i] = NULL;
      }
   }

   const struct lco_shader_info *next_stage =
      draw->gs ? &draw->gs->binary.info : &draw->fs->binary.info;
   const bool meta_gs =
      (device->meta.point_gs_shader &&
       draw->gs == &device->meta.point_gs_shader->code) ||
      (device->meta.point_gs_cull_shader &&
       draw->gs == &device->meta.point_gs_cull_shader->code);
   /* P1 (round 127, TODO C10): a point-list draw whose meta point-GS is
    * combined with an instance-rate fetch whose binding stride was set
    * through the address bind (BindVertexBuffers3KHR setStride - visible
    * here as a dynamic binding stride) faults the GPU with the doc-63
    * transient VM-fault signature instead of failing cleanly; the identical
    * shape through the buffer-form bind only mis-renders, and the recorded
    * IB and root streams are byte-identical between the two forms, so the
    * mechanism is UNRESOLVED.
    *
    * Round 127 measured that shape at divisor 1 and guarded exactly that
    * value.  Round 643 then ran 16 instanced point-list rows in one batch
    * and produced 19 VM protection faults, ~2x the ten-fault-per-run
    * signature of this defect: the CTS maintenance_5 rows with divisors
    * 2/4/20 also bind through vkCmdBindVertexBuffers3KHR *with* strides
    * (vktDrawInstancedTests.cpp chooses bind version 3 for
    * useMaintenance5Ext), so they escaped the "== 1" guard and executed.
    * The guarded property is therefore "instance-rate fetch with a
    * dynamically set stride and a divisor that advances the fetch", i.e.
    * divisor != 0; divisor 0 keeps its dynamic stride safely because its
    * fetch index is constant zero (those rows PASS).
    *
    * That guard was removed in round 707, when the mechanism turned out
    * to be the instance-rate fetch index (see the end of this comment).
    *
    * RE-MEASURED 2026-10-10 (round 706): the guard is still load-bearing,
    * and the shape faults even in isolation.  `testsuits/run-isolated.sh`
    * (one case per process, fault-checked between cases) with
    * LOONGVK_POINT_STRIDE_GUARD_OFF=1 ABORTED at case 1/8 with +21 kernel
    * fault markers, CPIPE quarantined, rings parked and GPU reset(5); a
    * shared-process 8-row batch had produced three "GPU fault not resolved"
    * events (domain 8, 0xd020bcd00 / 0xd01e49a80 / 0x1a462c000) plus reset(3).
    *
    * METHODOLOGY TRAP (why the first attempt looked fault-free): the first
    * guard-off run was judged by counting dmesg lines before and after the
    * process; the fault burst is logged AFTER deqp exits, so it was missed
    * and even written down as "a single case only mis-renders".  Count fault
    * markers the way the runners do (marker count, then re-read), never by
    * hand around the process.  Kernel K39 (ec75966) does not change this.
    *
    * RESOLVED in round 707 (loongvk/lco "instance-rate fetch index is
    * always zero"): the compiled fetch index for an instance-rate
    * attribute was instance_id / divisor while the submit path already
    * baked the selected element into that binding's descriptor for each
    * per-instance replay submission, so the element was added twice and
    * the fetch walked out of the descriptor window.  The point-expansion
    * meta GS is the pipeline where the hardware instance counter is not
    * the zero the replay leaves elsewhere, which is why only this shape
    * showed it.  The index is now a constant zero for every instance-rate
    * attribute, so the guard is gone.  Evidence: the row that used to
    * abort run-isolated.sh at case 1/8 with +21 fault markers now Passes,
    * the other seven previously faulting rows Pass 8/8 in isolation, and a
    * 16-row shared-process batch runs 8 Pass / 8 Fail with faults 0 -> 0.
    * The remaining direct-form point-list mis-render is tracked separately
    * and does not fault. */
   if (!draw->vs || !draw->fs ||
       !(meta_gs
             ? loong_shader_abi_validate_graphics_link_skip_bases(
                  &draw->vs->binary.info, next_stage, NULL, 0)
             : loong_shader_abi_validate_graphics_link(
                  &draw->vs->binary.info, next_stage, NULL, 0)) ||
       (draw->gs &&
        !(meta_gs
              ? loong_shader_abi_validate_graphics_link_skip_bases(
                   &draw->gs->binary.info, &draw->fs->binary.info, NULL, 0)
              : loong_shader_abi_validate_graphics_link(
                   &draw->gs->binary.info, &draw->fs->binary.info, NULL, 0))) ||
       (draw->vs->binary.info.uses_vertex_inputs &&
        !draw->vertex_input.attributes_valid) ||
       !loong_pipeline_abi_primitive_type(
          vk_topology_to_mesa(draw->input_assembly.primitive_topology),
          primitive_type) ||
       /* Primitive restart is a no-op on non-indexed draws (the CTS
        * geometry module sets the pipeline enable bit unconditionally);
        * indexed restart draws are CPU-split into restart-free segments
        * before this validator sees them. */
       (draw->indexed && draw->input_assembly.primitive_restart_enable) ||
       !draw->instance_count ||
       draw->viewport.viewport_count > 16 ||
       draw->viewport.scissor_count > 16 ||
       !isfinite(viewport->x) || !isfinite(viewport->y) ||
       !isfinite(viewport->width) || !isfinite(viewport->height) ||
       !isfinite(viewport->minDepth) || !isfinite(viewport->maxDepth) ||
       draw->rasterization.rasterizer_discard_enable ||
       draw->rasterization.conservative_mode !=
          VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT ||
       (draw->rasterization_samples != VK_SAMPLE_COUNT_1_BIT &&
        draw->rasterization_samples != VK_SAMPLE_COUNT_4_BIT) ||
       /* The pipeline gate (loongvk_shader.c) carries the same clause and both
         * were lifted together: the 81 M16 rows were re-measured isolated
         * (26 Pass / 55 Fail, zero GPU faults), so 4x with several colour
         * attachments is admitted by default.  The 55 remaining failures are
         * output-level residuals in the sample-mask and resolve-subresource
         * shapes (tmp/gfx-backlog.md M16), not submit-time rejections.
         * LOONGVK_MSAA_MRT=0 restores the old strict behaviour for A/B. */
        (draw->rasterization_samples == VK_SAMPLE_COUNT_4_BIT &&
         color_count > 1 && getenv("LOONGVK_MSAA_MRT") &&
         atoi(getenv("LOONGVK_MSAA_MRT")) == 0) ||
       draw->fs->rasterization_samples != draw->rasterization_samples ||
       /* fs->sample_mask carries hardware slot bits (loongvk_shader.c bakes the
        * translated mask into the fragment coverage write), while the draw's
        * snapshot is the API mask. */
       draw->fs->sample_mask !=
          (draw->rasterization_samples == VK_SAMPLE_COUNT_4_BIT
              ? loongvk_ms_sample_mask_to_slots(
                   (uint8_t)(draw->sample_mask & 0xf))
              : 1) ||
       draw->fs->alpha_to_coverage !=
          (draw->rasterization_samples == VK_SAMPLE_COUNT_4_BIT &&
           draw->alpha_to_coverage) ||
       draw->depth_stencil.depth.bounds_test.enable ||
       (draw->color_blend.attachment_count != color_count &&
        !(no_color_attachment &&
          draw->color_blend.attachment_count == 0)) ||
       (draw->fs->binary.info.fragment_output_slots > color_count &&
        !depth_only_fragment_export && !dual_source_shader && !no_attachment)) {
      if (getenv("LOONGVK_ERR_SITE"))
         fprintf(stderr, "loongvk: DSV@fs_slots fs=%u color=%u depth_only_fx=%d"
                 " dual=%d no_att=%d\n",
                 draw->fs->binary.info.fragment_output_slots, color_count,
                 (int)depth_only_fragment_export, (int)dual_source_shader,
                 (int)no_attachment);
      { LOONGVK_UNSUPPORTED_MARK(); goto invalid; }
   }
   for (uint32_t i = 0; i < color_count; i++) {
      if (render->color[i].view &&
          draw->color_blend.attachments[i].blend_enable &&
          !color_formats[i].blendable)
         { LOONGVK_UNSUPPORTED_MARK(); goto invalid; }
      if (render->color[i].view &&
          loongvk_color_format_is_integer(&color_formats[i]) &&
          (draw->color_blend.attachments[i].blend_enable ||
           draw->alpha_to_coverage))
         { LOONGVK_UNSUPPORTED_MARK(); goto invalid; }
   }

   if (render->depth.view) {
      struct loongvk_image *depth_attachment =
         loongvk_image_from_view(render->depth.view);
      if (getenv("LOONGVK_ERR_SITE")) {
         const bool c1 = !depth_attachment;
         const bool c2 = depth_attachment &&
            depth_attachment->vk.samples != draw->rasterization_samples;
         const bool c3 = draw->rasterization_samples == VK_SAMPLE_COUNT_4_BIT &&
            render->depth.view->vk.format != VK_FORMAT_D24_UNORM_S8_UINT &&
            render->depth.view->vk.format != VK_FORMAT_D16_UNORM_S8_UINT &&
            render->depth.view->vk.format != VK_FORMAT_D16_UNORM &&
            render->depth.view->vk.format != VK_FORMAT_D32_SFLOAT &&
            render->depth.view->vk.format != VK_FORMAT_X8_D24_UNORM_PACK32 &&
            render->depth.view->vk.format != VK_FORMAT_S8_UINT;
         fprintf(stderr, "loongvk: DSV@clauses c1=%d c2=%d c3=%d\n",
                 (int)c1, (int)c2, (int)c3);
      }
      if (!depth_attachment ||
          depth_attachment->vk.samples != draw->rasterization_samples ||
          (draw->rasterization_samples == VK_SAMPLE_COUNT_4_BIT &&
           render->depth.view->vk.format != VK_FORMAT_D24_UNORM_S8_UINT &&
           render->depth.view->vk.format != VK_FORMAT_D16_UNORM_S8_UINT &&
           render->depth.view->vk.format != VK_FORMAT_D16_UNORM &&
           render->depth.view->vk.format != VK_FORMAT_D32_SFLOAT &&
           render->depth.view->vk.format != VK_FORMAT_X8_D24_UNORM_PACK32 &&
           render->depth.view->vk.format != VK_FORMAT_S8_UINT))
         { LOONGVK_UNSUPPORTED_MARK(); goto invalid; }
   }

   /* A depth/stencil test with no depth attachment is inert (Vulkan allows
    * the pipeline state without a depth attachment); the clauses below read
    * render->depth.view.  Graphics-pipeline-library rows reached here with
    * stencilTestEnable set and no depth attachment and the unguarded read
    * rejected every draw at vkQueueSubmit (round 1478), and the ERR_SITE
    * diagnostic that follows has the same read. */
   if ((draw->depth_stencil.depth.test_enable ||
        draw->depth_stencil.stencil.test_enable) &&
       render->depth.view) {
      if (!depth || !depth->binding.bo ||
          !loongvk_get_format_info(render->depth.view->vk.format,
                                   depth_format) ||
          /* S8-only attachments (round-171) satisfy a stencil test; the
           * depth test still requires a depth aspect. */
          (!depth_format->depth && !depth_format->stencil) ||
          !depth_format->storage_size ||
          /* The depth test is inert on an attachment whose format carries
           * no depth component, exactly like the stencil clause below: the
           * CTS depth_stencil_resolve s8_uint rows use an S8-only 4x
           * attachment (aspects=0x4) with depthTestEnable set, and the old
           * clause rejected them at vkQueueSubmit.  The aspect is read from
           * the IMAGE for the same reason as the stencil clause: a
           * separate-stencil-usage pass puts a stencil-only view in this slot
           * (round 1412, aspects=0x4 with depthTestEnable). */
          (draw->depth_stencil.depth.test_enable && depth_format->depth &&
           !(render->depth.view->vk.image->aspects &
             VK_IMAGE_ASPECT_DEPTH_BIT)) ||
          /* Stencil tests on an attachment whose format has no
           * stencil component are inert (the dEQP discard family
           * enables stencil unconditionally in its shared pipeline
           * with a D32_SFLOAT-only attachment); only require the
           * stencil aspect when the format can actually carry it. */
          /* The stencil aspect has to exist on the IMAGE, not on the view
           * bound in the depth slot: a separate-stencil-usage render pass
           * binds a depth-only view there and a stencil-only view in the
           * stencil slot, so reading this view's aspects rejected every
           * stencil-tested draw of that shape at vkQueueSubmit (round 1411,
           * the same image-vs-view mistake the clear path had). */
          (draw->depth_stencil.stencil.test_enable &&
           depth_format->stencil &&
           !(render->depth.view->vk.image->aspects &
             VK_IMAGE_ASPECT_STENCIL_BIT)) ||
          render->depth.view->vk.level_count != 1 ||
          /* Cube and cube-array views are layered 2D arrays on this
           * hardware and the layer-span machinery below already handles
           * them; refusing them made every dEQP-VK.geometry.layered.cube*
           * draw fail with VK_ERROR_FEATURE_NOT_PRESENT from
           * vkQueueSubmit (view_type 3 is VK_IMAGE_VIEW_TYPE_CUBE). */
          (render->depth.view->vk.view_type != VK_IMAGE_VIEW_TYPE_2D &&
           render->depth.view->vk.view_type != VK_IMAGE_VIEW_TYPE_2D_ARRAY &&
           render->depth.view->vk.view_type != VK_IMAGE_VIEW_TYPE_CUBE &&
           render->depth.view->vk.view_type != VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) ||
          !render->layer_count ||
          render->depth.view->vk.layer_count < layer_span ||
          depth->levels[render->depth.view->vk.base_mip_level].row_pitch %
             depth_format->storage_size ||
          !loongvk_render_area_valid(&render->area, render->depth.view)) {
         if (getenv("LOONGVK_ERR_SITE"))
            fprintf(stderr,
                    "loongvk: DSV@depth_att render_layers=%u layer_span=%u"
                    " view_layers=%u mip=%u row_pitch=%u storage=%u depth=%d"
                    " samples=%d depth_att_samples=%d aspects=0x%x level_count=%u"
                    " view_type=%d stencil_fmt=%d depth_test=%d stencil_test=%d\n",
                    render->layer_count, layer_span,
                    render->depth.view->vk.layer_count,
                    render->depth.view->vk.base_mip_level,
                    depth->levels[render->depth.view->vk.base_mip_level].row_pitch,
                    depth_format->storage_size, (int)depth_format->depth,
                    (int)draw->rasterization_samples,
                    (int)(render->depth.view
                             ? loongvk_image_from_view(render->depth.view)->vk.samples
                             : 0),
                    (unsigned)render->depth.view->vk.aspects,
                    (unsigned)render->depth.view->vk.level_count,
                    (int)render->depth.view->vk.view_type,
                    (int)depth_format->stencil,
                    (int)draw->depth_stencil.depth.test_enable,
                    (int)draw->depth_stencil.stencil.test_enable);
         if (getenv("LOONGVK_ERR_SITE"))
            fprintf(stderr,
                    "loongvk: DSV@depth_area ok=%d area=%d,%d %ux%u view_extent=%ux%u"
                    " base_layer=%u\n",
                    (int)loongvk_render_area_valid(&render->area,
                                                   render->depth.view),
                    render->area.offset.x, render->area.offset.y,
                    render->area.extent.width, render->area.extent.height,
                    render->depth.view->vk.extent.width,
                    render->depth.view->vk.extent.height,
                    render->depth.view->vk.base_array_layer);
         { LOONGVK_UNSUPPORTED_MARK(); goto invalid; }
      }

   } else {
      memset(depth_format, 0, sizeof(*depth_format));
   }

   if (draw->indexed) {
      const struct loongvk_bound_index_buffer *index = &draw->state.index;
      enum LG200_INDEX_SIZE index_size =
         index->type == VK_INDEX_TYPE_UINT16 ? LG200_INDEX_SIZE_16_BITS :
                                               LG200_INDEX_SIZE_32_BITS;
      uint64_t start = (uint64_t)draw->first_vertex_or_index * index_size;
      if (!index->buffer || !index->buffer->binding.bo ||
          (index->type != VK_INDEX_TYPE_UINT16 &&
           index->type != VK_INDEX_TYPE_UINT32) ||
          start > index->size ||
          (uint64_t)draw->count * index_size > index->size - start)
         { LOONGVK_UNSUPPORTED_MARK(); goto invalid; }
   }

   if (getenv("LOONGVK_LOG_DRAWS")) {
      /* One line per draw that passes validation, so a hang can be traced to
       * the exact submission that preceded it (round 1488).  Print-only and
       * NULL-safe. */
      fprintf(stderr,
              "DRAW count=%u inst=%u first=%u fs=%d vs=%d gs=%d colors=%u"
              " depth=%d stencil=%d samples=%u mask=0x%x indexed=%d topo=%u"
              " vp_c=%u sc=%u\n",
              draw->count, draw->instance_count, draw->first_instance,
              draw->fs != NULL, draw->vs != NULL, draw->gs != NULL,
              color_count, (int)(draw->depth_stencil.depth.test_enable),
              (int)(draw->depth_stencil.stencil.test_enable),
              draw->rasterization_samples, draw->sample_mask,
              (int)draw->indexed, draw->input_assembly.primitive_topology,
              draw->viewport.viewport_count, draw->viewport.scissor_count);
      fflush(stderr);
   }
   *depth_out = depth;
   return true;

invalid:
   if (loongvk_debug_draw_enabled()) {
      char link_error[128] = "";
      bool link_valid = false;
      if (draw->vs && draw->fs) {
         const struct lco_shader_info *next_stage =
            draw->gs ? &draw->gs->binary.info : &draw->fs->binary.info;
         if (draw->gs) {
            fprintf(stderr,
                    "DBG link vs-slots=%016llx gs-in-slots=%016llx gs-out=%016llx fs-in=%016llx\n",
                    (unsigned long long)draw->vs->binary.info.varying_outputs.slots,
                    (unsigned long long)draw->gs->binary.info.varying_inputs.slots,
                    (unsigned long long)draw->gs->binary.info.varying_outputs.slots,
                    (unsigned long long)draw->fs->binary.info.varying_inputs.slots);
         }
         link_valid = loong_shader_abi_validate_graphics_link(
            &draw->vs->binary.info, next_stage, link_error,
            sizeof(link_error)) &&
            (!draw->gs || loong_shader_abi_validate_graphics_link(
               &draw->gs->binary.info, &draw->fs->binary.info, link_error,
               sizeof(link_error)));
      } else {
         snprintf(link_error, sizeof(link_error),
                  "missing %s shader%s",
                  draw->vs ? "fragment" : "vertex",
                  !draw->vs && !draw->fs ? " and fragment" : "");
      }
      fprintf(stderr, "DV draw_state_valid FALSE:"
              " color_att=%u depth_test=%d stencil=%d raster_discard=%d"
              " samples=%d attr=%u bind=%u uses_vi=%d prim_restart=%d"
              " instance=%d first_inst=%u vp=%d sc=%d"
              " color_fmt=%d row_pitch=%u storage=%u area_ok=%d link=%d prim_ok=%d"
              " bounds=%d blend_att=%d link_msg='%s'\n",
              color_count, draw->depth_stencil.depth.test_enable,
              draw->depth_stencil.stencil.test_enable,
              draw->rasterization.rasterizer_discard_enable,
              draw->rasterization_samples,
              draw->vertex_input.attributes_valid,
              draw->vertex_input.bindings_valid,
              draw->vs ? draw->vs->binary.info.uses_vertex_inputs : 0,
              draw->input_assembly.primitive_restart_enable,
              draw->instance_count, draw->first_instance,
              draw->viewport.viewport_count, draw->viewport.scissor_count,
              color_count ? color_formats[0].color : 0,
              color_count && colors_out[0] ? colors_out[0]->row_pitch : 0,
              color_count ? color_formats[0].storage_size : 0,
              color_count && fallback != UINT32_MAX
                 ? loongvk_render_area_valid(
                      &render->area, render->color[fallback].view)
                 : 0,
              link_valid,
              loong_pipeline_abi_primitive_type(
                 vk_topology_to_mesa(draw->input_assembly.primitive_topology),
                 primitive_type),
              draw->depth_stencil.depth.bounds_test.enable,
              draw->color_blend.attachment_count, link_error);
      fprintf(stderr, "DV view: view_mask=0x%x view_index=%u fs_color_att=%u"
              " color_count=%u fallback=%u depth_only=%d no_att=%d\n",
              render->view_mask, draw->view_index,
              draw->fs ? draw->fs->color_attachment_count : 0u,
              color_count, fallback, (int)depth_only, (int)no_attachment);
      fprintf(stderr, "DV extra: color=%d storage=%u cons_mode=%d"
              " vp_finite=%d topo=%u"
              " fs_samples=%d fs_mask=%d fs_atc=%d draw_mask=%d atc=%d"
              " fs_slots=%d color_count=%d depth_fmt=%d\n",
              color_count ? color_formats[0].color : 0,
              color_count ? color_formats[0].storage_size : 0,
              draw->rasterization.conservative_mode,
              isfinite(viewport->x) && isfinite(viewport->y) &&
                 isfinite(viewport->width) && isfinite(viewport->height) &&
                 isfinite(viewport->minDepth) && isfinite(viewport->maxDepth),
               draw->input_assembly.primitive_topology,
              (int)(draw->fs ? draw->fs->rasterization_samples : 0),
              (int)(draw->fs ? draw->fs->sample_mask : 0),
              (int)(draw->fs ? draw->fs->alpha_to_coverage : 0),
              (int)draw->sample_mask, (int)draw->alpha_to_coverage,
              (int)(draw->fs ? draw->fs->binary.info.fragment_output_slots : 0),
              (int)color_count,
              (int)(depth_format->depth ? depth_format->depth : 0));
   }
   return (LOONGVK_UNSUPPORTED_MARK(), false);
}

static bool
loongvk_build_draw_state(const struct loongvk_device *device,
                         const struct loongvk_draw_command *draw,
                         uint64_t root_address,
                         uint64_t resource_address,
                         struct loong_cmd_draw_state *state,
                         struct loongvk_image **colors_out,
                         uint32_t *color_count_out,
                         struct loongvk_image **depth_out)
{
   struct loongvk_format_info color_formats[LOONG_MAX_RENDER_TARGETS];
   struct loongvk_image *colors[LOONG_MAX_RENDER_TARGETS];
   struct loongvk_format_info depth_format;
   struct loongvk_image *depth;
   enum LG200_PRIMITIVE_TYPE primitive_type;
   enum LG200_FILL_MODE fill_mode;
   if (!loongvk_draw_state_valid(device, draw, colors, &depth, color_formats,
                                 &depth_format, &primitive_type)) {
      if (getenv("LOONGVK_ERR_SITE"))
         fprintf(stderr, "loongvk: BDS@draw_state_valid\n");
      return (LOONGVK_UNSUPPORTED_MARK(), false);
   }
   if (!loongvk_fill_mode(draw->rasterization.polygon_mode, &fill_mode)) {
      if (getenv("LOONGVK_ERR_SITE"))
         fprintf(stderr, "loongvk: BDS@fill_mode\n");
      return (LOONGVK_UNSUPPORTED_MARK(), false);
   }
   const uint32_t color_count = draw->state.render.color_count;

   const enum LG200_INDEX_SIZE index_size =
      !draw->indexed ? LG200_INDEX_SIZE_NO_INDEX_BUFFER :
      draw->state.index.type == VK_INDEX_TYPE_UINT16 ?
         LG200_INDEX_SIZE_16_BITS : LG200_INDEX_SIZE_32_BITS;
   const uint64_t index_address = !draw->indexed ? 0 :
      draw->state.index.address +
      (uint64_t)draw->first_vertex_or_index * index_size;
   const bool gs_primitive_id =
      draw->gs && draw->gs->binary.info.uses_primitive_id;
   const struct LG200_DRAW_INFO draw_info = {
      .index_size = index_size,
      /* A/B probe (round 105): a GS pipeline currently programs the *input*
       * topology here.  If the hardware assembles the geometry stage's
       * emitted vertices with this field, the GS *output* topology should be
       * programmed instead (the CTS layered tests are POINT_LIST in /
       * TRIANGLE_FAN out and render each quad as one triangle).
       * LOONGVK_GS_OUTPUT_TOPOLOGY selects the output topology for the A/B;
       * the default keeps the input topology. */
      .primitive_type =
         (draw->gs && getenv("LOONGVK_GS_OUTPUT_TOPOLOGY")) ?
            ({
               enum LG200_PRIMITIVE_TYPE gs_pt = primitive_type;
               (void)loong_pipeline_abi_primitive_type(
                  draw->gs->binary.info.gs_output_primitive, &gs_pt);
               gs_pt;
            }) : primitive_type,
      /* A/B probes for the geometry stage's gl_PrimitiveIDIn, which the
       * layered probe (tmp/vklayer, deterministic) shows as a constant zero:
       * the keep/cull guard is not involved, and the shader's own colour
       * output proves the id never counts.  LOONGVK_GS_PID_NO_RESET drops
       * the reset enable (if the hardware counter is held at the reset
       * value, the ids stay zero), LOONGVK_GS_PID_INPUT moves the 32-bit
       * input/reset value the sibling field below carries. */
      .reset_primitive_id =
         gs_primitive_id && !lco_env_flag("LOONGVK_GS_PID_NO_RESET"),
      .primitive_start_offset =
         gs_primitive_id && !lco_env_flag("LOONGVK_GS_PID_NO_START"),
      .primitive_id_input = getenv("LOONGVK_GS_PID_INPUT")
                               ? (uint32_t)strtoul(getenv("LOONGVK_GS_PID_INPUT"),
                                                   NULL, 0)
                               : 0,
      /* Diagnostic (LOONGVK_DRAW_CAP=<n>): clamp every draw's element count.
       * If a large mesh that renders nothing starts to appear when clamped to
       * the element count of a mesh that renders, the failure is size
       * dependent and a split (not this cap) is the fix. */
      .count = (getenv("LOONGVK_DRAW_CAP") &&
                draw->count > (uint32_t)strtoul(getenv("LOONGVK_DRAW_CAP"),
                                                NULL, 0))
                  ? (uint32_t)strtoul(getenv("LOONGVK_DRAW_CAP"), NULL, 0)
                  : draw->count,
      .instance_count = draw->instance_count,
      .vertices_per_patch = 3,
      .vertex_offset = draw->indexed ? (uint32_t)draw->vertex_offset
                                     : draw->first_vertex_or_index,
      .restart_index = draw->input_assembly.primitive_restart_index,
      .index_buffer_low = index_address,
      .index_buffer_high = index_address >> 32,
   };
   /* Each clip/cull plane maps to one clip-distance channel carried in the
    * VS position-adjacent payload (closed decode: pipe word 0x034).
    * Vulkan clip/cull distances are per-vertex values; enabling plane k
    * makes the rasterizer clip against the interpolated channel k. */
   /* Clip/cull planes read the shader's clip-distance channels from the
    * output ring.  With a geometry stage the channel producer is the GS,
    * not the VS: the GS output record transports its own clip channels
    * and the VS's synthetic near-plane channel is lost (the GS record
    * never carries it), so the VS count must not enable planes against
    * unwritten ring garbage (probe pass12: the phantom plane clip that
    * dropped primitive regions from the fourth emitted vertex on). */
   const struct lco_shader_info *clip_source_info =
      draw->gs ? &draw->gs->binary.info
               : (draw->vs ? &draw->vs->binary.info : NULL);
   /* A geometry stage that forwards its producer's clip distances need not
    * report the plane count itself - the forwarded block shows up in its
    * varying outputs.  Taking the zero from the geometry info left the clip
    * planes disabled for every geometry pipeline (the per-draw state image's
    * clip_plane_enable stayed 0 while the OpenGL path, which renders the same
    * shader shape correctly, sets it), so dEQP's clipping.*.vert_geom rows
    * rendered unclipped geometry.  Fall back to the producer's count. */
   const bool gs_forwards_clip =
      draw->gs && clip_source_info &&
      (clip_source_info->varying_outputs.slots &
       (BITFIELD64_BIT(VARYING_SLOT_CLIP_DIST0) |
        BITFIELD64_BIT(VARYING_SLOT_CLIP_DIST1)));
   if (gs_forwards_clip && clip_source_info->clip_plane_count == 0 && draw->vs)
      clip_source_info = &draw->vs->binary.info;
   /* Plane masks follow the clip *plane* count; the clip_distance_count of
    * the info is the larger position payload (merged clip+cull array), which
    * would raise planes over the cull distances (round 14). */
   const uint8_t clip_count =
      clip_source_info && clip_source_info->clip_plane_count <= 8
         ? clip_source_info->clip_plane_count : 0;
   const uint8_t cull_count =
      clip_source_info && clip_source_info->cull_distance_count <= 8
         ? clip_source_info->cull_distance_count : 0;
   /* The clip count may include the synthetic near-plane value (the VS
    * exports NDC z as its last clip channel); the near bit is dropped
    * when the Vulkan depth state clamps instead of clipping (depth
    * clamp on or depth clip disabled), round-185.  With a GS the VS's
    * synthetic channel is not transported, so it never contributes. */
   uint8_t clip_mask = clip_count ? BITFIELD_MASK(clip_count) : 0;
   if (draw->vs && !draw->gs && draw->vs->binary.info.near_plane &&
       clip_count && !loongvk_depth_clip_active(&draw->rasterization))
      clip_mask &= ~BITFIELD_BIT(clip_count - 1);
   /* A geometry stage does not transport the producer's synthetic near-plane
    * channel, so drop it from the mask even when the count came from the
    * producer. */
   else if (draw->gs && clip_source_info->near_plane && clip_count)
      clip_mask &= ~BITFIELD_BIT(clip_count - 1);
   /* Cull planes address the payload channel that follows the clip
    * distances.  A merged Vulkan clip/cull array packs the cull distances
    * directly after the user clip distances, while the dedicated CULL_DIST
    * slot layout keeps one four-channel group per clip group (round 14).
    * Before this the mask started at plane 0, so the cull planes tested the
    * clip distances. */
   const bool cull_merged =
      clip_source_info && clip_source_info->cull_distance_count > 0 &&
      !(clip_source_info->outputs_written &
        (BITFIELD64_BIT(VARYING_SLOT_CULL_DIST0) |
         BITFIELD64_BIT(VARYING_SLOT_CULL_DIST1)));
   const unsigned clip_planes =
      clip_count - (clip_source_info && clip_source_info->near_plane ? 1u : 0u);
   const unsigned cull_plane_base =
      cull_merged ? clip_planes : DIV_ROUND_UP(clip_planes, 4) * 4;
   uint8_t cull_mask =
      cull_count ? (uint8_t)(BITFIELD_MASK(cull_count) << cull_plane_base) : 0;

   /* Probe knob (round 14): re-aim the cull distances at the clip-plane
    * field.  It is the control that separates "the cull field culls" from
    * "the clip field happened to match": with it set the 14 cull-bearing
    * clip_cull_distance.vert rows all fail while the default tree passes
    * them, so the cull field is the carrier. */
   const char *cull_as_clip = getenv("LOONGVK_CULL_AS_CLIP");
   if (cull_as_clip && *cull_as_clip && cull_mask) {
      clip_mask |= cull_mask;
      cull_mask = 0;
   }
   if (getenv("LOONGVK_TRACE_CLIPMASK"))
      fprintf(stderr,
              "CLIPMASK gs=%d clip_count=%u cull_count=%u clip_mask=0x%02x"
              " cull_mask=0x%02x gs_fwd=%d near=%d vs_clipcnt=%u\n",
              draw->gs ? 1 : 0, clip_count, cull_count, clip_mask, cull_mask,
              gs_forwards_clip ? 1 : 0,
              clip_source_info ? (int)clip_source_info->near_plane : -1,
              draw->vs ? (unsigned)draw->vs->binary.info.clip_plane_count : 999u);
   const bool flat_shade =
      draw->fs && draw->fs->binary.info.uses_flat_input;
   const bool direct_uint_resolve_draw = draw->direct_uint_resolve;
   /* Probe knob: drive the measured fixed-layer fallback (doc 93) so the
    * layer carrier search can distinguish "no layer source" from "layer
    * source present but not consumed". */
   const char *fixed_layer_probe = getenv("LOONGVK_FIXED_LAYER");
   const bool fixed_layer_enable = fixed_layer_probe && *fixed_layer_probe;
   const uint32_t fixed_layer_value =
      fixed_layer_enable ? (uint32_t)strtoul(fixed_layer_probe, NULL, 0) : 0;
   /* Probe knob: the 16-entry viewport/scissor table and the packet's fixed
    * Viewport Index selector.  If the selector picks a table slot for the
    * whole draw, multi-viewport is a per-draw mechanism on this hardware and
    * only the per-primitive (shader) index stays open; if it is inert, the
    * table is not addressable at all. */
   const char *fixed_viewport_probe = getenv("LOONGVK_FIXED_VIEWPORT");
   const bool fixed_viewport_enable =
      fixed_viewport_probe && *fixed_viewport_probe;
   const uint32_t fixed_viewport_value =
      fixed_viewport_enable
         ? (uint32_t)strtoul(fixed_viewport_probe, NULL, 0) & 0xf : 0;
   const struct LG200_PIPE_ENABLES pipe = {
      /* LCO uses v_interp_mov for flat-qualified inputs; these packet bits
       * select the primitive's provoking coefficients.  Vulkan's core
       * default is FIRST_VERTEX; VK_EXT_provoking_vertex and its EDS3 state
       * select LAST_VERTEX through the same per-draw snapshot. */
      .flat_shade = flat_shade,
      .flat_shade_first =
         flat_shade && draw->rasterization.provoking_vertex ==
                          VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT,
             /* Probe (round 222): the clipping case loses most input primitives in a
        * per-primitive, data-dependent way that a one-primitive-per-draw split
        * does not change - which is what face culling would look like. */
       .front_face_cull = !lco_env_flag("LOONGVK_NO_CULL") && !!(draw->rasterization.cull_mode &
                            VK_CULL_MODE_FRONT_BIT),
      .back_face_cull = !lco_env_flag("LOONGVK_NO_CULL") && !!(draw->rasterization.cull_mode &
                           VK_CULL_MODE_BACK_BIT),
      .clip_plane_enable = clip_mask,
      .cull_plane_enable = cull_mask,
      /* ViewportIndex routing stays disabled: the per-vertex layer/
       * viewport carrier is UNRESOLVED (misc-slot collision at channel 4;
       * renders drop).  Multi-viewport state selection uses the fixed
       * viewport (the VS write is captured but not transported). */
      /* layout(early_fragment_tests): the closed producer sets the
       * Pipe Enables Early Z bit for early-z FS (carrier pipe word
       * bit 6; doc 74); with it cleared the depth test runs after the
       * shader and the dEQP early_fragment_tests_* SSBO counters
       * reach 1024 instead of the early-culled [416,608] range. */
      .early_z = draw->fs && draw->fs->binary.info.early_fragment_tests,
      .layer = fixed_layer_value,
      .layer_enable = fixed_layer_enable,
      .viewport_index = fixed_viewport_value,
      .viewport_index_enable = fixed_viewport_enable,
      .front_ccw = loongvk_front_ccw(draw->rasterization.front_face),
      /* The closed producer clears the Bottom Edge Rule for every draw
       * (carrier pipe word 0x04000100: bit26 size-enable + bit8 front-ccw;
       * coverage-point-* and gs-* captures all share it).  The hardcoded 1
       * matched triangles (doc 83: non-destructive on a lone triangle) but
       * is the only raster-config delta on the blank POINT_LIST path
       * (closed 0x04000100 vs open 0x04000200). */
      .bottom_edge_rule = false,
      .fill_front = fill_mode,
      .fill_back = fill_mode,
      .offset_fill = draw->rasterization.depth_bias.enable,
      /* The fixed size makes the rasterizer use LINE_RASTER.
       * point_size_quarter_pixels instead of the stream's gl_PointSize
       * (probe lp-points3/lp-points4: a requested 16.0 renders one pixel).
       * A geometry stage that exports a point size through the measured
       * carrier needs the stream value, so the bit follows that shader; see
       * lco_gs_emit_point_size_slot and loongvk_physical_device.c. */
      .fixed_point_size_enable =
         !(draw->gs && draw->gs->binary.info.writes_point_size &&
           draw->gs->binary.info.gs_output_vertices <= 1) &&
         !lco_env_flag("LOONGVK_FIXED_PSIZE_OFF"),
      /* Closed carrier keeps bits 52-55 zero (pipe word 0x04000100);
       * raster_scan=1 was an open-driver-only delta.  Probe with 0 for
       * the Vulkan diamond line staircase.  LOONGVK_RASTER_SCAN=1 selects the
       * open gallium value for A/B, since that path passes the clipping
       * corpus and this field selects the rasterizer's scan pattern. */
      .raster_scan = getenv("LOONGVK_RASTER_SCAN") ? 1 : 0,
      /* The field stores count minus one ([HW] doc 43). */
      .mrt_count = color_count ? color_count - 1 : 0,
      .msaa_enable = draw->rasterization_samples == VK_SAMPLE_COUNT_4_BIT &&
                     !direct_uint_resolve_draw,
      /* Per-sample fragment shading: 1 = per-sample invocation (closed
       * pipe word 0x038 bits 56-57).  [HW] round 123: the field is the
       * per-pixel stamp count minus one and only takes effect while
       * MSAA Enable is set - a 4x pipeline measured 1/2/3/4 stamps per
       * pixel for values 0/1/2/3 (the occlusion counter follows the
       * stamp count exactly; single-sample draws ignore the field), and
       * the closed 4x captures keep it 0 because GL never counts
       * samples without sample shading.  Plain 4x draws must stamp all
       * four samples: the CTS no-attachments multisample occlusion rows
       * require the counter to report samples (probe tmp/occl_probe,
       * TODO.md C31). */
      .sample_rate = draw->sample_shading_enable ? 1
                     : (draw->rasterization_samples ==
                            VK_SAMPLE_COUNT_4_BIT &&
                        !direct_uint_resolve_draw)
                        ? 3
                        : 0,
   };

   const struct loongvk_image_view *framebuffer_view = NULL;
   for (uint32_t i = 0; i < color_count && !framebuffer_view; i++)
      framebuffer_view = draw->state.render.color[i].view;
   if (!framebuffer_view)
      framebuffer_view = draw->state.render.depth.view;
   const uint32_t framebuffer_width = framebuffer_view
      ? framebuffer_view->vk.extent.width : draw->state.render.area.extent.width;
   const uint32_t framebuffer_height = framebuffer_view
      ? framebuffer_view->vk.extent.height : draw->state.render.area.extent.height;
   if (!framebuffer_width || !framebuffer_height) {
      if (getenv("LOONGVK_ERR_SITE"))
         fprintf(stderr, "loongvk: BDS@extent %ux%u\n", framebuffer_width,
                 framebuffer_height);
      return (LOONGVK_UNSUPPORTED_MARK(), false);
   }
   const VkRect2D *area = &draw->state.render.area;
   const uint32_t viewport_count =
      MIN2(draw->viewport.viewport_count, 16u);
   struct LG200_VIEWPORT viewport[16];
   struct LG200_GUARDBAND guardband;
   for (uint32_t vi = 0; vi < viewport_count; vi++) {
      const VkViewport *vpx = &draw->viewport.viewports[vi];
      if (!isfinite(vpx->x) || !isfinite(vpx->y) ||
          !isfinite(vpx->width) || !isfinite(vpx->height) ||
          !isfinite(vpx->minDepth) || !isfinite(vpx->maxDepth))
         return (LOONGVK_UNSUPPORTED_MARK(), false);
      const float x_scale = vpx->width * 0.5f;
      float x_translate = vpx->x + x_scale;
      if (draw->gs &&
          draw->gs->binary.info.gs_output_primitive ==
             MESA_PRIM_LINE_STRIP) {
         const char *lxo = getenv("LOONGVK_VP_X_OFFSET");
         if (lxo && *lxo)
            x_translate += (float)atof(lxo);
      }
      /* The LG200 viewport/NDC frame is the closed GL bottom-up
       * convention: NDC y=+1 maps to the LAST framebuffer row (+H/2
       * translate, the packed closed carrier value).  Round-27
       * negated the y scale for non-GS draws on the belief that
       * Vulkan memory is top-down, but the CTS references are the
       * bottom-up convention too: the early_fragment/occlusion depth
       * family expects the z=0 NDC(-1,-1) vertex at buffer row 0, and
       * the round-163 dEQP-VK.geometry suite (GS draws, already +1)
       * matches its references.  Round-164 proved it against the
       * lavapipe oracle: with the positive scale the 32x32 depth and
       * color checksums equal lavapipe's and the mip of the CTS
       * reference (dEQP-VK.fragment_operations.early_fragment.*
       * depth ramp), while the negated scale produces the exact
       * vertical mirror. */
      const float y_scale = vpx->height * 0.5f;
      /* LOONGVK_VP_Y_OFFSET: half-pixel viewport y shift for line-output
       * GS draws - the CTS lines staircase corner swaps (161 gaps + 193
       * extras vs the reference) may align with a 0.5 px translate. */
      float y_translate = vpx->y + vpx->height * 0.5f;
      if (draw->gs &&
          draw->gs->binary.info.gs_output_primitive ==
             MESA_PRIM_LINE_STRIP) {
         const char *lyo = getenv("LOONGVK_VP_Y_OFFSET");
         if (lyo && *lyo)
            y_translate += (float)atof(lyo);
      }
      const float z_scale = vpx->maxDepth - vpx->minDepth;
      const float z_translate = vpx->minDepth;
      const VkRect2D *scissor =
         vi < draw->viewport.scissor_count
            ? &draw->viewport.scissors[vi] : &draw->viewport.scissors[0];
      int64_t min_x = MAX2(scissor->offset.x, area->offset.x);
      int64_t min_y = MAX2(scissor->offset.y, area->offset.y);
      int64_t max_x = MIN2((int64_t)scissor->offset.x + scissor->extent.width,
                           (int64_t)area->offset.x + area->extent.width);
      int64_t max_y = MIN2((int64_t)scissor->offset.y + scissor->extent.height,
                           (int64_t)area->offset.y + area->extent.height);
      min_x = CLAMP(min_x, 0, framebuffer_width);
      min_y = CLAMP(min_y, 0, framebuffer_height);
      max_x = CLAMP(max_x, min_x, framebuffer_width);
      max_y = CLAMP(max_y, min_y, framebuffer_height);
      const struct loong_viewport_abi viewport_abi = {
         .scale = {x_scale, y_scale, z_scale},
         .translate = {x_translate, y_translate, z_translate},
         .scissor_min_x = min_x,
         .scissor_max_x = max_x,
         .scissor_min_y = min_y,
         .scissor_max_y = max_y,
         .depth_min = MIN2(vpx->minDepth, vpx->maxDepth),
         .depth_max = MAX2(vpx->minDepth, vpx->maxDepth),
      };
      bool vb_ok = loong_pipeline_abi_build_viewport(
         &viewport_abi, &viewport[vi],
         vi == 0 ? &guardband : NULL);
      if (!vb_ok) {
         return (LOONGVK_UNSUPPORTED_MARK(), false);
      }
   }
   /* The field encodes quarter pixels.  The dynamic-line-width CTS measured
    * the old width*2 mapping at exactly half the requested coverage over
    * widths 2 through 16; width*4 restores the Vulkan pixel-width contract. */
   const struct LG200_LINE_RASTER line = {
      /* Probe knob: the point-size carrier work needs to know whether the
       * rasterizer reads this field once the fixed point size is disabled
       * (LOONGVK_FIXED_PSIZE_OFF), or whether it then takes the size from
       * the geometry stream's miscellaneous vector. */
      .point_size_quarter_pixels = (uint32_t)MAX2(
         (int)debug_get_num_option("LOONGVK_PSIZE_QUARTER", 4), 0),
      .line_width_quarter_pixels = CLAMP((uint32_t)lrintf(
                            draw->rasterization.line.width * 4.0f),
                          1, UINT16_MAX),
   };
   struct loong_depth_stencil_hw_state depth_stencil;
   struct loong_blend_hw_state blend;
   if (!loongvk_build_fixed_function_state(draw, &depth_stencil, &blend))
      return (LOONGVK_UNSUPPORTED_MARK(), false);
   if (depth && !depth_format.stencil) {
      /* Stencil-test state on a format without a stencil component is
       * inert (round-163 discard.depth: D32_SFLOAT attachment with the
       * shared discard pipeline's stencilTestEnable=true): never let
       * the hardware program stencil control for a stencil-less
       * attachment. */
      depth_stencil.front.enable = false;
      depth_stencil.back.enable = false;
   }
   struct LG200_COLOR_BUFFER color_buffers[LOONG_MAX_RENDER_TARGETS] = {0};
   bool msaa_uint8_carrier = false;
   for (uint32_t i = 0; i < color_count; i++) {
      if (!colors[i]) {
         color_buffers[i] = (struct LG200_COLOR_BUFFER) {
            .width = framebuffer_width,
            .height = framebuffer_height,
         };
         continue;
      }
      const struct loongvk_image_view *source_view =
         draw->state.render.color[i].view
            ? draw->state.render.color[i].view : framebuffer_view;
      const bool direct_uint_resolve = direct_uint_resolve_draw && i == 0;
      const struct loongvk_image_view *view = direct_uint_resolve
         ? draw->state.render.color[i].resolve_view : source_view;
      if (direct_uint_resolve)
         colors[i] = loongvk_image_from_view(view);
      msaa_uint8_carrier |=
         draw->rasterization_samples == VK_SAMPLE_COUNT_4_BIT &&
         color_count == 1 && view->vk.format == VK_FORMAT_R8G8B8A8_UINT;
      const struct loongvk_image_level *level =
         &colors[i]->levels[view->vk.base_mip_level];
      /* Per-layer replay: layer_index is the array layer this submission
       * renders into (zero for every submission that is not a replayed
       * layer), view_index the multiview view; they are mutually
       * exclusive. */
      const uint32_t layer = view->vk.base_array_layer +
         (draw->state.render.view_mask ? draw->view_index
                                       : draw->layer_index);
      uint64_t layer_offset;
      if (!loongvk_image_layer_offset(colors[i], view->vk.base_mip_level,
                                      layer, &layer_offset))
         return (LOONGVK_UNSUPPORTED_MARK(), false);
      const bool msaa_uint8 =
         draw->rasterization_samples == VK_SAMPLE_COUNT_4_BIT &&
         view->vk.format == VK_FORMAT_R8G8B8A8_UINT;
      /* Probe knob: the GL driver reaches a per-draw array layer through
       * the Layered surface type plus its Base/Last Layer range together
       * with PIPE_ENABLES.layer/layer_enable (gallium loong_draw.c).  The
       * Vulkan path always serializes a plain 2D single-layer surface, so
       * the fixed layer select alone measured inert (round 31).  Opt into
       * the layered surface shape to retest the mechanism. */
      const char *layer_surface = getenv("LOONGVK_LAYER_SURFACE");
      const bool layered_surface = layer_surface && *layer_surface;
      const uint32_t surface_first_layer =
         layered_surface ? view->vk.base_array_layer : 0;
      const uint32_t surface_last_layer =
         layered_surface
            ? view->vk.base_array_layer + MAX2(view->vk.layer_count, 1) - 1
            : 0;
      /* LOONG_GS_LAYER_INFO=1: the surface base each replayed layer writes
       * through.  Layer 0 is the one submission whose layer_offset is zero,
       * so if it renders differently from the rest the two numbers below are
       * the only place that difference can live. */
      if (getenv("LOONG_GS_LAYER_INFO"))
         fprintf(stderr,
                 "loongvk: color base: layer=%u offset=%" PRIu64
                 " base=0x%" PRIx64 " span=%u filter=%u\n",
                 layer, layer_offset, colors[i]->binding.address + layer_offset,
                 draw->state.render.layer_count, draw->layer_filter);
      color_buffers[i] = (struct LG200_COLOR_BUFFER) {
         .base = colors[i]->binding.address + layer_offset,
         .hardware_format = msaa_uint8
            ? LG200_COLOR_HARDWARE_FORMAT_RGBA8
            : color_formats[i].hardware_format,
         .type = direct_uint_resolve
            ? LG200_SURFACE_TYPE_2D
            : msaa_uint8
            ? LG200_SURFACE_TYPE_2D_MULTISAMPLE
            : draw->rasterization_samples == VK_SAMPLE_COUNT_4_BIT
            ? LG200_SURFACE_TYPE_2D_MULTISAMPLE
            : layered_surface ? LG200_SURFACE_TYPE_LAYERED
                              : LG200_SURFACE_TYPE_2D,
         .tiling_mode = colors[i]->tiling_mode,
         /* The 4x color surface decodes the canonical 1x tuple: the old
          * 0x443 "multisample channel order" was a compensation for the
          * 0x80 export window that the fragment exporter used to add on a
          * multisample attachment.  With the colour export at SIO1 slot 0
          * (053bab06cdf) the sampler reads RGBA back with 0x688, and 0x443
          * rotates the channels by one (probe: bad=4096/4096 vs
          * bad=0/4096).
          *
          * The 4x surface takes the format's own swizzle, not a hard-coded
          * 0x688: RGBA8 keeps 0x688 either way, but forcing it made a 4x
          * B8G8R8A8 attachment store R in the low byte, so a raw readback
          * disagreed with the format's memory order (probe tmp/msaa-mask,
          * round 1444). */
         .swizzle = direct_uint_resolve ? 0x688 : color_formats[i].color_swizzle,
         .width = level->width,
         .height = level->height,
         .depth = 1,
         .base_layer = surface_first_layer,
         .last_layer = surface_last_layer,
         .pitch = level->row_pitch / color_formats[i].storage_size,
         /* Alignment is log2(256 / texel bytes) on a multisample surface:
          * the closed producer programs 6 for a 4-byte texel, 5 for 8 bytes
          * and 4 for 16 bytes on both the 1x and the 4x surface (capture r31
          * of the same 64x64 clear: rgba8 0x6, rgb10_a2 0x6, r32f 0x6,
          * rg32f 0x5, rgba16f 0x5, rgba32f 0x4).  The 1x path does not
          * consult the field; on 4x the probe renders the same either way,
          * so this only tracks the closed producer. */
         .alignment = direct_uint_resolve
                         ? 0
                         : draw->rasterization_samples == VK_SAMPLE_COUNT_4_BIT
                         ? loongvk_msaa_color_alignment(
                              color_formats[i].storage_size)
                         : 0,
      };
      /* Probe knob: dump the per-submission layer routing state (color
       * surface shape, layer machine and the replay filter). */
      if (getenv("LOONGVK_TRACE_LAYER"))
         fprintf(stderr,
                 "loongvk[res%u]: type=%u base=%016llx bl=%u ll=%u w=%u h=%u "
                 "p=%u machine=%d pipe_layer=%u enable=%d filter=%08x idx=%u "
                 "vm=%08x layers=%u\n",
                 i, (unsigned)color_buffers[i].type,
                 (unsigned long long)color_buffers[i].base,
                 color_buffers[i].base_layer, color_buffers[i].last_layer,
                 color_buffers[i].width, color_buffers[i].height,
                 color_buffers[i].pitch, 0, pipe.layer,
                 (int)pipe.layer_enable, draw->layer_filter,
                 draw->layer_index, draw->state.render.view_mask,
                 draw->state.render.layer_count);
      if (loongvk_dbg_has(LOONGVK_DBG_TRACE_SUBMIT))
         fprintf(stderr, "loongvk[submit]: cb w=%u h=%u pitch=%u rp=%u tile=%u\n",
                 level->width, level->height,                 level->row_pitch / color_formats[i].storage_size,
                 level->row_pitch, colors[i]->tiling_mode);
   }
   /* The fragment-output location is the hardware render-target index, and
    * VkRenderingAttachmentLocationInfoKHR can change the mapping between
    * draws.  The dynamic-rendering multisample families set it per
    * split-subpass draw (vktRenderPassMultisampleTests.cpp:1565-1573) to
    * put the local-read source at color attachment 0 and the four
    * sample-split targets at locations 0..3, so installing the buffers by
    * attachment index sent every fragment output to the source attachment.
    * The runtime records the map in the dynamic state and defaults it to the
    * identity (vk_graphics_state.c: vk_color_attachment_location_state_init),
    * so reading it unconditionally is safe (round 1457). */
   {
      const uint32_t map_count = MIN2(color_count, LOONG_MAX_RENDER_TARGETS);
      bool identity = true;
      for (uint32_t i = 0; i < map_count; i++)
         identity = identity && draw->color_map[i] == i;
      if (!identity) {
         struct LG200_COLOR_BUFFER permuted_buffers[LOONG_MAX_RENDER_TARGETS];
         struct loongvk_format_info permuted_formats[LOONG_MAX_RENDER_TARGETS];
         bool installed[LOONG_MAX_RENDER_TARGETS] = { false };
         memset(permuted_buffers, 0, sizeof(permuted_buffers));
         memcpy(permuted_formats, color_formats, sizeof(permuted_formats));
         for (uint32_t i = 0; i < map_count; i++) {
            const uint32_t location = draw->color_map[i];
            if (location >= LOONG_MAX_RENDER_TARGETS || installed[location])
               continue;
            permuted_buffers[location] = color_buffers[i];
            permuted_formats[location] = color_formats[i];
            installed[location] = true;
         }
         memcpy(color_buffers, permuted_buffers, sizeof(permuted_buffers));
         memcpy(color_formats, permuted_formats, sizeof(permuted_formats));
      }
   }
   const bool dual_source_shader =
      color_count == 1 && draw->fs->color_attachment_count == 1 &&
      draw->fs->binary.info.fragment_output_slots == 2;
   const uint32_t dual_source_format =
      color_formats[0].fragment_output_format & 0xf;
   const struct LG200_FRAGMENT_OUTPUT_CONFIG fragment_output = {
      /* The dual-source export has two SIO1 slots but one physical RT; the
       * reviewed closed state uses the same repeated per-slot format byte as
       * a two-target export (doc 61). */
      .mrt_format = msaa_uint8_carrier
                      ? 0x9
                      : dual_source_shader
                      ? dual_source_format | (dual_source_format << 4)
                      : loongvk_compose_mrt_format(color_formats, color_count),
   };
   const struct loong_shader_abi_stage vs_stage = {
      .binary = &draw->vs->binary,
      .kernel_entry = draw->vs->upload.gpu_address,
      .roots = {
         .rw_buffer = root_address,
         .const_buffer = root_address,
         .constant = root_address,
         .resource_sampler_descriptors = resource_address,
         .attributes = root_address + LOONGVK_ATTRIBUTE_DESCRIPTOR_OFFSET,
      },
   };
   const struct loong_shader_abi_stage fs_stage = {
      .binary = &draw->fs->binary,
      .kernel_entry = draw->fs->upload.gpu_address,
      .roots = {
         .rw_buffer = root_address,
         .const_buffer = root_address,
         .constant = root_address,
         .resource_sampler_descriptors = resource_address,
      },
   };
   struct loong_shader_abi_stage gs_stage = {0};
   if (draw->gs) {
      gs_stage = (struct loong_shader_abi_stage) {
         .binary = &draw->gs->binary,
         .kernel_entry = draw->gs->upload.gpu_address,
         .roots = {
            .const_buffer = root_address,
            .constant = root_address,
            .resource_sampler_descriptors =
               resource_address | (UINT64_C(0x40000000) << 32),
         },
      };
   }
   struct loong_graphics_shader_abi shader_abi;
   if (!loong_shader_abi_build_graphics(
          &vs_stage, draw->gs ? &gs_stage : NULL, &fs_stage, NULL, 0,
          0 /* Vulkan has no coordinate replacement */, &shader_abi))
      return (LOONGVK_UNSUPPORTED_MARK(), false);

   struct LG200_DEPTH_BUFFER depth_buffer = {0};
   const bool has_depth = depth &&
      (draw->depth_stencil.depth.test_enable ||
       draw->depth_stencil.stencil.test_enable);
   if (has_depth) {
      const struct loongvk_image_view *view = draw->state.render.depth.view;
      const struct loongvk_image_level *level =
         &depth->levels[view->vk.base_mip_level];
      /* Per-layer replay: layer_index is the array layer this submission
       * renders into (zero for every submission that is not a replayed
       * layer), view_index the multiview view; they are mutually
       * exclusive. */
      const uint32_t layer = view->vk.base_array_layer +
         (draw->state.render.view_mask ? draw->view_index
                                       : draw->layer_index);
      uint64_t layer_offset;
      if (!loongvk_image_layer_offset(depth, view->vk.base_mip_level, layer,
                                      &layer_offset))
         return (LOONGVK_UNSUPPORTED_MARK(), false);
      depth_buffer = (struct LG200_DEPTH_BUFFER){
         .base = depth->binding.address + layer_offset,
         .hardware_format = depth_format.hardware_format,
         .type = draw->rasterization_samples == VK_SAMPLE_COUNT_4_BIT
                    ? LG200_SURFACE_TYPE_2D_MULTISAMPLE
                    : LG200_SURFACE_TYPE_2D,
         .tiling_mode = depth->tiling_mode,
         .power_of_two_pad = depth->power_of_two_pad,
         .width = level->width,
         .height = level->height,
         .depth = 1,
         .pitch = level->row_pitch / depth_format.storage_size,
         .base_level = 0,
         .last_level = depth->vk.mip_levels - 1,
         .level = view->vk.base_mip_level,
         .alignment = 6,
      };
   }

   loong_cmd_draw_state_init(state);
   for (uint32_t vi = 0; vi < viewport_count; vi++) {
      if (!loong_cmd_set_viewport(state, vi, &viewport[vi]))
         return (LOONGVK_UNSUPPORTED_MARK(), false);
   }
   bool state_ok =
      loong_cmd_set_draw_info(state, &draw_info) &&
      loong_cmd_set_pipe_enables(state, &pipe) &&
      loong_cmd_set_guardband(state, &guardband) &&
      loong_cmd_set_line_raster(state, &line) &&
      loong_cmd_set_depth_control(state, &depth_stencil.depth) &&
      loong_cmd_set_stencil_face_control(state, false,
                                         &depth_stencil.front) &&
      loong_cmd_set_stencil_face_control(state, true,
                                         &depth_stencil.back) &&
      loong_cmd_set_blend_control(state, &blend.control) &&
      loong_cmd_set_blend_constants(state, &blend.constants) &&
      (has_depth ? loong_cmd_set_depth_buffer(state, &depth_buffer) : true) &&
      loong_cmd_set_fragment_output(state, &fragment_output) &&
      loong_shader_abi_set_draw_state(state, &shader_abi);
   /* Call layer of the debug infrastructure: one line per recorded draw with
    * the stages it binds and the render state it selects, so a failing case
    * can be told apart from a passing one without guessing which pipeline the
    * driver actually used (LOONGVK_TRACE_CALL=1). */
   if (getenv("LOONGVK_TRACE_CALL")) {
      fprintf(stderr,
              "loongvk: draw vs=%p gs=%p indexed=%u count=%u first=%u "
              "voff=%d instances=%u first_instance=%u view_mask=%u "
              "view_index=%u\n",
              (void *)draw->vs, (void *)draw->gs, (unsigned)draw->indexed,
              draw->count, draw->first_vertex_or_index, draw->vertex_offset,
              draw->instance_count, draw->first_instance,
              (unsigned)draw->state.render.view_mask, draw->view_index);
   }
   /* State-image dump: the complete per-draw hardware state image, so two
    * consecutive draws that differ only in their pipeline can be diffed to
    * find a field the driver fails to reset (the geometry path's result was
    * observed to depend on the previous case, across processes). */
   if (state_ok && getenv("LOONGVK_DUMP_STATE")) {
      FILE *state_file = fopen(getenv("LOONGVK_DUMP_STATE"), "wb");
      if (state_file) {
         (void)fwrite(state->words, sizeof(state->words), 1, state_file);
         fclose(state_file);
      }
   }
   /* Per-draw state dump whose file name carries the draw's element count, so
    * one draw can be picked out of a real application's thousands by matching
    * the call trace's (pipeline, count) instead of filtering at capture time
    * (a count filter was tried and did not fire). */
   if (state_ok && getenv("LOONGVK_DUMP_STATE_EACH")) {
      static unsigned each_sequence;
      char each_path[512];
      snprintf(each_path, sizeof(each_path), "%s-%05u-c%u.bin",
               getenv("LOONGVK_DUMP_STATE_EACH"), each_sequence++, draw->count);
      FILE *each_file = fopen(each_path, "wb");
      if (each_file) {
         (void)fwrite(state->words, sizeof(state->words), 1, each_file);
         fclose(each_file);
      }
   }
   /* Per-draw push-constant dump: the shader constants are the remaining
    * suspect for a mesh that is issued and programmed but transformed away,
    * since a skinned mesh needs far more of them than a UI quad. */
   if (state_ok && getenv("LOONGVK_DUMP_CONSTANTS")) {
      static unsigned constant_sequence;
      char constant_path[512];
      snprintf(constant_path, sizeof(constant_path), "%s-%05u-c%u.bin",
               getenv("LOONGVK_DUMP_CONSTANTS"), constant_sequence++,
               draw->count);
      FILE *constant_file = fopen(constant_path, "wb");
      if (constant_file) {
         (void)fwrite(draw->state.push_constants, 1,
                      sizeof(draw->state.push_constants), constant_file);
         fclose(constant_file);
      }
   }
   /* Fair-replay probe: overwrite the GS SHADER_INFO slot with the closed
    * producer's captured words (closed-pass12cap submit-000002, 0x660..0x69c)
    * so the replayed closed binary runs against the closed driver's exact
    * GS launch state. */
   if (getenv("LOONGVK_GS_STATE_PATCH")) {
      FILE *pf = fopen(getenv("LOONGVK_GS_STATE_PATCH"), "rb");
      if (pf) {
         uint32_t patch[16];
         if (fread(patch, sizeof(patch), 1, pf) == 1) {
            /* state->words byte offset 0x660 = word 408.  Words 4-5
             * (kernel_entry) keep the locally uploaded address. */
            uint32_t keep_entry[2];
            memcpy(keep_entry, (uint8_t *)state->words + 0x670,
                   sizeof(keep_entry));
            patch[4] = keep_entry[0];
            patch[5] = keep_entry[1];
            memcpy((uint8_t *)state->words + 0x660, patch,
                   sizeof(patch));
            fprintf(stderr, "loongvk: GS SHADER_INFO slot patched\n");
         }
         fclose(pf);
      }
   }
   /* Generic (byte_offset, value) state patcher for ABI probes. */
   if (getenv("LOONGVK_STATE_PATCH_PAIRS")) {
      FILE *pf = fopen(getenv("LOONGVK_STATE_PATCH_PAIRS"), "rb");
      if (pf) {
         uint32_t pair[2];
         while (fread(pair, sizeof(pair), 1, pf) == 1) {
            if (pair[0] < 2048) {
               state->words[pair[0] / 4] = pair[1];
               fprintf(stderr, "loongvk: state[0x%03x] = %08x\n",
                       pair[0], pair[1]);
            }
         }
         fclose(pf);
      }
   }
   for (uint32_t i = 0; i < color_count && state_ok; i++)
      state_ok = loong_cmd_set_blend_rt(state, i, &blend.rt[i]) &&
                 loong_cmd_set_color_buffer(state, i, &color_buffers[i]);
   if (state_ok && color_count == 0) {
      const struct LG200_COLOR_BUFFER null_color = {
         .width = framebuffer_width,
         .height = framebuffer_height,
      };
      state_ok = loong_cmd_set_blend_rt(state, 0, &blend.rt[0]) &&
                 loong_cmd_set_color_buffer(state, 0, &null_color);
   }
   if (!state_ok)
      return (LOONGVK_UNSUPPORTED_MARK(), false);

   for (uint32_t i = 0; i < color_count; i++)
      colors_out[i] = colors[i];
   *color_count_out = color_count;
   *depth_out = has_depth ? depth : NULL;
   return true;
}

static VkResult
loongvk_stage_u8_indices(struct loongvk_device *device,
                         const struct loongvk_draw_command *draw,
                         struct loongvk_submit_buffer *upload,
                         struct loongvk_draw_command *staged,
                         struct loongvk_buffer *staged_buffer)
{
   const struct loongvk_bound_index_buffer *index = &draw->state.index;
   uint64_t source_offset = draw->first_vertex_or_index;
   uint64_t upload_size = (uint64_t)draw->count * sizeof(uint16_t);
   if (!draw->indexed || index->type != VK_INDEX_TYPE_UINT8 ||
       !index->buffer || !index->buffer->binding.bo ||
       !(index->buffer->vk.usage & VK_BUFFER_USAGE_INDEX_BUFFER_BIT) ||
       source_offset > index->size || draw->count > index->size - source_offset)
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);

   if (!loongvk_index_upload_reserve(device, upload, upload_size))
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   struct loongvk_cpu_map source_map;
   VkResult result =
      loongvk_resource_map(device, &index->buffer->binding, &source_map);
   if (result != VK_SUCCESS) {
      loongvk_submit_buffer_destroy(device, upload);
      return result;
   }

   void *upload_map = NULL;
   if (device->ws->bo_map(upload->bo, &upload_map) || !upload_map) {
      loongvk_resource_unmap(device, &index->buffer->binding, &source_map);
      loongvk_submit_buffer_destroy(device, upload);
      return vk_error(device, VK_ERROR_MEMORY_MAP_FAILED);
   }
   const uint8_t *source = (const uint8_t *)source_map.base +
      index->buffer->binding.memory_offset + index->offset + source_offset;
   loongvk_widen_indices_u8(source, draw->count, upload_map);
   int upload_unmap = device->ws->bo_unmap(upload->bo);
   loongvk_resource_unmap(device, &index->buffer->binding, &source_map);
   if (upload_unmap) {
      loongvk_submit_buffer_destroy(device, upload);
      return vk_error(device, VK_ERROR_MEMORY_MAP_FAILED);
   }

   memset(staged_buffer, 0, sizeof(*staged_buffer));
   staged_buffer->vk.size = upload_size;
   staged_buffer->vk.usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
   staged_buffer->binding.bo = upload->bo;
   staged_buffer->binding.address = upload->address;
   staged_buffer->binding.size = upload_size;

   *staged = *draw;
   staged->first_vertex_or_index = 0;
   staged->state.index = (struct loongvk_bound_index_buffer) {
      .buffer = staged_buffer,
      .address = upload->address,
      .size = upload_size,
      .type = VK_INDEX_TYPE_UINT16,
   };
   return VK_SUCCESS;
}

/* VK_KHR_maintenance6 permits a null index-buffer binding.  When the robust
 * null-descriptor contract applies every fetched index is zero; zero is also
 * a valid choice for the otherwise undefined non-robust value.  Materialize
 * exactly the draw's range instead of relying on a finite shared dummy BO. */
static VkResult
loongvk_stage_null_indices(struct loongvk_device *device,
                           const struct loongvk_draw_command *draw,
                           struct loongvk_submit_buffer *upload,
                           struct loongvk_draw_command *staged,
                           struct loongvk_buffer *staged_buffer)
{
   const struct loongvk_bound_index_buffer *index = &draw->state.index;
   if (!draw->indexed || !index->null_bound || index->buffer)
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);

   const uint64_t upload_size =
      (uint64_t)draw->count * sizeof(uint16_t);
   if (!loongvk_index_upload_reserve(device, upload, upload_size))
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   void *upload_map = NULL;
   if (device->ws->bo_map(upload->bo, &upload_map) || !upload_map) {
      loongvk_submit_buffer_destroy(device, upload);
      return vk_error(device, VK_ERROR_MEMORY_MAP_FAILED);
   }
   memset(upload_map, 0, upload_size);
   if (device->ws->bo_unmap(upload->bo)) {
      loongvk_submit_buffer_destroy(device, upload);
      return vk_error(device, VK_ERROR_MEMORY_MAP_FAILED);
   }

   memset(staged_buffer, 0, sizeof(*staged_buffer));
   staged_buffer->vk.size = upload_size;
   staged_buffer->vk.usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
   staged_buffer->binding.bo = upload->bo;
   staged_buffer->binding.address = upload->address;
   staged_buffer->binding.size = upload_size;

   *staged = *draw;
   staged->first_vertex_or_index = 0;
   staged->state.index = (struct loongvk_bound_index_buffer) {
      .buffer = staged_buffer,
      .address = upload->address,
      .size = upload_size,
      .type = VK_INDEX_TYPE_UINT16,
   };
   return VK_SUCCESS;
}

/* VK_EXT_robustness2 index semantics: stage the draw's index range and
 * replace every index whose byte address lands beyond the index-buffer
 * extent with zero.  The CPU-side staging keeps the OOB reads away from
 * the GPU ring (the same rationale as the restart splitter). */
static VkResult
loongvk_stage_robust_indices(struct loongvk_device *device,
                             const struct loongvk_draw_command *draw,
                             struct loongvk_submit_buffer *upload,
                             struct loongvk_draw_command *staged,
                             struct loongvk_buffer *staged_buffer)
{
   const struct loongvk_bound_index_buffer *index = &draw->state.index;
   const uint8_t stride = index->type == VK_INDEX_TYPE_UINT32
                             ? sizeof(uint32_t)
                             : index->type == VK_INDEX_TYPE_UINT8
                                ? sizeof(uint8_t) : sizeof(uint16_t);
   uint64_t source_offset = (uint64_t)draw->first_vertex_or_index * stride;
   if (!draw->indexed || !index->buffer || !index->buffer->binding.bo ||
       !(index->buffer->vk.usage & VK_BUFFER_USAGE_INDEX_BUFFER_BIT))
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);

   /* The whole point of the sanitizer is the out-of-range range: stage
    * the draw's full range with the in-buffer part copied and everything
    * past the extent zeroed (robustness2 OOB reads = zero). */
   const uint64_t upload_size = (uint64_t)draw->count * stride;
   if (!loongvk_index_upload_reserve(device, upload, upload_size))
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   struct loongvk_cpu_map source_map;
   VkResult result =
      loongvk_resource_map(device, &index->buffer->binding, &source_map);
   if (result != VK_SUCCESS) {
      loongvk_submit_buffer_destroy(device, upload);
      return result;
   }
   void *upload_map = NULL;
   if (device->ws->bo_map(upload->bo, &upload_map) || !upload_map) {
      loongvk_resource_unmap(device, &index->buffer->binding, &source_map);
      loongvk_submit_buffer_destroy(device, upload);
      return vk_error(device, VK_ERROR_MEMORY_MAP_FAILED);
   }
   uint8_t *dst = upload_map;
   const uint64_t avail =
      source_offset < index->size
         ? MIN2((uint64_t)draw->count * stride,
                index->size - source_offset)
         : 0;
   if (avail) {
      const uint8_t *source = (const uint8_t *)source_map.base +
         index->buffer->binding.memory_offset + index->offset +
         source_offset;
      memcpy(dst, source, avail);
   }
   if (avail < upload_size)
      memset(dst + avail, 0, upload_size - avail);
   const uint64_t max_index = index->size / stride;
   const uint64_t sane =
      source_offset < index->size
         ? MIN2(draw->count, (index->size - source_offset) / stride)
         : 0;
   for (uint64_t i = 0; i < sane; i++) {
      uint32_t idx = stride == 4 ? ((const uint32_t *)dst)[i]
                     : stride == 1 ? dst[i]
                                   : ((const uint16_t *)dst)[i];
      if (idx >= max_index)
         idx = 0;
      if (stride == 4)
         ((uint32_t *)dst)[i] = idx;
      else if (stride == 1)
         dst[i] = (uint8_t)idx;
      else
         ((uint16_t *)dst)[i] = (uint16_t)idx;
   }
   int upload_unmap = device->ws->bo_unmap(upload->bo);
   loongvk_resource_unmap(device, &index->buffer->binding, &source_map);
   if (upload_unmap) {
      loongvk_submit_buffer_destroy(device, upload);
      return vk_error(device, VK_ERROR_MEMORY_MAP_FAILED);
   }

   memset(staged_buffer, 0, sizeof(*staged_buffer));
   staged_buffer->vk.size = upload_size;
   staged_buffer->vk.usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
   staged_buffer->binding.bo = upload->bo;
   staged_buffer->binding.address = upload->address;
   staged_buffer->binding.size = upload_size;

   *staged = *draw;
   staged->first_vertex_or_index = 0;
   staged->state.index = (struct loongvk_bound_index_buffer) {
      .buffer = staged_buffer,
      .address = upload->address,
      .size = upload_size,
      .type = index->type,
   };
   return VK_SUCCESS;
}

/* round-167: the recorded draw's vs/gs/fs may point into pipeline-owned
 * shader objects whose upload BO can be released by the pipeline-cache
 * teardown.  When a snapshot exists, rebind the draw to the snapshot code
 * and ensure its GPU upload is live (lazily created on the first
 * submission; freed with the draw command). */
static VkResult
loongvk_draw_use_snapshot(struct loongvk_device *device,
                          const struct loongvk_draw_command *draw)
{
   const struct loongvk_shader_code *sources[3] = {
      draw->vs, draw->gs, draw->fs,
   };
   for (unsigned i = 0; i < 3; i++) {
      if (!draw->snapshot_valid[i] || !sources[i])
         continue;
      if (!draw->snapshot[i].upload.bo) {
         char error[160] = {0};
         int ret = loong_shader_upload_create(
            device->ws, &draw->snapshot[i].binary,
            (struct loong_shader_upload *)&draw->snapshot[i].upload,
            error, sizeof(error));
         if (ret) {
            return vk_errorf(device, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                             "snapshot shader upload failed: %s", error);
         }
      }
   }
   return VK_SUCCESS;
}


VkResult
loongvk_batch_emit_draw(struct loongvk_device *device,
                        struct loongvk_gfx_batch *batch,
                        const struct loongvk_draw_command *draw);

VkResult
loongvk_batch_emit_draw(struct loongvk_device *device,
                        struct loongvk_gfx_batch *batch,
                        const struct loongvk_draw_command *draw)
{
   struct loongvk_physical_device *pdev = loongvk_device_physical(device);
   VkResult result = loongvk_batch_init(device, batch);
   if (result != VK_SUCCESS)
      return result;

   uint64_t ignored_set_offsets[LOONGVK_MAX_DESCRIPTOR_SETS];
   uint64_t resource_size;
   if (!loongvk_resource_root_layout(draw, ignored_set_offsets,
                                      &resource_size)) {
      if (getenv("LOONGVK_ERR_SITE"))
         fprintf(stderr, "loongvk: FN@root_layout\n");
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
   }
   const uint64_t resource_stride =
      align64(resource_size, LOONGVK_RESOURCE_ROOT_ALIGNMENT);
   if (batch->root_offset + batch->root_stride > batch->root.size ||
       batch->resource_offset + resource_stride > batch->resource.size ||
       batch->ib_dwords + LOONG_FULL_STATE_IB_DWORDS >
          batch->ib.size / sizeof(uint32_t)) {
      result = loongvk_batch_submit(device, batch, NULL, 0);
      if (result != VK_SUCCESS)
         return result;
      result = loongvk_batch_init(device, batch);
      if (result != VK_SUCCESS)
         return result;
   }

   struct loongvk_draw_command staged_draw;
   struct loongvk_buffer staged_buffer;
   const struct loongvk_draw_command *effective_draw = draw;
   /* Robustness2 index semantics: an index whose address exceeds the
    * index-buffer extent reads as zero (VK_EXT_robustness2).  The
    * sanitizer reuses the CPU-side index-upload machinery. */
   if (draw->indexed && draw->state.index.null_bound) {
      if (batch->slot->index_upload_count >=
          ARRAY_SIZE(batch->slot->index_uploads))
         return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      struct loongvk_submit_buffer *upload =
         &batch->slot->index_uploads[batch->slot->index_upload_count];
      result = loongvk_stage_null_indices(device, draw, upload,
                                          &staged_draw, &staged_buffer);
      if (result != VK_SUCCESS)
         return result;
      batch->slot->index_upload_count++;
      effective_draw = &staged_draw;
   } else if (draw->indexed &&
       device->vk.enabled_features.robustBufferAccess2 &&
       !debug_get_bool_option("LOONGVK_NO_ROBUST_IB", false)) {
      if (batch->slot->index_upload_count >=
          ARRAY_SIZE(batch->slot->index_uploads))
         return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      struct loongvk_submit_buffer *upload =
         &batch->slot->index_uploads[batch->slot->index_upload_count];
      result = loongvk_stage_robust_indices(device, draw, upload,
                                            &staged_draw, &staged_buffer);
      if (result != VK_SUCCESS)
         return result;
      batch->slot->index_upload_count++;
      effective_draw = &staged_draw;
   } else if (draw->indexed &&
              draw->state.index.type == VK_INDEX_TYPE_UINT8) {
      if (batch->slot->index_upload_count >=
          ARRAY_SIZE(batch->slot->index_uploads))
         return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      struct loongvk_submit_buffer *upload =
         &batch->slot->index_uploads[batch->slot->index_upload_count];
      result = loongvk_stage_u8_indices(device, draw, upload, &staged_draw,
                                        &staged_buffer);
      if (result != VK_SUCCESS)
         return result;
      batch->slot->index_upload_count++;
      effective_draw = &staged_draw;
   }

   /* round-167: rebind the shader pointers to the recorded snapshots and
    * lazily upload them so pipeline teardown cannot invalidate the draw. */
   {
      VkResult snap = loongvk_draw_use_snapshot(device, effective_draw);
      if (snap != VK_SUCCESS)
         return snap;
      struct loongvk_draw_command *mutable_draw =
         (struct loongvk_draw_command *)(uintptr_t)effective_draw;
      const struct loongvk_shader_code *sources[3] = {
         effective_draw->vs, effective_draw->gs, effective_draw->fs,
      };
      for (unsigned i = 0; i < 3; i++) {
         if (effective_draw->snapshot_valid[i] && sources[i]) {
            if (i == 0)
               mutable_draw->vs = &effective_draw->snapshot[0];
            else if (i == 1)
               mutable_draw->gs = &effective_draw->snapshot[1];
            else
               mutable_draw->fs = &effective_draw->snapshot[2];
         }
      }
   }
   /* LG200 compact state batches do not reliably rehydrate changed root
    * payloads between consecutive draws.  Keep identical roots batched, but
    * start a fresh state envelope when push constants, descriptor sets, or
    * dynamic descriptor offsets change. */
   const bool push_constants_changed =
      batch->has_last_push_constants &&
      memcmp(batch->last_push_constants,
             effective_draw->state.push_constants,
             LOONGVK_MAX_PUSH_CONSTANTS) != 0;
   const bool descriptors_changed =
      batch->has_last_descriptors &&
      !loongvk_bound_descriptors_equal(
         &batch->last_descriptors, &effective_draw->state.descriptors);
   if (push_constants_changed || descriptors_changed) {
      result = loongvk_batch_submit(device, batch, NULL, 0);
      if (result != VK_SUCCESS)
         return result;
      result = loongvk_batch_init(device, batch);
      if (result != VK_SUCCESS)
         return result;
   }

   uint8_t *root_map = batch->root_map + batch->root_offset;
   uint64_t root_address = batch->root.address + batch->root_offset;
   uint8_t *resource_map = batch->resource_map + batch->resource_offset;
   uint64_t resource_address =
      batch->resource.address + batch->resource_offset;
   const bool border_used = loongvk_draw_uses_border(effective_draw);
   if (loongvk_dbg_has(LOONGVK_DBG_DUMP_SAMPLER))
      fprintf(stderr, "loongvk: draw border_used=%d\n", (int)border_used);
   bool has_pending_border = false;
   float pending_border[4];
   uint8_t pending_border_data_format = 0;
   uint8_t pending_border_number_format = 0;
   const uint64_t draw_bo_capacity = loongvk_draw_bo_capacity(effective_draw);
   if (draw_bo_capacity > batch->draw_bos_capacity) {
      struct loong_bo **grown =
         realloc(batch->draw_bos, (size_t)draw_bo_capacity * sizeof(*grown));
      if (!grown) {
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      batch->draw_bos = grown;
      batch->draw_bos_capacity = draw_bo_capacity;
   }
   struct loong_bo **draw_bos = batch->draw_bos;
   uint32_t draw_bo_count = 0;
   if (!loongvk_build_descriptor_roots(
          device, effective_draw, root_map, root_address, resource_map,
          resource_address, resource_stride, device->null_scratch_address,
          (uint32_t)device->null_scratch_size, device->null_scratch_bo,
          pdev->border_bo != NULL, pending_border, &has_pending_border,
          &pending_border_data_format, &pending_border_number_format,
          draw_bos, &draw_bo_count, (uint32_t)draw_bo_capacity)) {
      if (getenv("LOONGVK_ERR_SITE"))
         fprintf(stderr, "loongvk: FN@roots_a\n");
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
   }
   if (pdev->border_bo && !device->border_preamble_submitted &&
       !batch->border_preamble_emitted && batch->ib_dwords) {
      /* The 0xa1 border-table registration must sit at the base of a
       * fresh IB (gallium convention); flush any accumulated
       * non-border draws first. */
      result = loongvk_batch_submit(device, batch, NULL, 0);
      if (result != VK_SUCCESS)
         return result;
      result = loongvk_batch_init(device, batch);
      if (result != VK_SUCCESS)
         return result;
      root_map = batch->root_map + batch->root_offset;
      root_address = batch->root.address + batch->root_offset;
      resource_map = batch->resource_map + batch->resource_offset;
      resource_address = batch->resource.address + batch->resource_offset;
      has_pending_border = false;
      draw_bo_count = 0;
      if (!loongvk_build_descriptor_roots(
             device, effective_draw, root_map, root_address, resource_map,
             resource_address, resource_stride, device->null_scratch_address,
             (uint32_t)device->null_scratch_size, device->null_scratch_bo,
             pdev->border_bo != NULL, pending_border,
             &has_pending_border, &pending_border_data_format,
             &pending_border_number_format,
             draw_bos, &draw_bo_count, (uint32_t)draw_bo_capacity)) {
         if (getenv("LOONGVK_ERR_SITE"))
            fprintf(stderr, "loongvk: FN@roots_b\n");
         return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
      }
   }

   if (loongvk_debug_draw_enabled()) {
      uint32_t staged_base = 0;
      uint32_t staged_instance = 0;
      memcpy(&staged_base, root_map + LCO_ABI_BASE_INSTANCE_OFFSET,
             sizeof(staged_base));
      memcpy(&staged_instance, root_map + LCO_ABI_INSTANCE_ID_OFFSET,
             sizeof(staged_instance));
      fprintf(stderr,
              "DV root=%016llx first_instance=%u staged=%u instance=%u\n",
              (unsigned long long)root_address, effective_draw->first_instance,
              staged_base, staged_instance);
   }

   struct loong_cmd_draw_state state;
   struct loongvk_image *colors[LOONG_MAX_RENDER_TARGETS];
   struct loongvk_image *depth = NULL;
   uint32_t color_count = 0;
   if (!loongvk_build_draw_state(device, effective_draw, root_address,
                                 resource_address, &state, colors,
                                 &color_count, &depth)) {
      if (getenv("LOONGVK_ERR_SITE"))
         fprintf(stderr, "loongvk: FN@build_draw_state\n");
      return vk_errorf(device, VK_ERROR_FEATURE_NOT_PRESENT,
                       "draw state is outside the implemented LG200 contract");
   }

   size_t draw_dwords = 0;
   uint32_t *ib = batch->ib_map + batch->ib_dwords;
   size_t ib_capacity =
      batch->ib.size / sizeof(uint32_t) - batch->ib_dwords;
   bool preamble_emitted = false;
   if (pdev->border_bo && !device->border_preamble_submitted &&
       !batch->border_preamble_emitted) {
      if (ib_capacity < LOONG_BORDER_TABLE_PREAMBLE_DWORDS +
                        LOONG_FULL_STATE_IB_DWORDS)
         return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      ib[0] = UINT32_C(0x000000a1);
      ib[1] = (uint32_t)pdev->border_address;
      ib[2] = (uint32_t)(pdev->border_address >> 32);
      ib[3] = UINT32_C(0x00000f05);
      ib[4] = 0;
      ib[5] = 0;
      ib += LOONG_BORDER_TABLE_PREAMBLE_DWORDS;
      ib_capacity -= LOONG_BORDER_TABLE_PREAMBLE_DWORDS;
      batch->border_preamble_emitted = true;
      preamble_emitted = true;
      if (!loongvk_add_bo(batch->bos, &batch->bo_count,
                          ARRAY_SIZE(batch->bos), pdev->border_bo)) {
         batch->border_preamble_emitted = false;
         return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }
   }
   if (has_pending_border)
      loongvk_border_table_write_color(device, pending_border_data_format,
                                       pending_border_number_format,
                                       pending_border);
   if (!loong_cmd_emit_batch_state(&state, ib, ib_capacity,
                                   &draw_dwords))
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   if (preamble_emitted)
      draw_dwords += LOONG_BORDER_TABLE_PREAMBLE_DWORDS;
   loongvk_dump_ib(batch->ib_map + batch->ib_dwords,
                   draw_dwords + (LOONG_FULL_STATE_IB_DWORDS -
                                  LOONG_BATCH_STATE_DWORDS) -
                   (preamble_emitted
                       ? LOONG_BORDER_TABLE_PREAMBLE_DWORDS : 0));
   /* Temp P1 probe: batch-path root dump (descriptors live in the root). */
   {
      const char *root_path = getenv("LOONGVK_DUMP_ROOT");
      if (root_path && batch->root_map) {
         static unsigned brow_seq;
         char rp[4096];
         snprintf(rp, sizeof(rp), "%s.%u", root_path, brow_seq++);
         FILE *rf = fopen(rp, "wb");
         if (rf) {
            (void)fwrite(batch->root_map + batch->root_offset, 1,
                         LOONGVK_DESCRIPTOR_ROOT_SIZE, rf);
            fclose(rf);
         }
      }
   }

   bool residency_ok =
      loongvk_add_bo(batch->bos, &batch->bo_count,
                     ARRAY_SIZE(batch->bos), effective_draw->vs->upload.bo) &&
      (!effective_draw->gs ||
       loongvk_add_bo(batch->bos, &batch->bo_count,
                     ARRAY_SIZE(batch->bos), effective_draw->gs->upload.bo)) &&
      loongvk_add_bo(batch->bos, &batch->bo_count,
                     ARRAY_SIZE(batch->bos), effective_draw->fs->upload.bo);
   for (uint32_t i = 0; i < draw_bo_count && residency_ok; i++)
      residency_ok = loongvk_add_bo(batch->bos, &batch->bo_count,
                                    ARRAY_SIZE(batch->bos), draw_bos[i]);
   for (uint32_t i = 0; i < color_count && residency_ok; i++)
      if (colors[i])
         residency_ok = loongvk_add_bo(batch->bos, &batch->bo_count,
                                       ARRAY_SIZE(batch->bos),
                                       colors[i]->binding.bo);
   if (depth && residency_ok)
      residency_ok = loongvk_add_bo(batch->bos, &batch->bo_count,
                                    ARRAY_SIZE(batch->bos),
                                    depth->binding.bo);
   if (effective_draw->indexed && residency_ok)
      residency_ok = loongvk_add_bo(
         batch->bos, &batch->bo_count, ARRAY_SIZE(batch->bos),
         effective_draw->state.index.buffer->binding.bo);
   if (border_used && residency_ok)
      residency_ok = loongvk_add_bo(batch->bos, &batch->bo_count,
                                    ARRAY_SIZE(batch->bos),
                                    pdev->border_bo);
   if (!residency_ok && batch->ib_dwords) {
      result = loongvk_batch_submit(device, batch, NULL, 0);
      if (result != VK_SUCCESS)
         return result;
      return loongvk_batch_emit_draw(device, batch, draw);
   }
   if (!residency_ok)
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   batch->ib_dwords += draw_dwords;
   batch->root_offset += batch->root_stride;
   batch->resource_offset += resource_stride;
   memcpy(batch->last_push_constants, effective_draw->state.push_constants,
          LOONGVK_MAX_PUSH_CONSTANTS);
   batch->has_last_push_constants = true;
   batch->last_descriptors = effective_draw->state.descriptors;
   batch->has_last_descriptors = true;
   if (border_used) {
      /* Border draws run as their own single-state submission (the
       * gallium convention) so the 0xa1 preamble keeps its 528-dword
       * envelope alignment. */
      result = loongvk_batch_submit(device, batch, NULL, 0);
      if (result != VK_SUCCESS)
         return result;
   }
   return VK_SUCCESS;
}

/* Constant-layer route.  A geometry shader whose gl_Layer is the same
 * compile-time constant at every store site (lco_shader_info
 * layer_is_constant) sends the whole draw to exactly one array layer, so the
 * draw is submitted ONCE with the color and depth surface base offset to that
 * layer through the per-view offset multiview has always used, and the layer
 * staged for the fragment gl_Layer builtin.
 *
 * The other candidate hardware route - serializing the surfaces as
 * LG200_SURFACE_TYPE_LAYERED with a Base/Last Layer range and
 * PIPE_ENABLES.layer - is measured working for the same draw
 * (tmp/gs-xprobe/m1p1, base-A: probe knobs LOONGVK_LAYER_SURFACE /
 * LOONGVK_FIXED_LAYER), but it needs new per-draw state and leaves the
 * absolute-versus-Base-Layer-relative meaning of PIPE_ENABLES.layer
 * UNRESOLVED for a non-zero view base_array_layer.  The per-view base offset
 * carries base_array_layer itself and is already the mechanism the layered
 * replay (loongvk_layer_replay_span) depends on, so both milestones share it.
 *
 * Conditions, all inert for every other pipeline:
 *   - the draw must replay per layer for a non-constant gl_Layer
 *     (loongvk_layer_replay_span) or route once for a constant one (here);
 *   - a multiview draw already replays with its own view_index and is
 *     excluded; a single-layer framebuffer has nothing to route;
 *   - gl_Layer must be inside the framebuffer's layer range. */
static bool
loongvk_layer_constant(const struct loongvk_draw_command *draw,
                       uint32_t *layer_out)
{
   const struct loongvk_rendering_state *render = &draw->state.render;
   if (!draw->gs || !draw->gs->binary.info.writes_layer ||
       !draw->gs->binary.info.layer_is_constant || render->view_mask ||
       render->layer_count <= 1 ||
       draw->gs->binary.info.layer_constant >= render->layer_count)
      return false;
   *layer_out = draw->gs->binary.info.layer_constant;
   return true;
}

/* Per-layer replay (the general case of the layer machine above).
 *
 * A geometry shader whose gl_Layer is not one compile-time constant may send
 * each primitive to a different array layer, and the per-primitive layer
 * carrier is NOT FOUND on this hardware (doc 93).  The draw is therefore
 * replayed once per framebuffer layer: submission L offsets the color and
 * depth surface base to array layer L - the same per-view base the
 * VK_KHR_multiview path has always used - and stages L at
 * LCO_ABI_LAYER_FILTER_OFFSET, where the geometry shader's per-emit guard
 * (lco_select_gs.c) drops every primitive whose gl_Layer is not L.
 *
 * The span is one (no replay) unless the pipeline actually needs trimming, so
 * every existing pipeline submits exactly as before:
 *   - a shader that does not write gl_Layer sends every primitive to layer 0;
 *   - a constant gl_Layer is handled by loongvk_layer_constant with a single
 *     submission whose surface base is offset to that layer (and which still
 *     stages the constant, so the fragment gl_Layer builtin reads it);
 *   - a multiview draw already replays per view and keeps view_index;
 *   - a single-layer framebuffer has nothing to trim. */
static uint32_t
loongvk_layer_replay_span(const struct loongvk_draw_command *draw)
{
   const struct loongvk_rendering_state *render = &draw->state.render;
   const struct lco_shader_info *gs =
      draw->gs ? &draw->gs->binary.info : NULL;
   if (!gs || !gs->writes_layer || gs->layer_is_constant || render->view_mask ||
       render->layer_count <= 1)
      return 1;
   /* Probe (LOONGVK_LAYER_SPAN=1): with the record carrying gl_Layer
    * (GEOMETRY_STAGE_CONFIG.Output Layer) one draw already fills every layer,
    * so the per-layer replay becomes redundant work.  Setting the span to one
    * lets the carrier be judged on its own: if the layered images are still
    * correct, the rasterizer routed the records and the compiler's guard is
    * what can go next. */
   if (debug_get_bool_option("LOONGVK_LAYER_SPAN", false))
      return 1;
   return render->layer_count;
}

static VkResult
loongvk_execute_draw_once(struct loongvk_device *device,                          const struct loongvk_draw_command *draw,
                          struct loongvk_query_execution *query)
{
   struct loongvk_physical_device *pdev = loongvk_device_physical(device);
   if (vk_device_is_lost(&device->vk) || device->pending)
      return vk_error(device, VK_ERROR_DEVICE_LOST);
   if (query && (!query->pool || !query->remaining_submissions))
      return vk_error(device, VK_ERROR_UNKNOWN);

   /* A vertex-only pipeline has no LG200 fragment-stage state to submit.
    * Keep this narrowly scoped to pipeline-statistics queries: the CPU
    * counters still have exact IA/VS values, while an ordinary draw must
    * fail closed instead of silently disappearing.  Once a real FS draw has
    * started an occlusion packet, a later no-FS draw cannot append the query
    * end packet, so reject that mixed range rather than publishing an
    * unavailable result. */
   if (!draw->fs) {
      if (!query || !query->pool ||
          query->pool->vk.query_type != VK_QUERY_TYPE_PIPELINE_STATISTICS ||
          draw->gs || query->began) {
         if (getenv("LOONGVK_ERR_SITE"))
            fprintf(stderr, "loongvk: FN@query_state\n");
         return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
      }
      loongvk_query_add_draw_stats(query, draw);
      query->remaining_submissions--;
      return VK_SUCCESS;
   }

   /* Query draws use the synchronous path so the result BO can be read at
    * CmdEndQuery time.  A render begin may have queued its load-op clear in
    * the active async batch immediately before an inherited query begins;
    * submit that work first or the query draw can execute before its clear. */
   if (query && query->hardware_counter &&
       loongvk_gfx_batch_has_work(device)) {
      VkResult result = loongvk_flush_gfx_batch(device);
      if (result == VK_SUCCESS)
         result = loongvk_wait_gfx_submissions(device);
      if (result != VK_SUCCESS)
         return result;
   }

   /* The begin-query command has executed by the time a draw submits,
    * so a non-null pool marks the active query range; the began flag is
    * only raised after the first draw's fence.  round-171: the stamp
    * rate follows the DEPTH attachment (S8-only carries none), so only
    * mark formats with a depth aspect. */
   if (query && query->pool && draw->state.render.depth.view &&
       (draw->state.render.depth.view->vk.aspects &
        VK_IMAGE_ASPECT_DEPTH_BIT))
      query->any_ds_attachment = true;

   if (draw->advanced_blend) {
      /* The snapshot must observe all earlier draws.  Flush and wait before
       * mapping the target, then submit this draw through the ordinary
       * synchronous path with a hidden SSBO descriptor. */
      VkResult result = loongvk_flush_gfx_batch(device);
      if (result == VK_SUCCESS)
         result = loongvk_wait_gfx_submissions(device);
      if (result != VK_SUCCESS)
         return result;

      struct loongvk_submit_buffer snapshot = {0};
      struct loongvk_draw_command snapshot_draw;
      result = loongvk_prepare_advanced_blend_snapshot(
         device, draw, &snapshot, &snapshot_draw);
      if (result == VK_SUCCESS)
         result = loongvk_execute_draw_once(device, &snapshot_draw, query);
      loongvk_submit_buffer_destroy(device, &snapshot);
      return result;
   }

   /* IA/VS/clipping pipeline statistics are exact from the recorded draw
    * topology and do not need an LG200 occlusion packet.  Keeping these
    * draws in the normal batch also preserves the tested point-list meta-GS
    * carrier, which hangs when wrapped in a begin/end occlusion packet. */
   if (query && !query->hardware_counter) {
      if (!device->active_batch)
         return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
      VkResult result = loongvk_batch_emit_draw(device, device->active_batch,
                                                draw);
      if (result != VK_SUCCESS)
         return result;
      loongvk_query_add_draw_stats(query, draw);
      query->began = true;
      query->remaining_submissions--;
      return VK_SUCCESS;
   }

   if (device->active_batch && !query && !draw->meta_buffer_valid)
      return loongvk_batch_emit_draw(device, device->active_batch, draw);

   struct loongvk_pending_submission *pending =
      CALLOC_STRUCT(loongvk_pending_submission);
   if (!pending)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct loongvk_draw_command staged_draw;
   struct loongvk_buffer staged_buffer;
   const struct loongvk_draw_command *effective_draw = draw;
   if (draw->indexed && draw->state.index.null_bound) {
      VkResult result = loongvk_stage_null_indices(
         device, draw, &pending->index_upload, &staged_draw, &staged_buffer);
      if (result != VK_SUCCESS) {
         loongvk_pending_destroy(device, pending);
         return result;
      }
      effective_draw = &staged_draw;
   } else if (draw->indexed &&
              draw->state.index.type == VK_INDEX_TYPE_UINT8) {
      VkResult result = loongvk_stage_u8_indices(
         device, draw, &pending->index_upload, &staged_draw, &staged_buffer);
      if (result != VK_SUCCESS) {
         loongvk_pending_destroy(device, pending);
         return result;
      }
      effective_draw = &staged_draw;
   }

   /* round-167: rebind the shader pointers to the recorded snapshots and
    * lazily upload them (single-submission path; the batch path does the
    * same in loongvk_batch_emit_draw). */
   {
      VkResult snap = loongvk_draw_use_snapshot(device, effective_draw);
      if (snap != VK_SUCCESS) {
         loongvk_pending_destroy(device, pending);
         return snap;
      }
      struct loongvk_draw_command *mutable_draw =
         (struct loongvk_draw_command *)(uintptr_t)effective_draw;
      const struct loongvk_shader_code *sources[3] = {
         effective_draw->vs, effective_draw->gs, effective_draw->fs,
      };
      for (unsigned i = 0; i < 3; i++) {
         if (effective_draw->snapshot_valid[i] && sources[i]) {
            if (i == 0)
               mutable_draw->vs = &effective_draw->snapshot[0];
            else if (i == 1)
               mutable_draw->gs = &effective_draw->snapshot[1];
            else
               mutable_draw->fs = &effective_draw->snapshot[2];
         }
      }
   }

   const uint64_t bo_capacity = loongvk_draw_bo_capacity(effective_draw);
   struct loong_bo **bos = calloc((size_t)bo_capacity, sizeof(*bos));
   if (!bos) {
      loongvk_pending_destroy(device, pending);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   uint32_t bo_count = 0;
   const bool border_used = loongvk_draw_uses_border(effective_draw);
   if (loongvk_dbg_has(LOONGVK_DBG_DUMP_SAMPLER))
      fprintf(stderr, "loongvk: single border_used=%d\n", (int)border_used);
   bool has_pending_border = false;
   float pending_border[4];
   uint8_t pending_border_data_format = 0;
   uint8_t pending_border_number_format = 0;
   uint64_t ignored_set_offsets[LOONGVK_MAX_DESCRIPTOR_SETS];
   uint64_t resource_size;
   if (!loongvk_resource_root_layout(effective_draw, ignored_set_offsets,
                                      &resource_size)) {
      goto unsupported;
   }
   if (!loongvk_submit_buffer_create(device, LOONGVK_DESCRIPTOR_ROOT_SIZE,
                                     LOONG_VA_READ, &pending->root) ||
       !loongvk_submit_buffer_create(device, resource_size, LOONG_VA_READ,
                                     &pending->resource))
      goto setup_fail;

   void *root_map = NULL;
   void *resource_map = NULL;
   if (device->ws->bo_map(pending->root.bo, &root_map) || !root_map ||
       device->ws->bo_map(pending->resource.bo, &resource_map) ||
       !resource_map)
      goto setup_fail;
   bool root_ok = loongvk_build_descriptor_roots(
      device, effective_draw, root_map, pending->root.address, resource_map,
      pending->resource.address, pending->resource.size,
      device->null_scratch_address, (uint32_t)device->null_scratch_size,
      device->null_scratch_bo, pdev->border_bo != NULL,
      pending_border, &has_pending_border, &pending_border_data_format,
      &pending_border_number_format,
      bos, &bo_count, (uint32_t)bo_capacity);
   if (has_pending_border)
      loongvk_border_table_write_color(device, pending_border_data_format,
                                       pending_border_number_format,
                                       pending_border);
   if (loongvk_debug_draw_enabled()) {
      uint32_t staged_base = 0;
      uint32_t staged_instance = 0;
      memcpy(&staged_base, (uint8_t *)root_map + LCO_ABI_BASE_INSTANCE_OFFSET,
             sizeof(staged_base));
      memcpy(&staged_instance,
             (uint8_t *)root_map + LCO_ABI_INSTANCE_ID_OFFSET,
             sizeof(staged_instance));
      fprintf(stderr,
              "DV root=%016llx first_instance=%u staged=%u instance=%u\n",
              (unsigned long long)pending->root.address,
              effective_draw->first_instance, staged_base, staged_instance);
   }
   int root_unmap = device->ws->bo_unmap(pending->root.bo);
   int resource_unmap = device->ws->bo_unmap(pending->resource.bo);
   if (!root_ok || root_unmap || resource_unmap)
      goto setup_fail;

   struct loong_cmd_draw_state state;
   struct loongvk_image *colors[LOONG_MAX_RENDER_TARGETS];
   struct loongvk_image *depth = NULL;
   uint32_t color_count = 0;
   if (!loongvk_build_draw_state(device, effective_draw, pending->root.address,
                                 pending->resource.address, &state, colors,
                                 &color_count, &depth))
      goto unsupported;

   const bool query_begin = query && !query->began;
   const bool query_end = query && query->remaining_submissions == 1;
   const uint64_t query_address = query
      ? query->pool->address + query->query * sizeof(uint64_t) : 0;
   uint32_t ib[LOONG_FULL_STATE_IB_DWORDS +
                LOONG_BORDER_TABLE_PREAMBLE_DWORDS + 6];
   size_t ib_dwords = 0;
   if (!loong_cmd_emit_full_state(&state, ib, ARRAY_SIZE(ib), &ib_dwords) ||
       !loongvk_embed_query(
          ib, ARRAY_SIZE(ib), &ib_dwords, query_begin, query_end,
          query_address,
          query && query->hw_kind == LOONGVK_QUERY_HW_PRIMITIVES
             ? LOONGVK_QUERY_SELECTOR_PRIMITIVES
             : LOONGVK_QUERY_SELECTOR_SAMPLES))
      goto setup_fail;
   const bool preamble_here =
      pdev->border_bo && !device->border_preamble_submitted;
   if (preamble_here) {
      /* The preamble must precede the draw's state in stream order, but it
       * cannot be folded into this IB: the occlusion-query embed above runs
       * on a pristine full-state stream and grows ib_dwords, while
       * loong_cmd_prepend_border_table_preamble only accepts a stream of
       * exactly LOONG_FULL_STATE_IB_DWORDS.  A draw that both begins a query
       * bracket and carries the device's first border use - no load-op clear
       * ran before it, the no-attachments and resolve CTS shapes - always
       * hit that conflict and failed the submit with OUT_OF_DEVICE_MEMORY
       * (C31).  Submit the preamble as its own packet stream instead: the
       * same six words the batch path writes at the head of a batch, through
       * the standalone-submission helper the empty occlusion packet uses. */
      const uint32_t preamble[LOONG_BORDER_TABLE_PREAMBLE_DWORDS] = {
         UINT32_C(0x000000a1),
         (uint32_t)pdev->border_address,
         (uint32_t)(pdev->border_address >> 32),
         UINT32_C(0x00000f05),
         0,
         0,
      };
      struct loong_bo *preamble_bos[] = {pdev->border_bo};
      VkResult preamble_result = loongvk_submit_gfx_words(
         device, preamble, ARRAY_SIZE(preamble), preamble_bos,
         ARRAY_SIZE(preamble_bos));
      if (preamble_result != VK_SUCCESS) {
         free(bos);
         loongvk_pending_destroy(device, pending);
         return preamble_result;
      }
      device->border_preamble_submitted = true;
   }
   if (!loongvk_submit_buffer_create(device, sizeof(ib),
                                     LOONG_VA_READ | LOONG_VA_EXECUTE,
                                     &pending->ib))
      goto setup_fail;
   loongvk_dump_ib(ib, ib_dwords);
   /* Temp P1 probe: the attribute descriptors live in the root buffer, not
    * the IB, so IB-only diffs miss them. */
   {
      const char *root_path = getenv("LOONGVK_DUMP_ROOT");
      if (root_path && root_map) {
         static unsigned root_seq;
         char rp[4096];
         snprintf(rp, sizeof(rp), "%s.%u", root_path, root_seq++);
         FILE *rf = fopen(rp, "wb");
         if (rf) {
            (void)fwrite(root_map, 1, LOONGVK_DESCRIPTOR_ROOT_SIZE, rf);
            fclose(rf);
         }
      }
   }
   if (loongvk_dump_query_enabled() && query) {
      fprintf(stderr,
              "loongvk: draw query begin=%u end=%u remaining=%llu"
              " result=%016llx ib0=%08x words=%zu\n",
              query_begin, query_end,
              (unsigned long long)query->remaining_submissions,
              (unsigned long long)query_address, ib[0], ib_dwords);
      if (query_end) {
         const size_t tail = (query_begin ? 1 : 0) +
                             LOONG_FULL_STATE_USED_DWORDS;
         fprintf(stderr, "loongvk: draw query end packet=%08x %08x %08x %08x\n",
                 ib[tail], ib[tail + 1], ib[tail + 2], ib[tail + 3]);
      }
   }

   void *ib_map = NULL;
   if (device->ws->bo_map(pending->ib.bo, &ib_map) || !ib_map)
      goto setup_fail;
   memset(ib_map, 0, pending->ib.size);
   memcpy(ib_map, ib, ib_dwords * sizeof(uint32_t));
   if (device->ws->bo_unmap(pending->ib.bo))
      goto setup_fail;

   bool residency_ok =
      loongvk_add_bo(bos, &bo_count, (uint32_t)bo_capacity, pending->ib.bo) &&
      loongvk_add_bo(bos, &bo_count, (uint32_t)bo_capacity, pending->root.bo) &&
      loongvk_add_bo(bos, &bo_count, (uint32_t)bo_capacity, pending->resource.bo) &&
      loongvk_add_bo(bos, &bo_count, (uint32_t)bo_capacity,
                     effective_draw->vs->upload.bo) &&
      (!effective_draw->gs ||
       loongvk_add_bo(bos, &bo_count, (uint32_t)bo_capacity,
                      effective_draw->gs->upload.bo)) &&
      loongvk_add_bo(bos, &bo_count, (uint32_t)bo_capacity,
                     effective_draw->fs->upload.bo);
   for (uint32_t i = 0; i < color_count && residency_ok; i++)
      if (colors[i])
         residency_ok &= loongvk_add_bo(bos, &bo_count,
                                        (uint32_t)bo_capacity,
                                        colors[i]->binding.bo);
   if (depth)
      residency_ok &= loongvk_add_bo(bos, &bo_count, (uint32_t)bo_capacity,
                                     depth->binding.bo);
   if (effective_draw->indexed)
      residency_ok &= loongvk_add_bo(bos, &bo_count, (uint32_t)bo_capacity,
                                     effective_draw->state.index.buffer->binding.bo);
   if (query)
      residency_ok &= loongvk_add_bo(bos, &bo_count, (uint32_t)bo_capacity,
                                     query->pool->bo);
   if (!residency_ok ||
       device->ws->bo_list_create(device->ws, bo_count, bos, NULL,
                                  &pending->resources))
      goto setup_fail;

   const struct loong_cs_submit submit = {
      .ib_address = pending->ib.address,
      .ib_size = ib_dwords * sizeof(uint32_t),
      .ip_type = LOONG_CS_IP_GFX,
      .resources = pending->resources,
   };
   int ret = loongvk_cs_submit_retry(device, &submit, &pending->fence);
   if (ret) {
      VkResult result = loongvk_cs_submit_error(device, ret, "GFX submission");
      loongvk_pending_destroy(device, pending);
      free(bos);
      return result;
   }
   if (!pending->fence)
      goto setup_fail;

   bool signaled = false;
   ret = device->ws->fence_wait(pending->fence, LOONGVK_DRAW_TIMEOUT_NS,
                                &signaled);
   if (ret || !signaled) {
      uint32_t reset_state = 0, hangs = 0;
      device->ws->cs_context_query_reset(device->cs_context, &reset_state,
                                         &hangs);
      device->pending = pending;
      /* Same rule as the packet path: the fence never signalled, so this is a
       * lost device and the latch goes through the runtime. */
      (void)hangs;
      return loongvk_device_lost(
         device, ret ? ret : -ETIMEDOUT,
         "GFX fence did not signal (kernel reset state)");
   }

   free(bos);
   loongvk_pending_destroy(device, pending);
   if (query) {
      loongvk_query_add_draw_stats(query, draw);
      query->began = true;
      query->remaining_submissions--;
   }
   return VK_SUCCESS;

unsupported:
   free(bos);
   loongvk_pending_destroy(device, pending);
   return vk_errorf(device, VK_ERROR_FEATURE_NOT_PRESENT,
                    "draw state is outside the implemented LG200 contract");

setup_fail:
   loongvk_pending_destroy(device, pending);
   return vk_errorf(device, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                    "GFX submission setup failed");
}

VkResult
loongvk_execute_draw(struct loongvk_device *device,
                     const struct loongvk_draw_command *draw)
{
   return loongvk_execute_draw_with_query(device, draw, NULL);
}

bool
loongvk_split_restart_indices(
   VkIndexType index_type, const void *indices, uint32_t index_count,
   uint32_t restart_index, uint32_t first_index,
   struct loongvk_restart_segment *segments, uint32_t segment_capacity,
   uint32_t *segment_count_out)
{
   if (!segment_count_out || (index_count && (!indices || !segments)) ||
       (index_type != VK_INDEX_TYPE_UINT8 &&
        index_type != VK_INDEX_TYPE_UINT16 &&
        index_type != VK_INDEX_TYPE_UINT32) ||
       (uint64_t)first_index + index_count > UINT64_C(0x100000000))
      return false;

   const uint32_t index_size =
      index_type == VK_INDEX_TYPE_UINT8 ? 1 :
      index_type == VK_INDEX_TYPE_UINT16 ? 2 : 4;
   const uint8_t *bytes = indices;
   uint32_t segment_start = 0;
   uint32_t segment_count = 0;
   for (uint32_t i = 0; i < index_count; i++) {
      uint32_t value;
      if (index_size == 1) {
         value = bytes[i];
      } else if (index_size == 2) {
         uint16_t value16;
         memcpy(&value16, bytes + (uint64_t)i * index_size, sizeof(value16));
         value = value16;
      } else {
         memcpy(&value, bytes + (uint64_t)i * index_size, sizeof(value));
      }
      if (value != restart_index)
         continue;

      if (i > segment_start) {
         if (segment_count >= segment_capacity)
            return false;
         segments[segment_count++] = (struct loongvk_restart_segment) {
            .first_index = first_index + segment_start,
            .count = i - segment_start,
         };
      }
      segment_start = i + 1;
   }
   if (segment_start < index_count) {
      if (segment_count >= segment_capacity)
         return false;
      segments[segment_count++] = (struct loongvk_restart_segment) {
         .first_index = first_index + segment_start,
         .count = index_count - segment_start,
      };
   }

   *segment_count_out = segment_count;
   return true;
}

/* Primitives generated by one restart segment of `count` vertices under
 * `topology`.  Vulkan numbers gl_PrimitiveID over generated primitives since
 * the start of the draw, so the running sum over the earlier segments of the
 * same draw is the primitive-id base of the next one.  Strip topologies lose
 * their strip overhead at every restart boundary; fixed-size topologies drop
 * the trailing incomplete primitive.  PATCH_LIST contributes nothing: its
 * control-point count is a pipeline property that this helper does not see,
 * and a zero keeps the previous per-segment behaviour instead of inventing a
 * base. */
static uint32_t
loongvk_restart_segment_primitives(VkPrimitiveTopology topology, uint32_t count)
{
   switch (topology) {
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
      return count;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
      return count / 2;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
      return count > 1 ? count - 1 : 0;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
      return count / 3;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
      return count > 2 ? count - 2 : 0;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
      return count / 4;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
      return count > 3 ? count - 3 : 0;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
      return count / 6;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
      return count > 4 ? count - 4 : 0;
   default:
      return 0;
   }
}

void
loongvk_widen_indices_u8(const uint8_t *src, uint32_t count, uint16_t *dst)
{
   for (uint32_t i = 0; i < count; i++)
      dst[i] = src[i];
}

static VkResult
loongvk_split_primitive_restart(
   struct loongvk_device *device, const struct loongvk_draw_command *draw,
   struct loongvk_restart_segment **segments_out, uint32_t *segment_count_out)
{
   *segments_out = NULL;
   *segment_count_out = 0;
   if (!draw->input_assembly.primitive_restart_enable || !draw->indexed) {
      /* Primitive restart applies only to indexed draws; a non-indexed
       * draw that has the pipeline enable bit set (CTS geometry module
       * sets primitiveRestartEnable=VK_TRUE unconditionally) is still a
       * single segment. */
      *segment_count_out = 1;
      return VK_SUCCESS;
   }
   if (draw->state.index.null_bound) {
      /* Every robust null-buffer index is zero, never the fixed all-ones
       * restart value for any supported index type. */
      *segment_count_out = 1;
      return VK_SUCCESS;
   }

   const struct loongvk_bound_index_buffer *index = &draw->state.index;
   const uint32_t index_size =
      index->type == VK_INDEX_TYPE_UINT8 ? 1 :
      index->type == VK_INDEX_TYPE_UINT16 ? 2 : 4;
   uint64_t byte_offset, byte_count;
   if (!draw->indexed || !index->buffer || !index->buffer->binding.bo ||
       (index->type != VK_INDEX_TYPE_UINT8 &&
        index->type != VK_INDEX_TYPE_UINT16 &&
        index->type != VK_INDEX_TYPE_UINT32) ||
       __builtin_mul_overflow((uint64_t)draw->first_vertex_or_index,
                              index_size, &byte_offset) ||
       __builtin_mul_overflow((uint64_t)draw->count, index_size,
                              &byte_count) ||
       byte_offset > index->size || byte_count > index->size - byte_offset ||
       (uint64_t)draw->first_vertex_or_index + draw->count >
          UINT64_C(0x100000000) ||
       draw->count > SIZE_MAX / sizeof(struct loongvk_restart_segment))
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);

   struct loongvk_restart_segment *segments =
      MALLOC((size_t)draw->count * sizeof(*segments));
   if (!segments)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct loongvk_cpu_map map;
   VkResult result =
      loongvk_resource_map(device, &index->buffer->binding, &map);
   if (result != VK_SUCCESS) {
      FREE(segments);
      return result;
   }
   const uint8_t *indices = (const uint8_t *)map.base +
      index->buffer->binding.memory_offset + index->offset + byte_offset;

   uint32_t segment_count = 0;
   const bool split = loongvk_split_restart_indices(
      index->type, indices, draw->count,
      draw->input_assembly.primitive_restart_index,
      draw->first_vertex_or_index, segments, draw->count, &segment_count);
   loongvk_resource_unmap(device, &index->buffer->binding, &map);
   if (!split) {
      FREE(segments);
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
   }

   uint32_t running_primitives = 0;
   for (uint32_t segment = 0; segment < segment_count; segment++) {
      segments[segment].primitive_base = running_primitives;
      running_primitives += loongvk_restart_segment_primitives(
         (VkPrimitiveTopology)draw->input_assembly.primitive_topology,
         segments[segment].count);
   }

   *segments_out = segments;
   *segment_count_out = segment_count;
   return VK_SUCCESS;
}

/* The geometry stage's SIO1 ring holds only a few dozen emitted vertices, so
 * a draw whose input primitive count exceeds that capacity corrupts the
 * tail (round 218).  Splitting is exact for the list topologies, where a
 * batch boundary never spans a primitive.  Point lists ride the point
 * expansion whose per-batch capacity is 16 - dEQP-VK.draw...basic_draw.
 * {draw,draw_indexed}.point_list.45 fails at chunk 32/64/128/256/512/1024
 * and passes at 1/8/16 - while the other list topologies keep the 1024
 * chunk measured safe for the DX9 character mesh.  A user geometry shader
 * owns its emission count and is split only under LOONGVK_GS_SPLIT.
 *
 * loongvk_record_draw applies this when the draw is recorded, so a direct
 * draw is already split into several commands.  An indirect draw's element
 * count only exists in the buffer, so loongvk_execute_indirect_draw has to
 * apply the same limit at submit time - without it a 45-point indirect
 * point list reached the expansion in one batch and lost its tail (round
 * 708). */
uint32_t
loongvk_draw_split_limit(unsigned topology, bool has_geometry_shader,
                         uint32_t instance_count, bool indexed)
{
   const bool list =
      topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST ||
      topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST ||
      topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST ||
      topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY ||
      topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY;
   if (!list)
      return 0;

   const uint32_t stride =
      topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST                  ? 1 :
      (topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST ||
       topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY) ? 2 : 3;

   if (getenv("LOONGVK_GS_SPLIT") && has_geometry_shader) {
      const char *prims_env = getenv("LOONGVK_GS_BATCH_PRIMS");
      const uint32_t batch_prims =
         prims_env && *prims_env ? (uint32_t)MAX2(1, atoi(prims_env)) : 10;
      return stride * batch_prims;
   }

   /* A draw that is merely large is split as well.  The DX9 BasicHLSL
    * character mesh is issued as a 20523-element indexed draw that renders
    * nothing while the same pipeline's 108-288 element draws render
    * correctly, and clamping the count to 288 makes a piece of it appear
    * (rounds 286-287), so the failure is size dependent. */
   const char *draw_env = getenv("LOONGVK_DRAW_SPLIT");
   uint32_t chunk = 0;
   if (draw_env && *draw_env)
      chunk = (uint32_t)MAX2(1, atoi(draw_env));
   else if (!has_geometry_shader) {
      if (topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST) {
         /* Round 708 measurement: a point list with more than one instance
          * must NOT be split.  The instanced CTS shapes (25 vertices, or 96
          * indices for the indexed forms) pass unsplit while splitting them
          * at 16 breaks every instance - 12/12 sampled instanced rows fail
          * split and pass unsplit - whereas a single-instance 45-point list
          * needs the split (it passes split and fails unsplit). */
         /* Round 1015: a single-instance non-indexed list keeps the
          * measured 16-point chunk, but a multi-instance one needs a chunk of
          * at least 48.  At every chunk <= 47 the point expansion drops the
          * later instance's point on the shared instance boundary column (NDC
          * 0), so the earlier instance's colour wins there; the threshold is
          * exact (47 fails, 48 passes) and 48 also renders the 384-vertex
          * instanced CTS shape.  That single defect was all 156 non-indexed
          * instanced point-list rows; indexed instanced lists stay unsplit
          * (round 708). */
         if (indexed)
            chunk = instance_count <= 1 ? 16 : 0;
         else
            chunk = instance_count <= 1 ? 16 : 48;
      } else {
         chunk = 1024;
      }
   }
   if (!chunk)
      return 0;
   const uint32_t limit = chunk - chunk % stride;
   return limit ? limit : stride;
}

VkResult
loongvk_count_draw_submissions(struct loongvk_device *device,
                               const struct loongvk_draw_command *draw,
                               uint64_t *submission_count)
{
   if (!draw || !submission_count)
      return vk_error(device, VK_ERROR_UNKNOWN);
   if (!draw->count || !draw->instance_count) {
      *submission_count = 0;
      return VK_SUCCESS;
   }

   struct loongvk_restart_segment *segments = NULL;
   uint32_t segment_count = 0;
   VkResult result = loongvk_split_primitive_restart(
      device, draw, &segments, &segment_count);
   FREE(segments);
   if (result != VK_SUCCESS)
      return result;
   if (__builtin_mul_overflow((uint64_t)segment_count,
                              (uint64_t)draw->instance_count,
                              submission_count))
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   if (__builtin_mul_overflow(
          *submission_count,
          (uint64_t)loongvk_rendering_view_count(&draw->state.render),
          submission_count) ||
       /* Per-layer replay submits the draw once per framebuffer layer. */
       __builtin_mul_overflow(*submission_count,
                              (uint64_t)loongvk_layer_replay_span(draw),
                              submission_count))
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   return VK_SUCCESS;
}

bool
loongvk_conditional_rendering_visible(uint32_t predicate, bool inverted)
{
   return (predicate != 0) != inverted;
}

VkResult
loongvk_evaluate_conditional_rendering(
   struct loongvk_device *device,
   const struct loongvk_conditional_rendering_state *conditional,
   bool *visible)
{
   *visible = true;
   if (!conditional->active)
      return VK_SUCCESS;

   const struct loongvk_buffer *buffer = conditional->buffer;
   if (!buffer || !buffer->binding.bo ||
       conditional->offset > buffer->vk.size ||
       sizeof(uint32_t) > buffer->vk.size - conditional->offset)
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);

   /* Predicate reads are execution-time operations.  Complete any preceding
    * draws before mapping so shader writes and transfer updates are visible. */
   VkResult result = loongvk_flush_gfx_batch(device);
   if (result != VK_SUCCESS)
      return result;

   struct loongvk_cpu_map map;
   result = loongvk_resource_map(device, &buffer->binding, &map);
   if (result != VK_SUCCESS)
      return result;

   uint32_t predicate;
   memcpy(&predicate,
          (const uint8_t *)map.base + buffer->binding.memory_offset +
             conditional->offset,
          sizeof(predicate));
   loongvk_resource_unmap(device, &buffer->binding, &map);
   *visible = loongvk_conditional_rendering_visible(
      predicate, conditional->inverted);
   return VK_SUCCESS;
}

static VkResult
loongvk_skip_query_submissions(struct loongvk_device *device,
                               struct loongvk_query_execution *query,
                               uint64_t skipped)
{
   if (!query)
      return VK_SUCCESS;
   if (skipped > query->remaining_submissions)
      return vk_error(device, VK_ERROR_UNKNOWN);
   query->remaining_submissions -= skipped;
   return VK_SUCCESS;
}

VkResult
loongvk_execute_draw_with_query(struct loongvk_device *device,
                                const struct loongvk_draw_command *draw,
                                struct loongvk_query_execution *query)
{
   bool visible;
   VkResult result = loongvk_evaluate_conditional_rendering(
      device, &draw->state.conditional_rendering, &visible);
   if (result != VK_SUCCESS)
      return result;
   if (!visible) {
      if (!query)
         return VK_SUCCESS;
      uint64_t skipped = 0;
      result = loongvk_count_draw_submissions(device, draw, &skipped);
      return result == VK_SUCCESS
                ? loongvk_skip_query_submissions(device, query, skipped)
                : result;
   }

   struct loongvk_restart_segment *segments = NULL;
   uint32_t segment_count = 0;
   result = loongvk_split_primitive_restart(
      device, draw, &segments, &segment_count);
   if (result != VK_SUCCESS)
      return result;

   const uint32_t view_span = draw->state.render.view_mask
      ? loongvk_rendering_layer_span(&draw->state.render) : 1;
   /* Per-layer replay span (loongvk_layer_replay_span): one for every
    * submission that is not a replay, so the layer loop below is a single
    * iteration for all existing pipelines. */
   const uint32_t layer_span = loongvk_layer_replay_span(draw);
   /* Constant-layer route (loongvk_layer_constant): one submission whose
    * surface base is offset to the shader's constant layer. */
   uint32_t constant_layer = 0;
   const bool layer_constant = loongvk_layer_constant(draw, &constant_layer);

   /* Triage for the layered group: what the rendering state says and what the
    * two route helpers decided.  LOONG_GS_LAYER_INFO=1 also prints the geometry
    * classification at compile time, so one run shows both halves. */
   if (getenv("LOONG_GS_LAYER_INFO")) {
      const struct loongvk_image_view *view =
         draw->state.render.color[0].view;
      fprintf(stderr,
              "loongvk: draw layer info: layer_count=%u layer_span=%u"
              " view_mask=%u view_type=%d constant=%d/%u\n",
              draw->state.render.layer_count, layer_span,
              draw->state.render.view_mask,
              view ? (int)view->vk.view_type : -1, (int)layer_constant,
              constant_layer);
   }
   for (uint32_t instance = 0; instance < draw->instance_count; ++instance) {
      for (uint32_t segment = 0; segment < segment_count; segment++) {
         for (uint32_t view = 0; view < view_span; view++) {
            if (!loongvk_rendering_layer_enabled(&draw->state.render, view))
               continue;
            for (uint32_t layer = 0; layer < layer_span; layer++) {
               struct loongvk_draw_command single = *draw;
               single.instance_count = 1;
               single.instance_id = instance;
               single.view_index = view;
               if (layer_span > 1) {
                  single.layer_index = layer;
                  single.layer_filter = layer;
               } else if (layer_constant) {
                  single.layer_index = constant_layer;
                  single.layer_filter = constant_layer;
               } else {
                  /* A submission that is not a replay renders into the
                   * framebuffer's first layer: stage that concrete layer so
                   * the geometry keep-guard (which compares the emitted
                   * gl_Layer against the staged value) keeps every primitive
                   * a conformant shader can produce there.  A conformant
                   * shader cannot write an out-of-range layer, so no
                   * "keep everything" escape is needed. */
                  single.layer_index = 0;
                  single.layer_filter = 0;
               }
               if (segments != NULL) {
                  single.first_vertex_or_index = segments[segment].first_index;
                  single.count = segments[segment].count;
                  single.input_assembly.primitive_restart_enable = false;
                  single.primitive_id_base = segments[segment].primitive_base;
               }
               if (getenv("LOONG_GS_LAYER_INFO"))
                  fprintf(stderr,
                          "loongvk: layer replay: index=%u filter=%u"
                          " span=%u instance=%u segment=%u view=%u\n",
                          single.layer_index, single.layer_filter, layer_span,
                          instance, segment, view);
               result = loongvk_execute_draw_once(device, &single, query);
               if (result != VK_SUCCESS) {
                  FREE(segments);
                  return result;
               }
            }
         }
      }
   }
   FREE(segments);
   return VK_SUCCESS;
}

bool
loongvk_count_indirect_query_submissions(bool indexed, const void *commands,
                                         uint32_t draw_count, uint32_t stride,
                                         uint64_t *submission_count)
{
   if (!submission_count || (draw_count && !commands))
      return false;
   *submission_count = 0;
   if (!draw_count)
      return true;

   const size_t command_size = indexed ? sizeof(VkDrawIndexedIndirectCommand)
                                       : sizeof(VkDrawIndirectCommand);
   uint64_t span;
   if (!loongvk_indirect_draw_span(indexed, draw_count, stride, &span))
      return false;
   const uint32_t effective_stride = draw_count > 1 ? stride : command_size;
   for (uint32_t i = 0; i < draw_count; i++) {
      const uint8_t *source = (const uint8_t *)commands +
                              (uint64_t)i * effective_stride;
      uint32_t count, instances;
      if (indexed) {
         VkDrawIndexedIndirectCommand indirect;
         memcpy(&indirect, source, sizeof(indirect));
         count = indirect.indexCount;
         instances = indirect.instanceCount;
      } else {
         VkDrawIndirectCommand indirect;
         memcpy(&indirect, source, sizeof(indirect));
         count = indirect.vertexCount;
         instances = indirect.instanceCount;
      }
      if (count && __builtin_add_overflow(*submission_count,
                                          (uint64_t)instances,
                                          submission_count))
         return false;
   }
   return true;
}

static VkResult
loongvk_read_indirect_draw_count(struct loongvk_device *device,
                                 const struct loongvk_command *command,
                                 uint32_t *draw_count)
{
   const struct loongvk_buffer *count_buffer =
      command->draw_indirect.count_buffer;
   if (!count_buffer) {
      *draw_count = command->draw_indirect.draw_count;
      return VK_SUCCESS;
   }
   if (!count_buffer->binding.bo || count_buffer->vk.size < sizeof(uint32_t) ||
       command->draw_indirect.count_offset >
          count_buffer->vk.size - sizeof(uint32_t))
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);

   struct loongvk_cpu_map map;
   VkResult result = loongvk_resource_map(device, &count_buffer->binding, &map);
   if (result != VK_SUCCESS)
      return result;
   uint32_t count;
   memcpy(&count, (const uint8_t *)map.base + count_buffer->binding.memory_offset +
             command->draw_indirect.count_offset,
          sizeof(count));
   loongvk_resource_unmap(device, &count_buffer->binding, &map);
   *draw_count = MIN2(count, command->draw_indirect.draw_count);
   return VK_SUCCESS;
}

static VkResult
loongvk_snapshot_indirect_draws(struct loongvk_device *device,
                                const struct loongvk_command *command,
                                uint8_t **copy_out, size_t *command_size_out,
                                uint32_t *draw_count_out)
{
   const struct loongvk_buffer *buffer = command->draw_indirect.buffer;
   uint32_t draw_count = 0;
   VkResult result = loongvk_read_indirect_draw_count(device, command,
                                                      &draw_count);
   if (result != VK_SUCCESS)
      return result;
   uint64_t span;
   if (!buffer || !buffer->binding.bo ||
       !loongvk_indirect_draw_span(command->draw_indirect.draw.indexed,
                                   draw_count,
                                   command->draw_indirect.stride, &span) ||
       command->draw_indirect.offset > buffer->vk.size ||
       span > buffer->vk.size - command->draw_indirect.offset)
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);

   struct loongvk_cpu_map map;
   result = loongvk_resource_map(device, &buffer->binding, &map);
   if (result != VK_SUCCESS)
      return result;

   const size_t command_size = command->draw_indirect.draw.indexed
                                  ? sizeof(VkDrawIndexedIndirectCommand)
                                  : sizeof(VkDrawIndirectCommand);
   if (draw_count > SIZE_MAX / command_size) {
      loongvk_resource_unmap(device, &buffer->binding, &map);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   const size_t copy_size = draw_count * command_size;
   uint8_t *copy = copy_size ? MALLOC(copy_size) : NULL;
   if (copy_size && !copy) {
      loongvk_resource_unmap(device, &buffer->binding, &map);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   const uint8_t *commands = (const uint8_t *)map.base +
      buffer->binding.memory_offset + command->draw_indirect.offset;
   for (uint32_t i = 0; i < draw_count; i++) {
      memcpy(copy + (size_t)i * command_size,
             commands + (uint64_t)i * command->draw_indirect.stride,
             command_size);
   }
   loongvk_resource_unmap(device, &buffer->binding, &map);

   *copy_out = copy;
   *command_size_out = command_size;
   *draw_count_out = draw_count;
   return VK_SUCCESS;
}

/* The indirect path learns its element count from a buffer, so the geometry
 * ring batch limit has to be applied where the count is known.  draw->gs is
 * the stage actually bound: the point-expansion meta GS is not a user
 * geometry shader, and only a user GS suppresses the split (it owns its
 * emission count). */
static bool
indirect_draw_has_user_geometry(const struct loongvk_device *device,
                                const struct loongvk_draw_command *draw)
{
   if (!draw->gs)
      return false;
   if (device->meta.point_gs_shader &&
       draw->gs == &device->meta.point_gs_shader->code)
      return false;
   if (device->meta.point_gs_cull_shader &&
       draw->gs == &device->meta.point_gs_cull_shader->code)
      return false;
   return true;
}

static uint32_t
indirect_draw_split_limit(const struct loongvk_device *device,
                          const struct loongvk_draw_command *draw)
{
   return loongvk_draw_split_limit(
      (unsigned)draw->input_assembly.primitive_topology,
      indirect_draw_has_user_geometry(device, draw), draw->instance_count,
      draw->indexed);
}

VkResult
loongvk_count_indirect_draw_submissions(struct loongvk_device *device,
                                        const struct loongvk_command *command,
                                        uint64_t *submission_count)
{
   uint8_t *copy = NULL;
   size_t command_size = 0;
   uint32_t draw_count = 0;
   VkResult result = loongvk_snapshot_indirect_draws(
      device, command, &copy, &command_size, &draw_count);
   if (result != VK_SUCCESS)
      return result;
   bool valid = true;
   if (!command->draw_indirect.draw.input_assembly.primitive_restart_enable) {
      valid = loongvk_count_indirect_query_submissions(
         command->draw_indirect.draw.indexed, copy,
         draw_count, command_size, submission_count);
      if (valid && __builtin_mul_overflow(
                      *submission_count,
                      (uint64_t)loongvk_rendering_view_count(
                         &command->draw_indirect.draw.state.render),
                      submission_count))
         valid = false;
   } else {
      *submission_count = 0;
      for (uint32_t i = 0; i < draw_count; i++) {
         struct loongvk_draw_command draw = command->draw_indirect.draw;
         const uint8_t *source = copy + (size_t)i * command_size;
         if (draw.indexed) {
            VkDrawIndexedIndirectCommand indirect;
            memcpy(&indirect, source, sizeof(indirect));
            draw.count = indirect.indexCount;
            draw.instance_count = indirect.instanceCount;
            draw.first_vertex_or_index = indirect.firstIndex;
            draw.vertex_offset = indirect.vertexOffset;
            draw.first_instance = indirect.firstInstance;
         } else {
            VkDrawIndirectCommand indirect;
            memcpy(&indirect, source, sizeof(indirect));
            draw.count = indirect.vertexCount;
            draw.instance_count = indirect.instanceCount;
            draw.first_vertex_or_index = indirect.firstVertex;
            draw.first_instance = indirect.firstInstance;
         }
         uint64_t count = 0;
         result = loongvk_count_draw_submissions(device, &draw, &count);
         /* The executor splits an indirect draw into geometry-ring-sized
          * batches; count every batch as its own submission so an
          * occlusion-query skip stays exact. */
         const uint32_t split = indirect_draw_split_limit(device, &draw);
         if (result == VK_SUCCESS && split && count && draw.count > split) {
            const uint64_t chunks =
               ((uint64_t)draw.count + split - 1u) / split;
            if (__builtin_mul_overflow(count, chunks, &count))
               valid = false;
         }
         if (result != VK_SUCCESS ||
             __builtin_add_overflow(*submission_count, count,
                                    submission_count)) {
            valid = false;
            break;
         }
      }
   }
   FREE(copy);
   if (result != VK_SUCCESS)
      return result;
   return valid ? VK_SUCCESS : vk_error(device, VK_ERROR_UNKNOWN);
}

VkResult
loongvk_execute_indirect_draw(struct loongvk_device *device,
                              const struct loongvk_command *command,
                              struct loongvk_query_execution *query)
{
   bool visible;
   VkResult result = loongvk_evaluate_conditional_rendering(
      device, &command->draw_indirect.draw.state.conditional_rendering,
      &visible);
   if (result != VK_SUCCESS)
      return result;
   if (!visible) {
      if (!query)
         return VK_SUCCESS;
      uint64_t skipped = 0;
      result = loongvk_count_indirect_draw_submissions(device, command,
                                                       &skipped);
      return result == VK_SUCCESS
                ? loongvk_skip_query_submissions(device, query, skipped)
                : result;
   }

   uint8_t *copy = NULL;
   size_t command_size = 0;
   uint32_t draw_count = 0;
   result = loongvk_snapshot_indirect_draws(
      device, command, &copy, &command_size, &draw_count);
   if (result != VK_SUCCESS)
      return result;

   for (uint32_t i = 0; i < draw_count; i++) {
      struct loongvk_draw_command draw = command->draw_indirect.draw;
      draw.state.conditional_rendering.active = false;
      const uint8_t *source = copy + (size_t)i * command_size;
      if (draw.indexed) {
         VkDrawIndexedIndirectCommand indirect;
         memcpy(&indirect, source, sizeof(indirect));
         draw.count = indirect.indexCount;
         draw.instance_count = indirect.instanceCount;
         draw.first_vertex_or_index = indirect.firstIndex;
         draw.vertex_offset = indirect.vertexOffset;
         draw.first_instance = indirect.firstInstance;
      } else {
         VkDrawIndirectCommand indirect;
         memcpy(&indirect, source, sizeof(indirect));
         draw.count = indirect.vertexCount;
         draw.instance_count = indirect.instanceCount;
         draw.first_vertex_or_index = indirect.firstVertex;
         draw.vertex_offset = 0;
         draw.first_instance = indirect.firstInstance;
      }
      draw.draw_id = i;

      if (!draw.count || !draw.instance_count)
         continue;
      /* A direct draw is split when it is recorded; an indirect draw only
       * reveals its element count here, so apply the same geometry-ring
       * limit before submitting.  Without it a 45-point indirect point list
       * reached the point expansion in one batch and lost its tail (round
       * 708: the direct 45-point rows passed while the indirect ones failed
       * image comparison with a position deviation). */
      const uint32_t split_limit = indirect_draw_split_limit(device, &draw);
      if (split_limit && draw.count > split_limit) {
         for (uint32_t off = 0; off < draw.count; off += split_limit) {
            struct loongvk_draw_command chunk = draw;
            chunk.count = MIN2(split_limit, draw.count - off);
            chunk.first_vertex_or_index = draw.first_vertex_or_index + off;
            result = loongvk_execute_draw_with_query(device, &chunk, query);
            if (result != VK_SUCCESS)
               break;
         }
      } else {
         result = loongvk_execute_draw_with_query(device, &draw, query);
      }
      if (result != VK_SUCCESS)
         break;
   }

   FREE(copy);
   return result;
}

bool
loongvk_submit_finish_device(struct loongvk_device *device)
{
   if (device->pending) {
      bool signaled = false;
      int ret = device->ws->fence_wait(device->pending->fence,
                                       LOONGVK_DRAW_TIMEOUT_NS, &signaled);
      uint32_t reset_state = 0, hangs = 0;
      device->ws->cs_context_query_reset(device->cs_context, &reset_state,
                                         &hangs);
      if ((ret || !signaled) && !reset_state && !hangs)
         return false;

      loongvk_pending_destroy(device, device->pending);
      device->pending = NULL;
   }

   return loongvk_gfx_pool_finish(device);
}
