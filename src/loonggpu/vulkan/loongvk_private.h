/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONGVK_PRIVATE_H
#define LOONGVK_PRIVATE_H

#include "loong_drm_winsys.h"
#include "loong_shader_upload.h"
#include "loong_winsys.h"

#include "lco_compile.h"
#include "lco_debug.h"

#include "util/mesa-blake3.h"
#include "util/simple_mtx.h"
#include "vk_device.h"
#include "vk_device_memory.h"
#include "vk_buffer.h"
#include "vk_buffer_view.h"
#include "vk_command_buffer.h"
#include "vk_graphics_state.h"
#include "vk_descriptor_set_layout.h"
#include "vk_image.h"
#include "vk_instance.h"
#include "vk_physical_device.h"
#include "vk_query_pool.h"
#include "vk_queue.h"
#include "vk_sampler.h"
#include "loong_descriptor.h"
#include "loong_pipeline_abi.h"
#include "loongvk_kd.h"
#include "vk_shader.h"
#include "vk_sync.h"
#include "vk_sync_timeline.h"
#include "vk_ycbcr_conversion.h"
#include "wsi_common.h"
#include "loongvk_memory_policy.h"

#include "util/list.h"

#if DETECT_OS_LINUX || DETECT_OS_BSD
/* DRM_FORMAT_MOD_LINEAR / DRM_FORMAT_MOD_INVALID for the
 * VK_EXT_image_drm_format_modifier paths (format properties, image creation
 * and the modifier query). */
#include "drm-uapi/drm_fourcc.h"
#endif

#include <stdatomic.h>
#include <sys/types.h>

#define LOONGVK_API_VERSION VK_MAKE_API_VERSION(0, 1, 3, VK_HEADER_VERSION)
#define LOONGVK_VENDOR_ID   0x0014
#ifndef VK_DRIVER_ID_MESA_LOONGVK
/* Provisional local allocation pending Khronos VkDriverId registration. */
#define VK_DRIVER_ID_MESA_LOONGVK ((VkDriverId)31)
#endif
#define LOONGVK_MAX_DESCRIPTOR_SETS 4
#define LOONGVK_MAX_DYNAMIC_OFFSETS 32
#define LOONGVK_MAX_PUSH_DESCRIPTORS 32
#define LOONGVK_MAX_VERTEX_BINDINGS 16
#define LOONGVK_MAX_VERTEX_ATTRIBUTES 16
#define LOONGVK_MAX_PUSH_CONSTANTS LCO_ABI_PUSH_CONSTANT_MAX
#define LOONGVK_META_COLOR_SHADER_CACHE_SIZE 64
/* Layers one internal GPU blit call may cover (each needs a view; the host
 * path handles larger or otherwise unsupported regions). */
#define LOONGVK_MAX_BLIT_LAYERS 8
#define LOONGVK_DESCRIPTOR_SLOT_SIZE LOONG_DESCRIPTOR_SLOT_SIZE
#define LOONGVK_DESCRIPTOR_SAMPLER_OFFSET LOONG_DESCRIPTOR_SAMPLER_OFFSET
#define LOONGVK_MAX_DESCRIPTORS_PER_SET 500000u
/* 2^25-byte in-set offset window / 64-byte slot: 512 KiB..32 MiB per set. */
#define LOONGVK_MAX_DESCRIPTOR_SLOTS_PER_SET 524288u
#define LOONGVK_MAX_INLINE_UNIFORM_BLOCK_SIZE 256u
#define LOONGVK_MAX_INLINE_UNIFORM_BLOCKS_PER_SET 4u
#define LOONGVK_MAX_FRAMEBUFFER_LAYERS 256u
#define LOONGVK_MAX_MULTIVIEW_VIEWS 6u
#define LOONGVK_INLINE_UNIFORM_SET_STRIDE                                 \
   (LOONGVK_MAX_INLINE_UNIFORM_BLOCK_SIZE *                               \
    LOONGVK_MAX_INLINE_UNIFORM_BLOCKS_PER_SET)
enum {
   LOONGVK_STORAGE_IMAGE_DATA_OFFSET = 0x00,
   LOONGVK_STORAGE_IMAGE_WIDTH_OFFSET = 0x10,
   LOONGVK_STORAGE_IMAGE_HEIGHT_OFFSET = 0x20,
   LOONGVK_STORAGE_IMAGE_ROW_PITCH_OFFSET = 0x30,
   /* A formatless storage texel buffer (SPIR-V ImageFormat Unknown, which is
    * how DXVK declares every typed-buffer UAV) has no compile-time texel
    * format, so the lowering recovers the runtime texel geometry from the same
    * four-slot tuple a storage image uses: slot one carries the texel block
    * size and slot two the texel count, both in the descriptor byte-size dword
    * get_ssbo_size reads.  A binding is either a storage image or a storage
    * texel buffer, so the two interpretations never alias. */
   LOONGVK_TEXEL_BUFFER_BLOCK_SIZE_OFFSET = 0x10,
   LOONGVK_TEXEL_BUFFER_TEXEL_COUNT_OFFSET = 0x20,
};
static_assert(LOONGVK_STORAGE_IMAGE_ROW_PITCH_OFFSET +
                 LOONG_BUFFER_DESCRIPTOR_DWORDS * sizeof(uint32_t) ==
              LOONGVK_DESCRIPTOR_SLOT_SIZE);
#define LOONGVK_DESCRIPTOR_SET_STRIDE                                      \
   (1u << LCO_ABI_VK_DESCRIPTOR_SET_SHIFT)
#define LOONGVK_RESOURCE_ROOT_POINTER_STRIDE                               \
   LCO_ABI_VK_DESCRIPTOR_POINTER_STRIDE
#define LOONGVK_RESOURCE_ROOT_POINTER_SIZE                                 \
   ((LOONGVK_MAX_DESCRIPTOR_SETS + 1u) * LOONGVK_RESOURCE_ROOT_POINTER_STRIDE)
#define LOONGVK_RESOURCE_ROOT_ALIGNMENT 64u
#define LOONGVK_PRIVATE_RESOURCE_DESCRIPTOR_OFFSET                         \
   ((LOONGVK_RESOURCE_ROOT_POINTER_SIZE +                                  \
     LOONGVK_RESOURCE_ROOT_ALIGNMENT - 1u) &                               \
    ~(LOONGVK_RESOURCE_ROOT_ALIGNMENT - 1u))
#define LOONGVK_ATTRIBUTE_DESCRIPTOR_OFFSET                                \
   (LCO_ABI_DRAW_PARAMS_OFFSET + LCO_ABI_DRAW_PARAMS_SIZE)
#define LOONGVK_ATTRIBUTE_DESCRIPTOR_SIZE                                  \
   (LOONGVK_MAX_VERTEX_ATTRIBUTES * LOONG_BUFFER_DESCRIPTOR_DWORDS *       \
    sizeof(uint32_t))
#define LOONGVK_FIXED_ROOT_SIZE                                             \
   (LOONGVK_ATTRIBUTE_DESCRIPTOR_OFFSET +                                  \
    LOONGVK_ATTRIBUTE_DESCRIPTOR_SIZE)
#define LOONGVK_INLINE_UNIFORM_ROOT_OFFSET                                  \
   ((LOONGVK_FIXED_ROOT_SIZE +                                              \
     LOONGVK_MAX_INLINE_UNIFORM_BLOCK_SIZE - 1u) &                          \
    ~(LOONGVK_MAX_INLINE_UNIFORM_BLOCK_SIZE - 1u))
#define LOONGVK_VERTEX_ZERO_OFFSET                                          \
   (LOONGVK_INLINE_UNIFORM_ROOT_OFFSET +                                    \
    LOONGVK_INLINE_UNIFORM_SET_STRIDE * LOONGVK_MAX_DESCRIPTOR_SETS)
#define LOONGVK_VERTEX_ZERO_SIZE 16u
#define LOONGVK_DESCRIPTOR_ROOT_SIZE                                       \
   (LOONGVK_VERTEX_ZERO_OFFSET + LOONGVK_VERTEX_ZERO_SIZE)
#define LOONGVK_PUSH_CONSTANT_ROOT_OFFSET LCO_ABI_PUSH_CONSTANT_OFFSET

static_assert(LOONGVK_MAX_DESCRIPTOR_SLOTS_PER_SET *
                 LOONGVK_DESCRIPTOR_SLOT_SIZE <=
              LOONGVK_DESCRIPTOR_SET_STRIDE);

static inline uint32_t
loongvk_descriptor_offset(uint32_t set, uint32_t descriptor_index)
{
   return set * LOONGVK_DESCRIPTOR_SET_STRIDE +
          descriptor_index * LOONGVK_DESCRIPTOR_SLOT_SIZE;
}

static inline uint32_t
loongvk_inline_uniform_offset(uint32_t set, uint32_t binding_offset)
{
   return LOONGVK_INLINE_UNIFORM_ROOT_OFFSET +
          set * LOONGVK_INLINE_UNIFORM_SET_STRIDE + binding_offset;
}

#if defined(VK_USE_PLATFORM_WAYLAND_KHR) ||                                  \
   defined(VK_USE_PLATFORM_XCB_KHR) || defined(VK_USE_PLATFORM_XLIB_KHR) ||  \
   defined(VK_USE_PLATFORM_DISPLAY_KHR)
#define LOONGVK_USE_WSI_PLATFORM
#endif

struct loongvk_instance {
   struct vk_instance vk;
   uint8_t driver_build_sha[BLAKE3_KEY_LEN];
};

VK_DEFINE_HANDLE_CASTS(loongvk_instance, vk.base, VkInstance,
                       VK_OBJECT_TYPE_INSTANCE)

struct loongvk_queue_family {
   VkQueueFlags flags;
   uint32_t count;
};

/* Shared by every VkPhysicalDevice for the same DRM render node so
 * VK_EXT_memory_budget reports process-wide usage across VkInstances. */
struct loongvk_memory_budget {
   struct list_head link;
   dev_t render_dev;
   uint32_t ref_count;
   atomic_uint_fast64_t used[VK_MAX_MEMORY_HEAPS];
};

struct loongvk_physical_device {
   struct vk_physical_device vk;
   dev_t render_dev;
   struct loong_winsys *ws;
   struct wsi_device wsi;

   /* Sized for the full Vulkan range: loongvk_init_memory_properties can add
    * a VRAM, a lazily-allocated VRAM and a GTT type, so the arrays must cover
    * all three; a smaller array would let the third type write past it. */
   VkMemoryHeap memory_heaps[VK_MAX_MEMORY_HEAPS];
   VkMemoryType memory_types[VK_MAX_MEMORY_TYPES];
   uint32_t memory_heap_count;
   uint32_t memory_type_count;
   struct loongvk_memory_budget *memory_budget;

   /* The host-visible cache contract of this platform
    * (loongvk_memory_policy.h).  UNKNOWN publishes no host-visible type: the
    * physical device is refused instead of advertising one this driver cannot
    * maintain. */
   enum loongvk_memory_profile memory_profile;

   /* Family 0 is the unified graphics queue.  Family 1 is the CPIPE
    * compute-only queue, present only when the kernel reports usable
    * compute queues (LG200/LG210). */
   struct loongvk_queue_family queue_families[2];
   uint32_t queue_family_count;

   struct vk_sync_type syncobj_type;
   struct vk_sync_timeline_type sync_timeline_type;
   const struct vk_sync_type *sync_types[3];

   /* Process-shared LG200 border-color table.  Every VkLogicalDevice on this
    * physical device (same DRM file -> same kernel VM) must share one BO
    * mapped at the fixed border-table VA: the kernel rejects a second mapping
    * of the same address in one VM, and the table is a hardware-global
    * resource whose 0xa1 preamble only accepts LOONG_BORDER_TABLE_ADDRESS.
    * ref_count tracks the VkDevices using it; the last destroy unmaps and
    * frees it. */
   struct loong_bo *border_bo;
   struct loong_va *border_va;
   uint64_t border_address;
   uint32_t border_ref_count;
   /* The BO/VA came from the winsys' per-VM fixed-address registry
    * (loong_winsys::fixed_bo_get), so this physical device only holds a
    * reference and must not destroy them. */
   bool border_shared;
   simple_mtx_t border_lock;

   /* Process-shared CPIPE user compute queue, for the same reason as the
    * border table above: every VkLogicalDevice of this physical device shares
    * one DRM file, and the kernel allows exactly ONE user queue per DRM file
    * (loonggpu_drm_userq.c returns -EBUSY for a second one, because the LG200
    * teardown packet is filtered by PASID rather than by queue id).  Holding
    * the queue per logical device fails the second VkDevice's first dispatch
    * with EBUSY.
    *
    * cs_queue_refs counts the logical devices using it; the last destroy frees
    * it.  cs_queue_lock guards creation and the refcount; cs_submit_lock
    * serializes the dispatch path itself, because one ring, one kernarg
    * staging buffer and one completion signal are shared by all of them. */
   struct loongvk_cs_queue *cs_queue;
   uint32_t cs_queue_refs;
   simple_mtx_t cs_queue_lock;
   simple_mtx_t cs_submit_lock;
};

VK_DEFINE_HANDLE_CASTS(loongvk_physical_device, vk.base, VkPhysicalDevice,
                       VK_OBJECT_TYPE_PHYSICAL_DEVICE)

struct loongvk_shader_code {
   struct lco_binary binary;
   struct loong_shader_upload upload;
   /* The upload above is borrowed from the command buffer's shader_uploads
    * table (or from another owner), so loongvk_draw_free_snapshot() must not
    * destroy it. */
   bool upload_is_shared;
   uint8_t color_attachment_count;
   VkFormat color_attachment_formats[LOONG_MAX_RENDER_TARGETS];
   VkSampleCountFlagBits rasterization_samples;
   uint8_t sample_mask;
   bool alpha_to_coverage;
   /* Descriptor (set, binding) of the stage's cube sampler, or (-1, -1)
    * when the shader has no cube tap.  The frontend stages the sampler's
    * filter mode into the draw-parameter record (the per-draw root for a
    * graphics stage, the dispatch root for a compute stage) so the seamless
    * cube lowering can reproduce the reference filter path. */
   int16_t cube_sampler_set;
   int16_t cube_sampler_binding;
};

struct loongvk_vertex_shader_variant {
   uint32_t attributes_valid;
   uint32_t fetch_zero_mask;
   /* True when this variant feeds a geometry pipeline: the VS must write its
    * outputs into the DS ring the GS reads, not direct rasterizer exports. */
   bool geometry_pipeline;
   /* True when the variant injects the VAR1 position mirror (meta point GS
    * passthrough); part of the cache key, because a user-GS variant without
    * the mirror must not serve a point draw. */
   bool position_mirror;
   uint8_t components[LOONGVK_MAX_VERTEX_ATTRIBUTES];
   uint8_t packed_formats[LOONGVK_MAX_VERTEX_ATTRIBUTES];
   /* Per-attribute fetch divisors (see vertex_instance_zero_mask): part of the
    * cache key, because two draws with identical attributes/formats but
    * different binding rates or divisors compile different fetch indices. */
   uint32_t divisors[LOONGVK_MAX_VERTEX_ATTRIBUTES];
   uint32_t divisor_zero_mask;
   struct loongvk_shader_code code;
   bool compiling;
   struct loongvk_vertex_shader_variant *next;
};

struct loongvk_meta_color_shader {
   VkFormat format;
   VkSampleCountFlagBits samples;
   bool clear_ready;
   bool resolve_ready;
   struct loongvk_shader_code clear;
   struct loongvk_shader_code resolve;
};

struct loongvk_gfx_batch;
struct loongvk_gfx_pool;

struct loongvk_device {
   struct vk_device vk;
   /* Primary command dispatch used when replaying emulated secondary
    * command buffers.  The public device table is wrapped with
    * vk_cmd_enqueue_unless_primary_* during device creation. */
   struct vk_device_dispatch_table cmd_dispatch;
   struct loong_winsys *ws;
   struct loong_cs_context *cs_context;
   /*
    * The CPIPE user compute queue, created lazily on the first dispatch.
    * This is a BORROWED reference: the queue is process-shared and lives on
    * loongvk_physical_device (see cs_queue there for why the kernel allows
    * only one per DRM file).  Opaque here: its layout is private to
    * loongvk_compute.c, which owns the ring, the kernarg staging and the
    * completion signal.  NULL until the first dispatch, and on any device
    * whose kernel reports no usable compute queue.
    */
   struct loongvk_cs_queue *cs_queue;
   /*
    * Serializes the whole compute-dispatch path.
    *
    * There is ONE user queue and ONE ring/staging allocation per device, but
    * submissions arrive from application threads and from every queue the
    * device exposes: the unified graphics+compute family and the compute-only
    * family both funnel into cs_emit_dispatch.  Without this lock two
    * concurrent submits race on q->slot, on the published write pointer and on
    * the single staging buffer, which holds the kernarg block, the descriptor
    * root, the push constants and the completion signal for the dispatch in
    * flight.  One dispatch can then clobber another's signal, or publish a
    * stream whose write pointer points at half of each.
    *
    * Held across the doorbell and the completion wait, not just the staging
    * writes: the wait is what makes the staging buffer reusable by the next
    * dispatch, so releasing earlier would reintroduce the clobber.
    */
   struct loongvk_gfx_batch *active_batch;
   struct loongvk_gfx_pool *gfx_pool;
   /*
    * VA->buffer registry for the address-taking commands
    * (VK_KHR_device_address_commands): those commands carry only a device
    * address, and every execution path here consumes a loongvk_buffer (BO
    * mapping, range checks, residency), so the binding of each buffer is
    * registered at BindBufferMemory2 and looked up at record time.  Entries are
    * sorted by VA start; buffer VA ranges never overlap.
    */
   simple_mtx_t va_registry_lock;
   struct loongvk_va_buffer_entry *va_registry;
   uint32_t va_registry_count, va_registry_capacity;
   /* The image views the application still owns.  The submit path uses this to
    * tell a live descriptor view from one the application has already
    * destroyed: VK_EXT_descriptor_indexing lets a descriptor that the shader
    * does not dynamically use point at a destroyed resource, so the shadow's
    * view pointer cannot be dereferenced on its own. */
   struct set *live_image_views;
   /* The texel buffer views the application still owns.  A texel buffer
    * descriptor stores the raw view pointer, so the submit path needs the same
    * liveness check the image-view side has. */
   struct set *live_buffer_views;
   struct loongvk_pending_submission *pending;
   struct {
      struct loongvk_shader_code depth_clear_vs;
      struct loongvk_shader_code depth_clear_fs;
      struct loongvk_shader_code depth_clear_fs_msaa;
      /* 4x resolve VS: the clear VS plus a varying carrying the pixel
       * coordinate, because the meta pipeline's gl_FragCoord is broken. */
      struct loongvk_shader_code resolve_vs;
      /* Internal GPU resolve/blit path: real Vulkan objects (shader modules,
       * descriptor set layout, pipeline layout, pipelines) built from
       * loongvk_meta_spirv.h, so a sampled fetch runs through the same
       * machinery an application pipeline uses.  Recording happens in the
       * command buffer; nothing is submitted from here. */
      struct {
         VkShaderModule resolve_vs;
         VkShaderModule resolve_fs;
         VkShaderModule blit_fs;
         VkShaderModule blit_fs_3d;
         VkDescriptorSetLayout set_layout;
         VkPipelineLayout pipeline_layout;
         VkPipeline resolve_pipeline;
         VkPipeline blit_pipeline;
         VkDescriptorPool descriptor_pool;
         VkSampler blit_samplers[2];
      } gpu;
      /* Guards every lazily created object in .gpu and every per-image cache
       * the blit/resolve helpers fill in: command buffers may be recorded
       * concurrently, and the caches are shared device state.  It lives
       * outside .gpu because loongvk_meta_gpu_finish() memsets that
       * sub-struct, and outside loongvk_meta_finish()'s save/restore because
       * the device-creation failure path runs meta_finish twice. */
      simple_mtx_t gpu_lock;
      bool gpu_lock_ready;
      /* Pass-through point GS for plain POINT_LIST pipelines: the LG200
       * rasterizes points only through the GS-emitted stream.  Compiled
       * through the same pipeline sequence as an application GS, so multi-read
       * codegen matches. */
      struct loongvk_shader *point_gs_shader;
      /* Near-culling variant of the point passthrough GS: drops points with
       * NDC z < 0, for pipelines that clip at the near plane. */
      struct loongvk_shader *point_gs_cull_shader;
      /* Baked fragment stage for a pipeline that declares none (index 0 =
       * 1x, 1 = 4x).  A geometry-only pipeline is legal Vulkan; the draw
       * path substitutes this stage so the draw reaches the ABI instead of
       * being rejected. */
      struct loongvk_shader_code empty_fs[2];
      uint32_t color_shader_count;
      struct loongvk_meta_color_shader
         color_shaders[LOONGVK_META_COLOR_SHADER_CACHE_SIZE];
   } meta;
   /* Robustness2 null-buffer scratch: null descriptors point here (pre-filled
    * with the OOB sentinel pattern) so shader memory operations always hit
    * mapped memory and a zero byte-size descriptor is never encoded. */
   struct loong_bo *null_scratch_bo;
   struct loong_va *null_scratch_va;
   uint64_t null_scratch_address;
   uint64_t null_scratch_size;
   /* Per-shader scratch (private) memory.  One BO, grown on demand to the
    * largest dispatch seen and reused afterwards, the same lifetime as the
    * kernarg staging below.  The descriptor covers the whole segment, so the
    * MCS is told the segment size (private_segment_size) and not a per-slot
    * log2 (scratch_slot_size_log2): loongvk_mcs.c reads them as alternatives
    * chosen by has_scratch, and mixing the two would describe less memory
    * than the shader can address. */
   struct loong_bo *scratch_bo;
   struct loong_va *scratch_va;
   bool scratch_mapped;
   uint64_t scratch_address;
   uint64_t scratch_size;
   /* Retired scratch segments.  The firmware reads scratch asynchronously, so
    * unmapping a segment as soon as the dispatch that used it returns can hand
    * the hardware a VA that was just released.  A grown-out segment is
    * therefore kept until the device is destroyed rather than freed one
    * generation later; the cost is at most LOONGVK_CS_MAX_RETIRED_SCRATCH small
    * segments per device. */
#define LOONGVK_CS_MAX_RETIRED_SCRATCH 8
   struct {
      struct loong_bo *bo;
      struct loong_va *va;
      uint64_t size;
   } retired_scratch[LOONGVK_CS_MAX_RETIRED_SCRATCH];
   unsigned retired_scratch_count;
   /* The 0xa1 border-table registration must be the first command on this
    * device's GFX ring: a preamble batch submitted after an earlier non-border
    * batch hangs the ring.  Set once the first IB carrying the preamble has
    * been submitted; later border draws reuse the registered table. */
   bool border_preamble_submitted;
   bool lost;
};

VK_DEFINE_HANDLE_CASTS(loongvk_device, vk.base, VkDevice,
                       VK_OBJECT_TYPE_DEVICE)

struct loongvk_queue {
   struct vk_queue vk;
};

struct loongvk_render_attachment {
   struct loongvk_image_view *view;
   VkImageLayout layout;
   VkAttachmentLoadOp load_op;
   VkAttachmentStoreOp store_op;
   VkClearValue clear_value;
   struct loongvk_image_view *resolve_view;
   VkImageLayout resolve_layout;
   VkResolveModeFlagBits resolve_mode;
};

struct loongvk_rendering_state {
   bool active;
   VkRenderingFlags flags;
   VkRect2D area;
   uint32_t layer_count;
   uint32_t view_mask;
   uint32_t color_count;
   struct loongvk_render_attachment color[LOONG_MAX_RENDER_TARGETS];
   struct loongvk_render_attachment depth;
   VkImageLayout stencil_layout;
   VkAttachmentLoadOp stencil_load_op;
   VkAttachmentStoreOp stencil_store_op;
   uint8_t stencil_clear_value;
   /* The stencil slot's own resolve request.  It is stored apart from the
    * depth attachment because a combined D24S8 surface reaches this state
    * through the depth slot while the stencil resolve mode/image view arrive
    * in the stencil slot (VkSubpassDescriptionDepthStencilResolve and the
    * equivalent dynamic-rendering structure). */
   struct loongvk_image_view *stencil_resolve_view;
   VkResolveModeFlagBits stencil_resolve_mode;
};

VkResult loongvk_meta_get_empty_fs_shader(
   struct loongvk_device *device, VkSampleCountFlagBits samples,
   struct loongvk_shader_code **shader_out);
VkResult loongvk_meta_get_point_gs_shader(
   struct loongvk_device *device, bool cull_near,
   struct loongvk_shader_code **shader_out);
VkResult loongvk_meta_compile_gs_shader(struct loongvk_device *device,
                                        nir_shader *nir,
                                        struct loongvk_shader **shader_out);
void loongvk_meta_destroy_gs_shader(struct loongvk_device *device,
                                    struct loongvk_shader *shader);

static inline uint32_t
loongvk_rendering_layer_span(const struct loongvk_rendering_state *rendering)
{
   return rendering->view_mask
             ? 32u - (uint32_t)__builtin_clz(rendering->view_mask)
             : rendering->layer_count;
}

static inline uint32_t
loongvk_rendering_view_count(const struct loongvk_rendering_state *rendering)
{
   return rendering->view_mask
             ? (uint32_t)__builtin_popcount(rendering->view_mask) : 1u;
}

static inline bool
loongvk_rendering_layer_enabled(
   const struct loongvk_rendering_state *rendering, uint32_t layer)
{
   return !rendering->view_mask ||
          (layer < 32 && (rendering->view_mask & BITFIELD_BIT(layer)));
}

/* Alignment field of an LG200 color-buffer descriptor: log2(256 / texel
 * bytes), the same value on the 1x and the 4x surface.  A texel size that is
 * not a power of two has no defined encoding; 6 (4-byte texels, which is also
 * what the formula returns for them) is the fallback. */
static inline uint32_t
loongvk_msaa_color_alignment(uint32_t storage_size)
{
   if (!storage_size || (storage_size & (storage_size - 1)))
      return 6;
   return 8u - (uint32_t)__builtin_ctz(storage_size);
}

struct loongvk_bound_vertex_buffer {
   struct loongvk_buffer *buffer;
   uint64_t address;
   uint64_t size;
   uint64_t offset;
   uint32_t stride;
};

struct loongvk_bound_index_buffer {
   struct loongvk_buffer *buffer;
   uint64_t address;
   uint64_t size;
   uint64_t offset;
   VkIndexType type;
   bool null_bound;
};

struct loongvk_bound_descriptors {
   struct loongvk_descriptor_set *sets[LOONGVK_MAX_DESCRIPTOR_SETS];
   uint32_t dynamic_offset_count[LOONGVK_MAX_DESCRIPTOR_SETS];
   uint32_t dynamic_offsets[LOONGVK_MAX_DESCRIPTOR_SETS]
                           [LOONGVK_MAX_DYNAMIC_OFFSETS];
};

struct loongvk_conditional_rendering_state {
   struct loongvk_buffer *buffer;
   uint64_t offset;
   bool active;
   bool inverted;
};

struct loongvk_recording_state {
   struct loongvk_rendering_state render;
   struct loongvk_bound_vertex_buffer
      vertex_buffers[LOONGVK_MAX_VERTEX_BINDINGS];
   struct loongvk_bound_index_buffer index;
   struct loongvk_bound_descriptors descriptors;
   struct loongvk_conditional_rendering_state conditional_rendering;
   uint8_t push_constants[LOONGVK_MAX_PUSH_CONSTANTS];
   struct loongvk_query_pool *active_occlusion_pool;
   uint32_t active_occlusion_query;
};

struct loongvk_cmd_buffer {
   struct vk_command_buffer vk;
   struct loongvk_shader *shaders[MESA_SHADER_STAGES];
   struct list_head commands;
   struct list_head push_descriptor_sets;
   struct vk_vertex_input_state dynamic_vi;
   struct vk_sample_locations_state dynamic_sample_locations;
   struct loongvk_recording_state state;
   struct loongvk_draw_command *direct_resolve_candidate;
   uint32_t direct_resolve_candidate_count;
   bool direct_resolve_disqualified;
   /* Uploads of the recorded draws' snapshotted shader code, one per source
    * code object.  A draw's snapshot keeps the binary alive across pipeline
    * and cache teardown, but the upload only has to outlive the command
    * buffer, and every draw of one buffer that snapshots the same shader can
    * share it - the alternative allocated a buffer object and copied the
    * binary for each of the three stages of every draw. */
   struct loongvk_shader_upload_entry {
      const struct loongvk_shader_code *src;
      struct loong_shader_upload upload;
      bool valid;
   } shader_uploads[8];
   unsigned shader_upload_count;
};

VK_DEFINE_HANDLE_CASTS(loongvk_cmd_buffer, vk.base, VkCommandBuffer,
                       VK_OBJECT_TYPE_COMMAND_BUFFER)

extern const struct vk_command_buffer_ops loongvk_cmd_buffer_ops;
extern const struct vk_device_shader_ops loongvk_device_shader_ops;

void loongvk_cmd_buffer_free_push_descriptors(struct loongvk_cmd_buffer *cmd);

/* Forward declaration: mentioning the tag inside a prototype first would
 * give it prototype scope and clash with the definition below. */
struct loongvk_image;

/* Internal GPU blit (loongvk_meta.c): records a real draw into the command
 * buffer.  Returns false when the region is outside what the GPU path
 * supports, in which case the host per-pixel path handles it. */
bool loongvk_meta_gpu_blit(struct loongvk_cmd_buffer *cmd,
                           struct loongvk_image *src,
                           struct loongvk_image *dst,
                           const VkImageBlit2 *region, VkFilter filter);

/* Internal GPU 4x resolve (loongvk_meta.c), same record-phase machinery. */
bool loongvk_meta_gpu_resolve(struct loongvk_cmd_buffer *cmd,
                              struct loongvk_image *src,
                              struct loongvk_image *dst,
                              const VkImageResolve2 *region);

/* rsrc1's float_denorm_mode fields for a compute shader, from its SPIR-V
 * float-control execution modes.  Pre-shifted for the kernel descriptor. */
uint32_t loongvk_denorm_mode_for_nir(const nir_shader *nir);

void loongvk_get_device_extensions(struct vk_device_extension_table *extensions);

/* LG200 numbers its four 4x sample slots by descending x: hardware slot 0
 * holds the position Vulkan calls sample 1, slot 1 sample 3, slot 2 sample 0
 * and slot 3 sample 2 (the compiler's lco_ms_remap_sample_index carries the
 * same table for texel fetches).  Every place the driver turns a Vulkan sample
 * index into hardware bits has to use this mapping: the texel fetch, the
 * pipeline sample mask the fragment coverage write bakes in, and the
 * SAMPLE_ZERO resolve. */
static inline uint8_t
loongvk_ms_sample_slot(uint32_t sample)
{
   static const uint8_t slot[4] = {2, 0, 3, 1};
   return sample < 4 ? slot[sample] : (uint8_t)sample;
}

/* Remap an API sample mask (bit i = sample i) into hardware slot bits. */
static inline uint8_t
loongvk_ms_sample_mask_to_slots(uint8_t mask)
{
   uint8_t slots = 0;
   for (uint32_t i = 0; i < 4; i++) {
      if (mask & (1u << i))
         slots |= (uint8_t)(1u << loongvk_ms_sample_slot(i));
   }
   return slots;
}

/* Linear R8 stencil alias (loongvk_meta.c): refresh the alias for every
 * stencil-aspect view bound to this draw, so the descriptor packer can point
 * the texture unit at real stencil bytes.  Returns false on allocation
 * failure. */
bool loongvk_ensure_stencil_aliases(
   struct loongvk_device *device,
   const struct loongvk_bound_descriptors *descriptors);
/* Release the alias BO/VA with the image. */
void loongvk_stencil_alias_finish(struct loongvk_device *device,
                                  struct loongvk_image *image);
void loongvk_get_device_features(struct vk_features *features);
void loongvk_get_device_properties(const struct loong_winsys_info *info,
                                    struct vk_properties *properties);
uint32_t loongvk_filter_vertex_attributes(const nir_shader *nir,
                                          uint32_t attributes_valid);
VkResult loongvk_shader_get_vertex_variant(
   struct loongvk_device *device, struct loongvk_shader *shader,
   const struct vk_vertex_input_state *vertex_input,
   const uint16_t *binding_strides,
   const struct loongvk_bound_vertex_buffer *bound_buffers,
   bool geometry_pipeline, bool position_mirror,
   const struct loongvk_shader_code **code_out);

/* Object-lifetime borrow helpers: a recorded draw command holds one reference
 * on its shaders and application buffers, so destroying the pipeline or a
 * bound buffer after recording but before submit cannot leave pending commands
 * with dangling code/BO pointers. */
struct loongvk_device_memory;
void loongvk_shader_unref(struct loongvk_device *device,
                          struct loongvk_shader *shader);
void loongvk_buffer_unref(struct loongvk_device *device,
                          struct loongvk_buffer *buffer);
void loongvk_memory_unref(struct loongvk_device *device,
                          struct loongvk_device_memory *memory);

/* VA->buffer registry.  The entry type lives here because the device owns the
 * array; the implementation is in loongvk_resource.c next to the bind/destroy
 * hooks that maintain it. */
struct loongvk_va_buffer_entry {
   uint64_t address;
   uint64_t size;
   struct loongvk_buffer *buffer;
};

void loongvk_va_registry_insert(struct loongvk_device *device,
                                struct loongvk_buffer *buffer);
void loongvk_va_registry_remove(struct loongvk_device *device,
                                struct loongvk_buffer *buffer);
bool loongvk_buffer_from_device_address(struct loongvk_device *device,
                                        uint64_t address,
                                        struct loongvk_buffer **buffer_out,
                                        uint64_t *offset_out);

struct loongvk_shader {
   struct vk_shader vk;
   uint32_t refcnt;
   const VkAllocationCallbacks *allocator;
   struct loongvk_shader_code code;
   struct loongvk_shader_code direct_resolve_code;
   /*
    * GPU-resident 96-byte kernel descriptor (.kd) for a compute shader.
    *
    * The AQL kernel-dispatch packet's kernel_object is a GPU VA of this record,
    * NOT of the shader code: the entry address lives inside the record at +0x20
    * (see loongvk_kd.h).  Built and uploaded only for MESA_SHADER_COMPUTE; zero
    * (bo == NULL) for every graphics stage, which keeps using
    * code.upload.gpu_address.  kd_upload.gpu_address is what a dispatch must
    * put in the packet's kernel_object field.
    */
   struct loong_shader_upload kd_upload;
   /*
    * Compute local size (the shader's workgroup size).  A dispatch has to put
    * this in both the AQL packet and the implicit-argument block, and it lives
    * on the pipeline's shader rather than on the recorded dispatch.  Zero for
    * every non-compute stage.
    */
   uint16_t cs_local_size[3];
   /* Per-invocation private (scratch) bytes, straight from the compiled NIR.
    * The dispatch sizes the private segment from it (the compiler lowers
    * private arrays and its VGPR-exhaustion retry to scratch). */
   uint32_t scratch_size;
   /*
    * rsrc1's float_denorm_mode fields for a compute dispatch (bits 18:19 and
    * 20:21), pre-shifted.  Derived from the shader's SPIR-V DenormFlushToZero /
    * DenormPreserve execution modes at compile time - the compute pipe has no
    * other way to honour them, and the mode is a property of the shader rather
    * than of the device.  Zero for every non-compute stage.
    */
   uint32_t cs_float_denorm_mode;
   /*
    * Explicit-LOD clamp bound.  Set only when EVERY texture instruction in
    * this shader requests a constant LOD; lod_const_max is then the largest of
    * them.  An explicit-LOD sample's level is clamp(lod, minLod, maxLod), so
    * if all uses of a binding are constant L <= lod_const_max, capping that
    * sampler's maxLod at lod_const_max changes no sample's level; it only
    * removes the room the hardware's gradient-derived LOD can drift into.
    * Clear when any sample is derivative-based, where the cap would be wrong.
    */
   bool lod_const_valid;
   uint32_t lod_const_max;
   nir_shader *vertex_nir;
   struct lco_compile_options vertex_options;
   /* Vertex-input state the plain (pipeline-time) code was compiled with.  The
    * draw-time variant is only skipped when the draw's own vertex input
    * matches, because the zero-fetch mask depends on the binding strides the
    * draw actually uses (DXVK leaves the pipeline stride at 0 and sets it with
    * VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE). */
   uint32_t plain_attributes_valid;
   uint32_t plain_fetch_zero_mask;
   uint32_t plain_divisors[LOONGVK_MAX_VERTEX_ATTRIBUTES];
   uint32_t plain_divisor_zero_mask;
   bool vertex_drop_point_size;
   struct loongvk_vertex_shader_variant *vertex_variants;
   /* mtx_t rather than simple_mtx_t: cnd_wait() takes a C11 mtx_t, and the
    * variant cache is the one place in this file that has to sleep. */
   mtx_t vertex_variants_mutex;
   bool vertex_variants_mutex_initialized;
   cnd_t vertex_variants_cond;
   bool vertex_variants_cond_initialized;
};

struct loongvk_device_memory {
   struct vk_device_memory vk;
   uint32_t refcnt;
   const VkAllocationCallbacks *allocator;
   struct loong_bo *bo;
   uint64_t bo_size;
   struct loongvk_memory_budget *budget;
   uint64_t budget_size;
   uint32_t heap_index;
   void *map;
   /* VK_EXT_memory_priority hint (accepted, no eviction differentiation). */
   float priority;
   /* VK_EXT_device_memory_report: imported allocations emit IMPORT/UNIMPORT
    * instead of ALLOCATE/FREE. */
   bool is_imported;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(loongvk_device_memory, vk.base,
                               VkDeviceMemory,
                               VK_OBJECT_TYPE_DEVICE_MEMORY)

struct loongvk_resource_binding {
   struct loongvk_device_memory *memory;
   struct loong_bo *bo;
   struct loong_va *va;
   uint64_t address;
   uint64_t memory_offset;
   uint64_t size;
};

struct loongvk_cpu_map {
   void *base;
   bool owned;
};


/* BC block formats: decoded carrier plus original-block transfer shadow. */
bool
loongvk_format_is_cpu_decompressed(VkFormat format);

/* Vulkan format of the decoded pixels stored in a BC image. */
VkFormat
loongvk_bc_carrier_format(VkFormat format);

/* ETC2/EAC CPU block decode (loongvk_etc.c): decompresses a block-compressed
 * image into the RGBA8 carrier, mirroring loongvk_bc_decode. */
bool
loongvk_etc_decode(VkFormat format, const uint8_t *src, uint32_t src_stride,
                   uint8_t *dst, uint32_t dst_stride_bytes, uint32_t width,
                   uint32_t height);

/* Decode one mip of compressed data into RGBA8/RGBA16F carrier pixels. */
bool
loongvk_bc_decode(VkFormat format, const uint8_t *src, uint32_t src_stride,
                  uint8_t *dst, uint32_t dst_stride_bytes,
                  uint32_t width, uint32_t height);

struct loongvk_format_info {
   uint8_t block_size;
   uint8_t storage_size;
   uint8_t hardware_depth_bits;
   uint8_t hardware_format;
   uint16_t color_swizzle;
   uint32_t fragment_output_format;
   enum lco_fragment_export_format fragment_export_format;
   uint8_t fragment_export_channels;
   uint8_t image_data_format;
   uint8_t image_num_format;
   uint8_t sampled_swizzle[4];
   bool color;
   bool blendable;
   bool depth;
   bool stencil;
   bool sampled;
   /* BC block formats whose storage is CPU-decompressed to an RGBA8/RGBA16
    * carrier at upload (loongvk_format_bc.c); uploads carry block data. */
   bool cpu_decompressed;
};

static inline uint32_t
loongvk_compose_mrt_format(const struct loongvk_format_info *formats,
                           uint32_t count)
{
   /* A single render target carries the full format byte; multiple targets
    * pack one low nibble per slot: 0x99 for two RGBA8, 0x9999 for four. */
   uint32_t mrt_format = 0;
   for (uint32_t i = 0; i < count; i++) {
      if (count == 1)
         mrt_format = formats[i].fragment_output_format;
      else
         mrt_format |= (formats[i].fragment_output_format & 0xf) << (i * 4);
   }
   return mrt_format;
}

enum loongvk_command_type {
   LOONGVK_COMMAND_BEGIN_RENDERING,
   LOONGVK_COMMAND_COPY_BUFFER,
   LOONGVK_COMMAND_COPY_BUFFER_TO_IMAGE,
   LOONGVK_COMMAND_COPY_IMAGE_TO_BUFFER,
   LOONGVK_COMMAND_COPY_IMAGE,
   LOONGVK_COMMAND_BLIT_IMAGE,
   LOONGVK_COMMAND_RESOLVE_IMAGE,
   LOONGVK_COMMAND_UPDATE_BUFFER,
   LOONGVK_COMMAND_FILL_BUFFER,
   LOONGVK_COMMAND_CLEAR_IMAGE,
   LOONGVK_COMMAND_SET_EVENT,
   LOONGVK_COMMAND_RESET_EVENT,
   LOONGVK_COMMAND_WAIT_EVENT,
   LOONGVK_COMMAND_RESET_QUERY_POOL,
   LOONGVK_COMMAND_BEGIN_QUERY,
   LOONGVK_COMMAND_END_QUERY,
   LOONGVK_COMMAND_WRITE_TIMESTAMP,
   LOONGVK_COMMAND_COPY_QUERY_RESULTS,
   LOONGVK_COMMAND_DRAW,
   LOONGVK_COMMAND_DRAW_INDIRECT,
   LOONGVK_COMMAND_DISPATCH,
   LOONGVK_COMMAND_DISPATCH_INDIRECT,
   LOONGVK_COMMAND_PIPELINE_BARRIER,
};

/*
 * A recorded pipeline barrier.
 *
 * It is executed as a real stream: SYNC(flush_l2_cache) + CINV(0xf, eop) +
 * signal.  Only the distilled facts are kept - whether any memory dependency
 * was requested, and the raw stage masks for diagnosis - because the emission
 * is a full flush+invalidate regardless of scope: this driver does not use the
 * firmware's finer-grained MDDBAR acquire/release fences.
 */
struct loongvk_pipeline_barrier_command {
   bool memory;
   VkPipelineStageFlags2 src_stage_mask;
   VkPipelineStageFlags2 dst_stage_mask;
};

/*
 * A recorded compute dispatch.
 *
 * The AQL kernel-dispatch packet that this must eventually become is written
 * entirely from these fields: workgroup counts, the local size (which comes
 * from the shader's workgroup_size and therefore lives on the bound pipeline,
 * not here), and the first-group base for vkCmdDispatchBase.
 */
struct loongvk_dispatch_command {
   /* One reference on the bound compute pipeline's shader so destroying the
    * pipeline between record and submit cannot dangle.  Released in
    * loongvk_cmd_buffer_free_commands alongside the draw borrows. */
   struct loongvk_shader *borrow_shader;
   uint32_t group_count_x, group_count_y, group_count_z;
   uint32_t base_group_x, base_group_y, base_group_z;
   /*
    * Snapshot of the descriptor state at record time, exactly as
    * loongvk_draw_command carries its own.  A dispatch runs at submit, long
    * after recording, so reading cmd->state then would see a later bind - and
    * the shader resolves its SSBO/UBO handles through the descriptor root the
    * driver stages from THIS snapshot (see loongvk_cs_kernarg.h for why the
    * root and the kernarg are the same object for compute).
    */
   struct loongvk_bound_descriptors descriptors;
   uint8_t push_constants[LOONGVK_MAX_PUSH_CONSTANTS];
};

/*
 * A recorded indirect compute dispatch.
 *
 * The group counts are read on the GPU from the VkDispatchIndirect2InfoKHR
 * address range, so unlike loongvk_dispatch_command this carries no counts -
 * only the address and the base group.
 */
struct loongvk_dispatch_indirect_command {
   struct loongvk_shader *borrow_shader;
   /* 64-bit device address of a 3 x uint32 group-count triple (x, y, z). */
   uint64_t indirect_addr;
   uint64_t indirect_size;
   /* The buffer the address range came from and the offset inside it.  The AQL
    * packet the driver must build carries the counts as recorded numbers, so
    * the execute path reads the triple through this binding (the same
    * read-the-indirect-buffer-first approach the indirect DRAW path uses).  The
    * recorded address is normally inside the buffer, in which case
    * buffer_offset is derived from it; when it is not, the command is refused
    * at execute time rather than read from a guessed offset.
    *
    * Borrowed like the draw path's buffers so destroying the VkBuffer between
    * record and submit cannot dangle: the ref is taken at record time and
    * released in loongvk_cmd_buffer_free_commands. */
   struct loongvk_buffer *borrow_buffer;
   uint64_t buffer_offset;
   uint32_t base_group_x, base_group_y, base_group_z;
   /* Snapshot of the descriptor state at record time, exactly as
    * loongvk_dispatch_command carries its own. */
   struct loongvk_bound_descriptors descriptors;
   uint8_t push_constants[LOONGVK_MAX_PUSH_CONSTANTS];
};

struct loongvk_draw_command {
   /* Object-lifetime borrows: a recorded draw holds one reference on each
    * pipeline shader and bound buffer, so destroying the pipeline or the
    * vertex/index/conditional buffers after recording but before submit
    * (legal, and common in real applications) cannot leave the pending command
    * with dangling code/BO pointers.  The refs are taken at record time and
    * released in loongvk_cmd_buffer_free_commands (reset/destroy).  The
    * refcounts start at 1 on loongvk_shader and loongvk_buffer. */
   struct loongvk_shader *borrow_shaders[3];
   struct loongvk_buffer
      *borrow_buffers[LOONGVK_MAX_VERTEX_BINDINGS + 4];
   uint32_t borrow_buffer_count;
   /* Deep snapshots: the pipeline-cache path can release a shader upload BO
    * outside loongvk_shader_destroy (precomp/cache objects), so the recorded
    * draw also copies the compiled VS/GS/FS binaries into driver-owned memory
    * and re-uploads them at submit time.  The draw is then independent of
    * every pipeline object lifetime. */
   struct loongvk_shader_code snapshot[3];
   bool snapshot_valid[3];
   bool indexed;
   uint32_t count;
   uint32_t instance_count;
   uint32_t first_vertex_or_index;
   int32_t vertex_offset;
   uint32_t first_instance;
   uint32_t instance_id;
   uint32_t draw_id;
   uint32_t view_index;
   /* Per-layer replay (loongvk_layer_replay_span): the framebuffer array layer
    * this submission's color/depth surface base is offset to, zero for every
    * submission that is not a replay (including the constant-layer fast path,
    * whose surface base stays at the view's first layer). */
   uint32_t layer_index;
   /* Value staged at LCO_ABI_LAYER_FILTER_OFFSET for this submission: the
    * framebuffer layer it renders into, or LCO_ABI_LAYER_FILTER_NONE when it
    * covers the whole framebuffer.  The geometry stage keeps only the
    * primitives whose gl_Layer matches it and the fragment stage lowers the
    * gl_Layer builtin to it. */
   uint32_t layer_filter;
   /* gl_PrimitiveIDIn base: primitives generated by the earlier restart
    * segments of the same application draw (zero for an unsplit draw). */
   uint32_t primitive_id_base;
   uint32_t advanced_blend_stride;
   const struct loongvk_shader_code *vs;
   const struct loongvk_shader_code *gs;
   const struct loongvk_shader_code *fs;
   const struct loongvk_image_view *meta_sampled_view;
   /* Driver-owned linear float4 snapshot for the synchronous advanced-blend
    * carrier.  It is addressed through the fifth private root pointer. */
   bool advanced_blend;
   bool meta_buffer_valid;
   struct loong_buffer_descriptor meta_buffer;
   struct loong_bo *meta_buffer_bo;
   struct loongvk_recording_state state;
   struct vk_vertex_input_state vertex_input;
   /* Dynamic vertex-input binding strides captured from
    * cmd->vk.dynamic_graphics_state.vi_binding_strides. */
   uint16_t vi_binding_strides[LOONGVK_MAX_VERTEX_BINDINGS];
   struct vk_input_assembly_state input_assembly;
   struct vk_viewport_state viewport;
   struct vk_rasterization_state rasterization;
   struct vk_depth_stencil_state depth_stencil;
   struct vk_color_blend_state color_blend;
   VkSampleCountFlagBits rasterization_samples;
   uint16_t sample_mask;
   /* VkRenderingAttachmentLocationInfoKHR's map, captured when the draw is
    * recorded.  The fragment-output location is the hardware render-target
    * index and the application may change the map between draws, so
    * loongvk_build_draw_state installs the color buffers through it. */
   uint8_t color_map[LOONG_MAX_RENDER_TARGETS];
   bool alpha_to_coverage;
   bool sample_shading_enable;
   bool direct_uint_resolve;
   struct loongvk_draw_command *next_direct_resolve_candidate;
};

struct loongvk_restart_segment {
   uint32_t first_index;
   uint32_t count;
   /* Primitive ordinal of this segment's first primitive since the start of
    * the application draw; the splitter turns one restart draw into several
    * submissions and the hardware primitive-id counter restarts with each
    * one, so the GS adds this back for gl_PrimitiveIDIn. */
   uint32_t primitive_base;
};

struct loongvk_command {
   struct list_head link;
   enum loongvk_command_type type;
   union {
      struct loongvk_rendering_state rendering;
      struct {
         struct loongvk_buffer *src;
         struct loongvk_buffer *dst;
         VkBufferCopy2 region;
      } copy_buffer;
      struct {
         struct loongvk_buffer *buffer;
         struct loongvk_image *image;
         VkBufferImageCopy2 region;
      } buffer_image;
      struct {
         struct loongvk_image *src;
         struct loongvk_image *dst;
         VkImageCopy2 region;
      } copy_image;
      struct {
         struct loongvk_image *src;
         struct loongvk_image *dst;
         VkImageBlit2 region;
         VkFilter filter;
      } blit_image;
      struct {
         struct loongvk_image *src;
         struct loongvk_image *dst;
         VkImageResolve2 region;
         VkResolveModeFlagBits mode;
      } resolve_image;
      struct {
         struct loongvk_buffer *dst;
         uint64_t offset;
         uint64_t size;
         const uint8_t *data;
      } update_buffer;
      struct {
         struct loongvk_buffer *dst;
         uint64_t offset;
         uint64_t size;
         uint32_t data;
      } fill_buffer;
      struct {
         struct loongvk_image *image;
         VkRect2D rect;
         uint32_t mip_level;
         uint32_t base_array_layer;
         uint32_t layer_count;
         uint8_t value[16];
         uint8_t value_size;
         VkImageAspectFlags aspects;
         bool meta_color;
         VkClearColorValue color;
         struct loongvk_conditional_rendering_state conditional_rendering;
      } clear_image;
      struct {
         struct loongvk_event *event;
      } event;
      struct {
         struct loongvk_query_pool *pool;
         uint32_t first;
         uint32_t count;
         VkQueryControlFlags control_flags;
         struct loongvk_buffer *dst;
         uint64_t dst_offset;
         uint64_t stride;
         VkQueryResultFlags result_flags;
      } query;
      struct loongvk_draw_command draw;
      struct loongvk_dispatch_command dispatch;
      struct loongvk_dispatch_indirect_command dispatch_indirect;
      struct loongvk_pipeline_barrier_command barrier;
      struct {
         struct loongvk_buffer *buffer;
         uint64_t offset;
         uint32_t draw_count;
         uint32_t stride;
         struct loongvk_buffer *count_buffer;
         uint64_t count_offset;
         struct loongvk_draw_command draw;
      } draw_indirect;
   };
};

struct loongvk_buffer {
   struct vk_buffer vk;
   uint32_t refcnt;
   const VkAllocationCallbacks *allocator;
   struct loongvk_resource_binding binding;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(loongvk_buffer, vk.base, VkBuffer,
                               VK_OBJECT_TYPE_BUFFER)

#define LOONGVK_MAX_MIP_LEVELS 16

struct loongvk_image_level {
   uint64_t offset;
   uint64_t size;
   uint64_t bc_shadow_offset;
   uint64_t bc_shadow_size;
   uint32_t row_pitch;
   uint32_t bc_shadow_row_pitch;
   uint32_t width;
   uint32_t height;
   uint32_t depth;
};

struct loongvk_image_plane {
   VkFormat format;
   uint64_t offset;
   uint64_t size;
   uint32_t row_pitch;
   uint32_t width;
   uint32_t height;
};

struct loongvk_image {
   struct vk_image vk;
   struct loongvk_resource_binding binding;
   uint64_t layout_size;
   uint64_t allocation_size;
   uint64_t array_stride;
   uint64_t bc_shadow_offset;
   uint64_t bc_shadow_size;
   uint64_t bc_shadow_array_stride;
   uint32_t row_pitch;
   uint8_t tiling_mode;
   bool power_of_two_pad;
   bool tiled;
   uint8_t plane_count;
   struct loongvk_image_plane planes[3];
   struct loongvk_image_level levels[LOONGVK_MAX_MIP_LEVELS];
   /* VK_KHR_image_format_list: when the image is created with
    * VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT (and optionally an explicit
    * VkImageFormatListCreateInfo pNext), these are the view formats that may
    * be used with this image.  NULL and count zero mean only the image format
    * itself is allowed (non-mutable, or an empty list). */
   VkFormat *view_formats;
   uint32_t view_format_count;
   /* Internal GPU blit path, created lazily on first use: a full-subresource
    * view for the internal pipelines, one descriptor set per filter mode
    * (the source view + sampler), and the blit pipeline for this image's
    * format and extent.  Destroyed with the image. */
   VkImageView gpu_view;
   VkDescriptorSet gpu_sets[2];
   /* Indexed by whether the blit's source is a 3D image: a 3D source is
    * sampled through a per-slice 2D_ARRAY view with the sampler2DArray
    * shader, a 2D source through the plain sampler2D one. */
   VkPipeline gpu_blit_pipeline[2];
   VkPipeline gpu_resolve_pipeline;
   /* Views for mip/array subresources other than (0,0); a blit that needs
    * more than the cached few falls back to the host path. */
   struct {
      uint32_t mip;
      uint32_t layer;
      VkImageView view;
   } gpu_sub_views[LOONGVK_MAX_BLIT_LAYERS];
   uint32_t gpu_sub_view_count;
   /* Descriptor sets bound to a specific array layer (one per filter mode):
    * a multi-layer blit records one draw per layer, and each draw needs the
    * set that points at that layer's view. */
   struct {
      uint32_t layer;
      VkDescriptorSet set[2];
   } gpu_layer_sets[LOONGVK_MAX_BLIT_LAYERS];
   uint32_t gpu_layer_set_count;
   /* Linear R8 alias of the stencil plane, created lazily the first time a
    * shader reads the image through a stencil-aspect view.  LG200's texture
    * unit has no stencil image data format (only DEPTH, genxml image data
    * format 21), so a stencil-aspect sampled or input-attachment view would
    * otherwise read the depth bits; the driver copies the stencil bytes into
    * this linear byte image and describes that instead.  Refreshed on every
    * use (correct at the cost of one flush plus a host copy) and destroyed
    * with the image. */
   struct loong_bo *stencil_alias_bo;
   struct loong_va *stencil_alias_va;
   uint64_t stencil_alias_address;
   uint32_t stencil_alias_pitch;
   uint32_t stencil_alias_height;
};

struct loongvk_bc_copy_layout {
   uint32_t src_x;
   uint32_t src_y;
   uint32_t dst_x;
   uint32_t dst_y;
   uint32_t width;
   uint32_t height;
   uint32_t src_base_slice;
   uint32_t dst_base_slice;
   uint32_t slice_count;
   uint32_t element_size;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(loongvk_image, vk.base, VkImage,
                               VK_OBJECT_TYPE_IMAGE)

struct loongvk_sampler {
   struct vk_sampler vk;
   struct loongvk_sampler_state {
      VkFilter min_filter;
      VkFilter mag_filter;
      VkSamplerMipmapMode mipmap_mode;
      VkSamplerAddressMode address_mode_u;
      VkSamplerAddressMode address_mode_v;
      VkSamplerAddressMode address_mode_w;
      VkBorderColor border_color;
      VkBool32 compare_enable;
      VkCompareOp compare_op;
      VkBool32 anisotropy_enable;
      VkBool32 unnormalized_coordinates;
      float max_anisotropy;
      float mip_lod_bias;
      float min_lod;
      float max_lod;
      struct vk_ycbcr_conversion_state ycbcr_conversion;
      uint8_t ycbcr_plane_count;
   } state;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(loongvk_sampler, vk.base, VkSampler,
                               VK_OBJECT_TYPE_SAMPLER)

struct loongvk_image_view {
   struct vk_image_view vk;
};

/* False once the application has destroyed the view; a descriptor set may
 * still hold the pointer, so callers check before dereferencing. */
bool loongvk_image_view_is_live(const struct loongvk_image_view *view);

VK_DEFINE_NONDISP_HANDLE_CASTS(loongvk_image_view, vk.base, VkImageView,
                               VK_OBJECT_TYPE_IMAGE_VIEW)

struct loongvk_buffer_view {
   struct vk_buffer_view vk;
   uint8_t data_format;
   uint8_t number_format;
   uint8_t swizzle[4];
};

/* Liveness of a buffer view for a descriptor the application may have
 * already destroyed.  The device is passed explicitly: the view's own
 * vk_object_base::device field is inside the freed allocation, so reading it
 * here would be a use-after-free. */
bool loongvk_buffer_view_is_live(const struct loongvk_device *device,
                                 const struct loongvk_buffer_view *view);

VK_DEFINE_NONDISP_HANDLE_CASTS(loongvk_buffer_view, vk.base, VkBufferView,
                               VK_OBJECT_TYPE_BUFFER_VIEW)

struct loongvk_event {
   struct vk_object_base base;
   atomic_int status;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(loongvk_event, base, VkEvent,
                               VK_OBJECT_TYPE_EVENT)

struct loongvk_query_state {
   bool active;
   bool available;
   uint64_t values[11];
};

struct loongvk_query_pool {
   struct vk_query_pool vk;
   struct loong_bo *bo;
   struct loong_va *va;
   uint64_t address;
   uint64_t bo_size;
   mtx_t mutex;
   cnd_t condition;
   struct loongvk_query_state queries[];
};

VK_DEFINE_NONDISP_HANDLE_CASTS(loongvk_query_pool, vk.base, VkQueryPool,
                               VK_OBJECT_TYPE_QUERY_POOL)

/* With LOONGVK_ERR_LINE set, name the source line of an unsupported-path
 * rejection.  Mesa's error logging is compiled out of this build, so the bare
 * vk_command_buffer_set_error/vk_error calls are otherwise silent. */
static inline void
loongvk_unsupported_mark(const char *file, int line)
{
   if (getenv("LOONGVK_ERR_LINE"))
      fprintf(stderr, "loongvk: unsupported at %s:%d\n", file, line);
}
#define LOONGVK_UNSUPPORTED_MARK() loongvk_unsupported_mark(__FILE__, __LINE__)

/* The LG200 query begin/end opcode carries its counter selector in the high
 * 24 bits: 0x400000 counts covered samples, 0x2000 counts primitives generated
 * by the last pre-rasterization stage.  A query range in this driver runs at
 * most one of them. */
#define LOONGVK_QUERY_SELECTOR_SAMPLES UINT32_C(0x400000)
#define LOONGVK_QUERY_SELECTOR_PRIMITIVES UINT32_C(0x2000)

enum loongvk_query_hw_kind {
   LOONGVK_QUERY_HW_NONE = 0,
   /* VK_QUERY_TYPE_OCCLUSION: covered samples. */
   LOONGVK_QUERY_HW_SAMPLES,
   /* FRAGMENT_SHADER_INVOCATIONS: the same covered-sample counter. */
   LOONGVK_QUERY_HW_FS_INVOCATIONS,
   /* CLIPPING_INVOCATIONS/CLIPPING_PRIMITIVES and
    * GEOMETRY_SHADER_PRIMITIVES: primitives generated by the geometry stage,
    * or by the input assembly when the pipeline has none.  This is the
    * pre-clip count, not the count that survives clipping. */
   LOONGVK_QUERY_HW_PRIMITIVES,
};

struct loongvk_query_execution {
   struct loongvk_query_pool *pool;
   uint32_t query;
   uint64_t remaining_submissions;
   bool began;
   /* Pipeline-statistics bits other than the two counter-backed ones are
    * accounted on the CPU.  Keep the LG200 query packet only when it
    * contributes an actual Vulkan result (occlusion queries, fragment
    * invocations, or generated primitives). */
   bool hardware_counter;
   uint32_t hw_kind;
   uint64_t values[11];
   /* LG200 occlusion stamps are one per sample for a draw with a
    * depth/stencil attachment and two per sample without one, regardless of
    * the depth-test enable.  This flag records whether any draw inside the
    * query range had such an attachment, so the end-of-query scale can match
    * the hardware rate.  A range that mixes both cannot be scaled from a
    * single counter. */
   bool any_ds_attachment;
};

#define LOONGVK_CORE_DESCRIPTOR_TYPE_COUNT                                   \
   (VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT + 1)

struct loongvk_descriptor_set_binding_layout {
   VkDescriptorType type;
   VkShaderStageFlags stages;
   VkDescriptorBindingFlags flags;
   uint32_t array_size;
   uint32_t descriptor_index;
   uint32_t descriptor_stride;
   uint32_t dynamic_offset_index;
   uint32_t inline_uniform_size;
   uint32_t inline_uniform_offset;
   struct loongvk_sampler_state *immutable_samplers;
};

struct loongvk_descriptor_set_layout {
   struct vk_descriptor_set_layout vk;
   uint32_t binding_count;
   uint32_t descriptor_count;
   uint32_t api_descriptor_count;
   uint32_t inline_uniform_size;
   uint32_t inline_uniform_block_count;
   uint32_t variable_descriptor_binding;
   bool host_update_while_pending;
   uint32_t type_count[LOONGVK_CORE_DESCRIPTOR_TYPE_COUNT];
   struct loongvk_descriptor_set_binding_layout binding[];
};

VK_DEFINE_NONDISP_HANDLE_CASTS(loongvk_descriptor_set_layout, vk.base,
                               VkDescriptorSetLayout,
                               VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT)

struct loongvk_descriptor {
   VkDescriptorType type;
   union {
      struct {
         struct loongvk_buffer *buffer;
         uint64_t offset;
         uint64_t range;
      } buffer;
      struct {
         struct loongvk_image_view *view;
         struct loongvk_sampler_state sampler;
         VkImageLayout layout;
         uint8_t plane;
         bool sampler_valid;
      } image;
      struct {
         struct loongvk_buffer_view *view;
      } texel_buffer;
   };
};

struct loongvk_descriptor_pool {
   struct vk_object_base base;
   struct list_head sets;
   VkDescriptorPoolCreateFlags flags;
   uint32_t max_sets;
   uint32_t set_count;
   uint32_t inline_uniform_capacity;
   uint32_t inline_uniform_used;
   uint32_t max_inline_uniform_blocks;
   uint32_t inline_uniform_block_count;
   uint32_t capacity[LOONGVK_CORE_DESCRIPTOR_TYPE_COUNT];
   uint32_t used[LOONGVK_CORE_DESCRIPTOR_TYPE_COUNT];
};

VK_DEFINE_NONDISP_HANDLE_CASTS(loongvk_descriptor_pool, base,
                               VkDescriptorPool,
                               VK_OBJECT_TYPE_DESCRIPTOR_POOL)

struct loongvk_descriptor_set {
   struct vk_object_base base;
   struct list_head link;
   struct loongvk_descriptor_pool *pool;
   struct loongvk_descriptor_set_layout *layout;
   uint32_t variable_descriptor_count;
   simple_mtx_t update_mutex;
   struct loongvk_descriptor descriptors[];
};

static inline void
loongvk_descriptor_set_lock(struct loongvk_descriptor_set *set)
{
   if (set->layout->host_update_while_pending)
      simple_mtx_lock(&set->update_mutex);
}

static inline void
loongvk_descriptor_set_unlock(struct loongvk_descriptor_set *set)
{
   if (set->layout->host_update_while_pending)
      simple_mtx_unlock(&set->update_mutex);
}

static inline bool
loongvk_descriptor_layout_has_variable_count(
   const struct loongvk_descriptor_set_layout *layout)
{
   return layout->variable_descriptor_binding < layout->binding_count &&
          (layout->binding[layout->variable_descriptor_binding].flags &
           VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT);
}

static inline uint32_t
loongvk_descriptor_set_binding_array_size(
   const struct loongvk_descriptor_set *set, uint32_t binding)
{
   const struct loongvk_descriptor_set_binding_layout *bind =
      &set->layout->binding[binding];
   /* Inline uniform blocks occupy one physical descriptor slot; their
    * variable count is a byte size, not an array length. */
   if (bind->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK)
      return 1;
   return (bind->flags & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT)
           ? set->variable_descriptor_count
            : bind->array_size;
}

static inline uint32_t
loongvk_descriptor_set_binding_inline_uniform_size(
   const struct loongvk_descriptor_set *set, uint32_t binding)
{
   const struct loongvk_descriptor_set_binding_layout *bind =
      &set->layout->binding[binding];
   assert(bind->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK);
   return (bind->flags & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT)
             ? set->variable_descriptor_count
             : bind->inline_uniform_size;
}

static inline uint32_t
loongvk_descriptor_set_inline_uniform_size(
   const struct loongvk_descriptor_set *set)
{
   uint32_t size = set->layout->inline_uniform_size;
   if (loongvk_descriptor_layout_has_variable_count(set->layout)) {
      const uint32_t binding = set->layout->variable_descriptor_binding;
      const struct loongvk_descriptor_set_binding_layout *bind =
         &set->layout->binding[binding];
      if (bind->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         assert(size >= bind->inline_uniform_size);
         size -= bind->inline_uniform_size;
         size += set->variable_descriptor_count;
      }
   }
   return size;
}

static inline uint32_t
loongvk_descriptor_set_physical_count(const struct loongvk_descriptor_set *set)
{
   uint32_t count = set->layout->descriptor_count;
   if (loongvk_descriptor_layout_has_variable_count(set->layout)) {
      const struct loongvk_descriptor_set_binding_layout *variable =
         &set->layout->binding[set->layout->variable_descriptor_binding];
      if (variable->type != VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         count -= (variable->array_size - set->variable_descriptor_count) *
                  variable->descriptor_stride;
      }
   }
   return count;
}

static inline uint32_t
loongvk_descriptor_set_type_count(const struct loongvk_descriptor_set *set,
                                  VkDescriptorType type)
{
   uint32_t count = set->layout->type_count[type];
   if (!loongvk_descriptor_layout_has_variable_count(set->layout))
      return count;

   const struct loongvk_descriptor_set_binding_layout *variable =
      &set->layout->binding[set->layout->variable_descriptor_binding];
   if (variable->type == type) {
      assert(variable->array_size >= set->variable_descriptor_count);
      count -= variable->array_size - set->variable_descriptor_count;
   }
   return count;
}

static inline uint8_t *
loongvk_descriptor_set_inline_uniform_data(struct loongvk_descriptor_set *set)
{
   return (uint8_t *)&set->descriptors[set->layout->descriptor_count];
}

static inline const uint8_t *
loongvk_descriptor_set_inline_uniform_data_const(
   const struct loongvk_descriptor_set *set)
{
   return (const uint8_t *)&set->descriptors[set->layout->descriptor_count];
}

VK_DEFINE_NONDISP_HANDLE_CASTS(loongvk_descriptor_set, base, VkDescriptorSet,
                               VK_OBJECT_TYPE_DESCRIPTOR_SET)

static inline struct loongvk_instance *
loongvk_physical_device_instance(struct loongvk_physical_device *pdev)
{
   return container_of(pdev->vk.instance, struct loongvk_instance, vk);
}

static inline struct loongvk_physical_device *
loongvk_device_physical(struct loongvk_device *device)
{
   return container_of(device->vk.physical, struct loongvk_physical_device,
                       vk);
}

VkResult loongvk_create_drm_physical_device(
   struct vk_instance *instance, struct _drmDevice *drm_device,
   struct vk_physical_device **pdev_out);
void loongvk_physical_device_destroy(struct vk_physical_device *vk_pdev);

VkResult loongvk_wsi_init(struct loongvk_physical_device *pdev);
void loongvk_wsi_finish(struct loongvk_physical_device *pdev);

uint64_t loongvk_resource_alignment(struct loongvk_device *device);

/* Graphics (vertex-stage) spill scratch: the device segment the compute
 * dispatch already grows and retires, sized per draw here.  A vertex shader
 * has no workgroup to size a private segment by, so its spill slots live in
 * this buffer, addressed by vertex and instance id (LCO_ABI_VS_SCRATCH_*). */
uint64_t loongvk_graphics_scratch_ensure(struct loongvk_device *device,
                                        uint64_t bytes);

/*
 * Alignment a created image must satisfy.
 *
 * loongvk_resource_alignment() is the allocator's own granularity and is what
 * the driver reports for buffers.  Images additionally carry a backing size
 * rounded to a larger boundary when they are cube-compatible or 4x
 * multisample, and the 4x surface addressing is expressed in 0x2000-byte
 * planes relative to the image base.  Reporting only the allocator granularity
 * lets a caller place such an image at an offset the 4x write path cannot
 * address, so the layout and the reported VkMemoryRequirements must both use
 * this rule.
 */
static inline uint64_t
loongvk_image_memory_alignment(uint64_t flags, VkSampleCountFlagBits samples,
                               uint64_t resource_alignment)
{
   const uint64_t surface_minimum =
      ((flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) ||
       samples == VK_SAMPLE_COUNT_4_BIT)
         ? (uint64_t)16 * 1024
         : 0;
   return resource_alignment > surface_minimum ? resource_alignment
                                                : surface_minimum;
}

/*
 * Pack one buffer descriptor (UBO/SSBO, plain or dynamic) into a hardware
 * slot, resolving a null binding to a zero-size descriptor.  Shared with the
 * compute descriptor root so both stages pack a binding identically; defined in
 * loongvk_submit.c.
 */
bool loongvk_pack_buffer_descriptor(uint32_t *dst,
                                    const struct loongvk_descriptor *descriptor,
                                    uint32_t dynamic_offset,
                                    uint64_t null_address,
                                    uint32_t null_size);

/*
 * Pack one API storage-image descriptor into the four consecutive buffer
 * descriptors of its root tuple (backing store, width, height, row pitch), all
 * within the single 64-byte slot the binding owns.  Shared with the compute
 * descriptor root so both paths produce byte-identical slots: the compiler's
 * storage-image lowering reads width/height at +0x10/+0x20 of the handle
 * (LOONGVK_STORAGE_IMAGE_WIDTH_OFFSET/HEIGHT_OFFSET), which only line up if the
 * tuple is packed by this one function.  `bo_out` may be NULL when the caller
 * keeps no per-submit residency list.  Defined in loongvk_submit.c.
 */
bool loongvk_pack_storage_image_descriptors(
   uint32_t *dst, const struct loongvk_descriptor *descriptor,
   struct loong_bo **bo_out);

/*
 * Pack one sampled-image / input-attachment descriptor into a 64-byte root
 * slot.  view_index selects a multiview layer (always 0 in compute).  A null
 * view is packed as a zero-extent descriptor pointing at null_address so the
 * robust fetch mask rejects every lane.  Defined in loongvk_submit.c.
 */
bool loongvk_pack_image_descriptor(uint32_t *dst,
                                   const struct loongvk_descriptor *descriptor,
                                   uint32_t view_index, uint64_t null_address);

/*
 * Pack one uniform/storage texel-buffer descriptor.  bo_out receives the
 * backing BO for a caller that keeps a residency list, and may be NULL.
 * Defined in loongvk_submit.c.
 */
bool loongvk_pack_texel_buffer_descriptor(
   const struct loongvk_device *device, uint32_t *dst,
   const struct loongvk_descriptor *descriptor, struct loong_bo **bo_out);

/*
 * Drop this logical device's reference to the shared CPIPE user compute queue.
 * The queue itself is owned by the physical device and is NOT destroyed here:
 * a VkDevice is created and destroyed per test case, and creating, destroying
 * and re-binding the VMID of the queue once per VkDevice is the window in which
 * the CPIPE ring faults.  A no-op when no dispatch ever ran.
 * Defined in loongvk_compute.c.
 */
bool loongvk_cs_queue_finish(struct loongvk_device *device);

/*
 * Destroy the physical device's compute queue if it still exists.  Called from
 * loongvk_physical_device_destroy() *before* pdev->ws is destroyed, because
 * the queue's ring/staging BOs belong to that winsys.  Defined in
 * loongvk_compute.c.
 */
void loongvk_cs_queue_finish_physical(struct loongvk_physical_device *pdev);
bool loongvk_cs_scratch_finish(struct loongvk_device *device);
bool loongvk_memory_allocation_size(
   const struct loongvk_physical_device *pdev, uint32_t memory_type_index,
   uint64_t requested_size, uint64_t alignment, uint64_t *allocation_size);
uint32_t loongvk_format_size(VkFormat format);
uint32_t loongvk_format_storage_size(VkFormat format);
bool loongvk_get_format_info(VkFormat format, struct loongvk_format_info *info);
bool loongvk_format_uses_tile2_render(VkFormat format);
bool loongvk_format_supports_4x_msaa(VkFormat format);
VkFormatFeatureFlags2 loongvk_format_features(VkFormat format,
                                              VkImageTiling tiling);
bool loongvk_get_texel_buffer_info(VkFormat format, uint32_t *block_size,
                                   uint8_t *data_format,
                                   uint8_t *number_format,
                                   uint8_t swizzle[4]);
bool loongvk_storage_texel_buffer_format(VkFormat format);
bool loongvk_get_vertex_format_info(
   VkFormat format, struct loong_buffer_descriptor *descriptor,
   uint8_t *component_count);
bool loongvk_lower_shader_descriptors_ex(
   nir_shader *nir, const struct vk_shader_compile_info *info, char *error,
   size_t error_size, bool *lod_const_valid, uint32_t *lod_const_max);

/* Convenience form for callers that do not want the constant-LOD accounting;
 * see struct loongvk_shader.lod_const_valid. */
static inline bool
loongvk_lower_shader_descriptors(
   nir_shader *nir, const struct vk_shader_compile_info *info, char *error,
   size_t error_size)
{
   return loongvk_lower_shader_descriptors_ex(nir, info, error, error_size,
                                              NULL, NULL);
}
bool loongvk_get_image_descriptor(const struct loongvk_image_view *view,
                                  struct loong_image_descriptor *descriptor);
bool loongvk_get_image_plane_descriptor(
   const struct loongvk_image_view *view, uint32_t plane,
   struct loong_image_descriptor *descriptor);
bool loongvk_get_input_attachment_descriptor(
   const struct loongvk_image_view *view, uint32_t view_index,
   struct loong_image_descriptor *descriptor);
bool loongvk_get_storage_texel_buffer_descriptor(
   const struct loongvk_buffer_view *view,
   struct loong_buffer_descriptor *descriptor);
bool loongvk_storage_image_format(VkFormat format);
bool loongvk_get_storage_image_descriptors(
   const struct loongvk_image_view *view,
   struct loong_buffer_descriptor descriptors[4]);
bool loongvk_image_layout_init(const VkImageCreateInfo *info,
                               uint64_t resource_alignment,
                               struct loongvk_image *image);
bool loongvk_ycbcr_format_supported(VkFormat format);
bool loongvk_format_is_software_packed_color(VkFormat format);
bool loongvk_pack_software_packed_color(VkFormat format, const void *source,
                                        void *destination);
bool loongvk_unpack_software_packed_color(VkFormat format, const void *source,
                                          void *destination);
bool loongvk_pack_color(VkFormat format, const VkClearColorValue *color,
                        uint32_t *packed);
bool loongvk_pack_clear_color(VkFormat format,
                              const VkClearColorValue *color, void *packed,
                              size_t packed_capacity,
                              uint32_t *packed_size);
bool loongvk_pack_depth(VkFormat format, float depth, uint32_t *packed);
bool loongvk_merge_d24s8_clear(uint32_t old_value, uint32_t clear_value,
                               VkImageAspectFlags aspects,
                               uint32_t *merged);
bool loongvk_image_pixel_offset(const struct loongvk_image *image,
                                uint32_t x, uint32_t y, uint64_t *offset);
bool loongvk_image_subresource_offset(const struct loongvk_image *image,
                                      uint32_t mip_level,
                                      uint32_t array_layer, uint32_t x,
                                      uint32_t y, uint64_t *offset);
bool loongvk_bc_copy_layout_init(const struct loongvk_image *src,
                                 const struct loongvk_image *dst,
                                 const VkImageCopy2 *region,
                                 struct loongvk_bc_copy_layout *layout);
VkResult loongvk_execute_bc_copy_image(
   const struct loongvk_image *src, const struct loongvk_image *dst,
   uint8_t *src_base, uint8_t *dst_base, const VkImageCopy2 *region,
   const struct loongvk_bc_copy_layout *layout);
bool loongvk_image_layer_offset(const struct loongvk_image *image,
                                uint32_t mip_level, uint32_t array_layer,
                                uint64_t *offset);
uint32_t loongvk_d16_to_z24(uint16_t value);
uint16_t loongvk_z24_to_d16(uint32_t value);
/* The lowering's storage-format gate: TRUE when the pipe format can be used
 * for storage (image or texel buffer) accesses.  Kept in sync with the
 * Vulkan-side storage lists (loongvk_storage_image_format,
 * loongvk_storage_texel_buffer_format). */
bool loongvk_storage_pipe_format(enum pipe_format format);
bool loongvk_resolve_combine_words(VkResolveModeFlagBits mode, VkFormat format,
                                   bool stencil_aspect,
                                   const uint32_t src[4], uint32_t *dst);
/* The depth/stencil resolve modes beyond SAMPLE_ZERO (MIN/MAX/AVERAGE) are
 * implemented for the formats this driver accepts.  LOONGVK_NO_DSR_MODES=1
 * restricts the advertisement and the resolve gates to SAMPLE_ZERO. */
static inline bool
loongvk_dsr_modes_enabled(void)
{
   return getenv("LOONGVK_NO_DSR_MODES") == NULL;
}
bool loongvk_4x_depth_word_offset(uint32_t x, uint32_t y,
                                  uint32_t sample, uint64_t *offset);
VkResult loongvk_meta_init(struct loongvk_device *device);
void loongvk_meta_finish(struct loongvk_device *device);
VkResult loongvk_meta_clear_depth(
   struct loongvk_device *device,
   const struct loongvk_rendering_state *rendering);
VkResult loongvk_meta_clear_color(
   struct loongvk_device *device,
   const struct loongvk_rendering_state *rendering);
VkResult loongvk_meta_clear_color_image(
   struct loongvk_device *device, struct loongvk_image *image,
   uint32_t mip_level, uint32_t base_array_layer, uint32_t layer_count,
   const VkRect2D *rect, const VkClearColorValue *color);
VkResult loongvk_meta_resolve_image(
   struct loongvk_device *device, const struct loongvk_command *command);
VkResult loongvk_resource_bind(struct loongvk_device *device,
                               struct loongvk_resource_binding *binding,
                               struct loongvk_device_memory *memory,
                               uint64_t memory_offset, uint64_t size);
void loongvk_resource_unbind(struct loongvk_device *device,
                             struct loongvk_resource_binding *binding);
VkResult loongvk_resource_map(
   struct loongvk_device *device,
   const struct loongvk_resource_binding *binding,
   struct loongvk_cpu_map *map);
void loongvk_resource_unmap(
   struct loongvk_device *device,
   const struct loongvk_resource_binding *binding,
   struct loongvk_cpu_map *map);
VkResult loongvk_execute_commands(struct loongvk_device *device,
                                  struct loongvk_cmd_buffer *cmd,
                                  bool synchronous);
VkResult loongvk_execute_begin_rendering(
   struct loongvk_device *device,
   const struct loongvk_rendering_state *rendering);
VkResult loongvk_execute_draw(struct loongvk_device *device,
                              const struct loongvk_draw_command *draw);
VkResult loongvk_execute_draw_with_query(
   struct loongvk_device *device, const struct loongvk_draw_command *draw,
   struct loongvk_query_execution *query);
VkResult loongvk_execute_indirect_draw(
   struct loongvk_device *device,
   const struct loongvk_command *command,
   struct loongvk_query_execution *query);
VkResult loongvk_count_indirect_draw_submissions(
   struct loongvk_device *device, const struct loongvk_command *command,
   uint64_t *submission_count);
VkResult loongvk_count_draw_submissions(
   struct loongvk_device *device, const struct loongvk_draw_command *draw,
   uint64_t *submission_count);
/* Batch limit for the geometry stage's SIO1 ring; 0 means "do not split".
 * Shared by the record-time split and the indirect submit-time split. */
uint32_t loongvk_draw_split_limit(unsigned topology,
                                  bool has_geometry_shader,
                                  uint32_t instance_count, bool indexed);
bool loongvk_split_restart_indices(
   VkIndexType index_type, const void *indices, uint32_t index_count,
   uint32_t restart_index, uint32_t first_index,
   struct loongvk_restart_segment *segments, uint32_t segment_capacity,
   uint32_t *segment_count);
void loongvk_widen_indices_u8(const uint8_t *src, uint32_t count,
                              uint16_t *dst);
VkResult loongvk_execute_dispatch(
   struct loongvk_device *device,
   const struct loongvk_dispatch_command *dispatch,
   struct loongvk_query_execution *query);
VkResult loongvk_execute_pipeline_barrier(
   struct loongvk_device *device,
   const struct loongvk_pipeline_barrier_command *barrier);
VkResult loongvk_execute_dispatch_indirect(
   struct loongvk_device *device,
   const struct loongvk_dispatch_indirect_command *dispatch,
   struct loongvk_query_execution *query);
VkResult loongvk_execute_event_wait(struct loongvk_device *device,
                                    struct loongvk_event *event);
VkResult loongvk_execute_query_command(struct loongvk_device *device,
                                       const struct loongvk_command *command,
                                       struct loongvk_query_execution *query,
                                       uint64_t submission_count);
VkResult loongvk_submit_gfx_words(struct loongvk_device *device,
                                  const uint32_t *words, uint32_t word_count,
                                  struct loong_bo *const *bos,
                                  uint32_t bo_count);
VkResult loongvk_begin_gfx_batch(
   struct loongvk_device *device,
   const struct loong_cs_syncobj *wait_syncobjs, uint32_t wait_syncobj_count,
   bool synchronous);
VkResult loongvk_flush_gfx_batch(struct loongvk_device *device);
VkResult loongvk_end_gfx_batch(
   struct loongvk_device *device,
   const struct loong_cs_syncobj *signal_syncobjs,
   uint32_t signal_syncobj_count);
bool loongvk_gfx_batch_has_pending_work(struct loongvk_device *device);
bool loongvk_cmd_buffer_can_submit_gfx_async(
   const struct loongvk_cmd_buffer *cmd);
bool loongvk_conditional_rendering_visible(uint32_t predicate,
                                           bool inverted);
VkResult loongvk_evaluate_conditional_rendering(
   struct loongvk_device *device,
   const struct loongvk_conditional_rendering_state *conditional,
   bool *visible);
VkResult loongvk_wait_gfx_submissions(struct loongvk_device *device);
bool loongvk_gfx_batch_has_work(struct loongvk_device *device);
bool loongvk_query_result_span(uint32_t query_count, uint64_t stride,
                               VkQueryResultFlags flags, uint64_t *span);
bool loongvk_query_result_span_for_pool(
   const struct loongvk_query_pool *pool, uint32_t query_count,
   uint64_t stride, VkQueryResultFlags flags, uint64_t *span);
bool loongvk_vertex_instance_offset(uint32_t first_instance,
                                    uint32_t instance_id, uint32_t divisor,
                                    uint32_t stride, uint64_t available_size,
                                    uint64_t *offset);
void loongvk_write_query_result(void *dst, VkQueryResultFlags flags,
                                bool available, uint64_t value);
void loongvk_write_query_results(
   void *dst, VkQueryResultFlags flags, bool available,
   VkQueryPipelineStatisticFlags statistics, const uint64_t values[11]);
void loongvk_query_add_draw_stats(
   struct loongvk_query_execution *query,
   const struct loongvk_draw_command *draw);
void loongvk_query_add_dispatch_stats(
   struct loongvk_query_execution *query,
   const struct loongvk_dispatch_command *dispatch);
/* Embed/emit an LG200 query bracket with an explicit counter selector (the
 * high 24 bits of the begin/end opcode; see loongvk_query_hw_kind). */
bool loongvk_embed_query(uint32_t *ib, size_t capacity, size_t *ib_dwords,
                         bool begin, bool end, uint64_t address,
                         uint32_t selector);
uint32_t loongvk_pack_empty_query(uint64_t address, uint32_t selector,
                                  uint32_t packet[5]);

/* Convenience form: the covered-sample (occlusion) selector. */
static inline bool
loongvk_embed_occlusion_query(uint32_t *ib, size_t capacity,
                              size_t *ib_dwords, bool begin, bool end,
                              uint64_t address)
{
   return loongvk_embed_query(ib, capacity, ib_dwords, begin, end, address,
                              LOONGVK_QUERY_SELECTOR_SAMPLES);
}

static inline uint32_t
loongvk_pack_empty_occlusion_query(uint64_t address, uint32_t packet[5])
{
   return loongvk_pack_empty_query(address, LOONGVK_QUERY_SELECTOR_SAMPLES,
                                   packet);
}
bool loongvk_count_indirect_query_submissions(bool indexed,
                                              const void *commands,
                                              uint32_t draw_count,
                                              uint32_t stride,
                                              uint64_t *submission_count);
bool loongvk_indirect_draw_span(bool indexed, uint32_t draw_count,
                                uint32_t stride, uint64_t *span);
void loongvk_get_draw_params(const struct loongvk_draw_command *draw,
                             uint32_t params[LCO_ABI_DRAW_PARAMS_SIZE /
                                             sizeof(uint32_t)]);
bool loongvk_resource_root_layout(
   const struct loongvk_draw_command *draw,
   uint64_t set_offsets[LOONGVK_MAX_DESCRIPTOR_SETS], uint64_t *size);
bool loongvk_build_fixed_function_state(
   const struct loongvk_draw_command *draw,
   struct loong_depth_stencil_hw_state *depth_stencil,
   struct loong_blend_hw_state *blend);
bool loongvk_pack_sampler_descriptor_capped(
   uint32_t dst[LOONG_SAMPLER_DESCRIPTOR_DWORDS],
   const struct loongvk_descriptor *descriptor,
   bool border_resident, float max_lod_cap);

/* Convenience form: no constant-LOD cap. */
static inline bool
loongvk_pack_sampler_descriptor(
   uint32_t dst[LOONG_SAMPLER_DESCRIPTOR_DWORDS],
   const struct loongvk_descriptor *descriptor, bool border_resident)
{
   return loongvk_pack_sampler_descriptor_capped(dst, descriptor,
                                                 border_resident, -1.0f);
}
bool loongvk_draw_uses_border(const struct loongvk_draw_command *draw);
bool loongvk_border_table_init(struct loongvk_device *device);
void loongvk_border_table_release(struct loongvk_device *device);
/* data_format/number_format are the LG200 image format the sampler will read
 * (the carrier for a cpu-decompressed view), because the entry must hold the
 * texel in that format; pass zero when no image format is known and the
 * packer falls back to an 8-bit UNORM texel. */
void loongvk_border_table_write_color(struct loongvk_device *device,
                                      uint8_t data_format,
                                      uint8_t number_format,
                                      const float color[4]);
/* LG200 image format of the image a sampler descriptor reads, or false when
 * the descriptor has no live image (a bare SAMPLER binding, a null view). */
bool loongvk_border_image_format(const struct loongvk_descriptor *descriptor,
                                 uint8_t *data_format, uint8_t *number_format);
bool loongvk_border_color_value(VkBorderColor color, float out[4]);
bool loongvk_submit_finish_device(struct loongvk_device *device);
bool loongvk_cmd_resolve_image(struct loongvk_cmd_buffer *cmd,
                               struct loongvk_image *src,
                               struct loongvk_image *dst,
                               const VkImageResolve2 *region,
                               VkResolveModeFlagBits mode,
                               bool require_transfer_usage);
bool loongvk_resolve_region_valid(const struct loongvk_image *src,
                                  const struct loongvk_image *dst,
                                  const VkImageResolve2 *region,
                                  VkResolveModeFlagBits mode,
                                  bool require_transfer_usage);
struct loongvk_command *
loongvk_cmd_alloc(struct loongvk_cmd_buffer *cmd,
                  enum loongvk_command_type type);
struct loongvk_command *
loongvk_cmd_alloc_size(struct loongvk_cmd_buffer *cmd,
                       enum loongvk_command_type type, size_t extra_size);

/* Clip and clamp are independent with VK_EXT_depth_clip_enable.  The legacy
 * NOT_CLAMP state retains the core inverse relationship; an explicit clip
 * value controls clipping while depthClampEnable alone controls clamping. */
static inline bool
loongvk_depth_clip_active(const struct vk_rasterization_state *rs)
{
   if (!rs)
      return true;
   switch (rs->depth_clip_enable) {
   case VK_MESA_DEPTH_CLIP_ENABLE_TRUE:      return true;
   case VK_MESA_DEPTH_CLIP_ENABLE_FALSE:     return false;
   case VK_MESA_DEPTH_CLIP_ENABLE_NOT_CLAMP: return !rs->depth_clamp_enable;
   }
   return true;
}

static inline bool
loongvk_depth_clamp_near_effective(const struct vk_rasterization_state *rs)
{
   if (!rs)
      return false;
   switch (rs->depth_clip_enable) {
   case VK_MESA_DEPTH_CLIP_ENABLE_TRUE:      return false;
   case VK_MESA_DEPTH_CLIP_ENABLE_FALSE:     return rs->depth_clamp_enable;
   case VK_MESA_DEPTH_CLIP_ENABLE_NOT_CLAMP: return rs->depth_clamp_enable;
   }
   return false;
}

static inline bool
loongvk_depth_clamp_far_effective(const struct vk_rasterization_state *rs)
{
   if (!rs)
      return false;
   switch (rs->depth_clip_enable) {
   case VK_MESA_DEPTH_CLIP_ENABLE_TRUE:      return false;
   /* LG200's native far clip has no separate disable bit.  Its far-clamp
    * control keeps the primitive but clamps the depth when Vulkan
    * depthClampEnable is false, so VK_EXT_depth_clip_enable remains
    * unadvertised until a software depth-write fallback exists. */
   case VK_MESA_DEPTH_CLIP_ENABLE_FALSE:     return true;
   case VK_MESA_DEPTH_CLIP_ENABLE_NOT_CLAMP: return rs->depth_clamp_enable;
   }
   return false;
}

bool
loongvk_view_format_compatible(const struct loongvk_image *image,
                               VkFormat view_format);

/* One mapping from the compiler's structured status to the Vulkan result, so
 * every pipeline-creation path reports an unsupported shader as
 * VK_ERROR_FEATURE_NOT_PRESENT (a capability answer) and only a true
 * allocation failure as VK_ERROR_OUT_OF_HOST_MEMORY. */
static inline VkResult
loongvk_lco_status_result(enum lco_status status)
{
   switch (status) {
   case LCO_SUCCESS:
      return VK_SUCCESS;
   case LCO_ERROR_OUT_OF_MEMORY:
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   case LCO_ERROR_UNSUPPORTED:
      return VK_ERROR_FEATURE_NOT_PRESENT;
   case LCO_ERROR_UNENCODABLE:
   case LCO_ERROR_INVALID_ARGUMENT:
   case LCO_ERROR_INVALID_IR:
      return VK_ERROR_UNKNOWN;
   }
   return VK_ERROR_UNKNOWN;
}

#endif
