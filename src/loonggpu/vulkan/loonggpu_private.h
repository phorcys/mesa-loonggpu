/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */
#ifndef LOONGGPU_PRIVATE_H
#define LOONGGPU_PRIVATE_H

#include <drm.h>
#include <errno.h>
#include <pthread.h>

#include "util/blend.h"

#include "loong_pipeline_abi.h"
#include <xf86drm.h>

#include "vulkan/vulkan.h"

#include "vk_device.h"
#include "vk_device_memory.h"
#include "vk_image.h"
#include "vk_format.h"
#include "vk_ycbcr_conversion.h"
#include "vk_descriptor_set_layout.h"
#include "vk_pipeline_layout.h"
#include "vk_command_buffer.h"
#include "vk_command_pool.h"
#include "vk_instance.h"
#include "vk_log.h"
#include "vk_physical_device.h"
#include "vk_queue.h"
#include "vk_drm_syncobj.h"
#include "vk_semaphore.h"
#include "vk_fence.h"
#include "vulkan/wsi/wsi_common.h"

#include "loong_cmd.h"
#include "loong_descriptor.h"
#include "lco_compile.h"
#include "lco_abi.h"
#include "loonggpu_format.h"
#include "loonggpu_mcs.h"
#include "loonggpu_shader.h"
#include "util/bitset.h"
#include "util/simple_mtx.h"
#include "loonggpu_sync.h"
#include "loonggpu_vk_device.h"
#include "loonggpu_winsys.h"

struct loonggpu_instance {
   struct vk_instance vk;
};

VK_DEFINE_HANDLE_CASTS(loonggpu_instance, vk.base, VkInstance,
                       VK_OBJECT_TYPE_INSTANCE)

uint32_t loonggpu_api_version(void);

struct loonggpu_physical_device {
   struct vk_physical_device vk;
   struct wsi_device wsi;
   int render_fd;
   struct loonggpu_drm_info info;
   const struct loonggpu_sparse_backend *sparse;
   VkQueueFamilyProperties queue_family;
   /* VK_KHR_display: the connectors enumerated once and kept alive for as long
    * as the application holds the handles. */
   struct loonggpu_display **displays;
   uint32_t display_count;
   /* Primary DRM node for display queries (a render node cannot enumerate
    * connectors); -1 until opened, and closed on device teardown when owned. */
   int display_fd;
   bool display_fd_owned;
   struct vk_sync_type drm_sync_type;
   const struct vk_sync_type *sync_types[2];
   struct vk_sync_type drm_sync_type_base;
};

VK_DEFINE_HANDLE_CASTS(loonggpu_physical_device, vk.base, VkPhysicalDevice,
                       VK_OBJECT_TYPE_PHYSICAL_DEVICE)

static inline struct loonggpu_instance *
loonggpu_physical_device_instance(struct loonggpu_physical_device *pdev)
{
   return container_of(pdev->vk.instance, struct loonggpu_instance, vk);
}

struct loonggpu_shader {
   struct vk_object_base base;
   uint32_t *spirv;
   size_t spirv_size;
};

VK_DEFINE_HANDLE_CASTS(loonggpu_shader, base, VkShaderModule,
                       VK_OBJECT_TYPE_SHADER_MODULE)

#define LOONGGPU_DESCRIPTOR_SETS 4
#define LOONGGPU_DYNAMIC_DESCRIPTORS 16
#define LOONGGPU_MAX_INLINE_BLOCK_SIZE 256
#define LOONGGPU_MAX_INLINE_BLOCKS 4

/* Value metadata survives application layout handle destruction and command
 * snapshot copies. Prefix N includes push ranges and set definitions 0..N. */
struct loonggpu_layout_key {
   uint32_t set_count;
   blake3_hash prefixes[LOONGGPU_DESCRIPTOR_SETS];
};

struct loonggpu_sampler_record {
   uint32_t sparse_state;
   uint32_t words[4];
   uint32_t max_taps;
   bool same_filter;
   bool non_seamless_cube;
};

struct loonggpu_descriptor_set_layout {
   struct vk_descriptor_set_layout vk;
   BITSET_WORD *immutable_mask;
   uint32_t slot_count, sparse_slots;
   uint32_t inline_bytes, inline_bindings;
   bool variable_count;
   struct loonggpu_sampler_record *immutable_samplers;
   uint32_t binding_count;
   struct loonggpu_descriptor_binding *bindings;
};

VK_DEFINE_HANDLE_CASTS(loonggpu_descriptor_set_layout, vk.base,
                       VkDescriptorSetLayout, VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT)

struct loonggpu_pipeline_layout {
   struct vk_pipeline_layout vk;
   struct loonggpu_layout_key key;
};

VK_DEFINE_HANDLE_CASTS(loonggpu_pipeline_layout, vk.base, VkPipelineLayout,
                       VK_OBJECT_TYPE_PIPELINE_LAYOUT)

/* Buffer descriptors retain the exact mapping identity and the bounds used
 * for dynamic offsets. The application may destroy an unused array element
 * before a partially bound set is submitted. */
struct loonggpu_descriptor_buffer {
   uint64_t va, token, size;
   uint64_t residency_va, residency_token, residency_gpu_va;
   uint32_t residency_bytes, texel_bytes;
};

struct loonggpu_descriptor_write {
   uint32_t binding;
   uint32_t slot;
   VkDescriptorType type;
   bool dynamic, partially_bound, update_unused;
   uint32_t count;
   /* Per-element state: arrays carry one descriptor per element and each
    * element takes its own dynamic offset. */
   struct loong_buffer_descriptor *elements;
   struct loonggpu_descriptor_buffer *element_buffers;
   uint64_t *element_offsets;
   uint64_t *element_ranges;
};

struct loonggpu_descriptor_pool;

/* One recorded image/sampler descriptor write, kept until draw time because
 * Vulkan allows updating a descriptor before binding the image it names; the
 * hardware table can only be packed once the image has memory. */
struct loonggpu_descriptor_image_write {
   bool used, partially_bound, update_unused;
   struct list_head view_link;
   VkDescriptorType type;
   struct loonggpu_image_view *view;
   enum {
      LOONGGPU_SAMPLER_ABSENT,
      LOONGGPU_SAMPLER_PACKED,
      LOONGGPU_SAMPLER_INVALID,
   } sampler_state;
   struct loonggpu_sampler_record sampler;
};

struct loonggpu_descriptor_set {
   struct vk_object_base base;
   struct loonggpu_descriptor_pool *pool;
   struct loonggpu_descriptor_set_layout *layout;
   uint8_t *table;
   struct loonggpu_vk_bo *inline_data;
   struct loonggpu_descriptor_write *writes;
   uint32_t write_count;
   uint32_t slot_count, inline_bytes;
   uint64_t serial;
   uint32_t table_slot;
   /* One image/sampler record per allocated hardware slot. */
   struct loonggpu_descriptor_image_write *image_writes;

   /* Set when a recorded binding could not be encoded into its slot.  A zero
    * slot is not a harmless placeholder: the shader reads it as a descriptor
    * with a zero address and the fetch faults, so the draw must be refused
    * rather than run with a table the client did not describe. */
   bool pack_failed;
};

VK_DEFINE_HANDLE_CASTS(loonggpu_descriptor_set, base, VkDescriptorSet,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET)

#define LOONGGPU_MAX_PUSH_DESCRIPTORS 32

struct loonggpu_descriptor_pool {
   struct vk_object_base base;
   struct loonggpu_descriptor_pool *next_push_pool;
   VkDescriptorPoolCreateFlags flags;
   uint32_t table_stride;
   VkAllocationCallbacks alloc;
   uint64_t capacity[11], used[11];
   uint64_t inline_bytes_available;
   uint32_t inline_bindings_available;
   uint32_t max_sets;
   uint32_t set_count;
   struct loonggpu_descriptor_set **sets;
   /* Pool reset invalidates every recorded binding. Individual frees keep
    * unrelated slots stable; each allocation also has a unique serial. */
   uint32_t generation;
   uint64_t next_serial;
   /* Host staging for the per-submission descriptor tables. */
   void *table_map;

   /* A mapped scratch page every null image descriptor points at.  An empty or
    * unencodable slot must name memory the engine can fetch from: with a zero
    * address a shader that samples it fetches VA 0, which is the kind of fetch
    * that leaves the pipe retrying instead of finishing the draw. */
   struct loonggpu_vk_bo *null_page;
};

VK_DEFINE_HANDLE_CASTS(loonggpu_descriptor_pool, base, VkDescriptorPool,
                       VK_OBJECT_TYPE_DESCRIPTOR_POOL)

struct loonggpu_recorded_draw;
uint64_t loonggpu_clip_strip_records(const struct loonggpu_recorded_draw *draw,
                                    const uint32_t *stream, unsigned vertices,
                                    uint32_t *output, uint64_t *generated, uint64_t *clipped);
VkResult loonggpu_count_vs_clip_records(const uint32_t *stream, const void *indices,
                                        const struct loonggpu_recorded_draw *draw,
                                        const struct lco_shader_info *vs);
uint64_t loonggpu_count_gs_clip_records(const uint32_t *stream, unsigned invocations,
                                        const struct lco_shader_info *gs, bool depth_clip_disable, bool negative_one_to_one);

struct loonggpu_geometry_stage {
   uint16_t strip_stride, strip_vertices;
   const struct loonggpu_clip_layout *clip_layout;
   const struct loonggpu_xfb_layout *xfb;
   struct loonggpu_vk_compute_pipeline *strip_capture, *strip_vs;
   struct lco_binary strip_capture_binary, strip_vs_binary;
   bool broadcast_flat_outputs;
   /* Without a GS the program stores its VS capture variant here. */
   struct loonggpu_vk_compute_pipeline *clip_shader;
   struct lco_binary clip_binary;
   struct loonggpu_vk_compute_pipeline *shader;
   struct lco_binary binary;
};

#define LOONGGPU_MAX_COLOR_ATTACHMENTS 4
enum loonggpu_dynamic_program_state {
   LOONGGPU_ALPHA_TO_COVERAGE = 1,
   LOONGGPU_ALPHA_TO_ONE = 2,
   LOONGGPU_DEPTH_CLIP_DISABLE = 4,
   LOONGGPU_FOUR_SAMPLES = 8,
   LOONGGPU_PARTIAL_SAMPLE_MASK = 16,
   LOONGGPU_NEGATIVE_ONE_TO_ONE = 32,
   LOONGGPU_PRIMITIVE_DEPTH_BIAS = 64,
};

#define LOONGGPU_LOGIC_VARIANT (1u << LOONGGPU_MAX_COLOR_ATTACHMENTS)

struct loonggpu_pipeline {
   struct vk_object_base base;
   uint8_t dynamic_program_mask;
   bool reads_sample_mask;
   uint32_t static_sample_mask;
   /* Index zero uses the base program with all dynamic program states off. */
   struct loonggpu_pipeline *program_variants[LOONGGPU_PRIMITIVE_DEPTH_BIAS * 2];
   struct loonggpu_pipeline *point_variants[2]; /* Indexed by provoking_vertex_last. */
   /* Nonzero blend masks index programmable exports. Logic operations may
    * need a separate export layout when integer and float targets coexist. */
   struct loonggpu_pipeline *color_variants[LOONGGPU_LOGIC_VARIANT + 1];
   uint8_t blend_variant_mask;
   struct loonggpu_shader *shader;
   struct loonggpu_vk_compute_pipeline *compute;
   struct vk_pipeline_cache_object *program;
   struct loonggpu_vk_compute_pipeline *vs;
   struct loonggpu_vk_compute_pipeline *fs;
   uint16_t api_gs_invocations;
   struct loonggpu_geometry_stage geometry;
   struct loonggpu_geometry_stage alternate_geometry;
   struct vk_pipeline_cache_object *alternate_program;
   struct lco_shader_info vs_info;
   struct lco_shader_info fs_info;
   bool dual_source_color, storage_depth_export;
   bool sample_shading;
   /* The compiled stages themselves: the graphics ABI builder consumes an
    * lco_binary, so the pipeline keeps the code, not just its metadata. */
   struct lco_binary vs_binary;
   struct lco_binary fs_binary;
   struct loonggpu_vk_compute_pipeline *depth_only_fs;
   struct lco_binary depth_only_binary;
   struct loonggpu_vk_compute_pipeline *outline_fs;
   struct lco_binary outline_binary;
   struct loonggpu_vk_compute_pipeline *query_fs;
   struct lco_binary query_fs_binary;
   struct loonggpu_vk_compute_pipeline *counted_fs[LOONGGPU_FS_VARIANT_COUNT];
   struct lco_binary counted_fs_binary[LOONGGPU_FS_VARIANT_COUNT];
   struct loonggpu_vk_compute_pipeline *query_vs;
   struct lco_binary query_vs_binary;
   struct loonggpu_vk_compute_pipeline *sample_fs;
   struct lco_binary sample_fs_binary;
   bool is_graphics;
   bool view_index_from_device_index;
   VkPrimitiveTopology topology;
   bool primitive_restart;
   /* Vertex input state, needed to pack the attribute descriptor table. */
   bool dynamic_vertex_stride;
   uint32_t vertex_binding_count;
   struct {
      uint32_t stride;
      uint32_t input_rate;
      uint32_t divisor;
   } vertex_bindings[LOONGGPU_VERTEX_BINDINGS];
   uint32_t attribute_count;
   VkVertexInputAttributeDescription attributes[32];
   struct loonggpu_layout_key layout_key;
   /* Static viewport/scissor from the create info; used when the application
    * did not enable the corresponding dynamic state. */
   bool has_static_viewport;
   VkViewport static_viewport;
   bool has_static_scissor;
   VkRect2D static_scissor;
   /* Depth/stencil state from the create info.  A pipeline without
    * pDepthStencilState has depth testing off, which is what a zeroed struct
    * here means. */
   bool depth_test_enable;
   bool depth_write_enable;
   /* Clipping selects the last pre-raster shader variant. The draw records
    * the independent clamp state for depth range programming. */
   bool depth_clamp_enable;
   bool depth_clip_disable;
   bool dynamic_depth_clamp;
   bool dynamic_depth_clamp_range;
   bool user_depth_clamp_range;
   VkDepthClampRangeEXT depth_clamp_range;
   bool dynamic_depth_clip;
   bool rasterizer_discard;
   bool dynamic_polygon_mode;
   bool negative_one_to_one;
   bool dynamic_provoking_vertex;
   enum LG200_FILL_MODE fill_mode;
   bool dynamic_line_width;
   float line_width;
   bool depth_bias_enable;
   bool dynamic_depth_bias;
   VkFormat depth_bias_format;
   VkDepthBiasRepresentationEXT depth_bias_representation;
   float depth_bias_constant_factor;
   float depth_bias_clamp;
   float depth_bias_slope_factor;
   bool depth_bounds_test_enable;
   VkCompareOp depth_compare_op;
   float depth_bounds_min;
   float depth_bounds_max;
   /* Stencil state, per face.  The hardware state block has one per face and
    * the driver was accepting the create info while packing all zeroes. */
   bool stencil_test_enable;
   bool dynamic_topology;
   bool dynamic_primitive_restart;
   bool dynamic_rasterizer_discard;
   bool dynamic_depth_bias_enable;
   bool dynamic_color_write_enable;
   bool dynamic_color_write_mask;
   bool dynamic_blend_enable;
   bool dynamic_blend_equation;
   bool dynamic_a2_equation;
   bool rounded_blend_alpha;
   bool dynamic_logic_op;
   bool dynamic_logic_op_enable;
   bool dynamic_depth_test, dynamic_depth_write, dynamic_depth_compare;
   bool dynamic_depth_bounds, dynamic_depth_bounds_test, dynamic_stencil_test, dynamic_stencil_op;
   bool dynamic_front_face;
   bool dynamic_cull_mode;
   bool front_ccw;
   bool provoking_vertex_last;
   VkCullModeFlags cull_mode;
   VkSampleCountFlagBits samples;
   bool dynamic_stencil_compare_mask;
   bool dynamic_stencil_write_mask;
   bool dynamic_stencil_reference;
   struct vk_stencil_test_face_state stencil_front, stencil_back;
   /* Colour blend state, one entry per render target.  The factors are kept
    * as pipe enums: that is what the shared LG200 blend ABI
    * (loong_pipeline_abi_build_blend) maps to the hardware fields. */
   uint32_t blend_rt_count;
   uint8_t blend_enables;
   struct loong_blend_rt_abi blend_rt[LOONG_MAX_RENDER_TARGETS];
   uint32_t blend_color_mask[LOONG_MAX_RENDER_TARGETS];
   uint8_t logic_float_targets;
   uint8_t blend_float_targets;
   bool logic_op_enable;
   VkLogicOp logic_op;
   float blend_constants[4];
   /* Which of the two the pipeline declared dynamic; a pipeline that declared
    * a state dynamic must not silently fall back to the static value. */
   bool dynamic_viewport;
   bool dynamic_scissor;
   bool dynamic_blend_constants;
   bool uses_render_pass;
   uint32_t subpass;
   uint32_t local_size[3];
   uint32_t api_workgroup_invocations;
   uint64_t sampled_slots;
   uint32_t push_constant_size;
};

VK_DEFINE_HANDLE_CASTS(loonggpu_pipeline, base, VkPipeline,
                       VK_OBJECT_TYPE_PIPELINE)

#define LOONGGPU_MAX_SAMPLER_LOD_BIAS 16.0f
#define LOONGGPU_MAX_LINE_WIDTH 16.0f

/* Event state is shared by the host and queue workers. Applications retain
 * event lifetime through execution, as for other recorded API objects. */
struct loonggpu_event {
   struct vk_object_base base;
   pthread_mutex_t mutex;
   pthread_cond_t changed;
   bool signaled;
};

VkResult loonggpu_event_write(struct vk_device *device,
                             struct loonggpu_event *event, bool signaled);
VkResult loonggpu_event_wait(struct vk_device *device,
                            struct loonggpu_event *event);

VK_DEFINE_HANDLE_CASTS(loonggpu_event, base, VkEvent, VK_OBJECT_TYPE_EVENT)

/* Ordinary pools reserve a fixed host table per set. Update-after-bind
 * pools allocate the host table with each set, using its allocated count.
 * GPU submissions pack the occupied spans consecutively in set order. */
#define LOONGGPU_DESCRIPTOR_TABLE_MAX_BYTES (LOONGGPU_DESCRIPTOR_SLOTS * LOONG_DESCRIPTOR_SLOT_SIZE)
#define LOONGGPU_GRAPHICS_TABLE_OFFSET (LOONGGPU_DESCRIPTOR_SETS * LCO_ABI_VK_DESCRIPTOR_POINTER_STRIDE)

struct loonggpu_descriptor_state {
   uint64_t unsampled_slots;
   /* Disturbed slots retain the disturbing layout identity even when their
    * descriptors are undefined. Pipeline binds do not modify this state. */
   struct loonggpu_layout_key layouts[LOONGGPU_DESCRIPTOR_SETS];
   struct loonggpu_descriptor_set *sets[LOONGGPU_DESCRIPTOR_SETS];
   struct loonggpu_descriptor_pool *pools[LOONGGPU_DESCRIPTOR_SETS];
   uint32_t generations[LOONGGPU_DESCRIPTOR_SETS];
   uint64_t serials[LOONGGPU_DESCRIPTOR_SETS];
   uint32_t slots[LOONGGPU_DESCRIPTOR_SETS];
   uint32_t dynamic_offsets[LOONGGPU_DESCRIPTOR_SETS][LOONGGPU_DYNAMIC_DESCRIPTORS];
   uint32_t dynamic_counts[LOONGGPU_DESCRIPTOR_SETS];
   uint32_t count;
};

#define LOONGGPU_MAX_PUSH_CONSTANTS LCO_ABI_PUSH_CONSTANT_MAX

enum loonggpu_push_stage {
   LOONGGPU_PUSH_VERTEX,
   LOONGGPU_PUSH_FRAGMENT,
   LOONGGPU_PUSH_GEOMETRY,
   LOONGGPU_PUSH_COMPUTE,
   LOONGGPU_PUSH_STAGE_COUNT,
};

struct loonggpu_push_constants {
   uint8_t data[LOONGGPU_MAX_PUSH_CONSTANTS];
   uint32_t size;
};

/* Submission slot capacity, independent of command-buffer recording length. */
#define LOONGGPU_GFX_BATCH_DRAWS 16
#define LOONGGPU_GFX_ARENA_SLOTS 32

/* Consecutive XDMA transfers share one EXEC.  The cap bounds the private
 * resource-view array (one staging plus at most two buffers per transfer). */
#define LOONGGPU_TRANSFER_GROUP_MAX 16

/*
 * One recorded draw.  The draw is built at submit time, so the state it uses
 * is snapshotted when it is recorded: the pipeline, the attachments of the
 * rendering scope it belongs to, its viewport/scissor and its vertex counts.
 * This is what makes several draws (and several scopes) in one command buffer
 * representable.
 */
struct loonggpu_vertex_binding {
   struct loonggpu_buffer *buffer;
   uint64_t offset;
   uint64_t size;
   uint32_t stride;
};

struct loonggpu_xfb_binding {
   struct loonggpu_buffer *buffer;
   uint64_t offset, size;
};

struct loonggpu_xfb_state {
   struct loonggpu_xfb_binding buffers[4];
   uint64_t primitives_written, primitives_needed;
   uint32_t cursor[4];
   bool active;
};

struct loonggpu_recorded_draw {
   struct loonggpu_xfb_state *xfb;
   struct loonggpu_pipeline *pipeline;
   struct loonggpu_image_view *colors[8];
   VkImageLayout color_layouts[8];
   struct loonggpu_vk_bo *logic_float_bo[LOONGGPU_MAX_COLOR_ATTACHMENTS];
   uint32_t color_count;
   bool occlusion_query_active;
   bool internal_draw;
   /* A clear recorded as a draw has to disappear inside a false conditional
    * rendering predicate; internal resolve draws still run there. */
   bool clear_draw;
   bool depth_clamp_enable;
   bool user_depth_clamp_range;
   VkDepthClampRangeEXT depth_clamp_range;
   /* Submit-time binding for the fragment shader that counts samples. */
   struct loonggpu_vk_bo *query_counter_bo;
   uint64_t query_counter_va;
   /* Submit-worker accumulator, shared by the hardware draws for this query. */
   uint64_t *gs_primitives;
   uint64_t *vs_invocations;
   uint64_t *fs_invocations;
   uint64_t *clipped_primitives;
   struct loonggpu_vk_bo *clip_records;
   struct loonggpu_vk_bo *layer_records;
   const struct loonggpu_geometry_stage *strip_replay;
   uint32_t layer_record_base;
   bool replay_layer_records;
   uint32_t sample_mask;
   uint32_t sample_pass_mask;
   struct loonggpu_vk_bo *sample_pass_depth;
   struct loonggpu_vk_bo **deferred_colors;
   bool capture_early_depth;
   bool signed_depth_stencil_gate;
   /* One-based occurrence at a sample of a rasterized triangle outline. */
   uint8_t outline_occurrence;
   bool outline_early_stencil;
   struct loonggpu_vk_bo *outline_export;
   uint64_t *signed_depth_samples;
   struct loonggpu_image_view *depth;
   uint32_t layer_count;
   uint32_t layer;
   uint32_t view_mask;
   uint32_t view_index;
   VkRect2D render_area;
   VkViewport viewport;
   VkRect2D scissor;
   uint32_t vertex_count;
   enum LG200_FILL_MODE fill_mode;
   bool provoking_vertex_last;
   uint32_t primitive_id_base;
   uint32_t instance_count;
   uint32_t first_vertex;
   uint32_t first_instance;
   uint32_t split_instance; /* instance ordinal of a replayed point */
   /* Everything the submit-time builder reads has to be here: they can all be
    * changed between two draws. */
   struct loonggpu_descriptor_state descriptors;
   struct loonggpu_vertex_binding vertex_buffers[LOONGGPU_VERTEX_BINDINGS];
   uint32_t vertex_buffer_count;
   struct loonggpu_push_constants push[LOONGGPU_PUSH_COMPUTE];
   VkCullModeFlags cull_mode;
   VkFrontFace front_face;
   const struct loonggpu_geometry_stage *geometry;
   VkPrimitiveTopology topology;
   bool logic_op_enabled;
   struct loong_blend_rt_abi dynamic_equations[LOONG_MAX_RENDER_TARGETS];
   uint8_t disabled_color_targets;
   uint8_t blend_enables;
   uint8_t color_write_mask[LOONG_MAX_RENDER_TARGETS];
   VkLogicOp logic_op;
   bool primitive_restart, rasterizer_discard, depth_bias_enable;
   bool depth_test_enable, depth_write_enable, depth_bounds_test_enable;
   float depth_bounds_min, depth_bounds_max;
   bool stencil_test_enable;
   VkCompareOp depth_compare_op;
   /* Dynamic state as it was when this draw was recorded: the submit-time
    * builder reads the snapshot, not the command buffer's current values. */
   float blend_constants[4];
   float line_width;
   /* The rest of the dynamic state the depth block consumes. */
   VkDepthBiasRepresentationEXT depth_bias_representation;
   float depth_bias_constant_factor;
   float depth_bias_clamp;
   float depth_bias_translation;
   float depth_bias_slope_factor;
   struct vk_stencil_test_face_state stencil_front, stencil_back;
   /* Indexed draws carry their own index buffer, width and offsets. */
   bool indexed;
   struct loonggpu_buffer *index_buffer;
   uint64_t index_offset;
   VkIndexType index_type;
   uint32_t index_count;
   uint32_t first_index;
   uint32_t restart_index;
   int32_t vertex_offset;
   /*
    * Indirect draws record where the parameters live and are resolved by the
    * submit-time builder, not here: the values must be read as late as this
    * driver executes, which is at submit.
    */
   bool indirect;
   struct loonggpu_buffer *indirect_buffer;
   uint64_t indirect_offset;
   uint32_t indirect_count;
   uint32_t indirect_stride;
   uint32_t byte_count_vertex_stride, byte_count_bias;
   struct loonggpu_buffer *count_buffer;
   uint64_t count_offset;
   uint32_t draw_id;
};

/* Fixed-point attachments use a Z24 raster surface, including logical D16. */
static inline unsigned
loonggpu_fixed_bias_shift(VkFormat format, VkDepthBiasRepresentationEXT repr)
{
   if (repr == VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT)
      return 24;
   return format == VK_FORMAT_D16_UNORM || format == VK_FORMAT_D16_UNORM_S8_UINT ? 8 : 0;
}

static inline bool
loonggpu_needs_primitive_bias(VkFormat format, VkDepthBiasRepresentationEXT repr,
                              float constant)
{
   if (vk_format_has_float_depth(format))
      return constant != 0 && repr != VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT;
   return fabsf(constant) > ldexpf(FLT_MAX, -(int)loonggpu_fixed_bias_shift(format, repr));
}

static inline enum LG200_FILL_MODE
loonggpu_polygon_mode(VkPolygonMode mode)
{
   switch (mode) {
   case VK_POLYGON_MODE_LINE: return LG200_FILL_MODE_LINE;
   case VK_POLYGON_MODE_POINT: return LG200_FILL_MODE_POINT;
   default: return LG200_FILL_MODE_FILL;
   }
}

static inline bool
loonggpu_topology_has_adjacency(VkPrimitiveTopology topology)
{
   return topology >= VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY &&
          topology <= VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY;
}

/* With no stencil or depth-bounds test, an inert depth attachment can use
 * the same early coverage and post-shader count as a color-only draw. */
static inline bool
loonggpu_draw_has_inert_depth_stencil(const struct loonggpu_recorded_draw *draw)
{
   return !draw->depth ||
          (!draw->stencil_test_enable && !draw->depth_bounds_test_enable &&
           (!draw->depth_test_enable ||
            (!draw->depth_write_enable && draw->depth_compare_op == VK_COMPARE_OP_ALWAYS)));
}

static inline bool
loonggpu_draw_has_pixel_depth_test(const struct loonggpu_recorded_draw *draw)
{
   const struct loonggpu_pipeline *pipeline = draw->pipeline;
   const struct lco_shader_info *fs = &pipeline->fs_binary.info;
   return draw->depth && draw->depth_test_enable &&
          !draw->stencil_test_enable && !draw->depth_bounds_test_enable &&
          !pipeline->sample_shading && !fs->writes_depth && !fs->early_fragment_tests &&
          loonggpu_fs_has_pixel_inputs(fs);
}

/* The VS root is cleared before each physical draw. Use the aligned word
 * immediately before its private query descriptor for the atomic result. */
#define LOONGGPU_VS_QUERY_RESULT_OFFSET (LCO_ABI_QUERY_DESCRIPTOR_OFFSET - 8)

static inline bool
loonggpu_draw_counts_vertices(const struct loonggpu_recorded_draw *draw)
{
   return draw->vs_invocations && !draw->replay_layer_records;
}

static inline struct loonggpu_vk_compute_pipeline *
loonggpu_draw_vs(const struct loonggpu_recorded_draw *draw)
{
   if (draw->strip_replay)
      return draw->strip_replay->strip_vs;
   if (draw->clip_records && !draw->geometry)
      return draw->pipeline->geometry.clip_shader;
   return loonggpu_draw_counts_vertices(draw) ? draw->pipeline->query_vs : draw->pipeline->vs;
}

#define LOONGGPU_FS_QUERY_RESULT_OFFSET (LCO_ABI_FS_INVOCATIONS_DESCRIPTOR_OFFSET - 8)

static inline enum loonggpu_fragment_variant
loonggpu_draw_fs_variant(const struct loonggpu_recorded_draw *draw)
{
   if (draw->outline_export)
      return LOONGGPU_FS_OUTLINE;
   if (draw->query_counter_bo)
      return LOONGGPU_FS_OCCLUSION;
   return draw->sample_pass_mask ? LOONGGPU_FS_SAMPLE_PASS : LOONGGPU_FS_NORMAL;
}

static inline struct loonggpu_vk_compute_pipeline *
loonggpu_draw_fs(const struct loonggpu_recorded_draw *draw)
{
   if (draw->capture_early_depth)
      return draw->pipeline->depth_only_fs;
   if (draw->fs_invocations)
      return draw->pipeline->counted_fs[loonggpu_draw_fs_variant(draw)];
   if (draw->outline_export)
      return draw->pipeline->outline_fs;
   if (draw->sample_pass_mask && !draw->query_counter_bo)
      return draw->pipeline->sample_fs;
   return draw->query_counter_bo ? draw->pipeline->query_fs : draw->pipeline->fs;
}

/* What the builder packed into DRAW_INFO for submission diagnostics.
 * Keep the client VA separate from the translated GPU address: VM_BIND and
 * EXEC consume client VAs, while DRAW_INFO carries the address the hardware
 * actually dereferences. */
struct loonggpu_draw_manifest {
   uint32_t count;
   uint32_t color_count;
   uint32_t instance_count;
   uint32_t index_size;
   uint64_t index_gpu_va;
   uint64_t index_client_va;
   bool restart;
   bool uses_border_table;
   /* Depth state as packed: the depth path has no hardware proof yet, so what
    * the builder actually put in the state block is worth asserting. */
   bool depth_enable;
   bool depth_write;
   uint32_t depth_format;
   uint32_t depth_compare;
   uint64_t depth_base;
};

/* Transfers remain in command order. Eligible linear buffer copy/fill uses
 * native XDMA; other shapes use the synchronized CPU fallback. */
enum loonggpu_transfer_kind {
   LOONGGPU_TRANSFER_BUFFER_COPY,
   LOONGGPU_TRANSFER_BUFFER_TO_IMAGE,
   LOONGGPU_TRANSFER_IMAGE_TO_BUFFER,
   LOONGGPU_TRANSFER_FILL_BUFFER,
   LOONGGPU_TRANSFER_CLEAR_COLOR_IMAGE,
   LOONGGPU_TRANSFER_CLEAR_BLOCK_VIEW,
   /* A depth attachment's LOAD_OP_CLEAR: the same 4-byte-per-texel fill into the
    * host mapping, with the depth value's bits as the fill word. */
   LOONGGPU_TRANSFER_CLEAR_DEPTH_IMAGE,
   LOONGGPU_TRANSFER_RESOLVE_DEPTH_STENCIL,
   LOONGGPU_TRANSFER_IMAGE_COPY,
   LOONGGPU_TRANSFER_UPDATE_BUFFER,
   LOONGGPU_TRANSFER_IMAGE_BLIT,
};


bool loonggpu_blit_format_supported(VkFormat format);

struct loonggpu_transfer {
   enum loonggpu_transfer_kind kind;
   struct loonggpu_buffer *src_buffer;
   struct loonggpu_buffer *dst_buffer;
   struct loonggpu_buffer *buffer;
   struct loonggpu_image *image;
   /* Image-to-image copy source; @image is the destination. */
   struct loonggpu_image *src_image;
   /* Blit: signed source deltas after normalizing destination orientation.
    * Source origin is src_offset/dst_offset; destination is image_x/image_y. */
   int32_t src_width;
   int32_t src_height;
   /* Source Z at the center of this destination slice. */
   double src_z;
   bool filter_linear;
   uint64_t src_offset;
   uint64_t dst_offset;
   uint64_t buffer_offset;
   uint64_t buffer_stride;
   uint64_t image_x;
   uint64_t image_y;
   uint64_t byte_count;
   uint32_t width;
   uint32_t height;
   uint32_t src_level;
   uint32_t dst_level;
   uint32_t src_layer;
   uint32_t dst_layer;
   VkImageAspectFlags aspect;
   VkResolveModeFlagBits resolve_mode;
   uint32_t texel_bytes;
   uint32_t fill_value;
   /* Clear pattern for formats wider than 4 bytes per texel (RGBA16F is
    * 8, RGBA32F is 16); fill_value is fill_words[0] for the 4-byte case. */
   uint32_t fill_words[4];
   /*
    * CmdUpdateBuffer's payload, copied out of the caller's pointer at record
    * time (the specification only guarantees it for the duration of the call)
    * and freed when the command buffer is reset or destroyed.
    */
   uint8_t *update_data;
};

/* Each GPU command owns its recording-time state. The linked order and
 * transfer boundary also cover compute/graphics interleaving and secondaries. */
struct loonggpu_recorded_dispatch {
   struct loonggpu_vk_compute_pipeline *pipeline;
   uint32_t local_size[3];
   uint32_t api_workgroup_invocations;
   uint32_t group_count[3];
   /* vkCmdDispatchBase's first group; zero for an ordinary dispatch. */
   uint32_t base_group[3];
   struct loonggpu_descriptor_state descriptors;
   struct loonggpu_push_constants push;
   struct loonggpu_buffer *indirect_buffer;
   uint64_t indirect_offset;
};

enum loonggpu_recorded_command_kind {
   LOONGGPU_RECORDED_DRAW,
   LOONGGPU_RECORDED_DISPATCH,
   LOONGGPU_RECORDED_BARRIER,
   LOONGGPU_RECORDED_SET_EVENT,
   LOONGGPU_RECORDED_RESET_EVENT,
   LOONGGPU_RECORDED_WAIT_EVENT,
   LOONGGPU_RECORDED_BEGIN_QUERY,
   LOONGGPU_RECORDED_END_QUERY,
   LOONGGPU_RECORDED_WRITE_TIMESTAMP,
   LOONGGPU_RECORDED_RESET_QUERY,
   LOONGGPU_RECORDED_COPY_QUERY_RESULTS,
   LOONGGPU_RECORDED_CLEAR_ATTACHMENTS,
   LOONGGPU_RECORDED_BEGIN_CONDITION,
   LOONGGPU_RECORDED_END_CONDITION,
   LOONGGPU_RECORDED_BIND_XFB,
   LOONGGPU_RECORDED_BEGIN_XFB,
   LOONGGPU_RECORDED_END_XFB,
   LOONGGPU_RECORDED_BEGIN_CLEAR,
   LOONGGPU_RECORDED_END_CLEAR,
};

/* Dependency records own all core fields; pNext is not retained. Extension
 * dependency semantics are not advertised. Hardware cache lowering remains
 * UNRESOLVED; recording these scopes is not a cache-visibility guarantee. */
struct loonggpu_recorded_barrier {
   union {
      VkMemoryBarrier2 memory;
      VkBufferMemoryBarrier2 buffer;
      VkImageMemoryBarrier2 image;
   };
};

struct loonggpu_recorded_command {
   struct loonggpu_recorded_command *next;
   uint32_t transfers_before;
   enum loonggpu_recorded_command_kind kind;
   uint32_t barrier_count;
   VkDependencyFlags dependency_flags;
   struct loonggpu_event *event;
   VkPipelineStageFlags2 reset_stage_mask;
   union {
      uint32_t draw_index;
      struct {
         struct loonggpu_buffer *buffer;
         VkDeviceSize offset;
         bool inverted;
      } condition;
      struct {
         uint32_t first, count;
         struct loonggpu_xfb_binding buffers[4];
      } xfb;
      struct loonggpu_recorded_dispatch dispatch;
      struct {
         VkClearAttachment attachment;
         VkClearRect rect;
      } clear;
      struct {
         struct loonggpu_query_pool *pool;
         uint32_t first;
         uint32_t count;
         struct loonggpu_buffer *dst;
         uint64_t dst_offset;
         uint64_t stride;
         VkQueryResultFlags flags;
      } query;
   };
   /* Tagged by the Vulkan sType shared by all three barrier structs. Inline
    * storage makes secondary copies independent without pointer fixups. */
   struct loonggpu_recorded_barrier barriers[];
};

#define LOONGGPU_MAX_COMMAND_BUFFER_NESTING_LEVEL 16

struct loonggpu_cmd_buffer {
   struct vk_command_buffer vk;

   struct loonggpu_recorded_command *commands, *commands_tail;
   uint32_t nesting_level;
   struct loonggpu_descriptor_pool *push_pool;
   bool has_query_ends;
   bool occlusion_query_active;
   struct loonggpu_pipeline *bound_pipeline[2];
   struct loonggpu_descriptor_state descriptors[2];
   /* GPU command nodes carry the boundary in this transfer array. */
   struct loonggpu_transfer *transfers;
   uint32_t transfer_count, transfer_capacity;
   bool transfer_conflict;
   struct loonggpu_recorded_draw *draws;
   uint32_t draw_count, draw_capacity;
   struct loonggpu_vertex_binding vertex_buffers[LOONGGPU_VERTEX_BINDINGS];
   uint32_t vertex_buffer_count;
   struct {
      struct loonggpu_buffer *buffer;
      uint64_t offset;
      uint64_t size;
      VkIndexType type;
   } index_buffer;
   bool has_index_buffer;
   /* A bound set holds a binding that could not be encoded. */
   bool descriptor_conflict;

   /* Graphics state recorded for the draw. */
   uint32_t color_attachment_count;
   struct loonggpu_image_view *color_resolves[LOONGGPU_MAX_COLOR_ATTACHMENTS];
   struct loonggpu_resolve_resources *resolve_resources;
   /* Views the GPU depth/stencil clear created for this recording. */
   struct loonggpu_depth_clear_view *depth_clear_views;
   /* Each draw snapshots its rendering scope. Transfer markers preserve
    * clears and uploads between scopes without modifying these snapshots. */
   bool rendering_active;
   bool rendering_suspending;
   /* Record boundaries around discardable load-op clears. */
   struct {
      bool eligible;
      struct loonggpu_recorded_command *before, *after;
      uint32_t draws_before, transfers_before, transfers_after;
   } load_clears;
   bool inherits_rendering;
   bool inherits_render_pass;
   uint32_t inherited_subpass;
   bool draw_conflict;
   struct loonggpu_image_view *color_attachments[8];
   VkImageLayout color_attachment_layouts[8];
   struct loonggpu_image_view *depth_attachment;
   struct {
      struct loonggpu_image_view *view;
      VkResolveModeFlagBits mode;
   } depth_stencil_resolves[2];
   VkImageAspectFlags depth_stencil_aspects;
   VkRect2D render_area;
   uint32_t render_layer_count;
   uint32_t render_view_mask;
   bool has_viewport;
   VkViewport viewport;
   bool has_scissor;
   VkRect2D scissor;
   struct loonggpu_push_constants push[LOONGGPU_PUSH_STAGE_COUNT];

   /*
    * Dynamic state, with the values the specification gives it before the
    * first vkCmdSet* call: line width 1.0, the rest zero, and the depth bounds
    * at 0..1.  The draw path reads these instead of hard-coding them, which is
    * what made vkCmdSetLineWidth and vkCmdSetBlendConstants impossible to
    * implement until now.
    */
   float blend_constants[4];
   float line_width;
   float depth_bounds_min;
   float depth_bounds_max;
};

#define LOONGGPU_IA_STATISTICS (VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT | \
                                VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT)
#define LOONGGPU_ASSEMBLY_STATISTICS (LOONGGPU_IA_STATISTICS | \
                                      VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_INVOCATIONS_BIT)
#define LOONGGPU_GENERATED_STATISTICS (VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_PRIMITIVES_BIT | \
                                       VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT)
#define LOONGGPU_SUPPORTED_STATISTICS (LOONGGPU_ASSEMBLY_STATISTICS | \
                                       VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT | \
                                       VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT | \
                                       VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_CONTROL_SHADER_PATCHES_BIT | \
                                       VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_EVALUATION_SHADER_INVOCATIONS_BIT | \
                                       VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT | \
                                       LOONGGPU_GENERATED_STATISTICS | \
                                       VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT)

/* Packed in Vulkan statistic bit order. Occlusion and timestamp use slot 0. */
struct loonggpu_query_values {
   uint64_t data[11];
};

struct loonggpu_query_state {
   bool available;
   bool read_samples;
   struct loonggpu_query_values values;
   uint64_t pending_ends;
   uint32_t serial_handle;
   uint64_t serial_point;
};

struct loonggpu_query_pool {
   struct vk_object_base base;
   VkQueryType query_type;
   VkQueryPipelineStatisticFlags statistics;
   uint32_t result_count;
   uint32_t query_count;
   /* Device-visible 64-bit sample slots, one per query, host mapped. */
   struct loonggpu_vk_bo *bo;
   uint64_t *slots;
   uint64_t *shader_samples;
   struct loonggpu_query_state *queries;
   int fd;
   pthread_mutex_t lock;
   pthread_cond_t cond;
};
VK_DEFINE_HANDLE_CASTS(loonggpu_query_pool, base, VkQueryPool,
                       VK_OBJECT_TYPE_QUERY_POOL)

bool loonggpu_query_pool_range_valid(const struct loonggpu_query_pool *pool,
                                     uint32_t first, uint32_t count);
void loonggpu_query_pool_reset_range(struct loonggpu_query_pool *pool,
                                     uint32_t first, uint32_t count);
void loonggpu_query_submit_enqueued(struct vk_queue *queue,
                                   const struct vk_queue_submit *submit);
/* Called after the submission that ends the query was admitted. */
void loonggpu_query_pool_publish(struct loonggpu_query_pool *pool,
                                 uint32_t index, uint32_t count, uint64_t previous_samples,
                                 uint32_t serial_handle, uint64_t serial_point);
void loonggpu_query_pool_publish_values(struct loonggpu_query_pool *pool,
                                       uint32_t index, uint32_t count,
                                       const struct loonggpu_query_values *values);
/* Allocate and link one query command node (used by loonggpu_query.c). */
struct loonggpu_recorded_command *
loonggpu_cmd_append_query(struct loonggpu_cmd_buffer *buffer,
                          enum loonggpu_recorded_command_kind kind);
/* Covered-sample selector for the GPIPE occlusion packets. */
uint32_t loonggpu_query_pool_selector(void);
/* CmdCopyQueryPoolResults executed on the CPU after the queue drained. */
VkResult loonggpu_query_pool_copy_results(struct loonggpu_query_pool *pool,
                                          uint32_t first, uint32_t count,
                                          struct loonggpu_buffer *dst, uint64_t dst_offset,
                                          uint64_t stride,
                                          VkQueryResultFlags flags);

/* Reserve recording storage without publishing new commands or counts. */
bool loonggpu_cmd_buffer_reserve(struct loonggpu_cmd_buffer *buffer,
                                 uint32_t draws, uint32_t transfers);
void loonggpu_cmd_reset_resolves(struct loonggpu_cmd_buffer *cmd);
void loonggpu_cmd_reset_depth_clear_views(struct loonggpu_cmd_buffer *cmd);
VkResult loonggpu_cmd_resolve_color(struct loonggpu_cmd_buffer *cmd,
                                   struct loonggpu_image *src, struct loonggpu_image *dst,
                                   VkFormat src_format, VkFormat dst_format,
                                   const VkImageResolve *region);
void loonggpu_cmd_resolve_depth_stencil(struct loonggpu_cmd_buffer *cmd,
                                        const struct loonggpu_image_view *src,
                                        const struct loonggpu_image_view *dst,
                                        VkImageAspectFlagBits aspect, VkResolveModeFlagBits mode,
                                        VkRect2D area, uint32_t first_layer, uint32_t layer_count);
VkResult loonggpu_cmd_clear_msaa_color(struct loonggpu_cmd_buffer *cmd,
                                       struct loonggpu_image *image, VkFormat format, unsigned layer,
                                       VkRect2D rect, const VkClearColorValue *color);

VK_DEFINE_HANDLE_CASTS(loonggpu_cmd_buffer, vk.base, VkCommandBuffer,
                       VK_OBJECT_TYPE_COMMAND_BUFFER)

extern const struct vk_command_buffer_ops loonggpu_cmd_buffer_ops;

/*
 * Record a rect clear of a colour image (render-pass LOAD_OP_CLEAR).  Returns
 * false when the image/format/rect cannot be expressed as a host clear.
 */
struct loonggpu_image;
bool loonggpu_cmd_record_clear(struct loonggpu_cmd_buffer *buffer,
                               const struct loonggpu_image_view *view,
                               uint32_t base_layer, uint32_t layer_count,
                               uint32_t x, uint32_t y, uint32_t width, uint32_t height,
                               const VkClearColorValue *color);

/*
 * Depth attachments clear the same way (a 4-byte-per-texel host fill).  Without
 * this the depth buffer keeps whatever the allocation held - on hardware that is
 * zero, every fragment fails LESS against it, and a depth-tested draw paints
 * nothing at all while the same draw without the test paints everything.
 */
struct loonggpu_device;
VkResult loonggpu_stage_depth_attachment(struct loonggpu_device *device,
                                          const struct loonggpu_recorded_draw *draw,
                                          const struct loonggpu_image_view *view,
                                          struct loonggpu_vk_bo **staging,
                                          VkRect2D area, const uint8_t *pass_mask);
/* An unmatched outline sample approaches the reference from below. Passing
 * resets the byte to zero (front) or complements the reference (back).
 * At most two subsequent edges can increment the resulting face tag. */
#define LOONGGPU_OUTLINE_STENCIL_REF 64
VkResult loonggpu_create_stencil_gate(struct loonggpu_device *device,
                                      const struct loonggpu_image_view *depth, VkRect2D area,
                                      const uint8_t *mask, unsigned occurrence, struct loonggpu_vk_bo **gate);
VkResult loonggpu_signed_depth_mask(struct loonggpu_device *device,
                                    const struct loonggpu_recorded_draw *draw,
                                    const struct loonggpu_vk_bo *candidate,
                                    VkRect2D area, uint8_t *mask);
bool loonggpu_copy_sample_pass_depth(struct loonggpu_device *device,
                                     const struct loonggpu_image_view *view,
                                     uint32_t layer,
                                     const struct loonggpu_vk_bo *copy);
bool loonggpu_restore_logic_float(struct loonggpu_device *device,
                                  const struct loonggpu_image_view *view,
                                  uint32_t layer,
                                  const struct loonggpu_vk_bo *aux, struct loonggpu_vk_bo *deferred);
bool loonggpu_transfer_image_mapped(const struct loonggpu_image *image);
/* Stored bytes per texel of a depth/stencil aspect (0 when unsupported). */
uint32_t loonggpu_depth_storage_bytes(VkFormat format, VkImageAspectFlags aspects);
bool loonggpu_refresh_image_view(struct vk_device *device,
                                 const struct loonggpu_image_view *view,
                                 unsigned base_layer, unsigned layer_count);

bool loonggpu_cmd_record_depth_stencil_clear(struct loonggpu_cmd_buffer *buffer,
                                             struct loonggpu_image *image,
                                             unsigned level, uint32_t base_layer, uint32_t layer_count,
                                             uint32_t x, uint32_t y,
                                             uint32_t width, uint32_t height,
                                             VkImageAspectFlags aspects,
                                             VkClearDepthStencilValue value);

/* GPU-side depth/stencil clear (loonggpu_depth_clear.c).  Records an internal
 * draw and returns true when the shape is taken; false leaves the caller on
 * the host fill, which stays the only path for the shapes the 2D ring fills. */
bool loonggpu_depth_clear_gpu_enabled(void);
void loonggpu_depth_clear_trace(VkImageAspectFlags aspects, unsigned level,
                                uint32_t width, uint32_t height, bool gpu);
bool loonggpu_cmd_try_depth_stencil_clear_gpu(struct loonggpu_cmd_buffer *cmd,
                                              struct loonggpu_image *image,
                                              unsigned level, uint32_t base_layer,
                                              uint32_t layer_count, uint32_t x, uint32_t y,
                                              uint32_t width, uint32_t height,
                                              VkImageAspectFlags aspects,
                                              VkClearDepthStencilValue value, bool conditional);
void loonggpu_depth_clear_finish(struct loonggpu_device *device);
/* True when the 2D ring would fill this depth clear itself (loonggpu_device.c). */
bool loonggpu_transfer_depth_fill_supported(const struct loonggpu_device *device,
                                            const struct loonggpu_image *image,
                                            VkImageAspectFlags aspects, unsigned level,
                                            uint32_t x, uint32_t y,
                                            uint32_t width, uint32_t height);

/*
 * VK_KHR_display: the driver's view of one DRM connector.
 *
 * The display is the connector plus the CRTC that currently drives it (0 when
 * unassigned) and the plane that scans it out.  Modes are connector modes: the
 * hardware takes a mode list per output, and a mode object only names an index
 * into that list, so nothing here can describe a mode the connector cannot do.
 */
struct loonggpu_display {
   struct vk_object_base base;
   uint32_t connector_id;
   uint32_t crtc_id;
   uint32_t plane_id;
   uint32_t width, height;
   char name[32];
   struct loonggpu_display_mode **modes;
   uint32_t mode_count;
};

VK_DEFINE_HANDLE_CASTS(loonggpu_display, base, VkDisplayKHR,
                       VK_OBJECT_TYPE_DISPLAY_KHR)

struct loonggpu_display_mode {
   struct vk_object_base base;
   struct loonggpu_display *display;
   uint32_t index;      /* Index into the connector's DRM mode list. */
   uint32_t width, height, refresh;
};

VK_DEFINE_HANDLE_CASTS(loonggpu_display_mode, base, VkDisplayModeKHR,
                       VK_OBJECT_TYPE_DISPLAY_MODE_KHR)

/* Plane property IDs are immutable for the lifetime of a DRM plane.  Resolve
 * them when a display surface is created instead of walking all properties on
 * every present. */
struct loonggpu_plane_props {
   uint32_t fb_id;
   uint32_t crtc_id;
   uint32_t src_w;
   uint32_t src_h;
   uint32_t crtc_w;
   uint32_t crtc_h;
   uint32_t crtc_x;
   uint32_t crtc_y;
   uint32_t src_x;
   uint32_t src_y;
};

struct loonggpu_surface {
   VkIcdSurfaceBase base;
   /* Non-NULL for a VK_KHR_display surface: what it scans out on. */
   struct loonggpu_display *display;
   uint32_t plane_id;
   uint32_t crtc_id;
   uint32_t width, height;
   struct loonggpu_plane_props plane_props;
};

static inline bool
loonggpu_window_surface(VkSurfaceKHR surface)
{
   const VkIcdSurfaceBase *base = (const VkIcdSurfaceBase *)(uintptr_t)surface;
   return base && (base->platform == VK_ICD_WSI_PLATFORM_XCB ||
                   base->platform == VK_ICD_WSI_PLATFORM_XLIB ||
                   base->platform == VK_ICD_WSI_PLATFORM_WAYLAND);
}

static inline struct loonggpu_surface *
loonggpu_surface_from_handle(VkSurfaceKHR surface)
{
   return (struct loonggpu_surface *)(uintptr_t)surface;
}

VkResult loonggpu_wsi_init(struct loonggpu_physical_device *pdev);
bool loonggpu_window_swapchain(VkSwapchainKHR swapchain);
VkResult loonggpu_create_window_image_alias(VkSwapchainKHR swapchain,
                                           const VkAllocationCallbacks *alloc,
                                           VkImage *image);

struct loonggpu_swapchain {
   struct vk_object_base base;
   /* Common WSI uses this prefix for window swapchains. */
   const struct wsi_device *wsi;
   struct loonggpu_surface *surface;
   VkSwapchainCreateInfoKHR info;
   uint32_t image_count;
   struct loonggpu_image **images;
   uint32_t next_image;
   /* The display mode is validated once at creation.  Re-querying the CRTC
    * for every acquire/present adds two DRM ioctls per frame; hotplug/mode
    * invalidation will replace this cached contract when that support lands. */
   bool mode_valid;
   /* Scanout framebuffers, one per image; only display swapchains have them. */
   uint32_t *fb_ids;
};

VK_DEFINE_HANDLE_CASTS(loonggpu_swapchain, base, VkSwapchainKHR,
                       VK_OBJECT_TYPE_SWAPCHAIN_KHR)

/* Scan @fb_id out on the plane's CRTC (display WSI).  @wait selects a
 * synchronous FIFO flip; otherwise the commit is nonblocking and a frame that
 * arrives while the previous flip is pending is dropped (@async also asks the
 * CRTC to latch immediately, i.e. tearing is allowed). */
VkResult loonggpu_display_flip(int fd, uint32_t plane_id, uint32_t crtc_id,
                               const struct loonggpu_plane_props *props,
                               uint32_t fb_id, uint32_t width, uint32_t height,
                               uint32_t crtc_width, uint32_t crtc_height,
                               bool async, bool wait);

/* Cached mappings publish exact byte ranges from a private host copy. */
#define LOONGGPU_NON_COHERENT_ATOM_SIZE 256u

enum loonggpu_memory_type {
   LOONGGPU_MEMORY_LOCAL = 0,
   LOONGGPU_MEMORY_COHERENT = 1,
   LOONGGPU_MEMORY_CACHED = 2,
   LOONGGPU_MEMORY_TYPE_COUNT = 3,
};
#define LOONGGPU_MEMORY_TYPE_BITS ((1u << LOONGGPU_MEMORY_TYPE_COUNT) - 1)
#define LOONGGPU_MAX_BUFFER_SIZE (1ull << 30)

#define LOONGGPU_SPARSE_BUDGET (4ull << 30)

struct loonggpu_sparse;
struct loonggpu_sparse_backend {
   uint64_t budget;
   VkSampleCountFlags samples;
   VkPhysicalDeviceSparseProperties properties;
   bool software_feedback;
   VkResult (*hole)(struct loonggpu_device *, struct loonggpu_sparse *,
                    struct drm_loonggpu_vm_bind_op *);
   bool (*format)(VkFormat, VkImageType, VkSampleCountFlagBits, VkImageTiling,
                  VkSparseImageFormatProperties *);
};
const struct loonggpu_sparse_backend *
loonggpu_sparse_backend_select(int fd, const struct loonggpu_drm_info *info);
bool loonggpu_sparse_format(VkFormat format, VkImageType type,
                            VkSampleCountFlagBits samples, VkImageTiling tiling,
                            VkSparseImageFormatProperties *props);
struct loonggpu_device_memory {
   struct vk_device_memory vk;
   /* Non-NULL only for an internal virtual allocation. */
   struct loonggpu_sparse *sparse;
   struct loonggpu_vk_bo *residency;
   struct list_head bound_images;
   struct loonggpu_bo *bo;
   uint64_t memory_report_id;
   void *map;
   VkImage dedicated_image;
   VkBuffer dedicated_buffer;
   /* Type CACHED has an independent client cache. Internal command lowering
    * always uses map, the canonical BO mapping, never unflushed client bytes. */
   VkAllocationCallbacks alloc;
   float priority;
   void *host_cache_alloc, *host_cache;
   void *host_alias;
   size_t host_alias_size;
   VkDeviceSize mapped_offset, mapped_size;
   bool host_mapped;
};

VK_DEFINE_HANDLE_CASTS(loonggpu_device_memory, vk.base, VkDeviceMemory,
                       VK_OBJECT_TYPE_DEVICE_MEMORY)

struct loonggpu_buffer {
   struct vk_object_base base;
   struct list_head address_buffer_link;
   bool has_device_address;
   bool sparse;
   uint64_t capture_address;
   uint64_t size;
   VkBufferUsageFlags usage;
   VkExternalMemoryHandleTypeFlags external_types;
   struct loonggpu_device_memory *memory;
   uint64_t offset;
   uint64_t va;
   uint64_t va_token;
   /* GPU address of @va: what descriptors and command streams must carry. */
   uint64_t gpu_va;
};

VK_DEFINE_HANDLE_CASTS(loonggpu_buffer, base, VkBuffer, VK_OBJECT_TYPE_BUFFER)

VkResult
loonggpu_buffer_cpu_begin(struct loonggpu_device *device,
                          const struct loonggpu_buffer *buffer, uint64_t offset,
                          uint64_t size, unsigned access, uint8_t **map,
                          struct loonggpu_cpu_lease **lease);

#define LOONGGPU_TEXEL_BUFFER_OFFSET_ALIGNMENT 16
#define LOONGGPU_MAX_TEXEL_BUFFER_ELEMENTS BITFIELD_MASK(LOONGGPU_TEXEL_BUFFER_OFFSET_SHIFT)

bool loonggpu_texel_buffer_format(VkFormat format,
                                  struct loong_buffer_descriptor *descriptor);
static inline unsigned
loonggpu_storage_format_size(VkFormat format)
{
   /* The packed A8B8G8R8 aliases use the same four-byte storage layout as
    * RGBA8.  Their shader conversion is handled by the format descriptor. */
   return loonggpu_storage_image_block_size(vk_format_to_pipe_format(format));
}

struct loonggpu_buffer_view {
   struct vk_object_base base;
   struct loonggpu_buffer *buffer;
   VkFormat format;
   uint64_t offset;
   uint64_t range;
};

VK_DEFINE_HANDLE_CASTS(loonggpu_buffer_view, base, VkBufferView, VK_OBJECT_TYPE_BUFFER_VIEW)

#define LOONGGPU_MAX_IMAGE_MIP_LEVELS 13
#define LOONGGPU_MAX_COLOR_ARRAY_LAYERS 256
#define LOONGGPU_MAX_MULTIVIEW_VIEWS 6
#define LOONGGPU_MAX_IMAGE_DIMENSION_3D 512
#define LOONGGPU_MAX_IMAGE_RESOURCE_SIZE (1ull << 31)
#define LOONGGPU_IMAGE_3D_VIEW_FLAGS \
   (VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT | VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT)
#define LOONGGPU_IMAGE_SPARSE_FLAGS (VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT | VK_IMAGE_CREATE_SPARSE_ALIASED_BIT)
#define LOONGGPU_IMAGE_CREATE_FLAGS \
   (LOONGGPU_IMAGE_SPARSE_FLAGS | VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT | VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | \
    VK_IMAGE_CREATE_ALIAS_BIT | LOONGGPU_IMAGE_3D_VIEW_FLAGS | \
    VK_IMAGE_CREATE_EXTENDED_USAGE_BIT | VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT)

struct loonggpu_image_level {
   uint64_t offset;
   uint64_t row_pitch;
   uint64_t size;
};

bool loonggpu_multiplanar_format(VkFormat format);
bool loonggpu_plane_alias(VkFormat format, VkImageCreateFlags2KHR flags);
bool loonggpu_multiplanar_transfer_array(VkImageTiling tiling, VkImageUsageFlags2KHR usage);
bool loonggpu_multiplanar_usage(VkFormat format, VkImageType type, VkImageTiling tiling,
                                VkImageCreateFlags2KHR flags, VkImageUsageFlags2KHR usage,
                                const VkImageFormatListCreateInfo *list);
struct loonggpu_image *loonggpu_image_plane(struct loonggpu_image *image, VkImageAspectFlags aspect);
bool loonggpu_storage_image_supported(VkFormat format, VkImageType type,
                                      VkImageTiling tiling);
bool loonggpu_color_mips_supported(VkFormat format, VkImageTiling tiling,
                                   VkImageUsageFlags2KHR usage);
bool loonggpu_depth_mips_supported(VkFormat format, VkImageType type, VkImageTiling tiling);
VkImageUsageFlags2KHR loonggpu_image_backing_usage(VkImageUsageFlags2KHR usage);
VkImageUsageFlags2KHR loonggpu_image_combined_usage(VkFormat format,
                                                  VkImageUsageFlags2KHR usage,
                                                  const void *pNext);
bool loonggpu_image_usage_supported(
   VkFormat format, VkImageType type, VkImageTiling tiling,
   VkImageCreateFlags2KHR flags, const VkImageFormatListCreateInfo *view_formats,
   VkImageUsageFlags2KHR usage, VkImageUsageFlags2KHR *layout_usage,
   bool *packed_color, VkFormat *shadow_format);
bool loonggpu_color_arrays_supported(VkFormat format, VkImageType type,
                                    VkImageTiling tiling, VkImageUsageFlags2KHR usage);
bool loonggpu_cube_compatible_supported(VkFormat format, VkImageType type,
                                       VkImageTiling tiling, VkImageUsageFlags2KHR usage);
bool loonggpu_color_volume_supported(VkFormat format, VkImageTiling tiling,
                                     VkImageUsageFlags2KHR usage);
bool loonggpu_input_attachment_supported(VkFormat format, VkImageType type, VkImageTiling tiling);
bool loonggpu_color_msaa_supported(VkFormat format, VkImageType type,
                                    VkImageTiling tiling, VkImageUsageFlags2KHR usage);
bool loonggpu_depth_msaa_supported(VkFormat format, VkImageType type,
                                    VkImageTiling tiling, VkImageUsageFlags2KHR usage);

uint64_t loonggpu_linear_color_target_size(uint64_t pitch, uint32_t height);

struct loonggpu_image {
   struct vk_image vk;
   struct list_head views, memory_link;
   struct loonggpu_device_memory *memory;
   uint64_t offset;
   uint64_t va;
   uint64_t va_token;
   /* GPU address of @va: what image descriptors must carry. */
   uint64_t gpu_va;
   uint64_t allocation_size;
   /* Aligned row pitch in bytes, as allocated; the descriptor needs texels. */
   uint64_t row_pitch;
   /* The hardware's tile-2 image-data class.  The depth unit decodes 4x4
    * Morton tiles even for a single-level 2D surface, so a depth image's
    * layout is not row-major: pitch is the next power of two of the width,
    * rows are padded to the 4-row tile height and the level is rounded to
    * 256 bytes.  Colour images keep tile2 = false. */
   bool tile2;
   bool packed_color;
   VkSparseImageMemoryRequirements sparse_req;
   /* Rows in the allocation: ALIGN_POT(height, 4) for a tile-2 image. */
   uint32_t alloc_height;
   /* Bytes of the single subresource: what a whole-image clear has to fill. */
   uint64_t level_bytes;
   struct loonggpu_image_level levels[LOONGGPU_MAX_IMAGE_MIP_LEVELS];
   /* Bytes per array layer or per volume mip chain.
    * Zero for the single-level, non-array 1D and 2D layouts. */
   uint64_t layer_stride;

   /* Sampling and input attachments read an expansion of the packed texels. */
   struct loonggpu_image *packed_view_shadow;

   /* Plane images own their binding for DISJOINT and borrow the parent
    * mapping for a single memory bind. Offsets are relative to that bind. */
   struct loonggpu_image *planes[3];
   VkDeviceSize plane_offsets[3];

   /* Block-compressed images store the sampled surface and original blocks.
    * Mutable compressed images can have several decoded surfaces. */
   uint64_t decoded_surface_stride;
   unsigned decoded_surface_count;
   uint64_t compressed_offset;
   uint64_t compressed_layer_stride;
   struct loonggpu_image_level compressed_levels[LOONGGPU_MAX_IMAGE_MIP_LEVELS];

   /* Swapchain images and their bound aliases share this BO and its VA. */
   struct loonggpu_vk_bo *owned_bo;
   /* Display WSI uses one fence per image to track the queue submission that
    * consumes the application's render-complete semaphore.  The fence is
    * reset by acquire after the previous scanout has finished. */
   VkFence present_fence;
   bool present_fence_active;
   uint32_t view_format_count;
   VkFormat view_formats[];
};

static inline bool
loonggpu_image_color_is_expanded(const struct loonggpu_image *image)
{
   return !image->packed_color &&
          loonggpu_format_uses_expanded_color(image->vk.format);
}

static inline bool
loonggpu_color_layout_tiled(const struct loonggpu_image *image)
{
   return image->layer_stride && image->vk.tiling == VK_IMAGE_TILING_OPTIMAL &&
          !(image->vk.image_type == VK_IMAGE_TYPE_1D && image->vk.array_layers > 1);
}

static inline bool
loonggpu_depth_layout_tiled(const struct loonggpu_image *image)
{
   return image->vk.image_type != VK_IMAGE_TYPE_1D ||
          ((image->vk.usage | image->vk.stencil_usage) &
           (VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT)) ||
          loonggpu_color_layout_tiled(image);
}

static inline uint64_t
loonggpu_image_slice_offset(const struct loonggpu_image *image, unsigned level,
                            unsigned slice)
{
   return slice * (image->vk.image_type == VK_IMAGE_TYPE_3D ?
                   image->levels[level].size : image->layer_stride);
}

static inline uint64_t
loonggpu_image_raw_slice_offset(const struct loonggpu_image *image,
                                unsigned level, unsigned slice)
{
   const struct loonggpu_image_level *raw = &image->compressed_levels[level];
   return image->compressed_offset + raw->offset + slice *
      (image->vk.image_type == VK_IMAGE_TYPE_3D ? raw->size : image->compressed_layer_stride);
}

static inline bool
loonggpu_raw_blocks_tiled(const struct loonggpu_image *image)
{
   return image->vk.image_type == VK_IMAGE_TYPE_3D &&
          (image->vk.create_flags & VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT);
}

VK_DEFINE_HANDLE_CASTS(loonggpu_image, vk.base, VkImage, VK_OBJECT_TYPE_IMAGE)

struct loonggpu_image_view {
   struct vk_image_view vk;
   struct list_head descriptors, image_link;
   /* Driver pointer to the same image as vk.image; no additional ownership. */
   struct loonggpu_image *image;
   bool block_texel;
   bool packed_depth_clear;
   VkImageView plane_views[3];
};

static inline const struct loonggpu_image_level *
loonggpu_color_view_level(const struct loonggpu_image_view *view)
{
   const struct loonggpu_image *image = view->image;
   const unsigned mip = view->vk.base_mip_level;
   return view->block_texel ? &image->compressed_levels[mip] :
          image->layer_stride ? &image->levels[mip] : NULL;
}

static inline uint64_t
loonggpu_color_view_offset(const struct loonggpu_image_view *view, unsigned layer)
{
   const unsigned mip = view->vk.base_mip_level;
   const unsigned slice = view->vk.base_array_layer + layer;
   if (view->block_texel)
      return loonggpu_image_raw_slice_offset(view->image, mip, slice);

   const struct loonggpu_image_level *level = loonggpu_color_view_level(view);
   return (level ? level->offset : 0) + loonggpu_image_slice_offset(view->image, mip, slice);
}

static inline bool
loonggpu_color_view_tiled(const struct loonggpu_image_view *view)
{
   /* Even a single-level depth attachment uses Morton tiles. */
   if (view->packed_depth_clear)
      return true;
   return view->block_texel ? loonggpu_raw_blocks_tiled(view->image) :
                             loonggpu_color_layout_tiled(view->image);
}

VK_DEFINE_HANDLE_CASTS(loonggpu_image_view, vk.base, VkImageView,
                       VK_OBJECT_TYPE_IMAGE_VIEW)

bool loonggpu_image_resolve_range(const struct vk_image *image,
                                 const VkImageSubresourceRange *range,
                                 VkImageSubresourceRange *resolved);

struct loonggpu_sampler_conversion {
   struct vk_ycbcr_conversion_state state;
   VkFilter min_filter, mag_filter;
   float min_lod, max_lod, lod_bias;
};

void loonggpu_lower_ycbcr(struct nir_shader *nir, const struct loonggpu_shader_layout *layout);

struct loonggpu_sampler {
   struct vk_object_base base;
   VkSamplerCreateInfo info;
   VkSamplerReductionMode reduction_mode;
   bool unsupported_extension;
   struct vk_ycbcr_conversion_state conversion;
};

VK_DEFINE_HANDLE_CASTS(loonggpu_sampler, base, VkSampler,
                       VK_OBJECT_TYPE_SAMPLER)

struct loonggpu_queue {
   struct vk_queue vk;
   bool normal_priority;
   /* Only this queue's runtime submit worker advances the tail. */
   uint32_t serial;
   uint64_t serial_point;
   struct loonggpu_job *last_submit;
   /* Queue-private IB storage for overlapping transfer submissions. */
   struct loonggpu_vk_bo *transfer_staging[4];
   /* Keep mapped graphics batches available across outstanding submits. */
   struct loonggpu_vk_bo *gfx_arenas[LOONGGPU_GFX_ARENA_SLOTS];
   /* The compute arena (KD, root, descriptor tables, dispatch stream).  Only
    * the host writes it, so a returned one can back the next dispatch of the
    * same shape without another GEM create or VM_BIND. */
   /* Arena ring: a dispatch reuses an idle slot instead of creating a GEM BO.
    * One slot is not enough because the next dispatch is recorded while the
    * previous one is still in flight, and a busy slot forces a fresh GEM
    * create + VM_BIND (measured 0.25-0.4 ms) for every second dispatch. */
   struct loonggpu_vk_bo *compute_arena[LOONGGPU_COMPUTE_ARENA_SLOTS];
};

VK_DEFINE_HANDLE_CASTS(loonggpu_queue, vk.base, VkQueue, VK_OBJECT_TYPE_QUEUE)

#define LOONGGPU_EXTERNAL_MEMORY_FD_TYPES (VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT | \
                                           VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT)
VkExternalMemoryHandleTypeFlags loonggpu_image_fd_types(VkFormat format, VkImageTiling tiling);
extern const struct vk_device_extension_table loonggpu_device_extensions;

VkResult loonggpu_init_sync_types(struct loonggpu_physical_device *pdev,
                                  struct util_sync_provider *provider);
VkResult loonggpu_device_check_status(struct vk_device *vk);

/* One compiled depth/stencil clear pipeline per attachment format and sample
 * count.  A clear is recorded many times per frame, so the pipeline (and the
 * program behind it) is built once per device instead of once per clear. */
#define LOONGGPU_DEPTH_CLEAR_PIPELINES 9
struct loonggpu_depth_clear_pipeline {
   VkFormat format;
   VkSampleCountFlagBits samples;
   VkPipeline pipeline;
};

struct loonggpu_device {
   struct vk_device vk;
   struct vk_pipeline_cache *resolve_cache;
   struct loonggpu_vk_device *core;
   struct loonggpu_vk_bo *border_table;
   uint32_t normal_gfx_queue;
   uint32_t queue_count;
   struct loonggpu_queue *queues;
   /* Serializes host descriptor updates, submission snapshots and resource teardown. */
   simple_mtx_t descriptor_lock;
   mtx_t address_buffers_lock;
   struct list_head address_buffers;
   const struct loonggpu_sparse_backend *sparse_backend;
   simple_mtx_t sparse_lock;
   uint64_t sparse_bytes;
   struct loonggpu_bo *sparse_holes;
   simple_mtx_t depth_clear_lock;
   VkPipelineLayout depth_clear_layout;
   struct loonggpu_depth_clear_pipeline depth_clear_pipelines[LOONGGPU_DEPTH_CLEAR_PIPELINES];
   uint32_t depth_clear_pipeline_count;
};

VkResult loonggpu_sparse_create(struct loonggpu_device *device, uint64_t size,
                                bool addressable, bool residency, uint64_t *va,
                                uint64_t *token, uint64_t *gpu_va,
                                struct loonggpu_device_memory **memory);
void loonggpu_sparse_destroy(struct loonggpu_device *device,
                             struct loonggpu_device_memory *memory);
VkResult loonggpu_sparse_submit(struct loonggpu_device *device,
                                const struct vk_queue_submit *submit);

VK_DEFINE_HANDLE_CASTS(loonggpu_device, vk.base, VkDevice, VK_OBJECT_TYPE_DEVICE)

static inline simple_mtx_t *
loonggpu_set_descriptor_lock(const struct loonggpu_descriptor_set *set)
{
   struct loonggpu_device *device =
      container_of(set->pool->base.device, struct loonggpu_device, vk);
   return &device->descriptor_lock;
}

void loonggpu_image_view_attach(struct loonggpu_device *device, struct loonggpu_image_view *view,
                                struct loonggpu_image *image);
void loonggpu_image_detach_views(struct loonggpu_device *device, struct loonggpu_image *image);

static inline bool
loonggpu_device_is_lost(struct loonggpu_device *device)
{
   return vk_device_is_lost(&device->vk) || loonggpu_winsys_error(device->core->ws);
}

/* Allocation, binding, mapping and memory-FD commands do not list DEVICE_LOST
 * in vk.xml's required-error sets, so this boundary reports UNKNOWN while the
 * internal loss state (loonggpu_device_is_lost(), retained owners, sticky
 * winsys error) stays intact.  Queue and synchronization commands keep their
 * own result contract and do return DEVICE_LOST.
 *
 * UNRESOLVED (MR-043): whether returning DEVICE_LOST here would be *more*
 * correct needs a per-command vk.xml reading plus CTS coverage of a lost
 * device; until then the masking side is pinned by the memory-FD test so the
 * divergence cannot drift silently. */
static inline VkResult
loonggpu_memory_api_result(VkResult result)
{
   return result == VK_ERROR_DEVICE_LOST ? VK_ERROR_UNKNOWN : result;
}

/* Optional semantic trace (LOONGGPU_TRACE=<path>): one line per synchronisation
 * event named by the handle the application used, so host tests can check
 * ordering that native sync objects express. */
void loonggpu_trace_event(const char *format, ...)
   __attribute__((format(printf, 1, 2)));

VkResult loonggpu_create_drm_physical_device(struct vk_instance *vk_instance,
                                             drmDevicePtr drm_device,
                                             struct vk_physical_device **pdev_out);
void loonggpu_physical_device_destroy(struct vk_physical_device *pdev);

VKAPI_ATTR void VKAPI_CALL
loonggpu_GetPhysicalDeviceQueueFamilyProperties2(
   VkPhysicalDevice physicalDevice, uint32_t *pQueueFamilyPropertyCount,
   VkQueueFamilyProperties2 *pQueueFamilyProperties);
VKAPI_ATTR void VKAPI_CALL
loonggpu_GetPhysicalDeviceMemoryProperties2(
   VkPhysicalDevice physicalDevice,
   VkPhysicalDeviceMemoryProperties2 *pMemoryProperties);

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateDevice(VkPhysicalDevice physicalDevice,
                      const VkDeviceCreateInfo *pCreateInfo,
                      const VkAllocationCallbacks *pAllocator,
                      VkDevice *pDevice);
VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroyDevice(VkDevice device,
                       const VkAllocationCallbacks *pAllocator);

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_QueueSubmit(VkQueue queue, uint32_t submitCount,
                     const VkSubmitInfo *pSubmits, VkFence fence);
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_QueueWaitIdle(VkQueue queue);
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_DeviceWaitIdle(VkDevice device);

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateFence(VkDevice device, const VkFenceCreateInfo *pCreateInfo,
                     const VkAllocationCallbacks *pAllocator,
                     VkFence *pFence);
VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroyFence(VkDevice device, VkFence fence,
                      const VkAllocationCallbacks *pAllocator);
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetFenceStatus(VkDevice device, VkFence fence);
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_ResetFences(VkDevice device, uint32_t fenceCount,
                     const VkFence *pFences);
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_WaitForFences(VkDevice device, uint32_t fenceCount,
                       const VkFence *pFences, VkBool32 waitAll,
                       uint64_t timeout);

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateImage(VkDevice device, const VkImageCreateInfo *pCreateInfo,
                     const VkAllocationCallbacks *pAllocator,
                     VkImage *pImage);
VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroyImage(VkDevice device, VkImage image,
                      const VkAllocationCallbacks *pAllocator);
VKAPI_ATTR void VKAPI_CALL
loonggpu_GetImageMemoryRequirements(VkDevice device, VkImage image,
                                   VkMemoryRequirements *pMemoryRequirements);
VKAPI_ATTR void VKAPI_CALL
loonggpu_GetImageMemoryRequirements2(VkDevice device,
                                     const VkImageMemoryRequirementsInfo2 *pInfo,
                                     VkMemoryRequirements2 *pMemoryRequirements);
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_BindImageMemory(VkDevice device, VkImage image,
                         VkDeviceMemory memory, VkDeviceSize memoryOffset);
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateImageView(VkDevice device,
                         const VkImageViewCreateInfo *pCreateInfo,
                         const VkAllocationCallbacks *pAllocator,
                         VkImageView *pView);
VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroyImageView(VkDevice device, VkImageView view,
                          const VkAllocationCallbacks *pAllocator);
/* Build the draw state block, preserving allocation errors. Encoding/state
 * failures return VK_ERROR_UNKNOWN with a diagnostic reason. */
struct loonggpu_vk_bo;
bool loonggpu_cmd_buffer_execute_transfers(struct loonggpu_cmd_buffer *buffer);
bool loonggpu_cmd_buffer_execute_transfer_range(struct loonggpu_cmd_buffer *buffer,
                                                 uint32_t first, uint32_t end);
VkResult loonggpu_draw_build_and_emit(struct loonggpu_device *device,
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
                                  char *error, size_t error_size);

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdBeginRendering(VkCommandBuffer commandBuffer,
                           const VkRenderingInfo *pRenderingInfo);
VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdEndRendering(VkCommandBuffer commandBuffer);
VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdSetViewport(VkCommandBuffer commandBuffer, uint32_t firstViewport,
                        uint32_t viewportCount,
                        const VkViewport *pViewports);
VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdSetScissor(VkCommandBuffer commandBuffer, uint32_t firstScissor,
                       uint32_t scissorCount, const VkRect2D *pScissors);
VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdSetBlendConstants(VkCommandBuffer commandBuffer,
                              const float blendConstants[4]);
VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdSetLineWidth(VkCommandBuffer commandBuffer, float lineWidth);
VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdSetStencilReference(VkCommandBuffer commandBuffer,
                                VkStencilFaceFlags faceMask,
                                uint32_t reference);
VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdSetDepthBounds(VkCommandBuffer commandBuffer, float minDepthBounds,
                           float maxDepthBounds);

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateGraphicsPipelines(VkDevice device, VkPipelineCache pipelineCache,
                                 uint32_t createInfoCount,
                                 const VkGraphicsPipelineCreateInfo *pCreateInfos,
                                 const VkAllocationCallbacks *pAllocator,
                                 VkPipeline *pPipelines);
VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdDrawIndirect(VkCommandBuffer commandBuffer, VkBuffer buffer,
                         VkDeviceSize offset, uint32_t drawCount,
                         uint32_t stride);
VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdDrawIndexedIndirect(VkCommandBuffer commandBuffer, VkBuffer buffer,
                                VkDeviceSize offset, uint32_t drawCount,
                                uint32_t stride);
VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdDrawIndirectCount(VkCommandBuffer commandBuffer, VkBuffer buffer,
                              VkDeviceSize offset, VkBuffer countBuffer,
                              VkDeviceSize countBufferOffset,
                              uint32_t maxDrawCount, uint32_t stride);
VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdDrawIndexedIndirectCount(VkCommandBuffer commandBuffer,
                                     VkBuffer buffer, VkDeviceSize offset,
                                     VkBuffer countBuffer,
                                     VkDeviceSize countBufferOffset,
                                     uint32_t maxDrawCount, uint32_t stride);
VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdDraw(VkCommandBuffer commandBuffer, uint32_t vertexCount,
                 uint32_t instanceCount, uint32_t firstVertex,
                 uint32_t firstInstance);
VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdBindVertexBuffers(VkCommandBuffer commandBuffer, uint32_t firstBinding,
                              uint32_t bindingCount, const VkBuffer *pBuffers,
                              const VkDeviceSize *pOffsets);

void loonggpu_descriptor_set_pack_images(struct loonggpu_descriptor_set *set);
VkResult loonggpu_allocate_push_set(struct loonggpu_cmd_buffer *cmd,
                                    VkDescriptorSetLayout layout, VkDescriptorSet *set);
bool loonggpu_descriptor_state_valid(const struct loonggpu_descriptor_state *state, uint32_t index);
/* Bytes occupied by the set's allocated hardware slots. */
uint32_t loonggpu_descriptor_set_table_bytes(
   const struct loonggpu_descriptor_set *set);
/* Byte offsets of each set's table inside a packed table block, in set order,
 * and the total block size.  Unbound/empty sets reuse the running offset. */
uint32_t loonggpu_descriptor_state_table_offsets(
   const struct loonggpu_descriptor_state *state,
   uint32_t offsets[LOONGGPU_DESCRIPTOR_SETS]);
uint32_t loonggpu_descriptor_state_table_bytes(
   const struct loonggpu_descriptor_state *state);
bool loonggpu_descriptor_state_pack(const struct loonggpu_descriptor_state *state,
                                    void *tables, size_t tables_size, bool *uses_opaque_border);
bool loonggpu_descriptor_state_pack_graphics(
   const struct loonggpu_descriptor_state *state, void *tables,
   size_t tables_size, bool *uses_border_table, uint32_t view_index);
void loonggpu_border_table_init(void *table);
bool loonggpu_sampler_resolve_border(uint32_t sampler[4], const uint32_t image[8],
                                     bool *uses_table, bool *fixed_opaque);
bool loonggpu_image_pack_descriptor(struct loonggpu_image_view *view,
				    uint32_t dst[8]);
bool loonggpu_sampler_pack_descriptor(struct loonggpu_sampler *sampler,
				      uint32_t dst[4]);

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateSampler(VkDevice device,
                       const VkSamplerCreateInfo *pCreateInfo,
                       const VkAllocationCallbacks *pAllocator,
                       VkSampler *pSampler);
VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroySampler(VkDevice device, VkSampler sampler,
                        const VkAllocationCallbacks *pAllocator);

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateDescriptorSetLayout(VkDevice device,
                                   const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
                                   const VkAllocationCallbacks *pAllocator,
                                   VkDescriptorSetLayout *pSetLayout);
VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroyDescriptorSetLayout(VkDevice device,
                                    VkDescriptorSetLayout setLayout,
                                    const VkAllocationCallbacks *pAllocator);
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreatePipelineLayout(VkDevice device,
                              const VkPipelineLayoutCreateInfo *pCreateInfo,
                              const VkAllocationCallbacks *pAllocator,
                              VkPipelineLayout *pPipelineLayout);
VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroyPipelineLayout(VkDevice device, VkPipelineLayout pipelineLayout,
                               const VkAllocationCallbacks *pAllocator);
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateDescriptorPool(VkDevice device,
                              const VkDescriptorPoolCreateInfo *pCreateInfo,
                              const VkAllocationCallbacks *pAllocator,
                              VkDescriptorPool *pDescriptorPool);
VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroyDescriptorPool(VkDevice device, VkDescriptorPool descriptorPool,
                               const VkAllocationCallbacks *pAllocator);
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_AllocateDescriptorSets(VkDevice device,
                                const VkDescriptorSetAllocateInfo *pAllocateInfo,
                                VkDescriptorSet *pDescriptorSets);
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_FreeDescriptorSets(VkDevice device, VkDescriptorPool descriptorPool,
                            uint32_t descriptorSetCount,
                            const VkDescriptorSet *pDescriptorSets);
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_ResetDescriptorPool(VkDevice device, VkDescriptorPool descriptorPool,
                             VkDescriptorPoolResetFlags flags);
VKAPI_ATTR void VKAPI_CALL
loonggpu_UpdateDescriptorSets(VkDevice device, uint32_t descriptorWriteCount,
                              const VkWriteDescriptorSet *pDescriptorWrites,
                              uint32_t descriptorCopyCount,
                              const VkCopyDescriptorSet *pDescriptorCopies);

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateHeadlessSurfaceEXT(VkInstance instance,
                                  const VkHeadlessSurfaceCreateInfoEXT *pCreateInfo,
                                  const VkAllocationCallbacks *pAllocator,
                                  VkSurfaceKHR *pSurface);
VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroySurfaceKHR(VkInstance instance, VkSurfaceKHR surface,
                           const VkAllocationCallbacks *pAllocator);
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetPhysicalDeviceSurfaceSupportKHR(VkPhysicalDevice physicalDevice,
                                            uint32_t queueFamilyIndex,
                                            VkSurfaceKHR surface,
                                            VkBool32 *pSupported);
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetPhysicalDeviceSurfaceCapabilitiesKHR(
   VkPhysicalDevice physicalDevice, VkSurfaceKHR surface,
   VkSurfaceCapabilitiesKHR *pSurfaceCapabilities);
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetPhysicalDeviceSurfaceFormatsKHR(VkPhysicalDevice physicalDevice,
                                            VkSurfaceKHR surface,
                                            uint32_t *pSurfaceFormatCount,
                                            VkSurfaceFormatKHR *pSurfaceFormats);
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetPhysicalDeviceSurfacePresentModesKHR(
   VkPhysicalDevice physicalDevice, VkSurfaceKHR surface,
   uint32_t *pPresentModeCount, VkPresentModeKHR *pPresentModes);
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateSwapchainKHR(VkDevice device,
                            const VkSwapchainCreateInfoKHR *pCreateInfo,
                            const VkAllocationCallbacks *pAllocator,
                            VkSwapchainKHR *pSwapchain);
VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroySwapchainKHR(VkDevice device, VkSwapchainKHR swapchain,
                             const VkAllocationCallbacks *pAllocator);
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetSwapchainImagesKHR(VkDevice device, VkSwapchainKHR swapchain,
                               uint32_t *pSwapchainImageCount,
                               VkImage *pSwapchainImages);
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_AcquireNextImageKHR(VkDevice device, VkSwapchainKHR swapchain,
                             uint64_t timeout, VkSemaphore semaphore,
                             VkFence fence, uint32_t *pImageIndex);
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_QueuePresentKHR(VkQueue queue, const VkPresentInfoKHR *pPresentInfo);

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_AllocateMemory(VkDevice device,
                        const VkMemoryAllocateInfo *pAllocateInfo,
                        const VkAllocationCallbacks *pAllocator,
                        VkDeviceMemory *pMemory);
VKAPI_ATTR void VKAPI_CALL
loonggpu_FreeMemory(VkDevice device, VkDeviceMemory memory,
                    const VkAllocationCallbacks *pAllocator);
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_MapMemory(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset,
                   VkDeviceSize size, VkMemoryMapFlags flags, void **ppData);
VKAPI_ATTR void VKAPI_CALL
loonggpu_UnmapMemory(VkDevice device, VkDeviceMemory memory);
VKAPI_ATTR void VKAPI_CALL
loonggpu_GetDeviceMemoryCommitment(VkDevice device, VkDeviceMemory memory,
                                   VkDeviceSize *pCommittedMemoryInBytes);

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateBuffer(VkDevice device,
                      const VkBufferCreateInfo *pCreateInfo,
                      const VkAllocationCallbacks *pAllocator,
                      VkBuffer *pBuffer);
VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroyBuffer(VkDevice device, VkBuffer buffer,
                       const VkAllocationCallbacks *pAllocator);
VKAPI_ATTR void VKAPI_CALL
loonggpu_GetBufferMemoryRequirements(VkDevice device, VkBuffer buffer,
                                     VkMemoryRequirements *pMemoryRequirements);
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_BindBufferMemory(VkDevice device, VkBuffer buffer,
                          VkDeviceMemory memory, VkDeviceSize memoryOffset);
VKAPI_ATTR void VKAPI_CALL
loonggpu_GetBufferMemoryRequirements2(VkDevice device,
                                      const VkBufferMemoryRequirementsInfo2 *pInfo,
                                      VkMemoryRequirements2 *pMemoryRequirements);

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateSemaphore(VkDevice device,
                         const VkSemaphoreCreateInfo *pCreateInfo,
                         const VkAllocationCallbacks *pAllocator,
                         VkSemaphore *pSemaphore);
VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroySemaphore(VkDevice device, VkSemaphore semaphore,
                          const VkAllocationCallbacks *pAllocator);
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_SignalSemaphore(VkDevice device, const VkSemaphoreSignalInfo *pInfo);
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_WaitSemaphores(VkDevice device, const VkSemaphoreWaitInfo *pInfo,
                        uint64_t timeout);
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetSemaphoreCounterValue(VkDevice device, VkSemaphore semaphore,
                                  uint64_t *pValue);

#endif /* LOONGGPU_PRIVATE_H */
