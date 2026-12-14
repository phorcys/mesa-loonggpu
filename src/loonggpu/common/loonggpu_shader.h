/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * Compute shader compilation: SPIR-V -> NIR -> LCO.
 *
 * This is the driver-facing wrapper around the compiler: it owns the
 * translation options (Vulkan address formats, entry point "main") and the
 * small set of compile options the compute stage needs, and returns the code
 * plus the numbers the kernel descriptor and MCS stream must carry.
 */
#ifndef LOONGGPU_SHADER_H
#define LOONGGPU_SHADER_H


#include <vulkan/vulkan_core.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "compiler/shader_enums.h"
#include "lco_shader_info.h"
#include "lco_error.h"

#define LOONGGPU_DESCRIPTOR_SLOTS 1024
/* One 64-bit compute sampling mask covers four sets. Higher slots are
 * always treated as sampled when checking fixed border colours. */
#define LOONGGPU_TRACKED_SLOTS_PER_SET 16
#define LOONGGPU_UPDATE_AFTER_BIND_SLOTS 500000u
#define LOONGGPU_MAX_POINT_SIZE 64.0f
/* Software component mask following the hardware image descriptor. */
#define LOONGGPU_TEXTURE_MASK_OFFSET 0x20
/* Four words per level: byte base, row pitch, slice pitch, log2 bytes/texel.
 * One nonresidency dword per GPU page follows the fixed-size header. */
#define LOONGGPU_RESIDENCY_HEADER 256
#define LOONGGPU_RESIDENCY_PAGE_SHIFT 14
#define LOONGGPU_TEXTURE_UNORM8 8u
#define LOONGGPU_STORAGE_IMAGE_EXTENT_OFFSET 0x10
#define LOONGGPU_STORAGE_IMAGE_SLICE_OFFSET 0x20
#define LOONGGPU_STORAGE_IMAGE_PITCH_OFFSET 0x30
#define LOONGGPU_STORAGE_IMAGE_DIM_BITS 13
#define LOONGGPU_STORAGE_IMAGE_PITCH_BITS 18
#define LOONGGPU_STORAGE_IMAGE_FORMAT_SHIFT (2 * LOONGGPU_STORAGE_IMAGE_DIM_BITS)
/* Buffer views use two extent bits below the format for the byte offset
 * into the first dword. The remaining low bits hold the texel count. */
#define LOONGGPU_TEXEL_BUFFER_OFFSET_SHIFT (LOONGGPU_STORAGE_IMAGE_FORMAT_SHIFT - 2)
#define LOONGGPU_STORAGE_IMAGE_TILED_BIT (1u << 31)

/* Driver and compiler share the physical descriptor-slot assignment. Binding
 * numbers remain API identities and need not be dense or smaller than 16. */
struct loonggpu_descriptor_binding {
   uint32_t binding;
   VkDescriptorType type;
   uint32_t count;
   VkShaderStageFlags stages;
   uint32_t slot;
   uint32_t inline_size, inline_offset;
   VkDescriptorBindingFlags flags;
   uint32_t extra_planes;
   /* Byte offset to the parallel software residency records, or zero. */
   uint32_t sparse_offset;
   bool immutable_isotropic;
   const struct loonggpu_sampler_conversion *conversions;
};

struct nir_shader;

struct loonggpu_shader_layout {
   void (*lower_ycbcr)(struct nir_shader *, const struct loonggpu_shader_layout *);
   bool sampler_minmax;
   bool sampler_anisotropy;
   bool non_seamless_cube;
   bool lower_wide_workgroups;
   uint32_t set_count;
   uint32_t binding_count[4];
   const struct loonggpu_descriptor_binding *bindings[4];
};

/* Low nibbles select the two fixed-function depth channels on outline
 * replay. A partially clipped point polygon requires its own draw. */
#define LOONGGPU_CLIPPED_POINT_POLYGON (1u << 8)

/* Word offsets in a captured GS vertex, including its strip marker. */
struct loonggpu_clip_layout {
   uint16_t position, distances[8];
   uint8_t clip_count, vertices;
   bool outline_depth;
   uint8_t flat[VARYING_SLOT_MAX], linear[VARYING_SLOT_MAX];
   uint16_t offsets[VARYING_SLOT_MAX];
};

struct loonggpu_xfb_layout {
   uint8_t buffers_written;
   uint16_t stride[4], count;
   struct {
      uint16_t source_word, offset;
      uint8_t buffer;
   } components[VARYING_SLOT_MAX * 4];
};

struct loonggpu_shader_binary {
	uint32_t *code;
	size_t code_size;		/* bytes */
	/* Stored immediately after the CPU copy of the instructions. */
	uint32_t constant_size;
	uint32_t num_sgprs;
	uint32_t num_vgprs;
	uint32_t shared_size;
	uint32_t local_size[3];
	uint32_t api_workgroup_invocations;
	uint64_t sampled_slots;
	bool dual_source_color, storage_depth_export;
	bool rounded_blend_alpha;
	bool broadcast_flat_outputs;
	uint16_t strip_stride, strip_vertices;
	struct loonggpu_clip_layout clip_layout;
	/* Application GS invocation count before instancing lowering. */
	uint16_t api_gs_invocations;
	bool sample_shading;
	/* Full compiler ABI record: export channels, clip distances, register
	 * counts and the rest of what a draw's state block has to carry. */
	struct lco_shader_info info;
};

/* At pixel rate the rasterizer supplies the ordinary color interpolation
 * streams. The query variant adds its own coverage input and counter store
 * after the application shader has been classified. */
static inline bool
loonggpu_fs_has_pixel_inputs(const struct lco_shader_info *fs)
{
   return !(fs->ps_input_ena & ~0x0026u) && !fs->uses_ssbo;
}

/* Independent of the cacheable binary. On failure all outputs are empty. */
struct loonggpu_compile_result {
   enum lco_status status;
   enum lco_failure_reason reason;
   enum lco_compile_stage completed_stage;
   mesa_shader_stage shader_stage;
};

struct nir_spirv_specialization;
struct lco_compile_options;
struct nir_shader;

struct loonggpu_compile_result
loonggpu_compile_depth_only_fs(unsigned samples, uint32_t mask, struct loonggpu_shader_binary *out);

/* Compile NIR after Vulkan descriptor lowering, preprocessing and stage
 * linkage. On success the caller owns code and its appended constant data. */
struct loonggpu_compile_result
loonggpu_compile_nir(struct nir_shader *nir, const struct lco_compile_options *options,
                          struct loonggpu_shader_binary *out);

/*
 * Compile one stage.  The compute stage gets the staged kernarg/push-constant
 * ABI; graphics stages get the Vulkan frontend flags (attributes and
 * sample positions keyed by Vulkan locations).  Inter-stage linkage
 * (varying masks) is not applied yet, which is the next graphics step.
 */
struct loonggpu_compile_result
loonggpu_shader_compile(mesa_shader_stage stage, const uint32_t *spirv,
			     size_t word_count, const char *entrypoint,
			     struct nir_spirv_specialization *specialization,
			     bool robust_buffer_access,
			     bool robust_image_access,
			     const struct loonggpu_shader_layout *layout,
			     struct loonggpu_shader_binary *out);

struct loonggpu_graphics_stage {
   /* Optional accumulator for this request, including generated variants. */
   uint64_t *compile_duration;
   const uint32_t *spirv;
   size_t word_count;
   const char *entrypoint;
   struct nir_spirv_specialization *specialization;
   uint8_t logic_float_targets;
   uint8_t blend_float_targets;
   /* The rounded A2 export takes static factors or loads both from the draw root. */
   bool dynamic_a2_factors;
   uint8_t a2_src_factor;
   uint8_t a2_dst_factor;
   const uint8_t *vertex_packed_formats;
   bool dynamic_vertex_stride;
   bool negative_one_to_one;
   bool point_polygons;
   bool fill_triangles;
   bool primitive_depth_bias;
   bool signed_depth;
   bool provoking_vertex_last;
};

enum loonggpu_fragment_variant {
   LOONGGPU_FS_NORMAL,
   LOONGGPU_FS_OCCLUSION,
   LOONGGPU_FS_SAMPLE_PASS,
   LOONGGPU_FS_OUTLINE,
   LOONGGPU_FS_VARIANT_COUNT,
};

enum loonggpu_depth_query_mode {
   LOONGGPU_DEPTH_QUERY_NONE,
   LOONGGPU_DEPTH_QUERY_COUNT,
   LOONGGPU_DEPTH_QUERY_SPLIT,
};

/*
 * Compile the linked graphics stages with a common channel layout on each
 * interface. Geometry and fragment stages are optional.
 */
struct loonggpu_compile_result
loonggpu_shader_link_compile(const struct loonggpu_graphics_stage *vertex,
                                  const struct loonggpu_graphics_stage *fragment,
                                  const struct loonggpu_graphics_stage *geometry,
			     const VkFormat *color_formats, uint32_t color_count,
                                  const VkPipelineMultisampleStateCreateInfo *multisample,
                                  bool rasterizer_discard,
                                  bool depth_clip_enable,
                                  bool force_depth_coverage,
                                  bool reads_sample_mask,
                                  enum loonggpu_depth_query_mode depth_query,
                                  enum mesa_prim topology,
                                  bool robust_buffer_access,
                                  bool robust_image_access,
                                  const struct loonggpu_shader_layout *layout,
                                  const uint32_t *vertex_divisors, unsigned vertex_attribute_count,
                                  uint32_t vertex_zero_stride_mask,
				  struct loonggpu_shader_binary *vs_out,
				  struct loonggpu_shader_binary *fs_out,
				  struct loonggpu_shader_binary *gs_out,
				  struct loonggpu_shader_binary *query_fs_out,
                             struct loonggpu_shader_binary *sample_fs_out,
                             struct loonggpu_shader_binary *query_vs_out,
                             struct loonggpu_shader_binary *counted_fs_out,
                             struct loonggpu_shader_binary *clip_out,
                             struct loonggpu_shader_binary *strip_stages,
                             struct loonggpu_shader_binary *outline_fs_out,
                             struct loonggpu_xfb_layout *xfb_out);

struct loonggpu_compute_shader {
	uint32_t scratch_size;
	struct lco_target_id target;
	uint32_t *code;
	size_t code_size;		/* bytes */
	uint32_t num_sgprs;
	uint32_t num_vgprs;
	uint32_t shared_size;
	uint32_t local_size[3];
	uint32_t api_workgroup_invocations;
	uint64_t sampled_slots;
};

/*
 * Compiles the SPIR-V module @spirv (with @word_count dwords) as a compute
 * shader.  On success the caller owns shader->code and must free() it; on
 * failure the result carries the backend diagnostic and shader->code is NULL.
 */
struct loonggpu_compile_result
loonggpu_compute_shader_compile(const uint32_t *spirv, size_t word_count,
                                const char *entrypoint,
                                struct nir_spirv_specialization *specialization,
                                bool robust_buffer_access,
                                bool robust_image_access,
                                const struct loonggpu_shader_layout *layout,
                                struct loonggpu_compute_shader *shader);

bool loonggpu_shader_lower_descriptors(struct nir_shader *nir,
                                       const struct loonggpu_shader_layout *layout);

void loonggpu_shader_lower_robust_images(struct nir_shader *nir);

#endif /* LOONGGPU_SHADER_H */
