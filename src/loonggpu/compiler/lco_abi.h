/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_ABI_H
#define LCO_ABI_H

#include "compiler/shader_enums.h"

#include <stdbool.h>
#include <stdint.h>

/* Software profile for the LG200 encoding projection in isa/pinned. The
 * revision field is reserved for a documented stepping-specific variant. */
struct lco_target_id {
   uint32_t generation;
   uint32_t revision;
   uint32_t isa_schema;
   uint32_t abi_version;
};

/* LCO binary ABI v2 widens Vulkan descriptor offsets from 25 to 26
 * bits and carries sparse feedback metadata. DRM SHADER_ABI identifies
 * the hardware launch contract, independent of these userspace handles. */
#define LCO_LG200_TARGET_INIT { 200, 0, 1, 2 }

static inline bool
lco_target_is_lg200(struct lco_target_id id)
{
   const struct lco_target_id target = LCO_LG200_TARGET_INIT;
   return id.generation == target.generation && id.revision == target.revision &&
          id.isa_schema == target.isa_schema && id.abi_version == target.abi_version;
}

/* Zero-initialized options retain the original LG200 default. Explicit
 * requests name the complete profile, and binaries always name it explicitly. */
static inline bool
lco_target_request_supported(struct lco_target_id id)
{
   return (!id.generation && !id.revision && !id.isa_schema && !id.abi_version) ||
          lco_target_is_lg200(id);
}

/* Hardware slots 0..3 correspond to the standard Vulkan 4x positions
 * (7,3), (5,7), (3,1), (1,5) in eighths of a pixel. The fragment mask,
 * texture sample operand and driver state all use this permutation. */
static inline unsigned
lco_vulkan_sample_slot(unsigned sample)
{
   static const unsigned slots[4] = {2, 0, 3, 1};
   return slots[sample];
}

/* LG200 graphics-stage user SGPR roots. */
#define LCO_ABI_CONST_ROOT_LO 4
#define LCO_ABI_VS_CONST_ROOT_LO LCO_ABI_CONST_ROOT_LO
#define LCO_ABI_FS_RESOURCE_ROOT_LO 6
/* LoongVK descriptor handles use bits 0..25 for a byte offset within a set
 * and bits 26..27 for its index. The driver publishes four 16-byte pointer
 * records at the resource root. */
#define LCO_ABI_VK_DESCRIPTOR_SET_SHIFT 26
#define LCO_ABI_VK_DESCRIPTOR_SET_MASK 0x3u
#define LCO_ABI_VK_DESCRIPTOR_OFFSET_MASK ((1u << LCO_ABI_VK_DESCRIPTOR_SET_SHIFT) - 1u)
/* Bytes per descriptor slot, matching the driver's LOONG_DESCRIPTOR_SLOT_SIZE. */
#define LCO_ABI_VK_DESCRIPTOR_SLOT_SIZE 0x40u
#define LCO_ABI_VK_DESCRIPTOR_POINTER_STRIDE 0x10u
/* View level count at the start of the image metadata block. The hardware
 * last level must cover the full allocation to address array layers. */
#define LCO_ABI_VK_IMAGE_METADATA_OFFSET 0x20u
/* Metadata dword 1 holds the view's 8.8 LOD clamp and the sampler's
 * maximum tap count. Separate samplers use their own slot. */
#define LCO_ABI_VK_SAMPLER_ANISO_SHIFT 12u
#define LCO_ABI_VK_SAMPLER_ANISO_BITS 5u
#define LCO_ABI_VK_SAMPLER_NON_SEAMLESS_CUBE (1u << 17)
#define LCO_ABI_VK_SAMPLER_FIXED_LEVEL (1u << 18)
#define LCO_ABI_VK_IMAGE_SNORM8_VOLUME 0x10u
#define LCO_ABI_VK_DESCRIPTOR_SAMPLER_OFFSET 0x30u

/* The Vulkan vertex attribute root contains descriptors followed by one
 * uint32_t count of complete elements per attribute location. */
#define LCO_ABI_VK_VERTEX_ATTRIBUTE_SLOTS 32u
#define LCO_ABI_VK_VERTEX_ATTRIBUTE_STRIDE 16u
#define LCO_ABI_VK_VERTEX_ATTRIBUTE_COUNT_OFFSET \
   (LCO_ABI_VK_VERTEX_ATTRIBUTE_SLOTS * LCO_ABI_VK_VERTEX_ATTRIBUTE_STRIDE)

/* The resource root is read-only to shaders.  The driver builds it
 * (loongvk_resource_root_layout() packs the fixed root, the attribute
 * descriptors and the descriptor-set slots into one driver-private buffer)
 * and never exposes that buffer to the application, so no store the
 * application's shader issues can write it.  A load from the root is
 * therefore invariant across any other memory operation. */

/* Const-table slot of the argument-BO xfb descriptor (a full buffer
 * descriptor packed by the driver at const_root + 0x120; the vertex stage
 * loads it with load_s_flat_w4 for the VS-direct xfb stores). */
#define LCO_ABI_XFB_PAYLOAD_DESCRIPTOR_OFFSET 0x120
/* XFB descriptor stride: four packed dwords, matching the driver's
 * LOONG_ARGUMENT_XFB_DESCRIPTOR_OFFSET + buffer * 0x10. */
#define LCO_ABI_XFB_DESCRIPTOR_STRIDE 0x10
/* Per-draw record span (post-clip vertex count) packed by the driver at
 * const_root + 0x160: the VS-direct store guard redirects the padded
 * wave's out-of-range lanes to a safe address with it, so a wave padded to
 * max varyings cannot fault past the buffer. */
#define LCO_ABI_XFB_RECORD_COUNT_OFFSET 0x160
/* Base vertex id for XFB record addressing: record_id = v0 - base. */
#define LCO_ABI_XFB_RECORD_BASE_OFFSET 0x178
/* GS primitive-id fixup for the hardware LINE_LOOP + all-0xff restart
 * anomaly: the first primitive arrives with id == record_count.  The
 * driver packs the total when the anomaly applies (zero otherwise) and
 * the shader maps captured-id == fixup to zero. */
#define LCO_ABI_GS_PRIMITIVE_ID_FIXUP_OFFSET 0x188
/* Primitive ordinal of the first input in a split draw, relative to the
 * API draw and instance. The shader adds it to the per-submission
 * hardware ID. This is the second dword of the fixup vector. */
#define LCO_ABI_GS_PRIMITIVE_ID_BASE_OFFSET 0x18c
/* Driver-provided GS stats counter: a 4-dword buffer descriptor packed by
 * the driver at const_root + 0x1a0.  A loop-carried (counter-keyed)
 * geometry shader atomically adds its per-invocation emitted-vertex count
 * here at exit, so the driver can report PRIMITIVES_GENERATED/WRITTEN
 * without the declared max_vertices upper bound.  Zero disables it. */
#define LCO_ABI_GS_STATS_DESCRIPTOR_OFFSET 0x1a0
/* Indexed-XFB expansion descriptor (original index upload) packed by the
 * driver at LOONG_ARGUMENT_XFB_INDEX_DESCRIPTOR_OFFSET; constant-root
 * relative. */
#define LCO_ABI_XFB_INDEX_DESCRIPTOR_OFFSET 0x1690
/* Per-stage UBO descriptor tables (constant root relative).  Descriptor 0
 * stays the ordinary-uniform buffer; descriptor n (1..12) is slot n-1 of
 * the stage's 12-slot table. */
#define LCO_ABI_VS_UBO_DESCRIPTOR_OFFSET 0x1400
#define LCO_ABI_FS_UBO_DESCRIPTOR_OFFSET 0x14b0
/* Geometry-stage UBO table (constant-root relative).  The GS has a
 * constant root of its own (LOONG_ARGUMENT_GS_CONSTANT_DESCRIPTOR_OFFSET,
 * 0x1ce4), so it needs a dedicated base: the fragment offset would address
 * the middle of the fragment SSBO table there, and the descriptor the
 * selector dereferenced would be a storage record rather than the bound
 * uniform block.  The driver stages the GS table at
 * LOONG_ARGUMENT_GS_UBO_DESCRIPTOR_OFFSET and the two are tied by
 *   LOONG_ARGUMENT_GS_CONSTANT_DESCRIPTOR_OFFSET
 *     + LCO_ABI_GS_UBO_DESCRIPTOR_OFFSET
 *     == LOONG_ARGUMENT_GS_UBO_DESCRIPTOR_OFFSET
 * which gallium/drivers/loong/loong_state_abi.c asserts at compile time. */
#define LCO_ABI_GS_UBO_DESCRIPTOR_OFFSET 0x247c
#define LCO_ABI_UBO_DESCRIPTOR_STRIDE 0x10
#define LCO_ABI_MAX_UBO_DESCRIPTORS 12
/* Per-stage SSBO descriptor tables (constant-root relative).  The fragment
 * table sits in the FS constant window at 0x1570; the vertex and geometry
 * tables get their own driver-packed windows so a VS/GS storage block is
 * hydrated from that stage's bindings instead of aliasing the FS table. */
#define LCO_ABI_FS_SSBO_DESCRIPTOR_OFFSET 0x1570
#define LCO_ABI_VS_SSBO_DESCRIPTOR_OFFSET 0x1fa0
#define LCO_ABI_GS_SSBO_DESCRIPTOR_OFFSET 0x1f3c
#define LCO_ABI_SSBO_DESCRIPTOR_STRIDE 0x10
#define LCO_ABI_MAX_SSBO_DESCRIPTORS 16
/* Compute-stage (CPIPE) packed descriptor tables (constant-root relative).
 * A compute shader needs its own windows for the same reason VS and GS do:
 * a compute UBO/SSBO binding must be hydrated from the compute pipeline's
 * descriptor state instead of aliasing a graphics stage's table.  The pair
 * sits above the VS SSBO table, clear of the xfb records packed at
 * 0x120..0x1a0, and below the 0x4000 push-constant window; the static
 * asserts below pin both spans.
 *
 * DRIVER CONTRACT: the driver must stage the compute stage's 12-slot UBO
 * table at LCO_ABI_CS_UBO_DESCRIPTOR_OFFSET and its 16-slot SSBO table at
 * LCO_ABI_CS_SSBO_DESCRIPTOR_OFFSET, in the same packed buffer-descriptor
 * form the graphics tables use and relative to the hydrated compute
 * constant root.  Nothing else may occupy those windows while a compute
 * shader is compiled.  The compiler reads exactly these offsets. */
#define LCO_ABI_CS_UBO_DESCRIPTOR_OFFSET 0x20a0
#define LCO_ABI_CS_SSBO_DESCRIPTOR_OFFSET 0x2160

/* The LG200 general-source selector table (u-l-i-g, docs/gpu/isa/operands.md)
 * assigns 0x00..0x65 to ordinary scalar registers. */
#define LCO_ABI_ORDINARY_SGPR_COUNT 102

/*
 * Lanes per wave, i.e. the size of a subgroup.
 *
 * Each of the four predicate words p0..p3 holds one bit per lane of the
 * same wave. The supported compute launch uses ceil(lanes / 32) in
 * rsrc1's group_wave_num field.
 */
#define LCO_ABI_WAVE_SIZE 32

/* GS allocator policy. lco_ra_mark_abi_registers reserves the emit ABI's
 * live words inside s0..s11 before assigning mask temporaries. */
#define LCO_ABI_LANE_MASK_WINDOW 12
/* Eight-bit vector register index. The graphics Shader Info builder handles
 * the full-file high-water mark when writing its count field. */
#define LCO_ABI_VISIBLE_VGPR_COUNT 256
/* The first set bit exports the near plane, the second the far plane. */
static inline unsigned
lco_depth_plane_mask(unsigned payload, unsigned appended, unsigned reused)
{
   return (((1u << appended) - 1) << payload) | reused;
}

/* Scale before fixed-function interpolation to preserve sub-pixel depth differences. */
#define LCO_ABI_DEPTH_DISTANCE_SCALE_BITS 0x4b800000u /* 2^24 */

/* Compute KD rsrc0 stores ceil(VGPRs / 4) in a six-bit field.  256 would
 * encode as granule 64 and wrap to zero, so the largest representable compute
 * allocation is 63 * 4 = 252 registers.  Graphics uses a different ABI and
 * keeps the full visible v0..v255 range above. */
#define LCO_ABI_COMPUTE_VGPR_COUNT 252

/* The draw-state vertex offset is already applied to the initial VS ID. */
#define LCO_ABI_VERTEX_ID_VGPR 0
#define LCO_ABI_INSTANCE_ID_VGPR 1

/*
 * Compute (CPIPE) dispatch-id ABI.
 *
 * A compute shader receives:
 *   - group (workgroup) id  in ordinary SGPRs, immediately after the
 *     kernel's own scalar registers: s[kernel_sgpr_cnt + 0..2] = x, y, z.
 *   - local invocation id in VGPRs v0/v1/v2 = x, y, z (per-lane).
 *   - grid/group sizes from the implicit-argument block, a fixed region the
 *     host writes after the user arguments.  Its layout:
 *
 *       +0   u32  block_count_x      (grid size in workgroups)
 *       +4   u32  block_count_y
 *       +8   u32  block_count_z
 *       +12  u16  group_size_x       (local size)
 *       +14  u16  group_size_y
 *       +16  u16  group_size_z
 *       +18  u16  remainder_x
 *       +20  u16  remainder_y
 *       +22  u16  remainder_z
 *       +24  u16  grid_dims
 *       +32  i64  global_offset_x
 *       +40  i64  global_offset_y
 *       +48  i64  global_offset_z
 *
 * The block is reached from the KERNARG POINTER (s[6:7], below), not from a
 * constant root: compute has no constant-root register.  The driver declares
 * it staged with lco_compile_options::cs_implicit_arg_staged and gives its
 * distance from the kernarg pointer in cs_implicit_arg_offset.  The block
 * layout itself is fixed; only that distance is a driver choice.
 */
/*
 * The implicit-argument (kernarg) pointer arrives in the SGPR pair the kernel
 * descriptor's flags enable with en_sgpr_kernarg_ptr (bit 5 of +0x00; the
 * compute flags word 0x0fac sets it).  Every hidden-argument address is
 * s[6:7] + (user_arg_size + field offset).
 *
 * This is NOT the graphics constant root (LCO_ABI_CONST_ROOT_LO = 4, which
 * the ISA defines only for vertex/geometry/fragment).  Compute has no
 * constant-root register, so nothing populates s[4:5] for this stage.
 */
#define LCO_ABI_CS_KERNARG_SGPR_LO 6
#define LCO_ABI_CS_GROUP_ID_SGPR 11
#define LCO_ABI_CS_GROUP_ID_COUNT 3u
/* LCO spill-layout ceiling, also used by loonggpu_mcs_lds_representable().
 * The Vulkan launch additionally checks LOONGGPU_MAX_COMPUTE_SHARED_MEMORY
 * in loonggpu_compute_launch_valid() before programming the descriptor. */
#define LCO_ABI_COMPUTE_LDS_BYTES (128u * 1024u)
#define LCO_ABI_VK_CS_LDS_BYTES (32u * 1024u)

static inline uint32_t
lco_compute_lds_limit(uint32_t launch_limit)
{
   return launch_limit && launch_limit < LCO_ABI_COMPUTE_LDS_BYTES
             ? launch_limit : LCO_ABI_COMPUTE_LDS_BYTES;
}
/* The hardware writes group_id_x/y/z into s11-s13; a launch that describes
 * fewer SGPRs than this window would leave the registers the shader reads
 * outside the count it reports.  The compiler intentionally reports only the
 * ordinary allocatable high-water, so the launch carrier applies this floor. */
#define LCO_ABI_CS_ABI_SGPR_COUNT \
   (LCO_ABI_CS_GROUP_ID_SGPR + LCO_ABI_CS_GROUP_ID_COUNT)
#define LCO_ABI_CS_BLOCK_COUNT_OFFSET 0u
#define LCO_ABI_CS_GROUP_SIZE_OFFSET 12u
#define LCO_ABI_CS_REMAINDER_OFFSET 18u
#define LCO_ABI_CS_GRID_DIMS_OFFSET 24u
#define LCO_ABI_CS_GLOBAL_OFFSET_OFFSET 32u

/* Unlinked semantic-to-physical varying layout returned to the driver.
 * bases[] holds the dense LG200 fragment-attribute window, components[] the
 * local vec4 mask, and modes[] the interpolation stream selection. */
struct lco_varying_layout {
   uint64_t slots;
   uint8_t bases[VARYING_SLOT_MAX];
   uint8_t components[VARYING_SLOT_MAX];
   uint8_t modes[VARYING_SLOT_MAX];
};

/*
 * Push-constant staging inside the hydrated constant root: the driver copies
 * up to LOONGVK_MAX_PUSH_CONSTANTS bytes to this fixed byte offset of the
 * root buffer, and push-constant loads read them with a scalar flat load.
 */
#define LCO_ABI_PUSH_CONSTANT_OFFSET 0x4000
#define LCO_ABI_PUSH_CONSTANT_MAX 256
/* Frontend-owned per-draw values follow the application push-constant
 * window.  The first aligned vector carries the Vulkan draw-parameter
 * builtins.  A second vector carries software-replayed graphics builtins;
 * only its first dword (ViewIndex) is currently assigned. */
#define LCO_ABI_DRAW_PARAMS_OFFSET                                         \
   (LCO_ABI_PUSH_CONSTANT_OFFSET + LCO_ABI_PUSH_CONSTANT_MAX)
#define LCO_ABI_DRAW_PARAMS_SIZE 0x40
/* The fragment root uses the vertex base-instance word for the API sample mask. */
#define LCO_ABI_FS_SAMPLE_MASK_OFFSET LCO_ABI_DRAW_PARAMS_OFFSET
/* VS/GS only. The fragment stage has a separate root for sample state. */
#define LCO_ABI_LAYER_RECORD_PARAMS_OFFSET (LCO_ABI_DRAW_PARAMS_OFFSET + 48)
#define LCO_ABI_INTERPOLATION_CENTER_OFFSET (LCO_ABI_DRAW_PARAMS_OFFSET + 48)
/* Vulkan sample bit selected for a single pixel-rate pass. */
#define LCO_ABI_SAMPLE_PASS_MASK_OFFSET (LCO_ABI_DRAW_PARAMS_OFFSET + 52)
/* Vulkan blendConstants[3] for the RGB10A2 fragment epilogue. */
#define LCO_ABI_BLEND_CONSTANT_ALPHA_OFFSET (LCO_ABI_DRAW_PARAMS_OFFSET + 56)
/* Low two bytes are the source and destination pipe alpha blend factors. */
#define LCO_ABI_A2_BLEND_FACTORS_OFFSET (LCO_ABI_DRAW_PARAMS_OFFSET + 60)
/* A buffer descriptor for the graphics stage's immutable compiler data. */
#define LCO_ABI_SHADER_CONSTANTS_OFFSET (LCO_ABI_PUSH_CONSTANT_OFFSET - 16)
/* Per-stage descriptor for shader-side 64-bit query accumulation. */
#define LCO_ABI_QUERY_DESCRIPTOR_OFFSET (LCO_ABI_SHADER_CONSTANTS_OFFSET - 16)
/*
 * Driver-hidden compute window, at the same position relative to the
 * push-constant root that the graphics draw-parameter block occupies.
 *
 * Compute has no draw-parameter block, so the graphics carve-out below does
 * not cover it and this is its equivalent.  It carries the scratch (private)
 * segment base: a flat access is an ABSOLUTE 64-bit address pair whose scalar
 * pair position holds the architectural zero source, so the hardware adds no
 * implicit private-segment base and the shader cannot derive the segment
 * address by itself. The driver stages the base and the low 32 bits of
 * the first workgroup's linear byte offset. Only driver-generated loads
 * with a zero NIR range may reach this window. */
#define LCO_ABI_CS_HIDDEN_OFFSET LCO_ABI_PUSH_CONSTANT_MAX
#define LCO_ABI_CS_SCRATCH_ORIGIN_OFFSET (LCO_ABI_CS_HIDDEN_OFFSET + 8u)
#define LCO_ABI_CS_HIDDEN_SIZE 0x10u
/*
 * Size of the compute implicit-argument block the selectors read.
 *
 * There is deliberately NO const-root offset constant for it: the block is
 * reached from the kernarg pointer in s[6:7], not from the constant root
 * (compute has no constant-root register).  The driver declares it staged and
 * gives its distance from the kernarg pointer via
 * lco_compile_options::cs_implicit_arg_staged / ::cs_implicit_arg_offset.
 *
 * 64 bytes covers every field these selectors read (through +48), which
 * bounds the geometry region; it says nothing about the total kernarg
 * segment size.
 */
#define LCO_ABI_CS_IMPLICIT_ARG_SIZE 64
#define LCO_ABI_BASE_INSTANCE_OFFSET LCO_ABI_DRAW_PARAMS_OFFSET
#define LCO_ABI_INSTANCE_ID_OFFSET (LCO_ABI_DRAW_PARAMS_OFFSET + 4)
#define LCO_ABI_BASE_VERTEX_OFFSET (LCO_ABI_DRAW_PARAMS_OFFSET + 8)
#define LCO_ABI_DRAW_ID_OFFSET (LCO_ABI_DRAW_PARAMS_OFFSET + 12)
#define LCO_ABI_VIEW_INDEX_OFFSET (LCO_ABI_DRAW_PARAMS_OFFSET + 16)
/* Driver-private advanced-blend snapshot row stride. */
#define LCO_ABI_ADVANCED_BLEND_STRIDE_OFFSET (LCO_ABI_DRAW_PARAMS_OFFSET + 20)
/* Per-draw analytic cube-LOD axis scales staged by the frontend: two
 * floats (1.0/viewport.width, 1.0/viewport.height) at dwords 6 and 7.
 * The seamless cube lowering replaces an exploded HW fragment-derivative
 * axis with the analytic per-pixel scale, which exactly reproduces the
 * CTS reference LOD for cell-viewport quads. */
#define LCO_ABI_VIEWPORT_SCALE_OFFSET (LCO_ABI_DRAW_PARAMS_OFFSET + 24)
/* Per-draw cube sampler filter flags (dword 8): bit0 = mipmap mode LINEAR
 * (two-level LOD blend), bit1 = min filter LINEAR (seamless cube tap
 * remap).  Staged by the frontend from the FS cube sampler's state so the
 * seamless lowering reproduces the reference filter path exactly. */
#define LCO_ABI_CUBE_FILTER_FLAGS_OFFSET (LCO_ABI_DRAW_PARAMS_OFFSET + 32)
/* Per-draw cube sampler LOD clamp (dwords 9 and 10): the bound sampler's
 * minLod/maxLod floats, staged by the frontend (defaults -1000.0/+1000.0,
 * a no-op range, when no sampler is bound).  The seamless cube lowering
 * clamps the derived LOD to this range before mip-level selection and the
 * blend fraction, exactly like the reference (gluTextureTestUtil clamps
 * computeCubeLodFromDerivates to params.minLod/maxLod).  Vulkan requires
 * the sampler clamp: a non-mipmap filter test sampler (mapSampler) reports
 * maxLod=0.25 so the clamped LOD always selects level 0. */
#define LCO_ABI_CUBE_LOD_CLAMP_OFFSET (LCO_ABI_DRAW_PARAMS_OFFSET + 36)
/* The private blend table follows all four application set windows. */
#define LCO_ABI_ADVANCED_BLEND_DESCRIPTOR_HANDLE \
   ((LCO_ABI_VK_DESCRIPTOR_SET_MASK + 1u) << LCO_ABI_VK_DESCRIPTOR_SET_SHIFT)
#define LCO_ABI_LAYER_RECORD_HANDLE (LCO_ABI_ADVANCED_BLEND_DESCRIPTOR_HANDLE + 16)
#define LCO_ABI_FS_INVOCATIONS_HANDLE (LCO_ABI_LAYER_RECORD_HANDLE + 16)
#define LCO_ABI_FS_INVOCATIONS_DESCRIPTOR_OFFSET (LCO_ABI_QUERY_DESCRIPTOR_OFFSET - 16)
/* Private final-stage query stream. The header contains the invocation
 * count and the last writable block index. Position and packed distances
 * follow a VS instance/vertex key or a GS strip marker. */
#define LCO_ABI_CLIP_RECORD_HANDLE (LCO_ABI_FS_INVOCATIONS_HANDLE + 16)
#define LCO_ABI_CLIP_RECORD_DESCRIPTOR_OFFSET (LCO_ABI_QUERY_DESCRIPTOR_OFFSET - 16)
#define LCO_ABI_LAYER_RECORD_DESCRIPTOR_OFFSET LCO_ABI_QUERY_DESCRIPTOR_OFFSET
/* Signed outline depth and occlusion accumulation are exclusive FS passes. */
#define LCO_ABI_OUTLINE_DEPTH_HANDLE (LCO_ABI_CLIP_RECORD_HANDLE + 16)
#define LCO_ABI_OUTLINE_WIDTH_OFFSET LCO_ABI_INSTANCE_ID_OFFSET
struct lco_outline_depth_record {
   uint32_t depth_bits;
   float coverage_alpha;
};

#define LCO_ABI_ADVANCED_BLEND_POINTER_OFFSET \
   ((LCO_ABI_VK_DESCRIPTOR_SET_MASK + 1u) * LCO_ABI_VK_DESCRIPTOR_POINTER_STRIDE)

/* The Vulkan compute kernarg starts with the same descriptor pointer table. */
#define LCO_ABI_VK_CS_IMPLICIT_ARG_OFFSET \
   (LCO_ABI_ADVANCED_BLEND_POINTER_OFFSET + LCO_ABI_VK_DESCRIPTOR_POINTER_STRIDE)

/* Per-layer replay layer: dword 11 of the draw-parameter vector (the draw
 * parameters occupy dwords 0..10).  The LG200 has no found per-primitive layer
 * carrier, so a geometry shader whose gl_Layer varies per primitive is
 * emulated by replaying the draw once per framebuffer layer: the frontend
 * points the color/depth surface base at layer L and stages L here, the
 * geometry stage keeps only the primitives whose gl_Layer equals the staged
 * layer, and the fragment stage lowers the gl_Layer builtin to it.
 *
 * The frontend always stages a concrete layer: L for a replayed layer, the
 * shader's constant gl_Layer for the constant-layer fast path, and 0 for
 * every submission that is not replayed (which renders into the framebuffer's
 * first layer, the only layer a conformant shader can name there).  The
 * geometry guard must therefore be a single compare against a concrete
 * value: a branch condition that folds to "keep everything" makes the
 * hardware skip the emit even when the mask is all ones.
 *
 * Both stages read the value with one 16-byte constant load, which
 * returns the whole vector: it is component 3 of the quad at
 * LCO_ABI_LAYER_FILTER_QUAD_OFFSET.  LCO_ABI_LAYER_FILTER_LAYER_MASK masks the
 * reserved high bit out of the staged value. */
#define LCO_ABI_LAYER_FILTER_OFFSET (LCO_ABI_DRAW_PARAMS_OFFSET + 44)
#define LCO_ABI_LAYER_FILTER_QUAD_OFFSET (LCO_ABI_DRAW_PARAMS_OFFSET + 32)
#define LCO_ABI_LAYER_FILTER_LAYER_MASK 0x7fffffffu

/* Vertex-stage scratch (private) memory, constant-root relative.
 *
 * A compute invocation's private segment is sized by the workgroup and
 * addressed by the flattened local invocation id, so its base reaches the
 * shader through the compute hidden window.  A vertex stage has no workgroup,
 * so the spill slots of a vertex shader live in a driver-allocated scratch
 * buffer and the driver stages that buffer's address in the packed
 * buffer-descriptor form this compiler already uses for storage buffers:
 *
 *   LCO_ABI_VS_SCRATCH_DESCRIPTOR_OFFSET  four dwords: the scratch buffer
 *     descriptor (base, stride, size, format), addressed exactly like an SSBO
 *     record except that the driver owns it.
 *   LCO_ABI_VS_SCRATCH_STRIDE_OFFSET      four dwords: the per-instance byte
 *     stride in dword 0, i.e. the gap between instance i and instance i+1 in
 *     the buffer.  Only the driver knows it: it is the draw's vertex count
 *     times the per-invocation scratch size.
 *
 * A spilled value's byte offset into the descriptor is
 *
 *   vertex_id * scratch_size + instance_id * instance_stride + slot_offset
 *
 * with vertex_id in v0 and instance_id in v1 (LCO_ABI_VERTEX_ID_VGPR and the
 * next register) and scratch_size the per-invocation size the compiler reports
 * (lco_shader_info::scratch_size).  The driver sizes the buffer
 * instance_count * instance_stride bytes; the vertex id it stages for must
 * already include the draw's base vertex, exactly as it does for the id v0
 * carries, or the descriptor has to cover that offset too.
 *
 * Both windows are driver-owned and immutable for the draw; the shader only
 * reads them.  A driver that stages neither must not tell the compiler to use
 * them (lco_compile_options::graphics_scratch_staged): a shader that read an
 * unstaged descriptor would fault instead of failing to compile.  They sit in
 * the gap between the XFB index descriptor and the vertex storage-buffer table
 * of the constant-root layout, so nothing else may occupy them while a vertex
 * shader is compiled.
 */
#define LCO_ABI_VS_SCRATCH_DESCRIPTOR_OFFSET 0x1700
#define LCO_ABI_VS_SCRATCH_STRIDE_OFFSET 0x1710
#define LCO_ABI_VS_SCRATCH_SIZE 0x20

/* Sampler-descriptor word 0 carries the three per-axis address modes in bits
 * 0..8 (Clamp X/Y/Z, three bits each).  The explicit-LOD lowering's mip load
 * bypasses the sampler unit and clamps into the level unconditionally, so it
 * must read the mode back to reproduce REPEAT: these values mirror
 * `enum LG200_SAMPLER_CLAMP` in the genxml descriptor definition, which is
 * not on the compiler include path.  A mismatch is caught by the explicit-LOD
 * clamp/repeat CTS pair. */
#define LCO_ABI_SAMPLER_CLAMP_OFFSET 0u
#define LCO_ABI_SAMPLER_CLAMP_WIDTH 3u
#define LCO_ABI_SAMPLER_CLAMP_REPEAT 0u
#define LCO_ABI_SAMPLER_CLAMP_MIRROR_REPEAT 1u
#define LCO_ABI_SAMPLER_CLAMP_EDGE 2u
#define LCO_ABI_SAMPLER_CLAMP_MIRROR_EDGE 3u
#define LCO_ABI_SAMPLER_CLAMP_BORDER 6u

/* The compute tables and the driver-owned draw-parameter carve-out are
 * compiler/driver contracts.  Keep their spans compile-time checked here so a
 * later offset edit cannot silently overlap the push-constant window or the
 * neighbouring table. */
_Static_assert(LCO_ABI_CS_SSBO_DESCRIPTOR_OFFSET ==
                  LCO_ABI_CS_UBO_DESCRIPTOR_OFFSET +
                     LCO_ABI_MAX_UBO_DESCRIPTORS * LCO_ABI_UBO_DESCRIPTOR_STRIDE,
               "compute UBO table must end at the compute SSBO table");
_Static_assert(LCO_ABI_CS_SSBO_DESCRIPTOR_OFFSET +
                  LCO_ABI_MAX_SSBO_DESCRIPTORS * LCO_ABI_SSBO_DESCRIPTOR_STRIDE <=
                  LCO_ABI_PUSH_CONSTANT_OFFSET,
               "compute SSBO table must stay below push constants");
_Static_assert(LCO_ABI_LAYER_FILTER_OFFSET + 4 <=
                  LCO_ABI_DRAW_PARAMS_OFFSET + LCO_ABI_DRAW_PARAMS_SIZE,
               "layer filter must fit the draw-parameter block");
_Static_assert(LCO_ABI_LAYER_FILTER_QUAD_OFFSET + 16 <=
                  LCO_ABI_DRAW_PARAMS_OFFSET + LCO_ABI_DRAW_PARAMS_SIZE,
               "layer filter quad must fit the draw-parameter block");

#endif
