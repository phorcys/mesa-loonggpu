/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONG_STATE_H
#define LOONG_STATE_H

#include "pipe/p_state.h"
#include "loonggpu/common/loong_address.h"

#include <stdbool.h>
#include <stdint.h>

#define LOONG_MAX_VERTEX_ELEMENTS 16
#define LOONG_MAX_VERTEX_BUFFERS 16
#define LOONG_MAX_TEXTURE_SAMPLERS 16
#define LOONG_MAX_TEXTURE_BINDINGS (LOONG_MAX_TEXTURE_SAMPLERS + 1)
/* Border table entries are 32 bytes apart (the float4 at the base, the
 * format-typed texel area at +16) and the sampler descriptor addresses them
 * in 8-byte units, so consecutive entries step by four.  One draw may carry
 * several distinct border colours, one entry each. */
#define LOONG_BORDER_ENTRY_INDEX_STEP 4
/* GL 3.1 minimum uniform blocks (12) plus the ordinary-uniform slot 0. */
#define LOONG_MAX_UBO_BINDINGS 12
#define LOONG_MAX_CONSTANT_BUFFERS (LOONG_MAX_UBO_BINDINGS + 1)
#define LOONG_MAX_SHADER_BUFFERS 16
/* The argument BO is a pure driver convention: shader records reference the
 * constant descriptors, so the regions can move together as long as every
 * consumer uses these macros.  Sizes meet the GL 3.0 minimum after the
 * state-tracker reserve: (4352/4 - 36) >= 1024 VS components and
 * (4352/4 - 4) >= 1024 FS components. */
#define LOONG_MAX_VS_CONSTANT_DATA 4352
#define LOONG_MAX_FS_CONSTANT_DATA 4352
#define LOONG_MAX_CONSTANT_DATA LOONG_MAX_VS_CONSTANT_DATA
#define LOONG_ARGUMENT_VS_CONSTANT_OFFSET 0x1d00
#define LOONG_ARGUMENT_FS_CONSTANT_OFFSET 0x200
#define LOONG_ARGUMENT_RESOURCE_DESCRIPTOR_OFFSET 0x1300
#define LOONG_ARGUMENT_VS_RESOURCE_DESCRIPTOR_OFFSET 0x1740
#define LOONG_ARGUMENT_VS_CONSTANT_DESCRIPTOR_OFFSET 0x1b80
#define LOONG_ARGUMENT_FS_CONSTANT_DESCRIPTOR_OFFSET 0x1b90
#define LOONG_ARGUMENT_ATTRIBUTE_DESCRIPTOR_OFFSET 0x1ba0
/* VS-direct xfb descriptors (4 slots x 4 dwords) and the per-draw record
 * span.  0x1ca0 keeps the slots clear of the 16 attribute descriptors
 * (0x1ba0..0x1ca0) and below the VS constants (0x1d00); the compiler's
 * LCO_ABI_XFB_*_OFFSET values are relative to the VS const root. */
#define LOONG_ARGUMENT_XFB_DESCRIPTOR_OFFSET 0x1ca0
#define LOONG_ARGUMENT_XFB_RECORD_COUNT_OFFSET 0x1ce0
/* Per-draw base vertex id for non-indexed XFB draws: the store address
 * uses (v0 - base) so a draw with start > 0 still lands at record 0 of
 * the current buffer offset. */
#define LOONG_ARGUMENT_XFB_RECORD_BASE_OFFSET 0x1cf8
/* Geometry-stage constant descriptor window, between the xfb record count
 * and the VS constants. */
#define LOONG_ARGUMENT_GS_CONSTANT_DESCRIPTOR_OFFSET 0x1ce4
/* Memory-payload xfb: the vertex stage writes per-vertex streamout records
 * (stride dwords) here and the SS kernel copies them into the
 * transform-feedback buffer.  The region stays clear of the
 * constant/attribute/resource regions below it. */
#define LOONG_ARGUMENT_XFB_PAYLOAD_OFFSET 0x2e00
#define LOONG_ARGUMENT_XFB_PAYLOAD_SIZE 0x100
/* The SS kernel's control dwords: {record_count, stride_bytes}. */
#define LOONG_ARGUMENT_XFB_CONTROL_OFFSET 0x2f00
/* Per-stage UBO descriptor tables (12 slots x 4 dwords each).  The compiler
 * offsets (LCO_ABI_*_UBO_DESCRIPTOR_OFFSET) are relative to each stage's
 * constant root. */
#define LOONG_ARGUMENT_VS_UBO_DESCRIPTOR_OFFSET 0x2f80
#define LOONG_ARGUMENT_FS_UBO_DESCRIPTOR_OFFSET 0x3040
/* Geometry-stage UBO descriptor table (12 slots x 4 dwords).  The GS constant
 * root is LOONG_ARGUMENT_GS_CONSTANT_DESCRIPTOR_OFFSET (0x1ce4), so the table
 * has to sit at constant-root + LCO_ABI_GS_UBO_DESCRIPTOR_OFFSET (0x247c).  The
 * GS resource table ends at 0x4160 and the GS-safe vertex constants start at
 * 0x4400: that 0x2a0 gap is the only free window wide enough for 12 slots.  A
 * writer that indexes its own table from 0 lands on the argument region's first
 * dwords while the selector reads through the FS base. */
#define LOONG_ARGUMENT_GS_UBO_DESCRIPTOR_OFFSET 0x4160
#define LOONG_ARGUMENT_FS_SSBO_DESCRIPTOR_OFFSET 0x3100
/* Indexed-XFB expansion upload descriptor: the VS loads original index
 * values from here when the draw was rewritten to non-indexed, so
 * gl_VertexID keeps the API index value while the record address uses the
 * sequential invocation id. */
#define LOONG_ARGUMENT_XFB_INDEX_DESCRIPTOR_OFFSET 0x3210
/* Geometry-stage constant data window: the GS constant root descriptor
 * (0x1ce4) points here.  The size is quoted in bytes, and the state tracker
 * turns it into GL_MAX_GEOMETRY_UNIFORM_COMPONENTS as (size / 4) - 4 *
 * MAX_CLIP_PLANES - 4: this driver has no native clip planes and no fixed
 * point size, so st lowers both into the default-uniform space.
 *
 * It is the same size the vertex stage has: 4352 bytes -> 1088 - 36 = 1052
 * components, above the 1024 that GLSL 1.50 and 3.30 require from this stage.
 *
 * It sits at the END of the argument layout because nothing below 0x3b20 has a
 * 4352-byte gap: the window above 0x3220 is bounded by the VS/GS SSBO tables,
 * the GS resource and GS UBO tables.  Moving only the *data* window keeps every
 * compiler ABI offset intact - those are relative to the GS constant root
 * descriptor at 0x1ce4, which does not move - and the descriptor written for
 * this stage points at whatever offset is named here.  A draw without a
 * geometry stage reserves only up to the GS SSBO table, so the zeroing of this
 * window is gated on a bound GS (see loong_state_write_draw_arguments). */
#define LOONG_ARGUMENT_GS_CONSTANT_OFFSET    (LOONG_ARGUMENT_GS_SAFE_VS_CONSTANT_OFFSET + LOONG_MAX_VS_CONSTANT_DATA)
#define LOONG_MAX_GS_CONSTANT_DATA LOONG_MAX_VS_CONSTANT_DATA
/* Slot-2 descriptor window in the rw root (the xfb buffer descriptor). */
#define LOONG_ARGUMENT_SLOT2_OFFSET 0x20
/* Vertex-stage scratch window (lco_abi.h LCO_ABI_VS_SCRATCH_*): a packed
 * buffer descriptor of the draw's scratch region followed by the per-instance
 * byte stride.  It sits between the XFB index descriptor (0x3210) and the
 * vertex storage descriptors (0x3b20), so every draw's argument block covers
 * it, and it is the vertex constant root (0x1b80) plus the compiler's
 * offset. */
#define LOONG_ARGUMENT_VS_SCRATCH_DESCRIPTOR_OFFSET 0x3280
#define LOONG_ARGUMENT_VS_SCRATCH_BYTES 0x20
/* Arena sizing for that window.  A draw's scratch is the per-invocation size
 * the compiled shader reports times its vertex/instance span, and two draws
 * must not share a region while both can be in flight (the shader addresses
 * slots by vertex id), so regions are bump-allocated from an arena.  A draw
 * that does not fit starts a new arena; the old one is retired, never freed,
 * because a queued submission may still reference it.  The cap on per-draw
 * scratch and on retired arenas keeps one context's memory bounded; a draw
 * beyond it is refused with a message. */
#define LOONG_SCRATCH_ARENA_BYTES (4u * 1024u * 1024u)
#define LOONG_SCRATCH_MAX_PER_DRAW (64u * 1024u * 1024u)
#define LOONG_SCRATCH_MAX_ARENAS 8u
#define LOONG_SCRATCH_ALIGN 64u

struct loong_bo;
struct loong_va;
struct loong_scratch_arena {
   struct loong_bo *bo;
   struct loong_va *va;
   uint64_t address;
   uint64_t size;
   uint64_t used;
};
/* Vertex/geometry SSBO descriptor tables (16 slots x 4 dwords each).  The
 * compiler's LCO_ABI_{VS,GS}_SSBO_DESCRIPTOR_OFFSET values are relative to
 * each stage's constant root, matching the FS table. */
#define LOONG_ARGUMENT_VS_SSBO_DESCRIPTOR_OFFSET 0x3b20
#define LOONG_ARGUMENT_GS_SSBO_DESCRIPTOR_OFFSET 0x3c20
/* Geometry-stage texture descriptors.  The GS owns this table and reaches it
 * through its own resource root, so a GS textureSize/texelFetch never reads the
 * fragment table.
 *
 * The table is LOONG_MAX_TEXTURE_BINDINGS (17) slots of 0x40 bytes, exactly
 * like the FS and VS tables, and LOONG_ARGUMENT_REQUIRED_SIZE covers it.  A GS
 * table placed closer to the VS SSBO descriptors would let a GS sampling five
 * or more units write slots 4..16 over them: the resource packing runs after
 * the SSBO packing, so nothing notices, and a storage load then dereferences an
 * image descriptor as a base/stride pair - the fault class the descriptor
 * audit in loong_state.c exists to prevent. */
#define LOONG_ARGUMENT_RESOURCE_DESCRIPTOR_SLOTS LOONG_MAX_TEXTURE_BINDINGS
#define LOONG_ARGUMENT_GS_RESOURCE_DESCRIPTOR_OFFSET 0x3d20
#define LOONG_ARGUMENT_GS_RESOURCE_DESCRIPTOR_BYTES \
   (LOONG_ARGUMENT_RESOURCE_DESCRIPTOR_SLOTS * LOONG_DESCRIPTOR_SLOT_SIZE)
/* Second vertex constant window, used only while a geometry stage is bound.
 * The geometry ABI packs its xfb record count/base, primitive-id fixup and GS
 * stats descriptor at the GS constant root (0x1ce4) plus compiler ABI offsets,
 * and that span (0x1e44..0x1e94) lies INSIDE the default vertex constant window
 * (0x1d00..0x2e00).  Writing those fields after the vertex constants makes a
 * vertex shader using more than 81 constant components read a descriptor dword
 * as a float.  The vertex constant descriptor is pointed here for GS draws,
 * which removes the overlap without moving the ABI. */
#define LOONG_ARGUMENT_GS_SAFE_VS_CONSTANT_OFFSET 0x4400
#define LOONG_ARGUMENT_REQUIRED_SIZE \
   (LOONG_ARGUMENT_GS_CONSTANT_OFFSET + LOONG_MAX_GS_CONSTANT_DATA)

struct loong_ubo_binding {
   struct pipe_resource *buffer;
   unsigned offset;
   unsigned size;
};

struct loong_vertex_elements {
   unsigned count;
   struct pipe_vertex_element elements[LOONG_MAX_VERTEX_ELEMENTS];
};

struct loong_context;

/* Shared by the CSO half and the descriptor-ABI half (loong_state_abi.c). */
bool loong_state_error(char *error, size_t error_size, const char *message);
bool loong_sampler_compare_function(enum pipe_compare_func function,
                                    uint8_t *hardware);

void loong_state_cso_digest_update(struct loong_context *ctx);
void loong_state_init(struct loong_context *ctx);
void loong_state_fini(struct loong_context *ctx);
/* Write this draw's argument block.  scratch_vertices is the highest vertex id
 * the draw can launch plus one and scratch_instances the instance count; a
 * vertex shader that spills (lco_shader_info::scratch_size) needs them to size
 * and address its scratch region, and a draw whose ids they cannot cover is
 * refused rather than submitted. */
bool loong_state_write_draw_arguments(struct loong_context *ctx,
                                      uint32_t xfb_record_count,
                                      uint32_t xfb_stride_bytes,
                                      uint64_t scratch_vertices,
                                      uint64_t scratch_instances, char *error,
                                      size_t error_size);
/* Release every vertex scratch arena (lco_abi.h LCO_ABI_VS_SCRATCH_*).
 * The caller must have established that no submission can reference them any
 * more: loong_draw_fini calls it after waiting for the batch, and the unit test
 * that drives the staging calls it to give the BO/VA counters back. */
void loong_state_scratch_fini(struct loong_context *ctx);
bool loong_state_bound_sampler_uses_border(const struct loong_context *ctx);
bool loong_state_stage_has_ubo(const struct loong_context *ctx,
                               mesa_shader_stage stage);
bool loong_state_stage_has_ssbo(const struct loong_context *ctx,
                                mesa_shader_stage stage);

struct loong_resource;

/* Both conditions a live GPU address has to satisfy: it is at or above the
 * driver's VA base, and it is at or above the mapping the descriptor was
 * derived from.  Exported so the pipeline (colour/depth bases) and the shader
 * roots can use the same test the descriptor packers do. */
bool loong_descriptor_address_usable(const struct loong_resource *resource,
                                     uint64_t address, uint64_t size);

/* Post-pack audit of one draw's argument region.  Unpacks every descriptor
 * record the hardware can dereference and rejects any record whose base
 * address is a non-zero value below the driver's VA base: there is no
 * legitimate GPU address there, and handing one to the GPU is a protection
 * fault that quarantines the pipe and costs a reboot.  Returns false with a
 * named record in @error instead of submitting it.  Pure function of the
 * region bytes, so the unit tests drive it with a local buffer.  @gs_active
 * tells it whether a geometry stage is bound: records only the GS dereferences
 * share the vertex constant window and must not be read as addresses when the
 * context has no GS (see the table comment in loong_state.c). */
void loong_state_poison_addresses(uint8_t *region, uint64_t value);
bool loong_state_verify_argument_region(const void *map, bool gs_active,
                                         struct loong_address_space space,
                                        char *error, size_t error_size);
/*
 * Count the descriptor records that are still all zero in a table belonging to
 * a stage the draw runs.  An absent binding is packed as a record pointing at
 * the null buffer, so a zero one means the table was never written - and a
 * shader that reads through it fetches from VA 0, which is a device fault.
 * Bit 0 = vertex, bit 1 = fragment, bit 2 = geometry, bit 3 = transform
 * feedback tables (only when the draw captures).  used_resources[0..2] are the
 * number of resource-table slots each stage can actually index: the compiler
 * compacts the units a stage samples into slots 0..n-1 and the packer writes
 * them in that order, so slots below n are fetched and slots at or above it are
 * never named.  Returns the number of zero records found.
 */
unsigned loong_state_audit_zero_tables(const void *map, unsigned active_mask,
                                       bool xfb_active,
                                       const unsigned *used_resources);
/* Snapshot bound resource-backed slot-0 constants before draw argument/cache
 * construction. User pointers were already copied by the binding callback. */
bool loong_refresh_constant_buffers(struct loong_context *ctx);

/* Refresh the stipple pattern texture row order to match the current
 * Flip Coordinate Y state (FBO draws see a top-down FragCoord). */
void loong_stipple_update(struct loong_context *ctx,
                          struct pipe_context *pctx);

#endif
