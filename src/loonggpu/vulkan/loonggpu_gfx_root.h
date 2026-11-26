/* Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * Graphics constant root.
 *
 * The root buffer is what the shaders' const/rw/constant pointers name: push
 * constants at LCO_ABI_PUSH_CONSTANT_OFFSET and the draw-parameter vector at
 * LCO_ABI_DRAW_PARAMS_OFFSET, both fixed by the compiler ABI (lco_abi.h).
 * Each shader stage uses a separate constant-root region. The descriptor root is shared
 * and lives in a separate managed buffer.
 */
#ifndef LOONGGPU_GFX_ROOT_H
#define LOONGGPU_GFX_ROOT_H

#include <stdbool.h>
#include <stdint.h>

#include "lco_abi.h"

/* The attribute descriptor table follows the draw parameters; slot i is the
 * descriptor for vertex attribute location i. */
#define LOONGGPU_ATTRIBUTE_TABLE_OFFSET                                    \
   (LCO_ABI_DRAW_PARAMS_OFFSET + LCO_ABI_DRAW_PARAMS_SIZE)
#define LOONGGPU_ATTRIBUTE_SLOTS LCO_ABI_VK_VERTEX_ATTRIBUTE_SLOTS
#define LOONGGPU_ATTRIBUTE_SLOT_BYTES LCO_ABI_VK_VERTEX_ATTRIBUTE_STRIDE
#define LOONGGPU_ATTRIBUTE_COUNT_OFFSET                                    \
   (LOONGGPU_ATTRIBUTE_TABLE_OFFSET + LCO_ABI_VK_VERTEX_ATTRIBUTE_COUNT_OFFSET)
/* A 16-byte zero-filled window every unbound / out-of-range attribute points
 * at.  A descriptor with base 0 and size 0 is not a "read zero" descriptor:
 * the first fetch faults, so attributes that are declared but not bound read
 * from here instead (DXVK-style pipelines declare inputs they never bind). */
#define LOONGGPU_VERTEX_ZERO_OFFSET                                        \
   (LOONGGPU_ATTRIBUTE_COUNT_OFFSET + LOONGGPU_ATTRIBUTE_SLOTS * sizeof(uint32_t))
#define LOONGGPU_VERTEX_ZERO_BYTES 16
#define LOONGGPU_GFX_STAGE_ROOT_SIZE                                       \
   (LOONGGPU_VERTEX_ZERO_OFFSET + LOONGGPU_VERTEX_ZERO_BYTES)
/* Keep each stage's established root-relative ABI, including hidden draw
 * parameters. Only the base address changes; no shader encoding changes. */
#define LOONGGPU_GFX_FRAGMENT_ROOT_OFFSET                                 \
   ((LOONGGPU_GFX_STAGE_ROOT_SIZE + 255u) & ~255u)
#define LOONGGPU_GFX_ROOT_SIZE                                            \
   (LOONGGPU_GFX_FRAGMENT_ROOT_OFFSET + LOONGGPU_GFX_STAGE_ROOT_SIZE)
#define LOONGGPU_GFX_GEOMETRY_ROOT_OFFSET (2 * LOONGGPU_GFX_FRAGMENT_ROOT_OFFSET)
#define LOONGGPU_GFX_ROOT_SIZE_WITH_GEOMETRY                               \
   (LOONGGPU_GFX_GEOMETRY_ROOT_OFFSET + LOONGGPU_ATTRIBUTE_TABLE_OFFSET)

struct loonggpu_cmd_buffer;
struct loonggpu_pipeline;
struct loonggpu_recorded_draw;

/* Pack one buffer descriptor per vertex attribute location into the root
 * buffer.  The root is freshly allocated and zeroed for every draw, so slots
 * for locations the pipeline does not declare stay zero; declared but unbound
 * attributes are packed explicitly and point at the root's zero window. */
bool loonggpu_gfx_root_pack_attributes(const struct loonggpu_recorded_draw *draw,
				       const struct loonggpu_pipeline *pipeline,
				       uint8_t *root, uint64_t root_va,
				       uint32_t first_instance);

/* Fill the draw-parameter vector the vertex stage reads.  Fields are the
 * lco_abi.h dwords: base_instance, instance_id, base_vertex, draw_id,
 * view_index, advanced-blend stride, viewport scale, cube filter flags,
 * cube LOD clamp and the replay layer. */
void loonggpu_get_draw_params(const struct loonggpu_cmd_buffer *cmd,
			 const struct loonggpu_recorded_draw *draw,
			      uint32_t params[LCO_ABI_DRAW_PARAMS_SIZE /
					      sizeof(uint32_t)]);

#endif /* LOONGGPU_GFX_ROOT_H */
