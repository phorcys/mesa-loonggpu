/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONG_DRAW_H
#define LOONG_DRAW_H

#include "loong_context.h"
#include "loonggpu/common/loong_cmd.h"
#include "loong_debug.h"
#include "util/os_time.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>


/* Draw-phase timers, gated on LOONG_STAT_DRAW so a regular build pays
 * nothing: loong_phase_begin() returns 0 and every note becomes a no-op.
 * Shared by the draw dispatch and the state build, which is why they live
 * here rather than in one file. */
static inline int64_t
loong_phase_begin(void)
{
   return LOONG_DBG(LOONG_DBG_STAT_DRAW) ? (int64_t)os_time_get_nano() : 0;
}

static inline void
loong_phase_note(struct loong_context *ctx, enum loong_draw_phase phase,
                 int64_t start, int64_t *next)
{
   if (!start)
      return;
   const int64_t now = (int64_t)os_time_get_nano();
   ctx->stats.draw_phase_ns[phase] += (uint64_t)(now - start);
   if (next)
      *next = now;
}

struct loong_context;
struct pipe_context;
struct pipe_draw_info;
struct pipe_draw_indirect_info;
struct pipe_draw_start_count_bias;

int loong_draw_init(struct loong_context *ctx);
bool loong_draw_fini(struct loong_context *ctx);
struct loong_cmd_draw_state;
/* Build the 512-dword state block one draw submits.  The record that carries
 * it (full block or sparse delta) is the batching decision and lives in the
 * draw path, which is the only place that knows whether the batch already
 * holds a state block. */
bool loong_draw_build_state(
   struct pipe_context *pctx, const struct pipe_draw_info *info,
   const struct pipe_draw_start_count_bias *draw,
   struct loong_cmd_draw_state *state, char *error, size_t error_size);
void loong_draw_vbo(struct pipe_context *pctx,
                    const struct pipe_draw_info *info,
                    unsigned drawid_offset,
                    const struct pipe_draw_indirect_info *indirect,
                    const struct pipe_draw_start_count_bias *draws,
                    unsigned num_draws);

/* Fixed-function encoding (loong_draw_state.c). */
bool loong_u16_fits(unsigned value);
bool loong_fixed_function_state_supported(const struct loong_context *ctx,
                                          char *error, size_t error_size);
bool loong_draw_info_supported(const struct pipe_draw_info *info,
                               const struct pipe_draw_start_count_bias *draw,
                               enum LG200_PRIMITIVE_TYPE *primitive_type,
                               enum LG200_INDEX_SIZE *index_size, char *error,
                               size_t error_size);
/* Rewrite only the draw-info record of an already built state object: the draw
 * path's cache hit (loong_context.h state_object). */
bool loong_draw_state_patch_draw_info(struct loong_context *ctx,
                                      struct loong_cmd_draw_state *state,
                                      const struct pipe_draw_info *info,
                                      const struct pipe_draw_start_count_bias *draw,
                                      enum LG200_PRIMITIVE_TYPE primitive_type,
                                      enum LG200_INDEX_SIZE index_size);

bool loong_build_draw_state(struct loong_context *ctx,
                            const struct pipe_draw_info *info,
                            const struct pipe_draw_start_count_bias *draw,
                            enum LG200_PRIMITIVE_TYPE primitive_type,
                            enum LG200_INDEX_SIZE index_size,
                            struct loong_cmd_draw_state *state);
unsigned loong_draw_layer_select(struct loong_context *ctx);

#endif
