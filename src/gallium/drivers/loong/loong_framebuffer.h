/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONG_FRAMEBUFFER_H
#define LOONG_FRAMEBUFFER_H

#include <stdbool.h>

struct pipe_context;
struct pipe_framebuffer_state;

void loong_framebuffer_init(struct pipe_context *pctx);
bool loong_framebuffer_state_supported(
   const struct pipe_framebuffer_state *state);

#endif
