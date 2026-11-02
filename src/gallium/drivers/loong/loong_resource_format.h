/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONG_RESOURCE_FORMAT_H
#define LOONG_RESOURCE_FORMAT_H

#include "pipe/p_state.h"

#include <stdbool.h>

/* Format support predicates shared by resource creation, binding checks and
 * the transfer paths (see loong_resource_format.c). */
bool loong_array_target(enum pipe_texture_target target);
bool loong_layered_target(enum pipe_texture_target target);
bool loong_buffer_template_supported(const struct pipe_resource *tmpl);
bool loong_color_format_supported(enum pipe_format format);
bool loong_color_tile2_format(enum pipe_format format);
bool loong_color_tile2_render_format(enum pipe_format format);
bool loong_color_blendable_format(enum pipe_format format);
bool loong_vertex_format_supported(enum pipe_format format);
bool loong_vertex_element_format_supported(enum pipe_format format);
bool loong_integer_sampled_format(enum pipe_format format);
bool loong_integer_sampled_target(enum pipe_texture_target target);
bool loong_integer_msaa_sampled_format(enum pipe_format format);
bool loong_format_is_r8_storage(enum pipe_format format);
bool loong_legacy_buffer_only_format(enum pipe_format format);
bool loong_format_is_rgtc1(enum pipe_format format);
bool loong_format_is_rgtc2(enum pipe_format format);
bool loong_depth_format_supported(enum pipe_format format);
bool loong_image_target_supported(enum pipe_texture_target target);
unsigned loong_resource_level_layers(const struct pipe_resource *resource,
                                     unsigned level);
bool loong_image_template_supported(const struct pipe_resource *tmpl);

struct loong_resource;
struct loong_border_table;

#endif /* LOONG_RESOURCE_FORMAT_H */
