/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_SELECT_NIR_TEX_H
#define LCO_SELECT_NIR_TEX_H

#include "lco_instruction_selection.h"

/* Analyzed shape of one nir_tex_instr.  Shared by the texture state helpers
 * (lco_select_nir_tex_state.c), the coordinate packers
 * (lco_select_nir_tex_coords.c) and the selector itself. */
struct lco_tex_info {
   int coord_index;
   int texture_index;
   int sampler_index;
   int offset_index;
   unsigned texture_size_components;
   unsigned expected_coords;
   bool texture_size, is_array, array_sample, cube_array_sample, shadow_sample,
        texture_fetch, texture_fetch_ms, buffer_fetch, plain_sample,
        bias_sample, explicit_sample, explicit_gradient, shadow_gradient,
        native_gather, shadow_explicit_sample, any_gradient, shadow_gather,
        shadow_array_gradient, bias_offset_sample, shadow_bias_sample,
        shadow_bias_offset_sample, shadow_array_sample;
};

static inline bool
lco_tex_has_2d_gradient_tuple(const nir_tex_instr *tex,
                              const struct lco_tex_info *ti)
{
   return ti->explicit_gradient && !tex->is_array &&
      (tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_RECT);
}

/* Descriptor/query side: validation, packed offsets, level/size queries and
 * the image/sampler descriptor loads. */
enum lco_status
lco_tex_validate(const struct lco_isel_context *ctx,
                 const nir_tex_instr *tex,
                 const struct lco_tex_info *ti, char *error,
                 size_t error_size);

enum lco_status
lco_tex_pack_offset(struct lco_isel_context *ctx,
                    const nir_tex_instr *tex,
                    const struct lco_tex_info *ti, uint32_t *packed_out,
                    struct lco_index *src_out, char *error,
                    size_t error_size);

enum lco_status
lco_tex_query_levels(struct lco_isel_context *ctx, nir_tex_instr *tex,
                     const struct lco_index image[8], char *error,
                     size_t error_size);

/* Coordinate side: fill the packed carrier. */
enum lco_status
lco_tex_build_coordinates(struct lco_isel_context *ctx, nir_tex_instr *tex,
                          const struct lco_tex_info *ti,
                          struct lco_isel_value *coord,
                          const struct lco_index packed_texture_offset_src,
                          struct lco_index packed_coord[10], char *error,
                          size_t error_size);

enum lco_status
lco_clamp_texel_fetch_coords(struct lco_isel_context *ctx,
                             const struct lco_index image[8],
                             struct lco_index packed_coord[10],
                             unsigned num_spatial,
                             char *error, size_t error_size);

enum lco_status
lco_tex_scaled_int_coords(struct lco_isel_context *ctx,
                          const struct lco_index image[8],
                          struct lco_index packed_coord[9],
                          unsigned n, bool is_array,
                          const struct lco_sampler_lod_state *lod_state,
                          const struct lco_index *sampler,
                          char *error, size_t error_size);

/* Descriptor loads and result repair. */
enum lco_status
lco_tex_load_image(struct lco_isel_context *ctx,
                   const struct lco_index texture_value,
                   struct lco_index image[8], char *error,
                   size_t error_size);

enum lco_status
lco_tex_texture_size(struct lco_isel_context *ctx, nir_tex_instr *tex,
                     const struct lco_tex_info *ti,
                     const struct lco_index *image, char *error,
                     size_t error_size);

enum lco_status
lco_tex_load_sampler(struct lco_isel_context *ctx,
                     const struct lco_index handle,
                     struct lco_index sampler[4], char *error,
                     size_t error_size);

enum lco_status
lco_tex_repair_integer_gather(struct lco_isel_context *ctx,
                              const nir_tex_instr *tex,
                              const struct lco_index image[8],
                              struct lco_index result_regs[4], char *error,
                              size_t error_size);

#endif /* LCO_SELECT_NIR_TEX_H */
