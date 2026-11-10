/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_ISEL_H
#define LCO_ISEL_H

#include "lco_compiler.h"

enum lco_status lco_select_program(nir_shader *nir,
                                   const struct lco_compile_options *options,
                                   struct lco_program *program, char *error,
                                   size_t error_size);

/* Selection after compiler-injected GS prefix vertices, including retries on
 * cloned NIR. Direct selection receives the original vertex declaration. */
enum lco_status
lco_select_prepared_program(nir_shader *nir,
                            const struct lco_compile_options *options,
                            unsigned gs_prefix_vertices,
                            struct lco_program *program, char *error,
                            size_t error_size);

/* Vulkan's clip/cull lowering packs gl_CullDistance into the ClipDistance
 * array whenever the shader has no dedicated CULL_DIST output slot: the
 * CLIP_DIST slots then carry [clip0..clipN-1, cull0..cullM-1], so every
 * payload and plane computation must use the merged size rather than the
 * clip size alone. */
static inline bool
lco_cull_distances_merged(const nir_shader *nir)
{
   return (nir->info.stage == MESA_SHADER_VERTEX || nir->info.stage == MESA_SHADER_GEOMETRY) &&
          nir->info.cull_distance_array_size > 0 &&
          !(nir->info.outputs_written &
            (BITFIELD64_BIT(VARYING_SLOT_CULL_DIST0) |
             BITFIELD64_BIT(VARYING_SLOT_CULL_DIST1)));
}

/* Number of position-adjacent clip-distance channels the CLIP_DIST slots
 * occupy: the user clip distances plus the merged cull distances. */
static inline unsigned
lco_clip_cull_payload_count(const nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_VERTEX && nir->info.stage != MESA_SHADER_GEOMETRY)
      return 0;

   return nir->info.clip_distance_array_size +
          (lco_cull_distances_merged(nir) ? nir->info.cull_distance_array_size
                                          : 0u);
}

/* The final raster stage uses the packed layout. Dedicated cull outputs
 * occupy a separate channel group. */
static inline bool
lco_needs_depth_planes(const nir_shader *nir, const struct lco_compile_options *options)
{
   return options && options->pipeline.depth_plane_clip &&
          (nir->info.stage == MESA_SHADER_GEOMETRY ||
           (nir->info.stage == MESA_SHADER_VERTEX && !options->pipeline.geometry_pipeline)) &&
          (!nir->info.cull_distance_array_size || lco_cull_distances_merged(nir));
}

static inline unsigned
lco_appended_depth_planes(const nir_shader *nir, const struct lco_compile_options *options)
{
   const unsigned payload = lco_clip_cull_payload_count(nir);
   return lco_needs_depth_planes(nir, options) && payload < 8 ? MIN2(2u, 8 - payload) : 0;
}

#endif
