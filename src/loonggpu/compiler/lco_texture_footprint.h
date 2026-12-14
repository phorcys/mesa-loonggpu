/* SPDX-License-Identifier: MIT */
#ifndef LCO_TEXTURE_FOOTPRINT_H
#define LCO_TEXTURE_FOOTPRINT_H

#include "compiler/nir/nir_builder.h"

nir_def *
lco_cube_project_footprint(nir_builder *b, nir_def *direction, nir_def **face,
                           nir_def **dx, nir_def **dy);

nir_def *
lco_cube_unproject(nir_builder *b, nir_def *face, nir_def *a, nir_def *c);

nir_def *
lco_vulkan_sample_bias(nir_builder *b, nir_def *filters, nir_def *shader_bias);

nir_def *
lco_vulkan_sampler_descriptor(nir_builder *b, nir_def *handle);

nir_def *
lco_gradient_lod(nir_builder *b, nir_def *size, nir_def *dx, nir_def *dy);

nir_def *
lco_anisotropic_lod(nir_builder *b, nir_def *dx, nir_def *dy, nir_def *scale,
                    nir_def *max_taps, nir_def **axis, nir_def **count);

#endif
