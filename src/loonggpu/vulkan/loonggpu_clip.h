/* SPDX-License-Identifier: MIT */
#ifndef LOONGGPU_CLIP_H
#define LOONGGPU_CLIP_H

#include <stdbool.h>

/* Clipping a triangle against six view planes and eight user planes adds
 * at most one vertex per plane. Weights refer to the original input order
 * and interpolate homogeneous positions and smooth shader outputs. */
#define LOONGGPU_MAX_CLIPPED_VERTICES (3 + 6 + 8)
struct loonggpu_clipped_vertex {
   double weight[3];
};

unsigned loonggpu_clip_primitive(const float *const records[3], unsigned vertices,
                                 unsigned clip_planes, unsigned cull_planes,
                                 bool depth_clip_disable, bool negative_one_to_one,
                                 struct loonggpu_clipped_vertex *polygon);

unsigned loonggpu_outline_depth_channels(const float *const records[3], unsigned clips);

#endif
