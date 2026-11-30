/* SPDX-License-Identifier: MIT */
#include <assert.h>
#include <stddef.h>

#include "../loonggpu_clip.h"

/* A filled triangle straddles the near plane by less than a raster depth
 * increment. The two intersections must survive with distinct XY positions
 * even when all eight user distance channels are occupied. */
static void
check_near_plane(bool centered)
{
   float z = centered ? -1.0f : 0.0f;
   float delta = centered ? 0x1p-21f : 0x1p-26f;
   float v[3][12] = {{-.75f, -.75f, z + delta, 1}, {.75f, -.75f, z - delta, 1},
                     {-.75f, .75f, z + delta, 1}};
   const float *records[] = {v[0], v[1], v[2]};
   for (unsigned i = 0; i < 3; i++)
      for (unsigned j = 0; j < 8; j++)
         v[i][4 + j] = 1 + i + j;
   const double expected[][3] = {{1, 0, 0}, {.5, .5, 0}, {0, .5, .5}, {0, 0, 1}};
   struct loonggpu_clipped_vertex polygon[LOONGGPU_MAX_CLIPPED_VERTICES];
   assert(loonggpu_clip_primitive(records, 3, 8, 0, false, centered, polygon) == 4);
   for (unsigned i = 0; i < 4; i++)
      for (unsigned j = 0; j < 3; j++)
         assert(polygon[i].weight[j] == expected[i][j]);
   assert(loonggpu_clip_primitive(records, 3, 8, 0, true, centered, polygon) == 3);

   /* Only the second vertex survives the original cull-distance test.
    * Removing it at the near plane leaves a polygon with negative cull
    * distances which must still rasterize. */
   v[0][11] = v[2][11] = -2;
   v[1][11] = 1;
   assert(loonggpu_clip_primitive(records, 3, 7, 1, false, centered, polygon) == 4);
   v[1][11] = -1;
   assert(loonggpu_clip_primitive(records, 3, 7, 1, false, centered, polygon) == 0);
}

/* Clip each corner on its two incident edges with distinct planes. All six
 * interval endpoints matter. Rotate the channels so a fixed choice of two
 * spare planes fails for at least one ordering. */
static void
check_outline_channels(void)
{
   for (unsigned shift = 0; shift < 8; shift++) {
      float v[3][12] = {0};
      const float *records[] = {v[0], v[1], v[2]};
      for (unsigned p = 0; p < 8; p++) {
         const unsigned offset = 4 + ((shift + p) % 8);
         for (unsigned i = 0; i < 3; i++)
            v[i][offset] = 4;
         if (p < 6) {
            unsigned corner = p / 2, next = (corner + 1 + (p % 2)) % 3;
            v[corner][offset] = -1;
            v[next][offset] = 2;
         }
      }
      unsigned channels = loonggpu_outline_depth_channels(records, 8);
      unsigned near = (channels & 15) - 1, far = (channels >> 4) - 1;
      assert(near < 8 && far < 8 && near != far);
      assert((near + 8 - shift) % 8 >= 6 && (far + 8 - shift) % 8 >= 6);
      channels = loonggpu_outline_depth_channels(records, 7);
      assert((channels & 15) == 8 && (channels >> 4) <= 7);
   }
}

int
main(void)
{
   check_outline_channels();
   check_near_plane(false);
   check_near_plane(true);

   float a[] = {0, 0, .5f, 1, -0x1p-110f};
   float b[] = {0, 0, .5f, 1, 0x1p110f};
   const float *line[] = {a, b, NULL}, *reverse[] = {b, a, NULL};
   struct loonggpu_clipped_vertex polygon[LOONGGPU_MAX_CLIPPED_VERTICES];
   assert(loonggpu_clip_primitive(line, 2, 1, 0, false, false, polygon) == 2);
   assert(polygon[0].weight[1] == 0x1p-220);
   assert(loonggpu_clip_primitive(reverse, 2, 1, 0, false, false, polygon) == 2);
   assert(polygon[1].weight[0] == 0x1p-220);
   return 0;
}
