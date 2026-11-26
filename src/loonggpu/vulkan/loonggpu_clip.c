/* SPDX-License-Identifier: MIT */
#include "loonggpu_private.h"

#include "loonggpu_clip.h"

#define MAX_PLANES 14
struct clip_vertex {
   double distance[MAX_PLANES];
   struct loonggpu_clipped_vertex source;
};

static void
clip_edge(const struct clip_vertex *a, const struct clip_vertex *b, unsigned plane,
          unsigned planes, struct clip_vertex *v)
{
   /* Use the same operation order when a neighbour traverses this edge
    * backwards, including when multiply-add contraction is enabled. */
   if (a->distance[plane] < 0) {
      const struct clip_vertex *swap = a;
      a = b;
      b = swap;
   }
   const double da = fabs(a->distance[plane]), db = fabs(b->distance[plane]);
   /* Compute both weights directly. Subtracting the larger weight from one
    * can erase the smaller endpoint's contribution on nearly parallel edges. */
   const double wa = db / (da + db), wb = da / (da + db);
   for (unsigned i = plane + 1; i < planes; i++)
      v->distance[i] = wa * a->distance[i] + wb * b->distance[i];
   for (unsigned i = 0; i < 3; i++)
      v->source.weight[i] = wa * a->source.weight[i] + wb * b->source.weight[i];
}

/* Return vertices in primitive order. Cull tests precede clipping so a
 * newly generated endpoint cannot change the original primitive's cull. */
unsigned
loonggpu_clip_primitive(const float *const records[3], unsigned vertices, unsigned clip_planes,
                        unsigned cull_planes, bool depth_clip_disable, bool negative_one_to_one,
                        struct loonggpu_clipped_vertex *polygon)
{
   assert(vertices >= 1 && vertices <= 3 && clip_planes + cull_planes <= 8);
   struct clip_vertex buffers[2][LOONGGPU_MAX_CLIPPED_VERTICES] = {0};
   struct clip_vertex *in = buffers[0], *out = buffers[1];
   for (unsigned p = 0; p < cull_planes; ++p) {
      bool culled = true;
      for (unsigned v = 0; v < vertices; ++v)
         culled &= records[v][4 + clip_planes + p] < 0;
      if (culled)
         return 0;
   }
   const unsigned fixed = depth_clip_disable ? 4 : 6;
   const unsigned planes = fixed + clip_planes;
   unsigned outside = 0, common = BITFIELD_MASK(planes);
   for (unsigned i = 0; i < vertices; ++i) {
      const float *v = records[i];
      const double w = v[3];
      double *d = in[i].distance;
      d[0] = w + v[0];
      d[1] = w - v[0];
      d[2] = w + v[1];
      d[3] = w - v[1];
      d[4] = negative_one_to_one ? w + v[2] : v[2];
      d[5] = w - v[2];
      for (unsigned j = 0; j < clip_planes; ++j)
         d[fixed + j] = v[4 + j];
      in[i].source.weight[i] = 1;
      unsigned mask = 0;
      for (unsigned p = 0; p < planes; ++p)
         if (d[p] < 0)
            mask |= BITFIELD_BIT(p);
      outside |= mask;
      common &= mask;
   }
   if (common)
      return 0;

   unsigned count = vertices;
   u_foreach_bit(p, outside) {
      if (vertices == 2) {
         const bool a = in[0].distance[p] < 0, b = in[1].distance[p] < 0;
         if (a && b)
            return 0;
         if (a || b) {
            struct clip_vertex edge = {0};
            clip_edge(&in[0], &in[1], p, planes, &edge);
            in[a ? 0 : 1] = edge;
         }
         continue;
      }
      unsigned next = 0;
      for (unsigned i = 0; i < count; ++i) {
         const struct clip_vertex *a = &in[i ? i - 1 : count - 1], *b = &in[i];
         const double da = a->distance[p], db = b->distance[p];
         if ((da < 0 && db > 0) || (da > 0 && db < 0)) {
            if (next == LOONGGPU_MAX_CLIPPED_VERTICES)
               return polygon ? 0 : 1; /* Indeterminate non-finite polygon. */
            clip_edge(a, b, p, planes, &out[next++]);
         }
         if (db >= 0) {
            if (next == LOONGGPU_MAX_CLIPPED_VERTICES)
               return polygon ? 0 : 1; /* Indeterminate non-finite polygon. */
            out[next++] = *b;
         }
      }
      if (!next)
         return 0;
      count = next;
      struct clip_vertex *swap = in;
      in = out;
      out = swap;
   }
   if (polygon) {
      for (unsigned i = 0; i < count; i++)
         polygon[i] = in[i].source;
   }
   return count;
}

static void
interpolate_vertex(const struct loonggpu_clip_layout *layout, unsigned words,
                   const double weight[3], const float *const records[3],
                   const uint32_t *const src[3], const uint32_t *flat, uint32_t *out)
{
   double w = 0;
   unsigned endpoint = 0, terms = 0;
   for (unsigned v = 0; v < layout->vertices; v++) {
      if (weight[v] != 0) {
         w += weight[v] * records[v][3];
         endpoint = v;
         terms++;
      }
   }
   for (unsigned s = 0; s < VARYING_SLOT_MAX; s++) {
      unsigned start = layout->offsets[s];
      unsigned limit = s + 1 < VARYING_SLOT_MAX ? layout->offsets[s + 1] : words;
      for (unsigned k = start; k < limit; k++) {
         unsigned c = BITFIELD_BIT(k - start);
         if (layout->flat[s] & c) {
            out[k] = flat[k];
         } else if (terms == 1) {
            out[k] = src[endpoint][k];
         } else {
            double sum = 0;
            for (unsigned v = 0; v < layout->vertices; v++) {
               if (weight[v] == 0)
                  continue;
               double t = weight[v];
               if ((layout->linear[s] & c) && w != 0)
                  t *= records[v][3] / w;
               sum += t * uif(src[v][k]);
            }
            out[k] = fui((float)sum);
         }
      }
   }
}

/* Each oriented edge needs at most one plane to determine where it enters
 * the clip volume. Keeping the strongest entering plane in both directions
 * preserves the visible interval, including an empty interval. Three edges
 * therefore reserve at most six channels. The near and far planes can use
 * the two remaining channels without changing rasterization of original edges or points. */
unsigned
loonggpu_outline_depth_channels(const float *const records[3], unsigned clips)
{
   /* The marker is nonzero for a live primitive. Its low and high nibbles
    * are the one-based near and far channel numbers. */
   if (clips <= 6)
      return (clips + 1) | ((clips + 2) << 4);

   unsigned needed = 0;
   for (unsigned a = 0; a < 3; a++) {
      for (unsigned b = 0; b < 3; b++) {
         if (a == b)
            continue;
         unsigned plane = 0;
         double negative = 0, positive = 1;
         for (unsigned p = 0; p < clips; p++) {
            const double da = records[a][4 + p], db = records[b][4 + p];
            if (!(da < 0))
               continue;
            if (db < 0) {
               plane = BITFIELD_BIT(p);
               break;
            }
            /* Compare -da / (-da + db) without rounding the parameter. */
            if (!plane || -da * positive > negative * db) {
               negative = -da;
               positive = db;
               plane = BITFIELD_BIT(p);
            }
         }
         needed |= plane;
      }
   }
   unsigned available = (~needed) & 0xff;
   assert(util_bitcount(needed) <= 6);
   unsigned near = clips == 7 ? 8 : ffs(available);
   unsigned far = ffs(available & ~BITFIELD_BIT(near - 1));
   return near | (far << 4);
}

/* Decode strip runs in emission order. A clipped fan keeps the winding
 * of the source strip, including odd primitives. Flat values refer to
 * the application's original provoking vertex even when it was clipped. */
uint64_t
loonggpu_clip_strip_records(const struct loonggpu_recorded_draw *draw,
                            const uint32_t *stream, unsigned vertices,
                            uint32_t *output, uint64_t *generated, uint64_t *clipped)
{
   const struct loonggpu_clip_layout *layout = draw->geometry->clip_layout;
   const unsigned words = draw->geometry->strip_stride / 4;
   const unsigned width = layout->vertices;
   const unsigned culls = draw->geometry->binary.info.cull_distance_count;
   uint64_t written = 0;
   for (unsigned i = width - 1; i < vertices; i++) {
      const uint32_t *end = stream + (size_t)i * words;
      if (end[0] < width)
         continue;
      if (generated)
         (*generated)++;
      const uint32_t *src[3];
      for (unsigned v = 0; v < width; v++)
         src[v] = end - (width - 1 - v) * words;
      const uint32_t *flat = src[draw->provoking_vertex_last ? width - 1 : 0];
      if (width == 3 && !(end[0] & 1))
         SWAP(src[0], src[1]);
      float data[3][12];
      const float *records[] = {data[0], data[1], data[2]};
      for (unsigned v = 0; v < width; v++) {
         memcpy(data[v], src[v] + layout->position, 4 * sizeof(float));
         for (unsigned d = 0; d < layout->clip_count + culls; d++)
            data[v][4 + d] = uif(src[v][layout->distances[d]]);
      }
      struct loonggpu_clipped_vertex polygon[LOONGGPU_MAX_CLIPPED_VERTICES];
      unsigned n = loonggpu_clip_primitive(records, width, layout->clip_count, culls,
                                           draw->pipeline->depth_clip_disable, draw->pipeline->negative_one_to_one, polygon);
      if (clipped)
         *clipped += n > 2 ? n - 2 : n != 0;
      if (width == 3 && draw->fill_mode != LG200_FILL_MODE_FILL) {
         if (!n)
            continue;
         written += width;
         /* Preserve the original face and its three edges. The fixed planes
          * trim the point/line coverage without introducing fan diagonals. */
         if (output) {
            unsigned marker = layout->outline_depth ?
               loonggpu_outline_depth_channels(records, layout->clip_count) : 1;
            if (draw->fill_mode == LG200_FILL_MODE_POINT &&
                (n != 3 || polygon[0].weight[0] != 1 || polygon[1].weight[1] != 1 || polygon[2].weight[2] != 1))
               marker |= LOONGGPU_CLIPPED_POINT_POLYGON;
            for (unsigned v = 0; v < width; v++, output += words) {
               memcpy(output, src[v], words * sizeof(uint32_t));
               output[0] = marker;
               for (unsigned s = 0; s < VARYING_SLOT_MAX; s++) {
                  u_foreach_bit(c, layout->flat[s]) {
                     unsigned k = layout->offsets[s] + c;
                     if (k < (s + 1 < VARYING_SLOT_MAX ? layout->offsets[s + 1] : words))
                        output[k] = flat[k];
                  }
               }
            }
         }
         continue;
      }
      if (n < width)
         continue;
      written += width * (n - width + 1);
      if (!output)
         continue;
      uint32_t values[LOONGGPU_MAX_CLIPPED_VERTICES][1 + 4 * VARYING_SLOT_MAX];
      for (unsigned j = 0; j < n; j++)
         interpolate_vertex(layout, words, polygon[j].weight, records, src, flat, values[j]);
      for (unsigned j = width - 1; j < n; j++) {
         const unsigned fan[] = {0, width == 2 ? j : j - 1, j};
         for (unsigned k = 0; k < width; k++, output += words) {
            output[0] = k + 1;
            memcpy(output + 1, values[fan[k]] + 1, (words - 1) * sizeof(uint32_t));
         }
      }
   }
   return written;
}

static unsigned
clipped_count(const float *const records[3], unsigned vertices, unsigned clip_planes,
              unsigned cull_planes, bool depth_clip_disable, bool negative_one_to_one)
{
   const unsigned count = loonggpu_clip_primitive(records, vertices, clip_planes, cull_planes,
                                                  depth_clip_disable, negative_one_to_one, NULL);
   /* The clipping query includes a boundary-only result with an inside vertex. */
   return count > 2 ? count - 2 : count != 0;
}

uint64_t
loonggpu_count_gs_clip_records(const uint32_t *stream, unsigned invocations,
                               const struct lco_shader_info *gs, bool depth_clip_disable, bool negative_one_to_one)
{
   const unsigned vertices = mesa_vertices_per_prim(gs->gs_output_primitive);
   const unsigned stride = 5 + gs->clip_record_planes + gs->clip_record_cull_planes;
   const uint32_t *record = stream + 2;
   uint64_t total = 0;
   for (unsigned i = 0; i < invocations; ++i) {
      unsigned run = 0;
      const float *window[3] = {0};
      for (unsigned j = 0; j < gs->clip_record_vertices; ++j) {
         const uint32_t *v = record + j * stride;
         if (!v[0])
            break;
         if (v[0] == 2)
            run = 0;
         window[run++ % vertices] = (const float *)(v + 1);
         if (run >= vertices)
            total += clipped_count(window, vertices, gs->clip_record_planes,
                                   gs->clip_record_cull_planes, depth_clip_disable, negative_one_to_one);
      }
      record += gs->clip_record_vertices * stride;
   }
   return total;
}

struct clip_lookup {
   uint64_t key;
   const float *position;
};

static int
compare_vertex_key(const void *pa, const void *pb)
{
   const struct clip_lookup *a = pa, *b = pb;
   return (a->key > b->key) - (a->key < b->key);
}

/* For a complete input window, select the rasterized vertices and advance
 * to the start of the next window. A fan retains its first vertex. */
struct clip_assembly {
   unsigned width, step, count;
   unsigned slots[3];
};

static struct clip_assembly
clip_assembly(VkPrimitiveTopology topology)
{
   switch (topology) {
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST: return (struct clip_assembly){1, 1, 1, {0}};
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST: return (struct clip_assembly){2, 2, 2, {0, 1}};
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP: return (struct clip_assembly){2, 1, 2, {0, 1}};
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY: return (struct clip_assembly){4, 4, 2, {1, 2}};
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY: return (struct clip_assembly){4, 1, 2, {1, 2}};
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST: return (struct clip_assembly){3, 3, 3, {0, 1, 2}};
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN: return (struct clip_assembly){3, 1, 3, {0, 1, 2}};
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY: return (struct clip_assembly){6, 6, 3, {0, 2, 4}};
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY: return (struct clip_assembly){6, 2, 3, {0, 2, 4}};
   default: UNREACHABLE("unsupported clipping topology");
   }
}

VkResult
loonggpu_count_vs_clip_records(const uint32_t *stream, const void *indices,
                               const struct loonggpu_recorded_draw *draw,
                               const struct lco_shader_info *vs)
{
   const unsigned count = stream[0];
   const unsigned components = 4 + vs->clip_record_planes + vs->clip_record_cull_planes;
   struct clip_lookup *table = calloc(MAX2(count, 1), sizeof(*table));
   if (!table)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   const uint32_t *record = stream + 2;
   for (unsigned i = 0; i < count; i++, record += 2 + components) {
      table[i].key = (uint64_t)record[0] << 32 | record[1];
      table[i].position = (const float *)(record + 2);
   }
   qsort(table, count, sizeof(*table), compare_vertex_key);
   unsigned unique = 0;
   for (unsigned i = 0; i < count; i++) {
      if (unique && table[unique - 1].key == table[i].key) {
         struct clip_lookup *prev = &table[unique - 1];
         if (prev->position && memcmp(prev->position, table[i].position, components * sizeof(float)))
            prev->position = NULL;
      } else {
         table[unique++] = table[i];
      }
   }

   const struct clip_assembly prim = clip_assembly(draw->topology);
   const uint32_t elements = draw->indexed ? draw->index_count : draw->vertex_count;
   const bool short_indices = draw->index_type == VK_INDEX_TYPE_UINT16;
   uint64_t total = 0;
   for (uint32_t instance = 0; instance < draw->instance_count; instance++) {
      const struct clip_lookup *window[6];
      unsigned used = 0;
      for (uint32_t i = 0; i < elements; i++) {
         uint32_t vertex = draw->first_vertex + i;
         if (indices) {
            vertex = short_indices ? ((const uint16_t *)indices)[i] : ((const uint32_t *)indices)[i];
            if (draw->primitive_restart && vertex == draw->restart_index) {
               used = 0;
               continue;
            }
            vertex += draw->vertex_offset;
         }
         struct clip_lookup key = {.key = (uint64_t)instance << 32 | vertex};
         window[used++] = bsearch(&key, table, unique, sizeof(*table), compare_vertex_key);
         if (used < prim.width)
            continue;
         const float *positions[3];
         bool ambiguous = false;
         for (unsigned k = 0; k < prim.count; k++) {
            const struct clip_lookup *entry = window[prim.slots[k]];
            if (!entry) {
               free(table);
               return VK_ERROR_UNKNOWN;
            }
            positions[k] = entry->position;
            ambiguous |= !entry->position;
         }
         /* If separate executions of one vertex returned different outputs,
          * cache reuse cannot identify which one reached this primitive.
          * Count it once under the implementation-dependent clipping rule. */
         total += ambiguous ? 1 : clipped_count(positions, prim.count, vs->clip_record_planes,
                                                vs->clip_record_cull_planes, draw->pipeline->depth_clip_disable,
                                                draw->pipeline->negative_one_to_one);
         used -= prim.step;
         if (draw->topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN)
            window[1] = window[2];
         else
            memmove(window, window + prim.step, used * sizeof(window[0]));
      }
   }
   free(table);
   *draw->clipped_primitives += total;
   return VK_SUCCESS;
}
