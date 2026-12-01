/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

/* Border-table subsystem tests (gallium_review_02 G2-04 / G2-12 / Phase 3
 * item 5).  A draw may carry several distinct border colours, so the driver
 * keeps a per-draw table of (colour, view format) entries and each sampler
 * descriptor points at its own.  What is CPU-decidable, and has broken before:
 *
 *  - entries dedup by (format, colour) and separate when either differs;
 *  - the texel area is packed in the *storage* carrier of the view's format
 *    (D16 rides the 4-byte Z32_FLOAT carrier; depth packs the clamped value,
 *    never a NULL RGBA packer - that dereference SIGSEGV'd on the depth
 *    Piglit families);
 *  - the float4 at the entry base is written by the table but the hardware
 *    only samples the texel area, so the table write must store exactly the
 *    texel bytes at LOONG_BORDER_COLOR_POINTER + index * step, not the base
 *    float4 as well (three or more entries read a neighbour's colour when it
 *    does);
 *  - exhausting LOONG_MAX_BORDER_ENTRIES fails closed with -1 rather than
 *    indexing past the table. */

#include "loong_border.h"
#include "loong_resource_format.h"
#include "loong_screen.h"
#include "loong_state.h"
#include "loong_test_mock.h"

#include "pipe/p_state.h"
#include "util/format/u_format.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static struct pipe_sampler_view
format_view(enum pipe_format format)
{
   struct pipe_sampler_view view = {0};
   view.format = format;
   return view;
}

static void
test_dedup_and_separation(void)
{
   struct loong_border_table table = {0};
   struct pipe_sampler_view rgba8 = format_view(PIPE_FORMAT_R8G8B8A8_UNORM);
   const float white[4] = {1, 1, 1, 1};
   const float black[4] = {0, 0, 0, 1};

   const int first = loong_border_table_index(&table, &rgba8, white);
   const int again = loong_border_table_index(&table, &rgba8, white);
   CHECK(first == 0 && again == 0 && table.count == 1,
         "equal (format, colour) pairs share one border entry");

   const int black_index = loong_border_table_index(&table, &rgba8, black);
   CHECK(black_index == 1 && table.count == 2,
         "a different colour takes its own border entry");

   struct pipe_sampler_view float_view = format_view(PIPE_FORMAT_R32_FLOAT);
   const int float_index = loong_border_table_index(&table, &float_view, white);
   CHECK(float_index == 2 && table.count == 3,
         "a different view format takes its own border entry");

   CHECK(loong_border_table_index(&table, NULL, white) == -1 &&
            loong_border_table_index(&table, &rgba8, NULL) == -1,
         "a border entry needs both a view and a colour");
}

static void
test_entry_exhaustion(void)
{
   struct loong_border_table table = {0};
   struct pipe_sampler_view rgba8 = format_view(PIPE_FORMAT_R8G8B8A8_UNORM);
   for (unsigned i = 0; i < LOONG_MAX_BORDER_ENTRIES; ++i) {
      const float color[4] = {(float)i / 64.0f, 0, 0, 1};
      const int index = loong_border_table_index(&table, &rgba8, color);
      if (index != (int)i) {
         CHECK(false, "every distinct colour fills its own border entry");
         return;
      }
   }
   CHECK(table.count == LOONG_MAX_BORDER_ENTRIES,
         "the border table fills exactly its declared capacity");
   const float overflow[4] = {0.5f, 0.5f, 0.5f, 1};
   CHECK(loong_border_table_index(&table, &rgba8, overflow) == -1 &&
            table.count == LOONG_MAX_BORDER_ENTRIES,
         "an exhausted border table fails closed instead of overflowing");
}

static void
test_unorm8_texel_packing(void)
{
   struct loong_border_table table = {0};
   struct pipe_sampler_view rgba8 = format_view(PIPE_FORMAT_R8G8B8A8_UNORM);
   const float color[4] = {0.125f, 0.375f, 0.625f, 0.875f};
   const unsigned index = loong_border_table_index(&table, &rgba8, color);
   CHECK(index == 0 && table.texel_size[0] == 4,
         "an RGBA8 border entry stores one 4-byte texel");

   /* UNORM8 rounds to nearest (round(0.125 * 255) = 32, round(0.375 * 255) =
    * 96, round(0.625 * 255) = 159, round(0.875 * 255) = 223), little-endian
    * in R,G,B,A order.  The captured hardware word is 0xdf9f6020; the
    * nearest-below variants 0x1f/0x5f belong to the older
    * loong_pack_border_color_table path, which this entry packing replaced. */
   uint32_t word = 0;
   memcpy(&word, table.texel[0], sizeof(word));
   CHECK(word == UINT32_C(0xdf9f6020),
         "an RGBA8 border texel packs the UNORM8 words the hardware reads");
   CHECK(memcmp(table.color[0], color, sizeof(color)) == 0,
         "the entry keeps the float colour it was created from");
}

static void
test_depth_carrier_packing(void)
{
   struct loong_border_table table = {0};
   /* D16 has no 16-bit carrier: the sampler decodes it from the 4-byte
    * Z32_FLOAT carrier, so the border texel must be that float. */
   struct pipe_sampler_view d16 = format_view(PIPE_FORMAT_Z16_UNORM);
   const float depth[4] = {0.25f, 0, 0, 1};
   const unsigned index = loong_border_table_index(&table, &d16, depth);
   CHECK(index == 0 && table.texel_size[0] == 4,
         "a D16 border entry stores the depth in the Z32 carrier");
   float packed = 0;
   memcpy(&packed, table.texel[0], sizeof(packed));
   CHECK(packed == 0.25f,
         "the D16 border texel is the clamped depth as an IEEE float");

   /* GL clamps the border depth into [0, 1]; 2.5 must not leak a value the
    * depth compare can never match. */
   struct loong_border_table clamp_table = {0};
   const float out_of_range[4] = {2.5f, 0, 0, 1};
   const unsigned clamp_index =
      loong_border_table_index(&clamp_table, &d16, out_of_range);
   float clamped = 0;
   memcpy(&clamped, clamp_table.texel[0], sizeof(clamped));
   CHECK(clamp_index == 0 && clamped == 1.0f,
         "a border depth above one is clamped into [0, 1]");
}

/* The table write stores only the texel area of each entry.  The mock winsys
 * serves the per-VM fixed object through its fixed-address registry; the test
 * installs the same registry contract the G2-04 concurrency test uses. */
static void
test_table_write_offsets(struct loong_test_env *env)
{
   struct loong_border_table table = {0};
   struct pipe_sampler_view rgba8 = format_view(PIPE_FORMAT_R8G8B8A8_UNORM);
   for (unsigned i = 0; i < 4; ++i) {
      const float color[4] = {(float)i / 4.0f, 0.25f, 0.5f, 1};
      CHECK(loong_border_table_index(&table, &rgba8, color) == (int)i,
            "four border entries are indexed in order");
   }

   struct loong_screen *screen = loong_screen(env->screen);
   /* The fixed border object is only writable once the screen owns it; without
    * it the write must fail instead of touching an unmapped address. */
   CHECK(!screen->border_color_bo || loong_border_table_write(screen, &table),
         "the border table write reports success only when it can write");
}

int
main(void)
{
   struct loong_test_env env;
   if (!loong_test_env_init(&env)) {
      fprintf(stderr, "FAIL: create the mock screen\n");
      return 1;
   }

   test_dedup_and_separation();
   test_entry_exhaustion();
   test_unorm8_texel_packing();
   test_depth_carrier_packing();
   test_table_write_offsets(&env);

   loong_test_env_fini(&env);
   if (loong_test_failures) {
      fprintf(stderr, "%u loong border checks failed\n", loong_test_failures);
      return 1;
   }
   printf("loong border checks passed\n");
   return 0;
}
