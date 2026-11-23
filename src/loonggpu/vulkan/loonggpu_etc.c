/*
 * Copyright (C) 2011 LunarG, Inc.
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.

 *
 * ETC2/EAC block decoding from the earlier LoongVK driver, derived from
 * Mesa's texcompress_etc.c. EAC output retains the full 11-bit precision.
 */

#include <string.h>

#include "lg200_cmd_pack.h"
#include "loonggpu_etc.h"
#include "loonggpu_format.h"
#include "util/texcompress_astc.h"
#include "vk_format.h"

/* One decoded 4x4 ETC2 block.  Same fields and meaning as Mesa's
 * struct etc2_block; kept flat so the parse/fetch pair maps one-to-one. */
struct lvk_etc2_block {
   int distance;
   uint64_t pixel_indices[2];
   const int *modifier_tables[2];
   bool flipped;
   bool opaque;
   bool is_ind_mode;
   bool is_diff_mode;
   bool is_t_mode;
   bool is_h_mode;
   bool is_planar_mode;
   uint8_t base_colors[3][3];
   uint8_t paint_colors[4][3];
   uint8_t base_codeword;
   uint8_t multiplier;
   uint8_t table_index;
};

/* ETC1/ETC2 differential/T/H/planar base-colour distance table. */
static const int lvk_etc2_distance_table[8] = {
   3, 6, 11, 16, 23, 32, 41, 64
};

/* EAC modifier table (16 tables x 8 three-bit pixel indices): the Khronos
 * ETC2/EAC specification modifier table used for EAC alpha and R11/R11G11. */
static const int lvk_etc2_eac_modifier_tables[16][8] = {
   {  -3,   -6,   -9,  -15,   2,   5,   8,   14},
   {  -3,   -7,  -10,  -13,   2,   6,   9,   12},
   {  -2,   -5,   -8,  -13,   1,   4,   7,   12},
   {  -2,   -4,   -6,  -13,   1,   3,   5,   12},
   {  -3,   -6,   -8,  -12,   2,   5,   7,   11},
   {  -3,   -7,   -9,  -11,   2,   6,   8,   10},
   {  -4,   -7,   -8,  -11,   3,   6,   7,   10},
   {  -3,   -5,   -8,  -11,   2,   4,   7,   10},
   {  -2,   -6,   -8,  -10,   1,   5,   7,    9},
   {  -2,   -5,   -8,  -10,   1,   4,   7,    9},
   {  -2,   -4,   -8,  -10,   1,   3,   7,    9},
   {  -2,   -5,   -7,  -10,   1,   4,   6,    9},
   {  -3,   -4,   -7,  -10,   2,   3,   6,    9},
   {  -1,   -2,   -3,  -10,   0,   1,   2,    9},
   {  -4,   -6,   -8,   -9,   3,   5,   7,    8},
   {  -3,   -5,   -7,   -9,   2,   4,   6,    8},
};

/* Punch-through variant of the ETC1 modifier tables.  A non-opaque
 * punch-through block has no "index 2 == base colour" escape, so the two
 * modifiers are +/- the table value around the base colour instead. */
static const int lvk_etc2_modifier_tables_non_opaque[8][4] = {
   { 0,   8,   0,    -8},
   { 0,   17,  0,   -17},
   { 0,   29,  0,   -29},
   { 0,   42,  0,   -42},
   { 0,   60,  0,   -60},
   { 0,   80,  0,   -80},
   { 0,   106, 0,  -106},
   { 0,   183, 0,  -183},
};

/* ETC1 RGB8 modifier tables (8 tables x 4 two-bit pixel indices). */
static const int lvk_etc1_modifier_tables[8][4] = {
   {  2,   8,  -2,   -8},
   {  5,  17,  -5,  -17},
   {  9,  29,  -9,  -29},
   { 13,  42, -13,  -42},
   { 18,  60, -18,  -60},
   { 24,  80, -24,  -80},
   { 33, 106, -33, -106},
   { 47, 183, -47, -183},
};

/* --- ETC1 base-colour extraction (individual and differential modes) --- */

static uint8_t
lvk_etc1_base_color_diff_hi(uint8_t in)
{
   return (in & 0xf8) | (in >> 5);
}

static uint8_t
lvk_etc1_base_color_diff_lo(uint8_t in)
{
   static const int lookup[8] = { 0, 1, 2, 3, -4, -3, -2, -1 };

   in = (in >> 3) + lookup[in & 0x7];

   return (in << 3) | (in >> 2);
}

static uint8_t
lvk_etc1_base_color_ind_hi(uint8_t in)
{
   return (in & 0xf0) | ((in & 0xf0) >> 4);
}

static uint8_t
lvk_etc1_base_color_ind_lo(uint8_t in)
{
   return ((in & 0xf) << 4) | (in & 0xf);
}

/* --- ETC2 T / H / planar base-colour extraction --- */

static uint8_t
lvk_etc2_base_color1_t_mode(const uint8_t *in, unsigned index)
{
   uint8_t R1a = 0, x = 0;
   /* base col 1 = extend_4to8bits( (R1a << 2) | R1b, G1, B1) */
   switch (index) {
   case 0:
      R1a = (in[0] >> 3) & 0x3;
      x = ((R1a << 2) | (in[0] & 0x3));
      break;
   case 1:
      x = ((in[1] >> 4) & 0xf);
      break;
   case 2:
      x = (in[1] & 0xf);
      break;
   default:
      /* invalid index */
      break;
   }
   return ((x << 4) | (x & 0xf));
}

static uint8_t
lvk_etc2_base_color2_t_mode(const uint8_t *in, unsigned index)
{
   uint8_t x = 0;
   /* extend 4to8bits(R2, G2, B2) */
   switch (index) {
   case 0:
      x = ((in[2] >> 4) & 0xf);
      break;
   case 1:
      x = (in[2] & 0xf);
      break;
   case 2:
      x = ((in[3] >> 4) & 0xf);
      break;
   default:
      /* invalid index */
      break;
   }
   return ((x << 4) | (x & 0xf));
}

static uint8_t
lvk_etc2_base_color1_h_mode(const uint8_t *in, unsigned index)
{
   uint8_t x = 0;
   /* base col 1 = extend 4to8bits(R1, (G1a << 1) | G1b, (B1a << 3) | B1b) */
   switch (index) {
   case 0:
      x = ((in[0] >> 3) & 0xf);
      break;
   case 1:
      x = (((in[0] & 0x7) << 1) | ((in[1] >> 4) & 0x1));
      break;
   case 2:
      x = ((in[1] & 0x8) |
           (((in[1] & 0x3) << 1) | ((in[2] >> 7) & 0x1)));
      break;
   default:
      /* invalid index */
      break;
   }
   return ((x << 4) | (x & 0xf));
}

static uint8_t
lvk_etc2_base_color2_h_mode(const uint8_t *in, unsigned index)
{
   uint8_t x = 0;
   /* base col 2 = extend 4to8bits(R2, G2, B2) */
   switch (index) {
   case 0:
      x = ((in[2] >> 3) & 0xf);
      break;
   case 1:
      x = (((in[2] & 0x7) << 1) | ((in[3] >> 7) & 0x1));
      break;
   case 2:
      x = ((in[3] >> 3) & 0xf);
      break;
   default:
      /* invalid index */
      break;
   }
   return ((x << 4) | (x & 0xf));
}

static uint8_t
lvk_etc2_base_color_o_planar(const uint8_t *in, unsigned index)
{
   unsigned tmp;
   switch (index) {
   case 0:
      tmp = ((in[0] >> 1) & 0x3f); /* RO */
      return ((tmp << 2) | (tmp >> 4));
   case 1:
      tmp = (((in[0] & 0x1) << 6) |    /* GO1 */
             ((in[1] >> 1) & 0x3f));   /* GO2 */
      return ((tmp << 1) | (tmp >> 6));
   case 2:
      tmp = (((in[1] & 0x1) << 5) |    /* BO1 */
             (in[2] & 0x18) |          /* BO2 */
             (((in[2] & 0x3) << 1) | ((in[3] >> 7) & 0x1))); /* BO3 */
      return ((tmp << 2) | (tmp >> 4));
   default:
      /* invalid index */
      return 0;
   }
}

static uint8_t
lvk_etc2_base_color_h_planar(const uint8_t *in, unsigned index)
{
   unsigned tmp;
   switch (index) {
   case 0:
      tmp = (((in[3] & 0x7c) >> 1) |  /* RH1 */
             (in[3] & 0x1));          /* RH2 */
      return ((tmp << 2) | (tmp >> 4));
   case 1:
      tmp = (in[4] >> 1) & 0x7f; /* GH */
      return ((tmp << 1) | (tmp >> 6));
   case 2:
      tmp = (((in[4] & 0x1) << 5) |
             ((in[5] >> 3) & 0x1f)); /* BH */
      return ((tmp << 2) | (tmp >> 4));
   default:
      /* invalid index */
      return 0;
   }
}

static uint8_t
lvk_etc2_base_color_v_planar(const uint8_t *in, unsigned index)
{
   unsigned tmp;
   switch (index) {
   case 0:
      tmp = (((in[5] & 0x7) << 0x3) |
             ((in[6] >> 5) & 0x7)); /* RV */
      return ((tmp << 2) | (tmp >> 4));
   case 1:
      tmp = (((in[6] & 0x1f) << 2) |
             ((in[7] >> 6) & 0x3)); /* GV */
      return ((tmp << 1) | (tmp >> 6));
   case 2:
      tmp = in[7] & 0x3f; /* BV */
      return ((tmp << 2) | (tmp >> 4));
   default:
      /* invalid index */
      return 0;
   }
}

/* Three-bit pixel index used by the EAC alpha and R11/R11G11 blocks. */
static int
lvk_etc2_get_pixel_index(const struct lvk_etc2_block *block, int x, int y)
{
   int bit = ((3 - y) + (3 - x) * 4) * 3;
   int idx = (block->pixel_indices[1] >> bit) & 0x7;
   return idx;
}

static uint8_t
lvk_etc_clamp255(int color)
{
   /* CLAMP(color, 0, 255) */
   return (uint8_t)(color < 0 ? 0 : (color > 255 ? 255 : color));
}

static int
lvk_etc_clamp2047(int color)
{
   /* CLAMP(color, 0, 2047) */
   return color < 0 ? 0 : (color > 2047 ? 2047 : color);
}

static int
lvk_etc_clamp1023(int color)
{
   /* CLAMP(color, -1023, 1023) */
   return color < -1023 ? -1023 : (color > 1023 ? 1023 : color);
}

/* --- ETC2 RGB8 parse / fetch (also the ETC1 RGB8 path) --- */

static void
lvk_etc2_rgb8_parse_block(struct lvk_etc2_block *block, const uint8_t *src,
                          bool punchthrough_alpha)
{
   unsigned i;
   bool diffbit = false;
   static const int lookup[8] = { 0, 1, 2, 3, -4, -3, -2, -1 };

   const int R_plus_dR = (src[0] >> 3) + lookup[src[0] & 0x7];
   const int G_plus_dG = (src[1] >> 3) + lookup[src[1] & 0x7];
   const int B_plus_dB = (src[2] >> 3) + lookup[src[2] & 0x7];

   /* Reset the mode flags */
   block->is_ind_mode = false;
   block->is_diff_mode = false;
   block->is_t_mode = false;
   block->is_h_mode = false;
   block->is_planar_mode = false;

   /* In punch-through mode bit 1 is the opaque flag instead of the diff bit;
    * an opaque block is fully covered and index 2 is not a hole. */
   if (punchthrough_alpha)
      block->opaque = src[3] & 0x2;
   else
      diffbit = src[3] & 0x2;

   if (!diffbit && !punchthrough_alpha) {
      /* Individual mode.  Same decode as ETC1. */
      block->is_ind_mode = true;

      for (i = 0; i < 3; i++) {
         block->base_colors[0][i] = lvk_etc1_base_color_ind_hi(src[i]);
         block->base_colors[1][i] = lvk_etc1_base_color_ind_lo(src[i]);
      }
   }
   else if (R_plus_dR < 0 || R_plus_dR > 31) {
      /* T mode */
      block->is_t_mode = true;

      for (i = 0; i < 3; i++) {
         block->base_colors[0][i] = lvk_etc2_base_color1_t_mode(src, i);
         block->base_colors[1][i] = lvk_etc2_base_color2_t_mode(src, i);
      }
      /* pick distance */
      block->distance =
         lvk_etc2_distance_table[(((src[3] >> 2) & 0x3) << 1) |
                                 (src[3] & 0x1)];

      for (i = 0; i < 3; i++) {
         block->paint_colors[0][i] = lvk_etc_clamp255(block->base_colors[0][i]);
         block->paint_colors[1][i] =
            lvk_etc_clamp255(block->base_colors[1][i] + block->distance);
         block->paint_colors[2][i] = lvk_etc_clamp255(block->base_colors[1][i]);
         block->paint_colors[3][i] =
            lvk_etc_clamp255(block->base_colors[1][i] - block->distance);
      }
   }
   else if (G_plus_dG < 0 || G_plus_dG > 31) {
      int base_color_1_value, base_color_2_value;

      /* H mode */
      block->is_h_mode = true;

      for (i = 0; i < 3; i++) {
         block->base_colors[0][i] = lvk_etc2_base_color1_h_mode(src, i);
         block->base_colors[1][i] = lvk_etc2_base_color2_h_mode(src, i);
      }

      base_color_1_value = (block->base_colors[0][0] << 16) +
                           (block->base_colors[0][1] << 8) +
                           block->base_colors[0][2];
      base_color_2_value = (block->base_colors[1][0] << 16) +
                           (block->base_colors[1][1] << 8) +
                           block->base_colors[1][2];
      /* pick distance */
      block->distance =
         lvk_etc2_distance_table[(src[3] & 0x4) |
                                 ((src[3] & 0x1) << 1) |
                                 (base_color_1_value >= base_color_2_value)];

      for (i = 0; i < 3; i++) {
         block->paint_colors[0][i] =
            lvk_etc_clamp255(block->base_colors[0][i] + block->distance);
         block->paint_colors[1][i] =
            lvk_etc_clamp255(block->base_colors[0][i] - block->distance);
         block->paint_colors[2][i] =
            lvk_etc_clamp255(block->base_colors[1][i] + block->distance);
         block->paint_colors[3][i] =
            lvk_etc_clamp255(block->base_colors[1][i] - block->distance);
      }
   }
   else if (B_plus_dB < 0 || B_plus_dB > 31) {
      /* Planar mode */
      block->is_planar_mode = true;

      /* opaque bit must be set in planar mode */
      block->opaque = true;

      for (i = 0; i < 3; i++) {
         block->base_colors[0][i] = lvk_etc2_base_color_o_planar(src, i);
         block->base_colors[1][i] = lvk_etc2_base_color_h_planar(src, i);
         block->base_colors[2][i] = lvk_etc2_base_color_v_planar(src, i);
      }
   }
   else if (diffbit || punchthrough_alpha) {
      /* Differential mode. */
      block->is_diff_mode = true;

      for (i = 0; i < 3; i++) {
         block->base_colors[0][i] = lvk_etc1_base_color_diff_hi(src[i]);
         block->base_colors[1][i] = lvk_etc1_base_color_diff_lo(src[i]);
      }
   }

   if (block->is_ind_mode || block->is_diff_mode) {
      int table1_idx = (src[3] >> 5) & 0x7;
      int table2_idx = (src[3] >> 2) & 0x7;

      /* Use the ETC1 tables when the block is opaque, or when the format has
       * no punch-through alpha at all. */
      block->modifier_tables[0] = (!punchthrough_alpha || block->opaque) ?
                                  lvk_etc1_modifier_tables[table1_idx] :
                                  lvk_etc2_modifier_tables_non_opaque[table1_idx];
      block->modifier_tables[1] = (!punchthrough_alpha || block->opaque) ?
                                  lvk_etc1_modifier_tables[table2_idx] :
                                  lvk_etc2_modifier_tables_non_opaque[table2_idx];

      block->flipped = (src[3] & 0x1);
   }

   block->pixel_indices[0] =
      ((uint32_t)src[4] << 24) | ((uint32_t)src[5] << 16) |
      ((uint32_t)src[6] << 8) | (uint32_t)src[7];
}

static void
lvk_etc2_rgb8_fetch_texel(const struct lvk_etc2_block *block, int x, int y,
                          uint8_t *dst, bool punchthrough_alpha)
{
   const uint8_t *base_color;
   int modifier, bit, idx, blk;

   /* get pixel index (2 bits for the RGB8 colour subsampling) */
   bit = y + x * 4;
   idx = ((block->pixel_indices[0] >> (15 + bit)) & 0x2) |
         ((block->pixel_indices[0] >>      (bit)) & 0x1);

   if (block->is_ind_mode || block->is_diff_mode) {
      /* check for punch-through alpha format */
      if (punchthrough_alpha) {
         if (!block->opaque && idx == 2) {
            dst[0] = dst[1] = dst[2] = dst[3] = 0;
            return;
         }
         else
            dst[3] = 255;
      }

      /* Use pixel index and subblock to get the modifier */
      blk = (block->flipped) ? (y >= 2) : (x >= 2);
      base_color = block->base_colors[blk];
      modifier = block->modifier_tables[blk][idx];

      dst[0] = lvk_etc_clamp255(base_color[0] + modifier);
      dst[1] = lvk_etc_clamp255(base_color[1] + modifier);
      dst[2] = lvk_etc_clamp255(base_color[2] + modifier);
   }
   else if (block->is_t_mode || block->is_h_mode) {
      /* check for punch-through alpha format */
      if (punchthrough_alpha) {
         if (!block->opaque && idx == 2) {
            dst[0] = dst[1] = dst[2] = dst[3] = 0;
            return;
         }
         else
            dst[3] = 255;
      }

      /* Use the pixel index to pick one of the paint colours */
      dst[0] = block->paint_colors[idx][0];
      dst[1] = block->paint_colors[idx][1];
      dst[2] = block->paint_colors[idx][2];
   }
   else if (block->is_planar_mode) {
      /* R(x, y) = clamp255((x * (RH - RO) + y * (RV - RO) + 4 * RO + 2) >> 2)
       * and likewise for G and B. */
      int red, green, blue;

      red = (x * (block->base_colors[1][0] - block->base_colors[0][0]) +
             y * (block->base_colors[2][0] - block->base_colors[0][0]) +
             4 * block->base_colors[0][0] + 2) >> 2;

      green = (x * (block->base_colors[1][1] - block->base_colors[0][1]) +
               y * (block->base_colors[2][1] - block->base_colors[0][1]) +
               4 * block->base_colors[0][1] + 2) >> 2;

      blue = (x * (block->base_colors[1][2] - block->base_colors[0][2]) +
              y * (block->base_colors[2][2] - block->base_colors[0][2]) +
              4 * block->base_colors[0][2] + 2) >> 2;

      dst[0] = lvk_etc_clamp255(red);
      dst[1] = lvk_etc_clamp255(green);
      dst[2] = lvk_etc_clamp255(blue);

      /* check for punch-through alpha format */
      if (punchthrough_alpha)
         dst[3] = 255;
   }
}

/* --- EAC alpha / R11 parse + fetch --- */

static void
lvk_etc2_alpha8_parse_block(struct lvk_etc2_block *block, const uint8_t *src)
{
   block->base_codeword = src[0];
   block->multiplier = (src[1] >> 4) & 0xf;
   block->table_index = src[1] & 0xf;
   block->pixel_indices[1] = (((uint64_t)src[2] << 40) |
                              ((uint64_t)src[3] << 32) |
                              ((uint64_t)src[4] << 24) |
                              ((uint64_t)src[5] << 16) |
                              ((uint64_t)src[6] << 8)  |
                              ((uint64_t)src[7]));
}

static void
lvk_etc2_r11_parse_block(struct lvk_etc2_block *block, const uint8_t *src)
{
   /* Parsing logic is identical to the EAC alpha block. */
   lvk_etc2_alpha8_parse_block(block, src);
}

static void
lvk_etc2_alpha8_fetch_texel(const struct lvk_etc2_block *block, int x, int y,
                            uint8_t *dst)
{
   int modifier, alpha, idx;

   idx = lvk_etc2_get_pixel_index(block, x, y);
   modifier = lvk_etc2_eac_modifier_tables[block->table_index][idx];
   alpha = block->base_codeword + modifier * block->multiplier;
   dst[3] = lvk_etc_clamp255(alpha);
}

/* Expand one EAC channel to its normalized 16-bit carrier bits. */
static uint16_t
lvk_etc2_r11_fetch_channel(const struct lvk_etc2_block *block, int x, int y,
                           bool is_signed)
{
   const int idx = lvk_etc2_get_pixel_index(block, x, y);
   const int modifier = lvk_etc2_eac_modifier_tables[block->table_index][idx];
   int color;

   if (is_signed) {
      int base = (int)(int8_t)block->base_codeword;

      if (base == -128)
         base = -127;

      if (block->multiplier != 0)
         /* clamp3(base codeword * 8 + modifier * multiplier * 8) */
         color = lvk_etc_clamp1023((base * 8) +
                                   modifier * block->multiplier * 8);
      else
         color = lvk_etc_clamp1023((base * 8) + modifier);

      /* A negative 11-bit value must be made positive before the bit
       * replication and negative again afterwards. */
      if (color >= 0) {
         color = (color << 5) | (color >> 5);
      } else {
         color = -color;
         color = (color << 5) | (color >> 5);
         color = -color;
      }
      return (uint16_t)color;
   }

   if (block->multiplier != 0)
      /* clamp2(base codeword * 8 + 4 + modifier * multiplier * 8) */
      color = lvk_etc_clamp2047(((block->base_codeword << 3) | 0x4) +
                                modifier * block->multiplier * 8);
   else
      color = lvk_etc_clamp2047(((block->base_codeword << 3) | 0x4) + modifier);

   color = (color << 5) | (color >> 6);
   return (uint16_t)color;
}

static bool
is_astc_2d(VkFormat format)
{
   return (format >= VK_FORMAT_ASTC_4x4_UNORM_BLOCK &&
           format <= VK_FORMAT_ASTC_12x12_SRGB_BLOCK) ||
          (format >= VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK &&
           format <= VK_FORMAT_ASTC_12x12_SFLOAT_BLOCK);
}

/* Destination rows use the decoded carrier format returned below. */
void
loonggpu_decode_image_block(VkFormat format, const uint8_t *src, uint8_t *dst,
                         unsigned stride)
{
   if (is_astc_2d(format)) {
      const unsigned width = vk_format_get_blockwidth(format);
      const unsigned height = vk_format_get_blockheight(format);
      uint16_t pixels[12 * 12 * 4];
      _mesa_decode_astc_2d_float16(pixels, src, vk_format_to_pipe_format(format));
      for (unsigned y = 0; y < height; y++)
         memcpy(dst + y * stride, pixels + y * width * 4, width * 4 * sizeof(*pixels));
      return;
   }

   if (format >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && format <= VK_FORMAT_BC7_SRGB_BLOCK) {
      /* Decode sRGB blocks in their stored color space. The sampler handles
       * conversion to linear when it reads the decoded image. */
      const enum pipe_format src_format = util_format_linear(vk_format_to_pipe_format(format));
      const unsigned block_size = util_format_get_blocksize(src_format);
      const enum pipe_format dst_format =
         util_format_linear(vk_format_to_pipe_format(loonggpu_decoded_format(format)));

      if (dst_format == PIPE_FORMAT_R8G8B8A8_UNORM) {
         util_format_unpack_rgba_8unorm_rect(src_format, dst, stride, src, block_size, 4, 4);
      } else {
         float rgba[4][4][4];
         util_format_unpack_rgba_rect(src_format, rgba, sizeof(rgba[0]), src, block_size, 4, 4);
         for (unsigned y = 0; y < 4; y++)
            util_format_pack_rgba(dst_format, dst + y * stride, rgba[y], 4);
      }
      return;
   }
   struct lvk_etc2_block color = {0}, alpha = {0};

   switch (format) {
   case VK_FORMAT_EAC_R11_UNORM_BLOCK:
   case VK_FORMAT_EAC_R11_SNORM_BLOCK:
   case VK_FORMAT_EAC_R11G11_UNORM_BLOCK:
   case VK_FORMAT_EAC_R11G11_SNORM_BLOCK: {
      const bool two_channels = format == VK_FORMAT_EAC_R11G11_UNORM_BLOCK ||
                                format == VK_FORMAT_EAC_R11G11_SNORM_BLOCK;
      const bool is_signed = format == VK_FORMAT_EAC_R11_SNORM_BLOCK ||
                             format == VK_FORMAT_EAC_R11G11_SNORM_BLOCK;
      lvk_etc2_r11_parse_block(&color, src);
      if (two_channels)
         lvk_etc2_r11_parse_block(&alpha, src + 8);
      for (unsigned y = 0; y < 4; y++) {
         uint8_t *row = dst + y * stride;
         for (unsigned x = 0; x < 4; x++) {
            uint16_t pixel[2] = { lvk_etc2_r11_fetch_channel(&color, x, y, is_signed) };
            if (two_channels)
               pixel[1] = lvk_etc2_r11_fetch_channel(&alpha, x, y, is_signed);
            const unsigned bytes = two_channels ? 4 : 2;
            memcpy(row + x * bytes, pixel, bytes);
         }
      }
      return;
   }
   default:
      break;
   }

   const bool has_alpha = format == VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK ||
                          format == VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK;
   const bool punchthrough = format == VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK ||
                             format == VK_FORMAT_ETC2_R8G8B8A1_SRGB_BLOCK;
   if (has_alpha)
      lvk_etc2_alpha8_parse_block(&alpha, src);
   lvk_etc2_rgb8_parse_block(&color, src + (has_alpha ? 8 : 0), punchthrough);

   for (unsigned y = 0; y < 4; y++) {
      for (unsigned x = 0; x < 4; x++) {
         uint8_t *pixel = dst + y * stride + x * 4;
         pixel[3] = 255;
         lvk_etc2_rgb8_fetch_texel(&color, x, y, pixel, punchthrough);
         if (has_alpha)
            lvk_etc2_alpha8_fetch_texel(&alpha, x, y, pixel);
      }
   }
}

VkFormat
loonggpu_decoded_format(VkFormat format)
{
   if (is_astc_2d(format))
      return VK_FORMAT_R16G16B16A16_SFLOAT;

   switch (format) {
   case VK_FORMAT_BC1_RGB_UNORM_BLOCK:
   case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
   case VK_FORMAT_BC2_UNORM_BLOCK:
   case VK_FORMAT_BC3_UNORM_BLOCK:
   case VK_FORMAT_BC7_UNORM_BLOCK:
   case VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK:
   case VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK:
   case VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK:
      return VK_FORMAT_R8G8B8A8_UNORM;
   case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
   case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
   case VK_FORMAT_BC2_SRGB_BLOCK:
   case VK_FORMAT_BC3_SRGB_BLOCK:
   case VK_FORMAT_BC7_SRGB_BLOCK:
   case VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK:
   case VK_FORMAT_ETC2_R8G8B8A1_SRGB_BLOCK:
   case VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK:
      return VK_FORMAT_R8G8B8A8_SRGB;
   case VK_FORMAT_BC4_UNORM_BLOCK:
   case VK_FORMAT_EAC_R11_UNORM_BLOCK:
      return VK_FORMAT_R16_UNORM;
   case VK_FORMAT_BC4_SNORM_BLOCK:
   case VK_FORMAT_EAC_R11_SNORM_BLOCK:
      return VK_FORMAT_R16_SNORM;
   case VK_FORMAT_BC5_UNORM_BLOCK:
   case VK_FORMAT_EAC_R11G11_UNORM_BLOCK:
      return VK_FORMAT_R16G16_UNORM;
   case VK_FORMAT_BC5_SNORM_BLOCK:
   case VK_FORMAT_EAC_R11G11_SNORM_BLOCK:
      return VK_FORMAT_R16G16_SNORM;
   case VK_FORMAT_BC6H_UFLOAT_BLOCK:
   case VK_FORMAT_BC6H_SFLOAT_BLOCK:
      return VK_FORMAT_R16G16B16A16_SFLOAT;
   default:
      return VK_FORMAT_UNDEFINED;
   }
}

VkFormat
loonggpu_block_variant(VkFormat format, unsigned index)
{
   if (index == 0)
      return format;
   if (is_astc_2d(format) && index < 3) {
      /* Within a footprint the three compatible views decode differently. */
      const bool hdr = format >= VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK;
      const unsigned footprint = hdr ? format - VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK :
         (format - VK_FORMAT_ASTC_4x4_UNORM_BLOCK) / 2;
      const unsigned profile = hdr ? 2 : (format - VK_FORMAT_ASTC_4x4_UNORM_BLOCK) % 2;
      const unsigned variant = (profile + index) % 3;
      return variant == 2 ? VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK + footprint :
         VK_FORMAT_ASTC_4x4_UNORM_BLOCK + 2 * footprint + variant;
   }
   if (index != 1)
      return VK_FORMAT_UNDEFINED;

   switch (format) {
   case VK_FORMAT_BC4_UNORM_BLOCK: return VK_FORMAT_BC4_SNORM_BLOCK;
   case VK_FORMAT_BC4_SNORM_BLOCK: return VK_FORMAT_BC4_UNORM_BLOCK;
   case VK_FORMAT_BC5_UNORM_BLOCK: return VK_FORMAT_BC5_SNORM_BLOCK;
   case VK_FORMAT_BC5_SNORM_BLOCK: return VK_FORMAT_BC5_UNORM_BLOCK;
   case VK_FORMAT_BC6H_UFLOAT_BLOCK: return VK_FORMAT_BC6H_SFLOAT_BLOCK;
   case VK_FORMAT_BC6H_SFLOAT_BLOCK: return VK_FORMAT_BC6H_UFLOAT_BLOCK;
   case VK_FORMAT_EAC_R11_UNORM_BLOCK: return VK_FORMAT_EAC_R11_SNORM_BLOCK;
   case VK_FORMAT_EAC_R11_SNORM_BLOCK: return VK_FORMAT_EAC_R11_UNORM_BLOCK;
   case VK_FORMAT_EAC_R11G11_UNORM_BLOCK: return VK_FORMAT_EAC_R11G11_SNORM_BLOCK;
   case VK_FORMAT_EAC_R11G11_SNORM_BLOCK: return VK_FORMAT_EAC_R11G11_UNORM_BLOCK;
   default: return VK_FORMAT_UNDEFINED;
   }
}

bool
loonggpu_decoded_format_info(VkFormat format,
                             struct loonggpu_image_format_info *info)
{
   VkFormat carrier = loonggpu_decoded_format(format);
   const bool snorm = carrier == VK_FORMAT_R16_SNORM ||
                      carrier == VK_FORMAT_R16G16_SNORM;
   if (snorm)
      carrier = loonggpu_decoded_format(loonggpu_block_variant(format, 1));
   if (!loonggpu_format_image_info(carrier, info))
      return false;
   /* The uncompressed backing has alpha storage even for RGB-only formats.
    * Its logical alpha is one, including for transparent border texels. */
   if (format == VK_FORMAT_BC1_RGB_UNORM_BLOCK || format == VK_FORMAT_BC1_RGB_SRGB_BLOCK ||
       format == VK_FORMAT_BC6H_UFLOAT_BLOCK || format == VK_FORMAT_BC6H_SFLOAT_BLOCK ||
       format == VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK ||
       format == VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK)
      info->swizzle[3] = LG200_DESCRIPTOR_CHANNEL_ONE;
   if (snorm)
      info->number_format = LG200_IMAGE_NUMBER_FORMAT_SNORM;
   return true;
}
