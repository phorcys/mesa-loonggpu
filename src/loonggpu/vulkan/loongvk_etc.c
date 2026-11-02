/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* CPU ETC2/EAC block decode for the loongvk texture carrier.
 *
 * The LG200 texture unit natively decodes only RGTC and RGB9_E5, so the
 * mandatory Vulkan ETC2/EAC families take the same route as the S3TC/BPTC
 * paths in loongvk_bc.c: the compressed 4x4 blocks are uploaded verbatim and
 * decoded here into the uncompressed RGBA8 carrier that the sampler reads with
 * the matching UNORM/SNORM/sRGB number format.
 *
 * The block math matches Mesa's src/mesa/main/texcompress_etc.c (MIT,
 * Copyright (C) 2011 LunarG, Inc.): struct etc2_block, the base-colour
 * extraction helpers, the RGB8 parse/fetch pair, the EAC alpha parse/fetch pair
 * and the R11/R11G11 fetch helpers -- both the signed SNORM path and the
 * unsigned UNORM path, which is the ES3 spec formula.  The 16x8 EAC modifier
 * table is the Khronos ETC2/EAC modifier table shared by the alpha, R11 and
 * R11G11 blocks.  There is no GL glue: the carrier is RGBA8, so the 16-bit EAC
 * results are narrowed to a carrier channel, and the loops clamp to
 * width/height so a non-multiple-of-4 image never writes beyond its valid
 * texels.
 */

#include "loongvk_private.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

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

/* Narrow the 16-bit bit-replicated EAC UNORM sample to the 8-bit carrier.
 * The high byte is exact at both endpoints (0 -> 0, 2047 -> 255) and is
 * monotonic, which is all an 8-bit UNORM carrier can represent. */
static uint8_t
lvk_etc_unorm16_to_u8(uint16_t value)
{
   return (uint8_t)(value >> 8);
}

/* Narrow the 16-bit sign-replicated EAC SNORM sample to int8.  The magnitude
 * is rounded away from zero only to keep the result the same as an arithmetic
 * >> 8 (floor for negatives), which C leaves implementation-defined. */
static uint8_t
lvk_etc_snorm16_to_u8(int value)
{
   int narrowed = value >= 0 ? value / 256 : -(((-value) + 255) / 256);
   return (uint8_t)(int8_t)narrowed;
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

/* Decode one EAC R11 channel to the 8-bit carrier.  The 11-bit result is
 * bit-replicated to 16 bits, then narrowed. */
static uint8_t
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
         color = lvk_etc_clamp1023((base << 3) +
                                   ((modifier * block->multiplier) << 3));
      else
         color = lvk_etc_clamp1023((base << 3) + modifier);

      /* A negative 11-bit value must be made positive before the bit
       * replication and negative again afterwards. */
      if (color >= 0) {
         color = (color << 5) | (color >> 5);
      } else {
         color = -color;
         color = (color << 5) | (color >> 5);
         color = -color;
      }
      return lvk_etc_snorm16_to_u8(color);
   }

   if (block->multiplier != 0)
      /* clamp2(base codeword * 8 + 4 + modifier * multiplier * 8) */
      color = lvk_etc_clamp2047(((block->base_codeword << 3) | 0x4) +
                                ((modifier * block->multiplier) << 3));
   else
      color = lvk_etc_clamp2047(((block->base_codeword << 3) | 0x4) + modifier);

   color = (color << 5) | (color >> 6);
   return lvk_etc_unorm16_to_u8((uint16_t)color);
}

/* --- whole-image decode --- */

enum lvk_etc_kind {
   LVK_ETC_RGB8,         /* ETC2 / ETC1 R8G8B8, alpha = 255 */
   LVK_ETC_RGB8_PUNCH,   /* ETC2 R8G8B8A1 punch-through */
   LVK_ETC_RGBA8,        /* ETC2 R8G8B8A8 (EAC alpha) */
   LVK_ETC_R11,          /* EAC R11 UNORM */
   LVK_ETC_R11_SIGNED,   /* EAC R11 SNORM */
   LVK_ETC_RG11,         /* EAC R11G11 UNORM */
   LVK_ETC_RG11_SIGNED,  /* EAC R11G11 SNORM */
};

static void
lvk_etc_decode_image(enum lvk_etc_kind kind, const uint8_t *src,
                     uint32_t src_stride, uint8_t *dst,
                     uint32_t dst_stride_bytes, uint32_t width, uint32_t height)
{
   const uint32_t block_size = (kind == LVK_ETC_RGBA8 ||
                                kind == LVK_ETC_RG11 ||
                                kind == LVK_ETC_RG11_SIGNED) ? 16 : 8;
   const bool is_eac_r11 = kind == LVK_ETC_R11 || kind == LVK_ETC_R11_SIGNED ||
                           kind == LVK_ETC_RG11 || kind == LVK_ETC_RG11_SIGNED;
   const bool is_signed = kind == LVK_ETC_R11_SIGNED ||
                          kind == LVK_ETC_RG11_SIGNED;

   for (uint32_t by = 0; by < height; by += 4) {
      /* Clamp to the valid block row so a non-multiple-of-4 image never reads
       * past the compressed data or writes past the carrier row. */
      const uint32_t h = height - by < 4 ? height - by : 4;
      const uint8_t *block_src = src + (size_t)(by / 4) * src_stride;

      for (uint32_t bx = 0; bx < width; bx += 4) {
         const uint32_t w = width - bx < 4 ? width - bx : 4;
         struct lvk_etc2_block colour = { 0 }, alpha = { 0 }, eac[2] = { { 0 } };

         if (kind == LVK_ETC_RGBA8) {
            /* 128-bit block: 64-bit EAC alpha preceded by 64-bit ETC2 RGB. */
            lvk_etc2_alpha8_parse_block(&alpha, block_src);
            lvk_etc2_rgb8_parse_block(&colour, block_src + 8, false);
         } else if (kind == LVK_ETC_RGB8_PUNCH) {
            lvk_etc2_rgb8_parse_block(&colour, block_src, true);
         } else if (kind == LVK_ETC_RGB8) {
            lvk_etc2_rgb8_parse_block(&colour, block_src, false);
         } else if (is_eac_r11) {
            lvk_etc2_r11_parse_block(&eac[0], block_src);
            if (block_size == 16)
               lvk_etc2_r11_parse_block(&eac[1], block_src + 8);
         }

         for (uint32_t j = 0; j < h; j++) {
            uint8_t *dst_row = dst + (size_t)(by + j) * dst_stride_bytes +
                               (size_t)bx * 4;

            for (uint32_t i = 0; i < w; i++) {
               uint8_t *texel = dst_row + (size_t)i * 4;

               if (is_eac_r11) {
                  /* Channel 0 always exists; channel 1 only for R11G11.  The
                   * carrier is RGBA8, so the unused channels take the values
                   * Mesa's fetch functions report: G/B = 0, A = 1. */
                  texel[0] = lvk_etc2_r11_fetch_channel(&eac[0], (int)i,
                                                        (int)j, is_signed);
                  texel[1] = block_size == 16
                                ? lvk_etc2_r11_fetch_channel(&eac[1], (int)i,
                                                             (int)j, is_signed)
                                : 0;
                  texel[2] = 0;
                  texel[3] = 255;
               } else if (kind == LVK_ETC_RGBA8) {
                  lvk_etc2_rgb8_fetch_texel(&colour, (int)i, (int)j, texel,
                                            false);
                  lvk_etc2_alpha8_fetch_texel(&alpha, (int)i, (int)j, texel);
               } else {
                  lvk_etc2_rgb8_fetch_texel(&colour, (int)i, (int)j, texel,
                                            kind == LVK_ETC_RGB8_PUNCH);
                  if (kind != LVK_ETC_RGB8_PUNCH)
                     texel[3] = 255;
               }
            }
         }

         block_src += block_size;
      }
   }
}

bool
loongvk_etc_decode(VkFormat format, const uint8_t *src, uint32_t src_stride,
                   uint8_t *dst, uint32_t dst_stride_bytes, uint32_t width,
                   uint32_t height)
{
   enum lvk_etc_kind kind;

   if (!src || !dst || !width || !height || !src_stride || !dst_stride_bytes)
      return false;

   switch (format) {
   case VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK:
   case VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK:
      kind = LVK_ETC_RGB8;
      break;
   case VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK:
   case VK_FORMAT_ETC2_R8G8B8A1_SRGB_BLOCK:
      kind = LVK_ETC_RGB8_PUNCH;
      break;
   case VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK:
   case VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK:
      kind = LVK_ETC_RGBA8;
      break;
   case VK_FORMAT_EAC_R11_UNORM_BLOCK:
      kind = LVK_ETC_R11;
      break;
   case VK_FORMAT_EAC_R11_SNORM_BLOCK:
      kind = LVK_ETC_R11_SIGNED;
      break;
   case VK_FORMAT_EAC_R11G11_UNORM_BLOCK:
      kind = LVK_ETC_RG11;
      break;
   case VK_FORMAT_EAC_R11G11_SNORM_BLOCK:
      kind = LVK_ETC_RG11_SIGNED;
      break;
   /* Vulkan 1.3 defines no ETC1 format (ETC1 is a GL/GLES legacy format);
    * ETC1 content therefore arrives here as VK_FORMAT_ETC2_R8G8B8_*.  A valid
    * ETC1 stream only ever uses ETC1's individual/differential modes, so the
    * ETC2 RGB8 decoder above is bit-exact for it.  The guard below covers a
    * header that does define the ETC1 name. */
#if defined(VK_FORMAT_ETC1_R8G8B8_UNORM_BLOCK)
   case VK_FORMAT_ETC1_R8G8B8_UNORM_BLOCK:
      kind = LVK_ETC_RGB8;
      break;
#endif
   default:
      return false;
   }

   lvk_etc_decode_image(kind, src, src_stride, dst, dst_stride_bytes, width,
                        height);
   return true;
}
