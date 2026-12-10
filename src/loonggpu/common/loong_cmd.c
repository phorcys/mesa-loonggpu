/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_debug.h"
#include "loong_cmd.h"
#include "loong_descriptor.h"

#include "util/u_call_once.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
   LOONG_STATE_DRAW_INFO = 0x000,
   LOONG_STATE_PIPE_ENABLES = 0x030,
   LOONG_STATE_VIEWPORTS = 0x048,
   LOONG_STATE_VIEWPORT_STRIDE = 0x02c,
   LOONG_STATE_GUARDBAND = 0x308,
   LOONG_STATE_LINE_RASTER = 0x318,
   LOONG_STATE_DEPTH_CONTROL = 0x324,
   LOONG_STATE_STENCIL_FRONT = 0x334,
   LOONG_STATE_STENCIL_BACK = 0x338,
   LOONG_STATE_BLEND_CONTROL = 0x33c,
   LOONG_STATE_BLEND_RTS = 0x340,
   LOONG_STATE_BLEND_RT_STRIDE = 0x004,
   LOONG_STATE_BLEND_CONSTANTS = 0x360,
   LOONG_STATE_COLOR_BUFFERS = 0x370,
   LOONG_STATE_COLOR_BUFFER_STRIDE = 0x020,
   LOONG_STATE_DEPTH_BUFFER = 0x470,
   LOONG_STATE_SHADER_CONFIG = 0x4c0,
   LOONG_STATE_DS_CONFIG = 0x4d8,
   LOONG_STATE_GS_CONFIG = 0x4e0,
   LOONG_STATE_FRAGMENT_ATTRIBUTES = 0x4f0,
   LOONG_STATE_FRAGMENT_ATTRIBUTE_STRIDE = 0x002,
   LOONG_STATE_FRAGMENT_INPUT = 0x530,
   LOONG_STATE_FRAGMENT_OUTPUT = 0x538,
   LOONG_STATE_SHADER_INFO = LOONG_DRAW_STATE_VS_SHADER_INFO_OFFSET,
   LOONG_STATE_SHADER_INFO_STRIDE = LOONG_DRAW_STATE_SHADER_INFO_STRIDE,
};

static util_once_flag loong_cmd_debug_once = UTIL_ONCE_FLAG_INIT;
static bool loong_cmd_dump_cfg;

static void
loong_cmd_debug_init(void)
{
   loong_cmd_dump_cfg = lco_env_flag("LOONG_DUMP_CFG");
}

static bool
loong_cmd_dump_cfg_enabled(void)
{
   util_call_once(&loong_cmd_debug_once, loong_cmd_debug_init);
   return loong_cmd_dump_cfg;
}

/* Record the write of one state dword.  The runs stay ascending and merged
 * because the setters write the block in field order; a caller that stores a
 * dword out of order (the argument-base patch) simply appends another run, and
 * the emitter sorts. */
void
loong_cmd_note_write(struct loong_cmd_draw_state *state, unsigned offset)
{
   if (!state || state->log_full || offset >= LOONG_DRAW_STATE_DWORDS)
      return;
   if (state->log_count) {
      struct loong_cmd_state_write *last = &state->log[state->log_count - 1];
      if (offset >= last->start && offset < last->start + last->length)
         return;                                  /* already covered */
      if (offset == last->start + last->length) { /* extend the run */
         last->length++;
         return;
      }
   }
   if (state->log_count == LOONG_STATE_LOG_MAX) {
      state->log_full = true;
      return;
   }
   state->log[state->log_count].start = (uint16_t)offset;
   state->log[state->log_count].length = 1;
   state->log_count++;
}

/* The only way a field reaches the block.  Comparing here is what makes the
 * write log exact: a field re-encoded to the value the block already holds
 * costs one compare and never reaches the wire, so a state the application
 * rewrote identically is free. */
static bool
loong_cmd_copy_region(struct loong_cmd_draw_state *state, unsigned offset,
                      const uint32_t *packed, size_t length)
{
   if (!state || !packed || offset > sizeof(state->words) ||
       length > sizeof(state->words) - offset)
      return false;

   if (state->log_full) {
      memcpy((uint8_t *)state->words + offset, packed, length);
      return true;
   }

   if ((offset % sizeof(uint32_t)) == 0 && (length % sizeof(uint32_t)) == 0) {
      uint32_t *dst = (uint32_t *)((uint8_t *)state->words + offset);
      const size_t dwords = length / sizeof(*dst);
      const unsigned first = offset / sizeof(*dst);
      for (size_t i = 0; i < dwords; ++i) {
         if (dst[i] == packed[i])
            continue;
         dst[i] = packed[i];
         loong_cmd_note_write(state, first + i);
      }
      return true;
   }
   /* A field narrower than a dword: the fragment attribute map packs two
    * 16-bit entries per dword, so the write covers part of one or two dwords.
    * The log is dword-granular - a record carries whole dwords - so the write
    * marks every dword it touches. */
   uint8_t *dst = (uint8_t *)state->words + offset;
   if (memcmp(dst, packed, length) == 0)
      return true;
   memcpy(dst, packed, length);
   for (unsigned i = offset / sizeof(uint32_t);
        i <= (offset + length - 1) / sizeof(uint32_t); ++i)
      loong_cmd_note_write(state, i);
   return true;
}

void
loong_cmd_state_reset(struct loong_cmd_draw_state *state)
{
   if (!state)
      return;
   memset(state->words, 0, sizeof(state->words));
   state->log_count = 0;
   state->log_full = false;
   state->synced = false;
}

void
loong_cmd_state_unsync(struct loong_cmd_draw_state *state)
{
   if (!state)
      return;
   state->log_count = 0;
   state->log_full = false;
   state->synced = false;
}

void
loong_cmd_state_commit(struct loong_cmd_draw_state *state)
{
   if (!state)
      return;
   state->log_count = 0;
   state->log_full = false;
   state->synced = true;
}

void
loong_cmd_draw_state_init(struct loong_cmd_draw_state *state)
{
   loong_cmd_state_reset(state);
}

bool
loong_cmd_set_draw_info(struct loong_cmd_draw_state *state,
                        const struct LG200_DRAW_INFO *info)
{
   uint32_t packed[LG200_DRAW_INFO_WORDS];
   const bool ok = LG200_DRAW_INFO_pack(packed, info) &&
                   loong_cmd_copy_region(state, LOONG_STATE_DRAW_INFO, packed,
                                         LG200_DRAW_INFO_LENGTH);
   if (loong_cmd_dump_cfg_enabled())
      fprintf(stderr,
              "draw_info prim=%u count=%u instances=%u vpp=%u packed=%08x %08x %08x %08x %08x %08x %08x %08x %08x\n",
              info->primitive_type, info->count, info->instance_count,
              info->vertices_per_patch, packed[0], packed[1], packed[2],
              packed[3], packed[4], packed[5], packed[6], packed[7],
              packed[8]);
   return ok;
}

bool
loong_cmd_set_pipe_enables(struct loong_cmd_draw_state *state,
                           const struct LG200_PIPE_ENABLES *enables)
{
   uint32_t packed[LG200_PIPE_ENABLES_WORDS];
   return LG200_PIPE_ENABLES_pack(packed, enables) &&
          loong_cmd_copy_region(state, LOONG_STATE_PIPE_ENABLES, packed,
                                LG200_PIPE_ENABLES_LENGTH);
}

bool
loong_cmd_set_viewport(struct loong_cmd_draw_state *state, unsigned index,
                       const struct LG200_VIEWPORT *viewport)
{
   uint32_t packed[LG200_VIEWPORT_WORDS];
   if (index >= 16 || !LG200_VIEWPORT_pack(packed, viewport))
      return false;
   if (loong_cmd_dump_cfg_enabled())
      fprintf(stderr,
              "viewport[%u] scale=%08x %08x %08x offset=%08x %08x %08x scissor=%u,%u..%u,%u packed=%08x %08x %08x %08x %08x %08x %08x %08x %08x %08x\n",
              index, viewport->x_scale_bits, viewport->y_scale_bits,
              viewport->z_scale_bits, viewport->x_offset_bits,
              viewport->y_offset_bits, viewport->z_offset_bits,
              viewport->scissor_min_x, viewport->scissor_min_y,
              viewport->scissor_max_x, viewport->scissor_max_y, packed[0],
              packed[1], packed[2], packed[3], packed[4], packed[5], packed[6],
              packed[7], packed[8], packed[9]);
   return loong_cmd_copy_region(
      state, LOONG_STATE_VIEWPORTS + index * LOONG_STATE_VIEWPORT_STRIDE,
      packed, LG200_VIEWPORT_LENGTH);
}

bool
loong_cmd_set_guardband(struct loong_cmd_draw_state *state,
                        const struct LG200_GUARDBAND *guardband)
{
   uint32_t packed[LG200_GUARDBAND_WORDS];
   return LG200_GUARDBAND_pack(packed, guardband) &&
          loong_cmd_copy_region(state, LOONG_STATE_GUARDBAND, packed,
                                LG200_GUARDBAND_LENGTH);
}

bool
loong_cmd_set_line_raster(struct loong_cmd_draw_state *state,
                          const struct LG200_LINE_RASTER *raster)
{
   uint32_t packed[LG200_LINE_RASTER_WORDS];
   return LG200_LINE_RASTER_pack(packed, raster) &&
          loong_cmd_copy_region(state, LOONG_STATE_LINE_RASTER, packed,
                                LG200_LINE_RASTER_LENGTH);
}

bool
loong_cmd_set_depth_control(struct loong_cmd_draw_state *state,
                            const struct LG200_DEPTH_CONTROL *control)
{
   uint32_t packed[LG200_DEPTH_CONTROL_WORDS];
   return LG200_DEPTH_CONTROL_pack(packed, control) &&
          loong_cmd_copy_region(state, LOONG_STATE_DEPTH_CONTROL, packed,
                                LG200_DEPTH_CONTROL_LENGTH);
}

bool
loong_cmd_set_stencil_face_control(
   struct loong_cmd_draw_state *state, bool back,
   const struct LG200_STENCIL_FACE_CONTROL *control)
{
   uint32_t packed[LG200_STENCIL_FACE_CONTROL_WORDS];
   return LG200_STENCIL_FACE_CONTROL_pack(packed, control) &&
          loong_cmd_copy_region(
             state, back ? LOONG_STATE_STENCIL_BACK : LOONG_STATE_STENCIL_FRONT,
             packed, LG200_STENCIL_FACE_CONTROL_LENGTH);
}

bool
loong_cmd_set_blend_control(struct loong_cmd_draw_state *state,
                            const struct LG200_BLEND_CONTROL *control)
{
   uint32_t packed[LG200_BLEND_CONTROL_WORDS];
   return LG200_BLEND_CONTROL_pack(packed, control) &&
          loong_cmd_copy_region(state, LOONG_STATE_BLEND_CONTROL, packed,
                                LG200_BLEND_CONTROL_LENGTH);
}

bool
loong_cmd_set_blend_rt(struct loong_cmd_draw_state *state, unsigned index,
                       const struct LG200_BLEND_RT *blend)
{
   uint32_t packed[LG200_BLEND_RT_WORDS];
   if (index >= 8 || !LG200_BLEND_RT_pack(packed, blend))
      return false;
   return loong_cmd_copy_region(
      state, LOONG_STATE_BLEND_RTS + index * LOONG_STATE_BLEND_RT_STRIDE,
      packed, LG200_BLEND_RT_LENGTH);
}

bool
loong_cmd_set_blend_constants(
   struct loong_cmd_draw_state *state,
   const struct LG200_BLEND_CONSTANTS *constants)
{
   uint32_t packed[LG200_BLEND_CONSTANTS_WORDS];
   return LG200_BLEND_CONSTANTS_pack(packed, constants) &&
          loong_cmd_copy_region(state, LOONG_STATE_BLEND_CONSTANTS, packed,
                                LG200_BLEND_CONSTANTS_LENGTH);
}

bool
loong_cmd_set_color_buffer(struct loong_cmd_draw_state *state, unsigned index,
                           const struct LG200_COLOR_BUFFER *buffer)
{
   uint32_t packed[LG200_COLOR_BUFFER_WORDS];
   if (index >= 8 || !LG200_COLOR_BUFFER_pack(packed, buffer))
      return false;
   return loong_cmd_copy_region(
      state, LOONG_STATE_COLOR_BUFFERS + index * LOONG_STATE_COLOR_BUFFER_STRIDE,
      packed, LG200_COLOR_BUFFER_LENGTH);
}

bool
loong_cmd_set_depth_buffer(struct loong_cmd_draw_state *state,
                           const struct LG200_DEPTH_BUFFER *buffer)
{
   uint32_t packed[LG200_DEPTH_BUFFER_WORDS];
   const bool ok = LG200_DEPTH_BUFFER_pack(packed, buffer) &&
          loong_cmd_copy_region(state, LOONG_STATE_DEPTH_BUFFER, packed,
                                LG200_DEPTH_BUFFER_LENGTH);
   if (loong_cmd_dump_cfg_enabled()) {
      fprintf(stderr, "loong: DEPTH_BUFFER_pack ok=%d words:", ok);
      for (unsigned i = 0; i < ARRAY_SIZE(packed); ++i)
         fprintf(stderr, " %08x", packed[i]);
      fprintf(stderr, "\n");
   }
   return ok;
}

bool
loong_cmd_set_shader_config(struct loong_cmd_draw_state *state,
                            const struct LG200_SHADER_CONFIG *config)
{
   uint32_t packed[LG200_SHADER_CONFIG_WORDS];
   return LG200_SHADER_CONFIG_pack(packed, config) &&
          loong_cmd_copy_region(state, LOONG_STATE_SHADER_CONFIG, packed,
                                LG200_SHADER_CONFIG_LENGTH);
}

bool
loong_cmd_set_ds_config(
   struct loong_cmd_draw_state *state,
   const struct LG200_DOMAIN_STAGE_CONFIG *config)
{
   uint32_t packed[LG200_DOMAIN_STAGE_CONFIG_WORDS];
   const bool ok = LG200_DOMAIN_STAGE_CONFIG_pack(packed, config) &&
                   loong_cmd_copy_region(state, LOONG_STATE_DS_CONFIG, packed,
                                         LG200_DOMAIN_STAGE_CONFIG_LENGTH);
   if (loong_cmd_dump_cfg_enabled())
      fprintf(stderr, "ds_config packed = 0x%08x %08x\n", packed[0],
              packed[1]);
   return ok;
}

bool
loong_cmd_set_geometry_stage_config(
   struct loong_cmd_draw_state *state,
   const struct LG200_GEOMETRY_STAGE_CONFIG *config)
{
   uint32_t packed[LG200_GEOMETRY_STAGE_CONFIG_WORDS];
   if (!LG200_GEOMETRY_STAGE_CONFIG_pack(packed, config))
      return false;
   if (loong_cmd_dump_cfg_enabled())
      fprintf(stderr, "gs_config packed = 0x%08x %08x\n", packed[0],
              packed[1]);
   return loong_cmd_copy_region(state, LOONG_STATE_GS_CONFIG, packed,
                                LG200_GEOMETRY_STAGE_CONFIG_LENGTH);
}

bool
loong_cmd_set_fragment_attribute(
   struct loong_cmd_draw_state *state, unsigned index,
   const struct LG200_FRAGMENT_ATTRIBUTE_MAP_ENTRY *entry)
{
   uint32_t packed[LG200_FRAGMENT_ATTRIBUTE_MAP_ENTRY_WORDS];
   if (index >= 32 || !LG200_FRAGMENT_ATTRIBUTE_MAP_ENTRY_pack(packed, entry))
      return false;
   /* The fragment attribute map is what tells the rasterizer which varying
    * window each interpolated input comes from; printing it under
    * LOONG_DUMP_CFG makes the two paths' maps comparable, which the raw state
    * words alone cannot do. */
   if (loong_cmd_dump_cfg_enabled())
      fprintf(stderr,
              "fragment_attribute[%u] packed = 0x%08x id=%u generated=%d "
              "sprite=%d\n",
              index, packed[0], (unsigned)entry->attribute_id,
              (int)entry->generated, (int)entry->sprite_texture);
   return loong_cmd_copy_region(
      state,
      LOONG_STATE_FRAGMENT_ATTRIBUTES +
         index * LOONG_STATE_FRAGMENT_ATTRIBUTE_STRIDE,
      packed, LG200_FRAGMENT_ATTRIBUTE_MAP_ENTRY_LENGTH);
}

bool
loong_cmd_set_fragment_input(
   struct loong_cmd_draw_state *state,
   const struct LG200_FRAGMENT_INPUT_CONFIG *config)
{
   uint32_t packed[LG200_FRAGMENT_INPUT_CONFIG_WORDS];
   const bool ok = LG200_FRAGMENT_INPUT_CONFIG_pack(packed, config) &&
                   loong_cmd_copy_region(state, LOONG_STATE_FRAGMENT_INPUT,
                                         packed,
                                         LG200_FRAGMENT_INPUT_CONFIG_LENGTH);
   if (loong_cmd_dump_cfg_enabled())
      fprintf(stderr, "fragment_input packed = 0x%08x 0x%08x\n",
              packed[0], packed[1]);
   return ok;
}

bool
loong_cmd_set_fragment_output(
   struct loong_cmd_draw_state *state,
   const struct LG200_FRAGMENT_OUTPUT_CONFIG *config)
{
   uint32_t packed[LG200_FRAGMENT_OUTPUT_CONFIG_WORDS];
   return LG200_FRAGMENT_OUTPUT_CONFIG_pack(packed, config) &&
          loong_cmd_copy_region(state, LOONG_STATE_FRAGMENT_OUTPUT, packed,
                                LG200_FRAGMENT_OUTPUT_CONFIG_LENGTH);
}

bool
loong_cmd_set_shader_info(struct loong_cmd_draw_state *state,
                          enum loong_shader_slot slot,
                          const struct LG200_SHADER_INFO *info)
{
   uint32_t packed[LG200_SHADER_INFO_WORDS];
   if (slot < LOONG_SHADER_SLOT_VS || slot > LOONG_SHADER_SLOT_PS ||
       !LG200_SHADER_INFO_pack(packed, info))
      return false;
   if (loong_cmd_dump_cfg_enabled())
      fprintf(stderr,
              "shader_info slot=%u type=%u vgpr=%u init=%u packed=%08x %08x %08x %08x %08x %08x %08x %08x\n",
              slot, info->shader_type, info->vgpr_size,
              info->vgpr_initial_count, packed[0], packed[1], packed[2],
              packed[3], packed[4], packed[5], packed[6], packed[7]);
   return loong_cmd_copy_region(
      state, LOONG_STATE_SHADER_INFO + slot * LOONG_STATE_SHADER_INFO_STRIDE,
      packed, LG200_SHADER_INFO_LENGTH);
}

/* The full-block form of a record: header, the window (0, 512) that covers
 * the whole state block, terminator.  Reports the record length without the
 * command-end word, which the caller writes (or lets the next record
 * overwrite). */
static bool
loong_cmd_emit_full_record(const struct loong_cmd_draw_state *state,
                           uint32_t *ib, size_t ib_capacity_dwords,
                           size_t *ib_dwords)
{
   struct LG200_FULL_STATE_HEADER header = {0};
   struct LG200_STATE_TERMINATOR terminator = {0};

   if (!state || !ib || ib_capacity_dwords < LOONG_BATCH_STATE_DWORDS)
      return false;
   if (!LG200_FULL_STATE_HEADER_pack(ib, &header))
      return false;
   memcpy(&ib[LG200_FULL_STATE_HEADER_WORDS], state->words,
          sizeof(state->words));
   const size_t footer = LG200_FULL_STATE_HEADER_WORDS + LOONG_DRAW_STATE_DWORDS;
   if (!LG200_STATE_TERMINATOR_pack(&ib[footer], &terminator))
      return false;
   if (ib_dwords)
      *ib_dwords = LOONG_BATCH_STATE_DWORDS;
   return true;
}

/* Sort the log ascending and merge runs that overlap or touch.  The log holds
 * at most LOONG_STATE_LOG_MAX entries and is usually already ascending, so
 * this is an insertion sort over a nearly sorted array, not a scan of the
 * block. */
static unsigned
loong_state_log_sorted(const struct loong_cmd_draw_state *state,
                       struct loong_cmd_state_write *out)
{
   const unsigned n = state->log_count;
   for (unsigned i = 0; i < n; ++i)
      out[i] = state->log[i];
   for (unsigned i = 1; i < n; ++i) {
      const struct loong_cmd_state_write key = out[i];
      unsigned j = i;
      while (j && out[j - 1].start > key.start) {
         out[j] = out[j - 1];
         --j;
      }
      out[j] = key;
   }
   unsigned merged = 0;
   for (unsigned i = 0; i < n; ++i) {
      if (merged) {
         struct loong_cmd_state_write *last = &out[merged - 1];
         if (out[i].start <= last->start + last->length) {
            const unsigned end = MAX2((unsigned)out[i].start + out[i].length,
                                      (unsigned)last->start + last->length);
            last->length = (uint16_t)(end - last->start);
            continue;
         }
      }
      out[merged++] = out[i];
   }
   return merged;
}

static size_t
loong_cmd_emit_window(uint32_t *ib, const uint32_t *words,
                      unsigned start, unsigned length)
{
   ib[0] = (length << LOONG_STATE_WINDOW_LENGTH_SHIFT) |
           (start << LOONG_STATE_WINDOW_START_SHIFT) |
           LOONG_STATE_WINDOW_OPCODE;
   memcpy(ib + 1, words + start, length * sizeof(*ib));
   return 1 + length;
}

/* The two source records are full draw envelopes. Their block copies live in
 * cached host memory, so this never reads the write-combined graphics BO. */
bool
loong_cmd_append_draw(uint32_t *ib, size_t capacity, size_t *dwords,
                      const uint32_t *previous, const uint32_t *current)
{
   const unsigned prefix = current[0] == UINT32_C(0x000000a1) ?
      LOONG_BORDER_TABLE_PREAMBLE_DWORDS : 0;
   if (previous[0] != current[0] ||
       (prefix && memcmp(previous, current, prefix * sizeof(*current))))
      return false;

   const uint32_t *old = previous + prefix + LG200_FULL_STATE_HEADER_WORDS;
   const uint32_t *words = current + prefix + LG200_FULL_STATE_HEADER_WORDS;
   const size_t tail = LOONG_FULL_STATE_IB_DWORDS - LOONG_BATCH_STATE_DWORDS - prefix;
   const size_t start = *dwords - tail;
   uint32_t delta[LOONG_BATCH_STATE_DWORDS];
   size_t used = 1;
   delta[0] = LOONG_STATE_RECORD_OPCODE;

   for (unsigned i = 0; i < LOONG_DRAW_STATE_DWORDS;) {
      if (old[i] == words[i]) {
         i++;
         continue;
      }
      const unsigned first = i++;
      /* Including a single unchanged word costs the same as another window
       * header and keeps the stream shorter when there is another change. */
      while (i < LOONG_DRAW_STATE_DWORDS &&
             (old[i] != words[i] ||
              (i + 1 < LOONG_DRAW_STATE_DWORDS && old[i + 1] != words[i + 1])))
         i++;
      if (used + 1 + (i - first) + 1 >= ARRAY_SIZE(delta))
         return false;
      used += loong_cmd_emit_window(delta + used, words, first, i - first);
   }
   if (used == 1)
      used += loong_cmd_emit_window(delta + used, words,
                                    LOONG_STATE_DRAW_INFO / sizeof(*words), 1);
   delta[used++] = LOONG_STATE_RECORD_TERMINATOR;
   if (*dwords + used > capacity)
      return false;

   memcpy(ib + start, delta, used * sizeof(*ib));
   ib[start + used] = LOONG_STATE_RECORD_END_COMMAND;
   memset(ib + start + used + 1, 0, (tail - 1) * sizeof(*ib));
   *dwords += used;
   return true;
}

bool
loong_cmd_emit_state_record(struct loong_cmd_draw_state *state,
                            uint32_t *ib, size_t ib_capacity_dwords,
                            size_t *ib_dwords, unsigned *windows)
{
   if (ib_dwords)
      *ib_dwords = 0;
   if (windows)
      *windows = 1;
   if (!state || !ib)
      return false;
   /* Three cases take the full block: the command processor does not hold
    * this state yet (first record of a batch), the log overflowed, and the
    * log is empty - an unchanged state re-submitted as a draw has nothing to
    * say, and an empty record is not a form the hardware is known to accept.
    *
    * LOONG_FULL_STATE forces the full 512-dword record on every submission.
    * The delta path trusts the write log to name every dword that changed; a
    * write that never reaches loong_cmd_note_write leaves the column as the
    * hardware has it, and a field never programmed since the last state reset
    * still holds zero there.  A draw that then uses it makes the GPU read or
    * write address zero while every byte in the stream looks right. */
   {
      static int full_state = -1;

      if (full_state < 0)
         full_state = lco_env_flag("LOONG_FULL_STATE");
      if (full_state)
         return loong_cmd_emit_full_record(state, ib, ib_capacity_dwords,
                                           ib_dwords);
   }
   if (!state->synced || state->log_full || state->log_count == 0) {
      const bool ok = loong_cmd_emit_full_record(state, ib, ib_capacity_dwords,
                                                 ib_dwords);
      if (ok)
         memcpy(state->hw, state->words, sizeof(state->hw));
      return ok;
   }
   if (ib_capacity_dwords < LOONG_STATE_RECORD_MIN_DWORDS)
      return false;

   struct loong_cmd_state_write runs[LOONG_STATE_LOG_MAX];
   const unsigned count = loong_state_log_sorted(state, runs);

   /* Cross-check the log against what the hardware is believed to hold: every
    * dword that differs must be covered by a run. The runs are sorted and
    * merged, so only the gaps need checking. */
   size_t record_dwords = 2; /* Opcode and terminator. */
   unsigned gap_start = 0;
   bool missed = false;
   for (unsigned r = 0; r <= count; ++r) {
      const unsigned gap_end = r < count ? runs[r].start : LOONG_DRAW_STATE_DWORDS;
      if (gap_end > gap_start &&
          memcmp(&state->words[gap_start], &state->hw[gap_start],
                 (gap_end - gap_start) * sizeof(state->words[0])) != 0) {
         static bool reported[LOONG_DRAW_STATE_DWORDS];

         missed = true;
         for (unsigned i = gap_start; i < gap_end; ++i) {
            if (state->words[i] == state->hw[i] || reported[i])
               continue;
            reported[i] = true;
            fprintf(stderr,
                    "loong: state offset %u changed without a log write "
                    "(delta refused, full record emitted)\n", i);
         }
      }
      if (r == count)
         break;
      gap_start = runs[r].start + runs[r].length;
      record_dwords += 1 + runs[r].length;
   }
   if (missed || record_dwords > LOONG_BATCH_STATE_DWORDS) {
      const bool ok = loong_cmd_emit_full_record(state, ib, ib_capacity_dwords,
                                                 ib_dwords);
      if (ok)
         memcpy(state->hw, state->words, sizeof(state->hw));
      return ok;
   }
   if (record_dwords > ib_capacity_dwords)
      return false;

   size_t used = 0;
   ib[used++] = LOONG_STATE_RECORD_OPCODE;
   for (unsigned i = 0; i < count; ++i) {
      const unsigned start = runs[i].start;
      const unsigned length = runs[i].length;
      used += loong_cmd_emit_window(ib + used, state->words, start, length);
   }
   ib[used++] = LOONG_STATE_RECORD_TERMINATOR;
   if (ib_dwords)
      *ib_dwords = used;
   if (windows)
      *windows = count;
   memcpy(state->hw, state->words, sizeof(state->hw));
   return true;
}

bool
loong_cmd_replay_state(const uint32_t *ib, size_t ib_dwords,
                       uint32_t state[LOONG_DRAW_STATE_DWORDS],
                       size_t *consumed)
{
   if (!ib || !state)
      return false;
   size_t p = 0;
   /* A border-table preamble is a complete six-dword block in front of the
    * first record. */
   if (ib_dwords >= LOONG_BORDER_TABLE_PREAMBLE_DWORDS &&
       ib[0] == UINT32_C(0x000000a1))
      p = LOONG_BORDER_TABLE_PREAMBLE_DWORDS;
   while (p < ib_dwords && ib[p] == LOONG_STATE_RECORD_OPCODE) {
      p++;
      if (ib_dwords - p >= 2 && ib[p] == LOONG_STATE_RECORD_FULL_MODE) {
         if (ib[p + 1] != LOONG_STATE_RECORD_FULL_RANGE ||
             ib_dwords - p - 2 < LOONG_DRAW_STATE_DWORDS)
            return false;
         memcpy(state, &ib[p + 2], LOONG_DRAW_STATE_DWORDS * sizeof(*state));
         p += 2 + LOONG_DRAW_STATE_DWORDS;
      } else {
         for (;;) {
            if (p >= ib_dwords)
               return false;
            if (ib[p] == LOONG_STATE_RECORD_TERMINATOR)
               break;
            const uint32_t descriptor = ib[p];
            if ((descriptor & 0xffu) != LOONG_STATE_WINDOW_OPCODE)
               return false;
            const unsigned start = (descriptor >> 8) & 0xfffu;
            const unsigned length = descriptor >> 20;
            if (!length || start + length > LOONG_DRAW_STATE_DWORDS ||
                ib_dwords - p - 1 < length)
               return false;
            memcpy(&state[start], &ib[p + 1], length * sizeof(*state));
            p += 1 + length;
         }
      }
      /* Both forms end on the terminator; the envelope's end command after it
       * belongs to the batch, not to the record. */
      if (p >= ib_dwords || ib[p] != LOONG_STATE_RECORD_TERMINATOR)
         return false;
      p++;
   }
   if (consumed)
      *consumed = p;
   return true;
}


bool
loong_cmd_embed_queries(uint32_t *ib, size_t capacity, size_t *ib_dwords,
                        const struct loong_draw_query *queries, unsigned count)
{
   if (!count)
      return true;
   if (!ib || !ib_dwords || !queries || count > 2 || *ib_dwords != LOONG_FULL_STATE_IB_DWORDS)
      return false;
   unsigned prefix = 0, suffix = 0;
   for (unsigned i = 0; i < count; i++) {
      prefix += queries[i].begin;
      suffix += queries[i].end ? 3 : 0;
   }
   if (capacity < *ib_dwords + prefix + suffix)
      return false;
   const size_t first = ib[0] == UINT32_C(0x000000a1) ? LOONG_BORDER_TABLE_PREAMBLE_DWORDS : 0;
   const size_t end = first + LOONG_FULL_STATE_USED_DWORDS - 1;
   if (ib[end - 1] != LOONG_STATE_RECORD_TERMINATOR || ib[end] != LOONG_STATE_RECORD_END_COMMAND)
      return false;

   memmove(ib + end + prefix + suffix, ib + end, (*ib_dwords - end) * sizeof(*ib));
   memmove(ib + first + prefix, ib + first, (end - first) * sizeof(*ib));
   size_t begin_at = first, end_at = end + prefix;
   for (unsigned i = 0; i < count; i++) {
      if (queries[i].begin)
         ib[begin_at++] = (queries[i].selector << 8) | UINT32_C(0x0d);
      if (queries[i].end) {
         ib[end_at++] = (queries[i].selector << 8) | UINT32_C(0x0c);
         ib[end_at++] = (uint32_t)queries[i].address;
         ib[end_at++] = (uint32_t)(queries[i].address >> 32);
      }
   }
   *ib_dwords += prefix + suffix;
   return true;
}

bool
loong_cmd_emit_full_state(const struct loong_cmd_draw_state *state,
                          uint32_t *ib, size_t ib_capacity_dwords,
                          size_t *ib_dwords)
{
   struct LG200_END_COMMAND end = {0};

   if (ib_dwords)
      *ib_dwords = 0;
   if (!state || !ib || ib_capacity_dwords < LOONG_FULL_STATE_IB_DWORDS)
      return false;

   memset(ib, 0, LOONG_FULL_STATE_IB_DWORDS * sizeof(*ib));
   if (!loong_cmd_emit_full_record(state, ib, ib_capacity_dwords,
                                   NULL) ||
       !LG200_END_COMMAND_pack(&ib[LOONG_BATCH_STATE_DWORDS], &end))
      return false;
   if (ib_dwords)
      *ib_dwords = LOONG_FULL_STATE_IB_DWORDS;
   return true;
}

static unsigned
loong_cmd_audit_block(const struct loong_cmd_draw_state *state,
                      bool check_resources, struct loong_address_space space)
{
   if (!state)
      return 0;
   const uint32_t *words = state->words;
   unsigned bad = 0;

   struct LG200_DRAW_INFO draw;
   memset(&draw, 0, sizeof(draw));
   if (LG200_DRAW_INFO_unpack(words + LOONG_STATE_DRAW_INFO / 4, &draw) &&
       draw.index_size != 0) {
      const uint64_t ia = ((uint64_t)draw.index_buffer_high << 32) |
                          draw.index_buffer_low;
      if (!loong_address_contains(space, ia, 1)) {
         fprintf(stderr, "loong: AUDIT index buffer 0x%llx (index size %u)\n",
                 (unsigned long long)ia, draw.index_size);
         bad++;
      }
   }

   for (unsigned i = 0; i < 8; i++) {
      struct LG200_COLOR_BUFFER cb;
      const unsigned off = LOONG_STATE_COLOR_BUFFERS +
                           i * LOONG_STATE_COLOR_BUFFER_STRIDE;
      memset(&cb, 0, sizeof(cb));
      if (!LG200_COLOR_BUFFER_unpack(words + off / 4, &cb))
         continue;
      if (cb.base && !loong_address_contains(space, cb.base, 1)) {
         fprintf(stderr, "loong: AUDIT color buffer %u base 0x%llx\n", i,
                 (unsigned long long)cb.base);
         bad++;
      }
   }

   {
      struct LG200_DEPTH_BUFFER db;
      memset(&db, 0, sizeof(db));
      if (LG200_DEPTH_BUFFER_unpack(words + LOONG_STATE_DEPTH_BUFFER / 4, &db) &&
          db.base && !loong_address_contains(space, db.base, 1)) {
         fprintf(stderr, "loong: AUDIT depth buffer base 0x%llx\n",
                 (unsigned long long)db.base);
         bad++;
      }
   }

   /*
    * The per-draw argument bases.
    *
    * The adopt path moves these five 64-bit fields by the argument-region
    * delta and writes only their low words, so the high word the command
    * processor holds is load bearing: the mixed pair it can compose is not an
    * address either side contains, and its most damaging spelling is 0 - the
    * one address a client VM never maps.
    */
   {
      static const unsigned arg_sites[] = { 0x18c, 0x18e, 0x190, 0x1d4, 0x1d6 };

      for (unsigned i = 0; i < ARRAY_SIZE(arg_sites); ++i) {
         const unsigned site = arg_sites[i];
         const uint64_t value = (uint64_t)words[site] |
                                ((uint64_t)words[site + 1] << 32);

         if (value && !loong_address_contains(space, value, 1)) {
            fprintf(stderr,
                    "loong: AUDIT argument site %#05x = 0x%llx outside this VM\n",
                    site, (unsigned long long)value);
            bad++;
         } else if (!value && check_resources) {
            /* On an emitted record a zero here is only legal for a stage the
             * draw does not run; say so once per block instead of guessing. */
            static unsigned zero_reported;

            if (zero_reported++ < 4)
               fprintf(stderr,
                       "loong: AUDIT argument site %#05x is zero in an emitted "
                       "record (absent root, or the high word was dropped)\n",
                       site);
         }
      }
   }

   for (unsigned s = 0; s < 6; s++) {
      struct LG200_SHADER_INFO si;
      const unsigned off = LOONG_STATE_SHADER_INFO +
                           s * LOONG_STATE_SHADER_INFO_STRIDE;
      /* Only the two roots the CPU mirror owns.  The resource root is written
       * by the argument-base patch at emit time (loong_context.h,
       * state_object), so the mirror holds a stale value for it and checking it
       * here reports a violation for every draw; it has to be audited on the
       * emitted buffer instead. */
      const char *names[3] = { "kernel_entry", "constant", "resources" };
      uint64_t roots[3];
      const unsigned root_count = check_resources ? 3 : 2;

      if (off + LG200_SHADER_INFO_WORDS * 4 > LOONG_DRAW_STATE_DWORDS * 4)
         break;
      memset(&si, 0, sizeof(si));
      if (!LG200_SHADER_INFO_unpack(words + off / 4, &si))
         continue;
      /* A slot with no code is not part of this draw. */
      if (!si.code_size)
         continue;
      roots[0] = si.kernel_entry;
      roots[1] = si.constant;
      /* Clear the geometry stage's resource-root flag (bit 30 of the high
       * dword) and keep the whole 64-bit address: masking to 32 bits turns
       * every real address into something below the VA base. */
      roots[2] = si.resource_sampler_descriptors &
                 ~(UINT64_C(0x40000000) << 32);
      for (unsigned r = 0; r < root_count; r++) {
         if ((!roots[r] && r == 0) ||
             (roots[r] && !loong_address_contains(space, roots[r], 1))) {
            fprintf(stderr,
                    "loong: AUDIT slot %u (type %u) %s = 0x%llx outside this VM\n",
                    s, si.shader_type, names[r], (unsigned long long)roots[r]);
            bad++;
         }
      }
   }
   return bad;
}

bool
loong_cmd_emit_batch_state(const struct loong_cmd_draw_state *state,
                           uint32_t *ib, size_t ib_capacity_dwords,
                           size_t *ib_dwords)
{
   size_t full_dwords = 0;
   if (!loong_cmd_emit_full_state(state, ib, ib_capacity_dwords,
                                  &full_dwords) ||
       full_dwords != LOONG_FULL_STATE_IB_DWORDS)
      return false;

   /* The full-state builder has already written the end word at
    * LOONG_FULL_STATE_USED_DWORDS - 1.  A following state overwrites that
    * word with its header; the final state leaves it in place. */
   if (ib_dwords)
      *ib_dwords = LOONG_BATCH_STATE_DWORDS;
   return true;
}

unsigned
loong_cmd_audit_record(const uint32_t *ib, size_t ib_dwords,
                       const uint32_t *mirror, struct loong_address_space space)
{
   uint32_t block[LOONG_DRAW_STATE_DWORDS];
   struct loong_cmd_draw_state probe;
   unsigned bad;
   size_t i = 0;

   if (!ib || !ib_dwords ||
       ib_dwords > LOONG_FULL_STATE_IB_DWORDS +
                      LOONG_BORDER_TABLE_PREAMBLE_DWORDS)
      return 0;
   if (mirror)
      memcpy(block, mirror, sizeof(block));
   else
      memset(block, 0, sizeof(block));
   /* The border preamble, when present, is a standalone 0xa1 block in front of
    * the record; it carries state only through the border-table base.  It is
    * meaningful only at the beginning of the stream.  Searching the whole IB
    * would make an ordinary state dword look like a second preamble. */
   if (ib[0] == UINT32_C(0x000000a1))
      i = LOONG_BORDER_TABLE_PREAMBLE_DWORDS;

   /* A synchronous draw may prepend timestamp/reset packets before the state
    * record.  Consume only their fixed shapes; do not search for 0xf04 in the
    * state payload, where the same value is valid data. */
   while (i < ib_dwords && ib[i] != LOONG_STATE_RECORD_OPCODE) {
      const uint32_t opcode = ib[i];
      if ((opcode & 0xffu) == UINT32_C(0x13)) {
         if (i + 3 > ib_dwords)
            return 0;
         i += 3;
      } else if ((opcode & 0xffu) == 0x0du) {
         i++;
      } else {
         return 0;
      }
   }
   if (i >= ib_dwords)
      return 0;
   i++;

   /* Full records have a mode/range pair before the 512-dword state block.
    * Delta records contain one or more write windows instead.  The previous
    * audit treated the full-mode word as a delta terminator and consequently
    * scanned the state payload for query packets. */
   if (i + 1 < ib_dwords && ib[i] == LOONG_STATE_RECORD_FULL_MODE &&
       ib[i + 1] == LOONG_STATE_RECORD_FULL_RANGE) {
      i += 2;
      if (i + LOONG_DRAW_STATE_DWORDS > ib_dwords)
         return 0;
      memcpy(block, &ib[i], sizeof(block));
      i += LOONG_DRAW_STATE_DWORDS;
   } else {
      while (i < ib_dwords) {
         const uint32_t d = ib[i++];
         const unsigned len =
            (d >> LOONG_STATE_WINDOW_LENGTH_SHIFT) & 0xfffu;
         const unsigned start =
            (d >> LOONG_STATE_WINDOW_START_SHIFT) & 0xfffu;

         if ((d & 0xffu) != LOONG_STATE_WINDOW_OPCODE)
            break;
         if (len == 0 || start + len > LOONG_DRAW_STATE_DWORDS ||
             i + len > ib_dwords)
            return 0;
         memcpy(&block[start], &ib[i], len * sizeof(uint32_t));
         i += len;
      }
   }

   if (i >= ib_dwords || ib[i] != LOONG_STATE_RECORD_TERMINATOR)
      return 0;
   /* The command stream after this point is the only place where query/XFB
    * packets can occur.  In particular, never inspect the state block. */
   i++;

   memset(&probe, 0, sizeof(probe));
   memcpy(probe.words, block, sizeof(block));
   bad = loong_cmd_audit_block(&probe, true, space);

   /*
    * What the record carries against what the caller believed it carries.
    *
    * The emit path moves five argument bases by the region delta and, for two
    * of them, pins them back to region 0; the mirror keeps the value the
    * builder wrote.  When the record is wrong, the interesting question is
    * whether the caller was wrong too - that names the producer - or whether
    * the emit path composed it, in which case the field above is the culprit.
    */
   if (bad && mirror) {
      static const unsigned sites[] = { 0x18c, 0x18e, 0x190, 0x1d4, 0x1d6 };

      for (unsigned i = 0; i < ARRAY_SIZE(sites); ++i) {
         const unsigned site = sites[i];
         const uint64_t rec = (uint64_t)probe.words[site] |
                              ((uint64_t)probe.words[site + 1] << 32);
         const uint64_t mir = (uint64_t)mirror[site] |
                              ((uint64_t)mirror[site + 1] << 32);

         /* Only the offending site: every adopted site differs from the
          * builder's mirror by the region delta, which is not a finding. */
         if (!rec || loong_address_contains(space, rec, 1))
            continue;
         fprintf(stderr,
                 "loong: AUDIT record/driver differ at argument site %#05x: "
                 "record=0x%llx driver=0x%llx\n",
                 site, (unsigned long long)rec, (unsigned long long)mir);
      }
   }

   /*
    * The record's own dwords are not the whole indirect buffer: the border
    * table base is a standalone 0xa1 block in front of the record, and a
    * query's result address rides a 0x3 packet after it.  Both are addresses
    * the GPU dereferences, and neither is part of the state block.
    */
   if (ib[0] == UINT32_C(0x000000a1)) {
      const uint64_t addr = ((uint64_t)ib[2] << 32) | ib[1];

      if (!loong_address_contains(space, addr, 1)) {
         fprintf(stderr,
                 "loong: AUDIT border table base 0x%llx (record dword 0)\n",
                 (unsigned long long)addr);
         bad++;
      }
   }

   for (size_t k = i; k + 3 < ib_dwords;) {
      uint64_t addr;

      /* Streamout end writes the primitive count with a four-dword footer. */
      if (ib[k] == UINT32_C(0x0200000c)) {
         addr = ((uint64_t)ib[k + 2] << 32) | ib[k + 1];
         k += 4;
      /* Query samples and timestamp ends have a leading 0x3. */
      } else if (ib[k] == UINT32_C(0x00000003) &&
                 ((ib[k + 1] & 0xffu) == 0x0cu ||
                  (ib[k + 1] & 0xffu) == UINT32_C(0x13))) {
         addr = ((uint64_t)ib[k + 3] << 32) | ib[k + 2];
         k += 4;
      } else {
         k++;
         continue;
      }

      if (!loong_address_contains(space, addr, 1)) {
         fprintf(stderr,
                 "loong: AUDIT query result address 0x%llx (record dword %zu)\n",
                 (unsigned long long)addr, k - 4);
         bad++;
      }
   }
   return bad;
}

unsigned
loong_cmd_audit_addresses(const struct loong_cmd_draw_state *state,
                           struct loong_address_space space)
{
   return loong_cmd_audit_block(state, false, space);
}

void
loong_cmd_emit_border_table_preamble(
   uint32_t ib[LOONG_BORDER_TABLE_PREAMBLE_DWORDS], uint64_t address)
{
   ib[0] = UINT32_C(0x000000a1);
   ib[1] = (uint32_t)address;
   ib[2] = (uint32_t)(address >> 32);
   ib[3] = LOONG_STATE_RECORD_END_COMMAND;
   ib[4] = 0;
   ib[5] = 0;
}

bool
loong_cmd_prepend_border_table_preamble(
   uint32_t *ib, size_t ib_capacity_dwords, size_t *ib_dwords,
   uint64_t border_table_address)
{
   /* The preamble is a standalone 0xa1 block (address, end command) that has to
    * precede the first record of the buffer, so it is inserted in front of
    * whatever record form the caller built - full block or delta.  The only
    * shape requirement is that a complete record is handed in: it starts with
    * the record opcode and ends with its own terminator. */
   if (!ib || !ib_dwords)
      return false;
   /* Two forms reach here: the 528-dword envelope (header, block, terminator,
    * end command, pad) that loong_cmd_emit_full_state() still produces for the
    * Vulkan path and the tests, and the bare record the draw path builds.  The
    * envelope carries its own end command, which the preamble's slot 3 has to
    * preserve; a record ends on its terminator and gets the end command from
    * the batch tail. */
   const bool envelope = *ib_dwords == LOONG_FULL_STATE_IB_DWORDS;
   if (envelope) {
      /* The envelope's own pad covers the six dwords the preamble needs, so
       * the buffer does not have to grow. */
      if (ib_capacity_dwords < *ib_dwords ||
          ib[LOONG_FULL_STATE_USED_DWORDS - 2] != LOONG_STATE_RECORD_TERMINATOR ||
          ib[LOONG_FULL_STATE_USED_DWORDS - 1] != LOONG_STATE_RECORD_END_COMMAND)
         return false;
   } else if (*ib_dwords < LOONG_STATE_RECORD_MIN_DWORDS ||
              *ib_dwords > LOONG_BATCH_STATE_DWORDS ||
              ib_capacity_dwords <
                 *ib_dwords + LOONG_BORDER_TABLE_PREAMBLE_DWORDS ||
              ib[*ib_dwords - 1] != LOONG_STATE_RECORD_TERMINATOR) {
      return false;
   }
   if (ib[0] != LOONG_STATE_RECORD_OPCODE)
      return false;

   const size_t record_dwords = envelope ? LOONG_FULL_STATE_USED_DWORDS
                                         : *ib_dwords;
   memmove(ib + LOONG_BORDER_TABLE_PREAMBLE_DWORDS, ib,
           record_dwords * sizeof(*ib));
   loong_cmd_emit_border_table_preamble(ib, border_table_address);
   /* *ib_dwords stays the record's length: the six preamble dwords are not
    * part of the record, and loong_batch_append() adds them to both the copy
    * and the cursor advance when the caller says the block carries one. */
   if (envelope)
      memset(ib + record_dwords + LOONG_BORDER_TABLE_PREAMBLE_DWORDS, 0,
             (LOONG_FULL_STATE_IB_DWORDS -
              record_dwords - LOONG_BORDER_TABLE_PREAMBLE_DWORDS) * sizeof(*ib));
   return true;
}
