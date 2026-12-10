/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONG_CMD_H
#define LOONG_CMD_H

#include "lg200_cmd_pack.h"
#include "loong_address.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum {
   LOONG_DRAW_STATE_DWORDS = 512,
   LOONG_FULL_STATE_HEADER_WORDS = 3,
   LOONG_FULL_STATE_IB_DWORDS = 528,
   LOONG_FULL_STATE_USED_DWORDS = 517,
   /* A batched state keeps the state terminator (0x03), but leaves the
    * command-end word (0xf05) for the final state in the IB. */
   LOONG_BATCH_STATE_DWORDS = LOONG_FULL_STATE_USED_DWORDS - 1,
   LOONG_BORDER_TABLE_PREAMBLE_DWORDS = 6,
};

/* State records.
 *
 * A record is the command sequence
 *
 *    0xf04   <write> ...   0x03
 *
 * where every write is a (descriptor, data...) pair and the descriptor is
 *
 *    bits 0..7    window opcode (1)
 *    bits 8..19   first state dword of the window
 *    bits 20..31  window length in dwords
 *
 * so "write the whole 512-dword state block" is the single window
 * (start 0, length 512) = 0x20000001, and "write only what changed" is the
 * same packet with a shorter write list.  The command processor keeps the
 * state block the previous record left behind; 0x03 terminates the record and
 * makes the accumulated writes that draw's state.
 *
 * Gallium logs changed words as it builds state through
 * loong_cmd_copy_region(). Vulkan compares consecutive packed states in the
 * same IB. Both emit one window per run of changed dwords.
 */
enum {
   LOONG_STATE_WINDOW_OPCODE = 1,
   LOONG_STATE_WINDOW_START_SHIFT = 8,
   LOONG_STATE_WINDOW_LENGTH_SHIFT = 20,
   LOONG_STATE_RECORD_OPCODE = 0x00000f04,
   LOONG_STATE_RECORD_FULL_MODE = 10,
   LOONG_STATE_RECORD_FULL_RANGE = 0x20000001,
   LOONG_STATE_RECORD_TERMINATOR = 0x00000003,
   LOONG_STATE_RECORD_END_COMMAND = 0x00000f05,
   /* Smallest record that is not the full block.  A window-form record never
    * grows past one dword short of the full-block form, so a delta is never
    * larger than the block it replaces. */
   LOONG_STATE_RECORD_MIN_DWORDS = 4,
   /* Write-log capacity.  One entry covers a run of adjacent dwords, which
    * keeps a whole draw's changes well inside 32 entries; an overflow falls
    * back to the full block, which is always correct. */
   LOONG_STATE_LOG_MAX = 32,
};

/* One run of changed state dwords, as dword offsets into the block. */
struct loong_cmd_state_write {
   uint16_t start;
   uint16_t length;
};

/* Byte offsets of the Shader Info slots inside the state block. The VS slot
 * remains disabled in the current producer; its roots are not per-draw state.
 * loong_cmd.c's block layout enum spells its SHADER_INFO entries with these so
 * there is one definition of the offset. */
#define LOONG_DRAW_STATE_VS_SHADER_INFO_OFFSET 0x540
#define LOONG_DRAW_STATE_SHADER_INFO_STRIDE 0x060

enum loong_shader_slot {
   LOONG_SHADER_SLOT_VS,
   LOONG_SHADER_SLOT_HS,
   LOONG_SHADER_SLOT_DS,
   LOONG_SHADER_SLOT_GS,
   LOONG_SHADER_SLOT_SS,
   LOONG_SHADER_SLOT_PS,
};

struct loong_cmd_draw_state {
   uint32_t words[LOONG_DRAW_STATE_DWORDS];
   /* What the next record has to say relative to what the command processor
    * holds: filled by the writes themselves, drained by the record emitter.
    * Ascending runs are merged on write; a full log falls back to the block. */
   struct loong_cmd_state_write log[LOONG_STATE_LOG_MAX];
   unsigned log_count;
   bool log_full;
   /* The command processor is known to hold this block.  Cleared by every
    * batch flush, so the first record of an indirect buffer always
    * re-establishes all 512 dwords. */
   bool synced;
   /* The dwords the command processor is believed to hold (valid only while
    * "synced").  A delta trusts the write log to name every dword that
    * changed; a setter that writes the block without noting it leaves a
    * column the hardware keeps at its old value, and a draw that then uses it
    * reads or writes an address nobody programmed.  The emitter compares
    * "words" against this copy and refuses the delta when the log missed a
    * differing dword, so the worst case is a full record instead of a fault
    * at a plausible-looking address. */
   uint32_t hw[LOONG_DRAW_STATE_DWORDS];
};

/*
 * Check every GPU address the state block hands the hardware, on the block that
 * is actually about to be submitted.
 *
 * The per-emitter checks in the gallium driver run where a value is packed, and
 * the argument-region audit runs over the descriptor tables.  Neither looks at
 * the block as the command processor will see it: a block adopted from the
 * state-object cache is patched in a handful of words, and a delta record
 * relies on what the processor already holds.  An address that is 0 in either
 * case is a fetch at VA 0 - the one address a client VM never maps - and the
 * kernel answers it with a quarantine and a reset.  A zero only counts as a
 * violation where the field is live: an unused colour or depth target, a
 * non-indexed draw's index buffer and a shader slot with no code are all
 * legitimately zero. The caller supplies its VM address-space view; this
 * diagnostic does not replace capture or prove lifetime/retirement. Returns
 * the number of violations found.
 */
struct loong_draw_query {
   uint32_t selector;
   uint64_t address;
   bool begin, end;
};

/* Enclose the state record with the active GPIPE counters. */
bool loong_cmd_embed_queries(uint32_t *ib, size_t capacity, size_t *ib_dwords,
                             const struct loong_draw_query *queries, unsigned count);

unsigned loong_cmd_audit_addresses(const struct loong_cmd_draw_state *state,
                                   struct loong_address_space space);

/*
 * The same check on an emitted record: replay the record's write windows over
 * @mirror and audit the result.  This is the only view that carries the
 * addresses the argument-base patch writes at emit time - the CPU mirror holds
 * the pre-patch value there - and it also covers a delta record, which names
 * only the dwords it changed.
 */
unsigned loong_cmd_audit_record(const uint32_t *ib, size_t ib_dwords,
                                const uint32_t *mirror, struct loong_address_space space);

void loong_cmd_draw_state_init(struct loong_cmd_draw_state *state);
bool loong_cmd_set_draw_info(struct loong_cmd_draw_state *state,
                             const struct LG200_DRAW_INFO *info);
bool loong_cmd_set_pipe_enables(struct loong_cmd_draw_state *state,
                                const struct LG200_PIPE_ENABLES *enables);
bool loong_cmd_set_viewport(struct loong_cmd_draw_state *state,
                            unsigned index,
                            const struct LG200_VIEWPORT *viewport);
bool loong_cmd_set_guardband(struct loong_cmd_draw_state *state,
                             const struct LG200_GUARDBAND *guardband);
bool loong_cmd_set_line_raster(struct loong_cmd_draw_state *state,
                               const struct LG200_LINE_RASTER *raster);
bool loong_cmd_set_depth_control(struct loong_cmd_draw_state *state,
                                 const struct LG200_DEPTH_CONTROL *control);
bool loong_cmd_set_stencil_face_control(
   struct loong_cmd_draw_state *state, bool back,
   const struct LG200_STENCIL_FACE_CONTROL *control);
bool loong_cmd_set_blend_control(struct loong_cmd_draw_state *state,
                                 const struct LG200_BLEND_CONTROL *control);
bool loong_cmd_set_blend_rt(struct loong_cmd_draw_state *state,
                            unsigned index,
                            const struct LG200_BLEND_RT *blend);
bool loong_cmd_set_blend_constants(
   struct loong_cmd_draw_state *state,
   const struct LG200_BLEND_CONSTANTS *constants);
bool loong_cmd_set_color_buffer(struct loong_cmd_draw_state *state,
                                unsigned index,
                                const struct LG200_COLOR_BUFFER *buffer);
bool loong_cmd_set_depth_buffer(struct loong_cmd_draw_state *state,
                                const struct LG200_DEPTH_BUFFER *buffer);
bool loong_cmd_set_shader_config(struct loong_cmd_draw_state *state,
                                 const struct LG200_SHADER_CONFIG *config);
bool loong_cmd_set_ds_config(
   struct loong_cmd_draw_state *state,
   const struct LG200_DOMAIN_STAGE_CONFIG *config);
bool loong_cmd_set_geometry_stage_config(
   struct loong_cmd_draw_state *state,
   const struct LG200_GEOMETRY_STAGE_CONFIG *config);
bool loong_cmd_set_fragment_attribute(
   struct loong_cmd_draw_state *state, unsigned index,
   const struct LG200_FRAGMENT_ATTRIBUTE_MAP_ENTRY *entry);
bool loong_cmd_set_fragment_input(
   struct loong_cmd_draw_state *state,
   const struct LG200_FRAGMENT_INPUT_CONFIG *config);
bool loong_cmd_set_fragment_output(
   struct loong_cmd_draw_state *state,
   const struct LG200_FRAGMENT_OUTPUT_CONFIG *config);
bool loong_cmd_set_shader_info(struct loong_cmd_draw_state *state,
                               enum loong_shader_slot slot,
                               const struct LG200_SHADER_INFO *info);
/* The block's write log.  Every write to the block goes through the setters
 * below, which call loong_cmd_copy_region(); a setter that stores a field the
 * block already holds is free.  loong_cmd_note_write() is for the few callers
 * that store a dword directly (the argument-base patch sites). */
void loong_cmd_note_write(struct loong_cmd_draw_state *state, unsigned offset);
/* Zero the block and forget that the hardware holds it (new block, or a
 * context whose state was lost to a reset). */
void loong_cmd_state_reset(struct loong_cmd_draw_state *state);
/* Forget that the hardware holds the block, keeping its contents: the next
 * record re-establishes all 512 dwords.  Called when the batch empties. */
void loong_cmd_state_unsync(struct loong_cmd_draw_state *state);
/* The record carrying this block reached a submission: the hardware holds it
 * and the log is drained. */
void loong_cmd_state_commit(struct loong_cmd_draw_state *state);

/* Emit the record that brings the command processor's state block to this
 * one: the full block when it does not hold it yet (or when the log overflowed
 * or is empty), otherwise one window per changed run.  Does not drain the log;
 * loong_cmd_state_commit() does that once the record is submitted. */
bool loong_cmd_emit_state_record(struct loong_cmd_draw_state *state,
                                 uint32_t *ib, size_t ib_capacity_dwords,
                                 size_t *ib_dwords, unsigned *windows);
/* Replay the state records in [ib, ib + ib_dwords) onto @state without
 * clearing it first, so a caller can chain buffers (the records a batch
 * already accumulated, then the record about to be appended).  Returns false
 * when the stream does not parse.  This is the definition of what the command
 * processor is told the state is, which is why the draw path can assert the
 * built block against it (LOONG_VERIFY_STATE). */
bool loong_cmd_replay_state(const uint32_t *ib, size_t ib_dwords,
                            uint32_t state[LOONG_DRAW_STATE_DWORDS],
                            size_t *consumed);
bool loong_cmd_emit_full_state(const struct loong_cmd_draw_state *state,
                               uint32_t *ib, size_t ib_capacity_dwords,
                               size_t *ib_dwords);
/* Append the change between two full draw envelopes, moving the existing
 * command-end and padding after the new record. False leaves the IB intact. */
bool loong_cmd_append_draw(uint32_t *ib, size_t capacity, size_t *dwords,
                           const uint32_t *previous, const uint32_t *current);
bool loong_cmd_emit_batch_state(const struct loong_cmd_draw_state *state,
                                uint32_t *ib, size_t ib_capacity_dwords,
                                size_t *ib_dwords);
void loong_cmd_emit_border_table_preamble(
   uint32_t ib[LOONG_BORDER_TABLE_PREAMBLE_DWORDS], uint64_t address);
/* Insert the six-dword border-table preamble in front of the record already
 * written at @ib: either the 528-dword envelope of loong_cmd_emit_full_state()
 * or the bare record of loong_cmd_emit_state_record().  *@ib_dwords stays the
 * record length - the preamble is not part of the record, and the batch adds
 * its size to both the copy and the cursor.  Returns false when the record is
 * not in a form the preamble can precede. */
bool loong_cmd_prepend_border_table_preamble(
   uint32_t *ib, size_t ib_capacity_dwords, size_t *ib_dwords,
   uint64_t border_table_address);

#endif
