/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_PACK_INTERNAL_H
#define LCO_PACK_INTERNAL_H

#include "lg200_isa.h"
#include "lco_ir.h"
#include "lco_wait_class.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define LCO_PACK_FIXED_ZERO_SELECTOR UINT32_C(0x66)

/* The multi-component formatted load rows classify the legacy index byte
 * as print-ignored. Only these producers take its value from source 0. */
static inline bool
lco_pack_legacy_buffer_index(const struct lco_opcode_info *info)
{
   return info->format == LCO_FORMAT_LOAD_V_BUFF_FMTDESC &&
          (lg200_opcode_infos[info->machine_opcode].print_ignored_mask.inst_lo &
           UINT32_C(0x00ff0000)) == UINT32_C(0x00ff0000);
}

bool lco_validate_packed_bits(const struct lco_instr *instr,
                              const struct lg200_instruction *word,
                              char *error, size_t error_size);

/* Helpers the pack families share with the dispatcher. */
bool lco_pack_error(char *error, size_t error_size, const char *format, ...);
bool lco_pack_reg(const struct lco_index *index, enum lco_reg_class reg_class,
                  uint32_t *reg);
bool lco_pack_constant(const struct lco_index *index, uint32_t maximum,
                       uint32_t *value);
bool lco_pack_branch_offset(const struct lco_index *index, unsigned width,
                            uint64_t *offset);
bool lco_pack_sop_selector(const struct lco_index *index, uint32_t *selector);
bool lco_pack_vop_selector(const struct lco_index *index, uint32_t *selector);
bool lco_pack_consecutive(const struct lco_index *indices, unsigned count,
                          enum lco_reg_class reg_class, uint32_t *base);
bool lco_pack_aligned_consecutive(const struct lco_index *indices,
                                  unsigned count, unsigned alignment,
                                  enum lco_reg_class reg_class,
                                  uint32_t *base);
bool lco_pack_wide_selector(const struct lco_index *indices,
                            uint32_t *selector);
bool lco_pack_branch(const struct lco_instr *instr,
                     const struct lco_opcode_info *info,
                     struct lg200_instruction *instruction, char *error,
                     size_t error_size);
bool lco_pack_interp(const struct lco_instr *instr,
                     const struct lco_opcode_info *info,
                     struct lg200_instruction *instruction, char *error,
                     size_t error_size);
bool lco_pack_scalar_alu(const struct lco_instr *instr,
                         const struct lco_opcode_info *info,
                         struct lg200_instruction *instruction, char *error,
                         size_t error_size);
bool lco_pack_two_address(const struct lco_instr *instr,
                          const struct lco_opcode_info *info,
                          struct lg200_instruction *instruction, char *error,
                          size_t error_size);
bool lco_pack_scalar_load(const struct lco_instr *instr,
                          const struct lco_opcode_info *info,
                          struct lg200_instruction *instruction, char *error,
                          size_t error_size);
bool lco_pack_sio(const struct lco_instr *instr,
                  const struct lco_opcode_info *info,
                  struct lg200_instruction *instruction, char *error,
                  size_t error_size);
bool lco_pack_flat_memory(const struct lco_instr *instr,
                          const struct lco_opcode_info *info,
                          struct lg200_instruction *instruction, char *error,
                          size_t error_size);
bool lco_pack_buffer_memory(const struct lco_instr *instr,
                            const struct lco_opcode_info *info,
                            struct lg200_instruction *instruction,
                            char *error, size_t error_size);
bool lco_pack_buffer_store(const struct lco_instr *instr,
                           const struct lco_opcode_info *info,
                           struct lg200_instruction *instruction, char *error,
                           size_t error_size);
bool lco_pack_scalar_memory(const struct lco_instr *instr,
                            const struct lco_opcode_info *info,
                            struct lg200_instruction *instruction,
                            char *error, size_t error_size);
bool lco_pack_sampler(const struct lco_instr *instr,
                      const struct lco_opcode_info *info,
                      struct lg200_instruction *instruction, char *error,
                      size_t error_size);
bool lco_pack_lane_alu(const struct lco_instr *instr,
                       const struct lco_opcode_info *info,
                       struct lg200_instruction *instruction, char *error,
                       size_t error_size);

/* Table-driven field placement (WP-27 / ENC-003).
 *
 * A format's operands are a list of rows - which field, which operand class,
 * which def/source - instead of a chain of if/else with a hand-written
 * diagnostic per operand.  The lane-ALU file used to repeat "pack a register,
 * then name six operands in the error message" for each of its eighteen
 * formats; every new instruction meant editing the model, the packer and the
 * validator.  The emitter below validates each operand through the class its
 * row names and inserts it through the model's own field table, so a format is
 * data and a failure names the operand that failed.
 */
enum lco_pack_operand_kind {
   /* Definitions. */
   LCO_PACK_OP_VGPR_D8,             /* one 8-bit VGPR */
   LCO_PACK_OP_SGPR_D8,             /* one 8-bit ordinary SGPR */
   LCO_PACK_OP_LANE_MASK_D8,        /* a lane-mask/predicate register */
   LCO_PACK_OP_SGPR_OR_LANE_MASK_D8,/* the compare form: ballot or predicate */
   LCO_PACK_OP_VGPR_PAIR_D8,        /* an aligned VGPR pair */
   /* Sources. */
   LCO_PACK_OP_VOP_SRC,             /* VOP selector: register or inline constant */
   LCO_PACK_OP_VGPR_SRC,            /* one 8-bit VGPR, no inline constants */
   LCO_PACK_OP_LANE_MASK_SRC,       /* lane-mask register, packed as an SGPR */
   LCO_PACK_OP_WIDE_SRC,            /* 64-bit: aligned pair or replicated const */
   LCO_PACK_OP_IMM32,               /* a 32-bit literal */
   LCO_PACK_OP_IMM32_PLAIN,         /* the same, and no modifier bits */
   /* Tuples (WP-27c): a run of consecutive registers starting at the operand
    * the row names.  The length is the row's count, or - when count_from_info
    * is set - the instruction's definition count for a def row and the
    * opcode's source group size for a source row.  A zero alignment means
    * "align the run to its own length", which is what the memory formats ask
    * of a b64/b128 result group. */
   LCO_PACK_OP_VGPR_RUN,
   LCO_PACK_OP_SGPR_RUN,
   /* Rows with no operand (WP-27c, second batch).  A constant row writes the
    * fixed value its or_bits carries - the buffer family's architectural zero
    * selector 0x66 and the offen/bl1 modifier bits are the users.  The literal
    * row is a constant *operand* that must fit the field: the buffer offset is
    * twelve bits, and the packer refused anything wider before this existed. */
   LCO_PACK_OP_CONSTANT,
   /* A buffer descriptor base: ONE SGPR that must be four-aligned and must
    * leave room for the three registers the hardware reads after it.  It is
    * not a run - the instruction names only the base.  Written down wrong once
    * already (WP-27c batch 2 modelled it as a four-element run and broke 13
    * corpus programs), so the shape is spelled out here. */
   LCO_PACK_OP_SGPR_D4,
   LCO_PACK_OP_IMM12,
};

/* A row that occupies no field: the buffer atomics name only the definition's
 * register, and the source that must equal it is a validation, not a field. */
#define LCO_PACK_NO_FIELD UINT16_C(0xffff)

struct lco_pack_field_spec {
   uint16_t field;   /* LG200_FIELD_* this operand occupies */
   uint8_t kind;     /* enum lco_pack_operand_kind */
   uint8_t index;    /* first def or source that supplies the value */
   bool is_def;
   uint32_t or_bits; /* constant bits the field value carries */
   /* Tuple rows only (LCO_PACK_OP_*_RUN).  A zero count is a single operand,
    * which is what every row written before WP-27c is. */
   uint8_t count;          /* run length, or 0 when count_from_info decides */
   uint8_t alignment;      /* required alignment, or 0 for "the run length" */
   bool count_from_info;   /* length from the instruction/opcode, not the row */
   /* Dynamic-index rows (WP-27d).  The buffer stores put a variable number of
    * data registers first, so the operands after them have no compile-time
    * slot: index_delta is added to num_srcs to get the slot, and count_delta
    * adjusts a count_from_info run.  Zero means "use the static index above",
    * so every row written before WP-27d is unchanged. */
   int8_t index_delta;
   int8_t count_delta;
   /* Two-address check (WP-27d): 0 = none, otherwise 1 + the index of an
    * earlier row whose value this row's value must equal.  Zero is the
    * default because every row written before WP-27d omits it. */
   uint8_t equals_row;
};

/* An alignment of LCO_PACK_ALIGN_WIDTH means "the run's width when that width
 * is two or four, one otherwise".  A b64 load writes an aligned VGPR pair and a
 * b128 load an aligned quad, but a b96 load writes three consecutive VGPRs with
 * no alignment requirement: the width is not a power of two, so the encoding
 * does not align it.  The memory result groups are the only users. */
#define LCO_PACK_ALIGN_WIDTH UINT8_C(0xff)

struct lco_pack_format_table {
   const struct lco_pack_field_spec *fields;
   unsigned count;
   /* Opcode-level fixups a field list cannot express: the packed dot product's
    * implicit s0 selector is named by no row, so the VOP2 form clears those
    * bits after the fields are placed.  NULL for every other format. */
   void (*post)(const struct lco_instr *instr,
                struct lg200_instruction *instruction);
};

/* Validate every operand of @table and write its field.  Returns false with a
 * message naming the operand (definition/source, class, register) and, for a
 * register over the file limit, the limit itself. */
bool lco_pack_fields(const struct lco_instr *instr,
                     const struct lco_opcode_info *info,
                     const struct lco_pack_format_table *table,
                     struct lg200_instruction *instruction, char *error,
                     size_t error_size);

bool lco_pack_instruction_for_file(const struct lco_instr *instr, unsigned vgpr_count,
                                   struct lg200_instruction *instruction,
                                   char *error, size_t error_size);

#define LCO_PACK_FIELD(field, value)                                          \
   do {                                                                        \
      if (!lg200_insert_field(info->machine_opcode, LG200_FIELD_##field,       \
                              (uint64_t)(value), instruction))                  \
         return lco_pack_error(error, error_size,                              \
                               "%s has no reviewed " #field " XML field",      \
                               info->name);                                     \
   } while (0)

#endif
