/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_PACK_INTERNAL_H
#define LCO_PACK_INTERNAL_H

#include "lg200_isa.h"
#include "lco_ir.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Fixed bits a format always carries.  They are not operands and not part of
 * the field layout: mode bits the family requires, named here instead of
 * spelled as bare hex at each site. */
#define LCO_PACK_FIXED_SIO_SELECTOR UINT32_C(0x30000000)   /* HI[29:28]=3 */
#define LCO_PACK_FIXED_OFFEN_BL1 UINT32_C(0x08000000)      /* HI[27] offen+bl1 */
#define LCO_PACK_FIXED_SIO_SEL_BIT UINT32_C(0x20000000)    /* HI[29] */
#define LCO_PACK_FIXED_LITERAL_ROUTE UINT32_C(0x50000000)  /* HI[30,28] */
#define LCO_PACK_FIXED_LANE_SEL_BIT UINT32_C(0x80000000)   /* HI[31] */
#define LCO_PACK_FIXED_UNNORMALIZED UINT32_C(0x00000400)   /* HI[10] */
#define LCO_PACK_FIXED_ZERO_SELECTOR UINT32_C(0x00000066)  /* LO zero selector */
#define LCO_PACK_FIXED_PREDICATE_SEED UINT32_C(0x00000008) /* HI[3] */

/* Helpers the pack families share with the dispatcher. */
bool lco_pack_error(char *error, size_t error_size, const char *format, ...);
uint32_t lco_check_domain(void);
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

#define LCO_PACK_FIELD(field, value)                                          \
   do {                                                                        \
      if (!lg200_insert_field(info->machine_opcode, LG200_FIELD_##field,       \
                              (uint64_t)(value), instruction))                  \
         return lco_pack_error(error, error_size,                              \
                               "%s has no reviewed " #field " XML field",      \
                               info->name);                                     \
   } while (0)

#endif
