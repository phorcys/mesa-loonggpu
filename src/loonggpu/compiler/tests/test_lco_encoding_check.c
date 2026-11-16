/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_abi.h"
#include "lco_compiler.h"
#include "lco_ir.h"
#include "lco_effects.h"
#include "lco_pack.h"
#include "lco_pack_internal.h"
#include "lco_passes.h"

#include <string.h>

#include <stdio.h>
#include <stdlib.h>

/* Pack a complete block through the same entry point as shader compilation. */
static bool
can_pack(mesa_shader_stage stage, struct lco_instr *instr)
{
   struct lco_instr exit = { .opcode = LCO_OPCODE_EXIT };
   struct lco_instr *instructions[] = { instr, &exit };
   struct lco_block block = {
      .instructions = instructions,
      .instruction_count = ARRAY_SIZE(instructions),
   };
   struct lco_block *blocks[] = { &block };
   struct lco_program program = { .stage = stage, .blocks = blocks, .block_count = 1 };
   uint32_t words[LCO_INSTRUCTION_DWORDS * ARRAY_SIZE(instructions)];
   struct lco_binary binary = { .code = words, .instruction_count = ARRAY_SIZE(instructions), .code_size = sizeof(words) };
   char error[160];
   return lco_layout_program(&program, error, sizeof(error)) &&
          lco_pack_program(&program, &binary, false, error, sizeof(error));
}

/* Compare the final producer constraints and the individual active field
 * against independent bit positions from the buffer and VOP row layouts. */
static bool
check_producer_bits(void)
{
   char error[160];
   struct lco_instr load = {.opcode = LCO_OPCODE_LOAD_V_BUFF_B32, .num_defs = 1, .num_srcs = 3};
   load.defs[0] = lco_fixed(LCO_REG_VGPR, 1);
   load.srcs[0] = lco_fixed(LCO_REG_VGPR, 2);
   load.srcs[1] = lco_fixed(LCO_REG_SGPR, 4);
   load.srcs[2] = lco_constant(0xff);
   struct lg200_instruction base, changed;
   if (!lco_pack_instruction(&load, &base, error, sizeof(error)))
      return false;
   if ((base.inst_hi & UINT32_C(0x48000000)) != UINT32_C(0x08000000))
      return false;

   const uint32_t reserved[] = {UINT32_C(1) << 27, UINT32_C(1) << 30};
   for (unsigned i = 0; i < ARRAY_SIZE(reserved); ++i) {
      changed = base;
      changed.inst_hi ^= reserved[i];
      if (lco_validate_packed_bits(&load, &changed, error, sizeof(error)) ||
          !strstr(error, "load_v_buff_b32"))
         return false;
   }

   for (unsigned bit = 0; bit < 8; ++bit) {
      load.srcs[0] = lco_fixed(LCO_REG_VGPR, 2 ^ (1u << bit));
      if (!lco_pack_instruction(&load, &changed, error, sizeof(error)) ||
          changed.inst_hi != base.inst_hi ||
          (changed.inst_lo ^ base.inst_lo) != (UINT32_C(1) << (16 + bit)))
         return false;
   }

   /* c2 carries the source in the same byte, classified as print-ignored
    * on this particular row. Its value is still fixed by the IR operand. */
   load.opcode = LCO_OPCODE_LOAD_V_BUFF_FMTDESC_C2;
   load.num_defs = 2;
   load.defs[0] = lco_fixed(LCO_REG_VGPR, 4);
   load.defs[1] = lco_fixed(LCO_REG_VGPR, 5);
   load.srcs[0] = lco_fixed(LCO_REG_VGPR, 0x42);
   if (!lco_pack_instruction(&load, &changed, error, sizeof(error)) ||
       ((changed.inst_lo >> 16) & 0xff) != 0x42)
      return false;
   changed.inst_lo ^= UINT32_C(1) << 16;
   if (lco_validate_packed_bits(&load, &changed, error, sizeof(error)))
      return false;

   struct lco_instr add = {.opcode = LCO_OPCODE_V_ADD_F32, .num_defs = 1, .num_srcs = 2, .gate = lco_predicate(3)};
   add.defs[0] = lco_fixed(LCO_REG_VGPR, 8);
   add.srcs[0] = lco_fixed(LCO_REG_VGPR, 16);
   add.srcs[1] = lco_fixed(LCO_REG_VGPR, 24);
   if (!lco_pack_instruction(&add, &base, error, sizeof(error)))
      return false;
   for (unsigned bits = 0; bits < 8; ++bits) {
      add.result_scale = bits & 3;
      add.clamp_result = bits >> 2;
      if (!lco_pack_instruction(&add, &changed, error, sizeof(error)) ||
          changed.inst_lo != base.inst_lo || changed.inst_hi != (base.inst_hi | (bits << 9)))
         return false;
      changed.inst_hi ^= 1u << 9;
      if (lco_validate_packed_bits(&add, &changed, error, sizeof(error)))
         return false;
   }
   add.result_scale = 4;
   if (lco_pack_instruction(&add, &changed, error, sizeof(error)))
      return false;
   add.result_scale = LCO_SCALE_ONE;
   add.clamp_result = false;
   add.opcode = LCO_OPCODE_V_ADD_U32;
   add.num_defs = 2;
   add.defs[1] = lco_fixed(LCO_REG_LANE_MASK, 6);
   if (!lco_pack_instruction(&add, &changed, error, sizeof(error)))
      return false;
   add.result_scale = LCO_SCALE_MUL2;
   if (lco_pack_instruction(&add, &changed, error, sizeof(error)))
      return false;
   add.opcode = LCO_OPCODE_V_ADD_IMM_F32;
   add.num_defs = 1;
   add.srcs[1] = lco_constant(0x3f800000);
   if (lco_pack_instruction(&add, &changed, error, sizeof(error)))
      return false;
   add.result_scale = LCO_SCALE_ONE;
   if (!lco_pack_instruction(&add, &changed, error, sizeof(error)))
      return false;
   struct lco_instr move = {.opcode = LCO_OPCODE_V_MOV_B32, .num_defs = 1, .num_srcs = 1};
   move.defs[0] = lco_fixed(LCO_REG_VGPR, 1);
   move.srcs[0] = lco_fixed(LCO_REG_VGPR, 2);
   if (!lco_pack_instruction(&move, &base, error, sizeof(error)))
      return false;
   for (unsigned bit = 9; bit <= 11; ++bit) {
      changed = base;
      changed.inst_hi ^= UINT32_C(1) << bit;
      if (lco_validate_packed_bits(&move, &changed, error, sizeof(error)) ||
          !strstr(error, "v_mov_b32"))
         return false;
   }
   return true;
}

static bool
check_immediates(void)
{
   /* LG200 inline integer selectors end at 64. The literal move has IJ32;
    * a buffer load has an unsigned 12-bit byte offset. */
   const struct {
      enum lco_opcode opcode;
      uint32_t value;
      bool fits;
   } cases[] = {
      { LCO_OPCODE_V_MOV_B32, 64, true },
      { LCO_OPCODE_V_MOV_B32, 65, false },
      { LCO_OPCODE_V_MOV_B32, INT32_MAX, false },
      { LCO_OPCODE_V_MOV_IMM_B32, INT32_MAX, true },
      { LCO_OPCODE_LOAD_V_BUFF_B32, 0xfff, true },
      { LCO_OPCODE_LOAD_V_BUFF_B32, 0x1000, false },
      { LCO_OPCODE_LOAD_V_BUFF_B32, UINT32_MAX, false },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct lco_instr instr = { .opcode = cases[i].opcode, .num_defs = 1, .num_srcs = 1 };
      instr.defs[0] = lco_fixed(LCO_REG_VGPR, 1);
      if (instr.opcode == LCO_OPCODE_LOAD_V_BUFF_B32) {
         instr.srcs[0] = lco_fixed(LCO_REG_VGPR, 0);
         instr.srcs[1] = lco_fixed(LCO_REG_SGPR, 4);
         instr.num_srcs = 3;
      }
      instr.srcs[instr.num_srcs - 1] = lco_constant(cases[i].value);
      if (can_pack(MESA_SHADER_VERTEX, &instr) != cases[i].fits) {
         fprintf(stderr, "%s immediate %#x\n", lco_opcode_infos[instr.opcode].name,
                 cases[i].value);
         return false;
      }
   }
   return true;
}

/* Exercise the raw destination field and the scalar source selector through
 * both public pack paths. The expected sets come from LG200 ISA, Operands
 * and registers, and the compare RD8 layout in Vector arithmetic. */
static bool
check_scalar_selectors(void)
{
   struct lco_instr compare = {
      .opcode = LCO_OPCODE_V_CMP_EQ_U32, .num_defs = 1, .num_srcs = 2,
   };
   compare.srcs[0] = lco_fixed(LCO_REG_VGPR, 1);
   compare.srcs[1] = lco_fixed(LCO_REG_VGPR, 2);
   struct lco_instr move = {
      .opcode = LCO_OPCODE_S_MOV_B32, .num_defs = 1, .num_srcs = 1,
   };
   move.defs[0] = lco_fixed(LCO_REG_SGPR, 0);

   struct lco_instr scalar_compare = {
      .opcode = LCO_OPCODE_S_CMP_EQ_U32, .num_defs = 1, .num_srcs = 2,
   };
   scalar_compare.srcs[0] = lco_fixed(LCO_REG_SGPR, 1);
   scalar_compare.srcs[1] = lco_fixed(LCO_REG_SGPR, 2);
   const enum lco_reg_class classes[] = {LCO_REG_SGPR, LCO_REG_LANE_MASK, LCO_REG_SCC};
   for (unsigned c = 0; c < ARRAY_SIZE(classes); ++c) {
      for (unsigned reg = 0; reg <= 256; ++reg) {
         const bool scalar = classes[c] != LCO_REG_SCC && reg <= 0x65;
         const bool predicate = classes[c] == LCO_REG_LANE_MASK && reg >= 0x7c && reg <= 0x7f;
         const bool scc = classes[c] == LCO_REG_SCC && reg == 0x80;
         compare.defs[0] = move.srcs[0] = scalar_compare.defs[0] = lco_fixed(classes[c], reg);
         struct lco_instr *rows[] = {&compare, &move, &scalar_compare};
         const bool expected[] = {scalar || predicate, scalar || predicate,
                                  (classes[c] == LCO_REG_SGPR && scalar) || scc};
         for (unsigned i = 0; i < ARRAY_SIZE(rows); ++i) {
            struct lg200_instruction word;
            char error[160];
            bool single = lco_pack_instruction(rows[i], &word, error, sizeof(error));
            bool program = can_pack(MESA_SHADER_VERTEX, rows[i]);
            if (single != expected[i] || program != expected[i]) {
               fprintf(stderr, "%s class %u register %#x: single %u program %u expected %u\n",
                       lco_opcode_infos[rows[i]->opcode].name, classes[c], reg,
                       single, program, expected[i]);
               return false;
            }
         }
      }
   }
   return true;
}

static bool
check_registers(void)
{
   struct lco_instr move = { .opcode = LCO_OPCODE_V_MOV_B32, .num_defs = 1, .num_srcs = 1 };
   move.srcs[0] = lco_fixed(LCO_REG_VGPR, 0);
   move.defs[0] = lco_fixed(LCO_REG_VGPR, LCO_ABI_COMPUTE_VGPR_COUNT - 1);
   if (!can_pack(MESA_SHADER_COMPUTE, &move))
      return false;
   ++move.defs[0].value;
   if (can_pack(MESA_SHADER_COMPUTE, &move) || !can_pack(MESA_SHADER_VERTEX, &move))
      return false;

   move.opcode = LCO_OPCODE_S_MOV_B32;
   move.srcs[0] = lco_fixed(LCO_REG_SGPR, 0);
   if (can_pack(MESA_SHADER_VERTEX, &move))
      return false;

   struct lco_instr load = { .opcode = LCO_OPCODE_LOAD_V_BUFF_B128, .num_defs = 4,
                             .num_srcs = 3 };
   load.srcs[0] = lco_fixed(LCO_REG_VGPR, 0);
   load.srcs[1] = lco_fixed(LCO_REG_SGPR, 8);
   load.srcs[2] = lco_constant(0);
   for (unsigned base = 2; base <= 4; base += 2) {
      for (unsigned d = 0; d < load.num_defs; ++d)
         load.defs[d] = lco_fixed(LCO_REG_VGPR, base + d);
      if (can_pack(MESA_SHADER_VERTEX, &load) != (base == 4))
         return false;
   }
   return true;
}

/* Closed DRI captures from control-loop, int64-add-sub-high, ssbo-load-store-uint
 * and atomic-counter. The flat words use the LG200 ISA flat addressing layout.
 * The binary stores LO then HI. */
static bool
check_known_words(void)
{
   const struct lco_index zero = lco_constant(0);
   const struct {
      struct lco_instr instr;
      uint32_t lo, hi;
      enum lg200_format format;
      enum lg200_opcode row;
   } cases[] = {
      /* u-l-i-g 434af469, code/lg200/v_mov_imm_b32.cpp "data":
       * IJ32 = result = 0x12345678. The documented VD8 occupies HI[15:8].
       * v19 and the LCO immediate-form override complete the producer word. */
      {{.opcode = LCO_OPCODE_V_MOV_IMM_B32, .num_defs = 1, .num_srcs = 1,
        .defs = {lco_fixed(LCO_REG_VGPR, 19)}, .srcs = {lco_constant(0x12345678)}},
       0x12345678, 0x50681300, LG200_FORMAT_VOP_IMM, LG200_OPCODE_V_MOV_IMM_B32},
      {{.opcode = LCO_OPCODE_CB, .num_srcs = 2,
        .srcs = {lco_fixed(LCO_REG_SCC, LCO_SCC_REGISTER), lco_constant(18)}},
       0x00000012, 0x40270080, LG200_FORMAT_SOP_IMM_CONTROL, LG200_OPCODE_CB},
      {{.opcode = LCO_OPCODE_CZB, .num_srcs = 2,
        .srcs = {lco_fixed(LCO_REG_SCC, LCO_SCC_REGISTER), lco_constant(2)}},
       0x00000002, 0x40340080, LG200_FORMAT_SOP_IMM_CONTROL, LG200_OPCODE_CZB},
      {{.opcode = LCO_OPCODE_B, .num_srcs = 1, .srcs = {lco_constant((uint32_t)-24)}},
       0xffffffe8, 0x40260000, LG200_FORMAT_SOP_IMM_CONTROL, LG200_OPCODE_B},
      {{.opcode = LCO_OPCODE_V_ADDC_U32, .num_defs = 1, .num_srcs = 3,
        .defs = {lco_fixed(LCO_REG_VGPR, 8)},
        .srcs = {lco_fixed(LCO_REG_VGPR, 3), lco_fixed(LCO_REG_VGPR, 6),
                 lco_fixed(LCO_REG_LANE_MASK, 0)}},
       0x08000603, 0x10038009, LG200_FORMAT_VOP, LG200_OPCODE_V_ADDC_U32},
      {{.opcode = LCO_OPCODE_STORE_V_BUFF_B32, .num_srcs = 4,
        .srcs = {lco_fixed(LCO_REG_VGPR, 10), lco_fixed(LCO_REG_VGPR, 3),
                 lco_fixed(LCO_REG_SGPR, 0), zero}},
       0x0a030066, 0x29d45000, LG200_FORMAT_TEX_BUFFER, LG200_OPCODE_STORE_V_BUFF_B32},
      {{.opcode = LCO_OPCODE_ATOMIC_V_BUFF_ADD_I32, .num_defs = 1, .num_srcs = 7,
        .defs = {lco_fixed(LCO_REG_VGPR, 3)},
        .srcs = {lco_fixed(LCO_REG_VGPR, 3), lco_fixed(LCO_REG_SGPR, 12),
                 lco_fixed(LCO_REG_SGPR, 13), lco_fixed(LCO_REG_SGPR, 14),
                 lco_fixed(LCO_REG_SGPR, 15), lco_fixed(LCO_REG_SGPR, 6), zero}},
       0x03660c06, 0x294c4000, LG200_FORMAT_TEX_BUFFER, LG200_OPCODE_ATOMIC_V_BUFF_ADD_I32},
      {{.opcode = LCO_OPCODE_LOAD_V_FLAT_B32, .num_defs = 1, .num_srcs = 4,
        .defs = {lco_fixed(LCO_REG_VGPR, 3)},
        .srcs = {lco_fixed(LCO_REG_VGPR, 8), lco_fixed(LCO_REG_VGPR, 9), zero, zero}},
       0x40006600, 0x70780308, LG200_FORMAT_FLAT, LG200_OPCODE_LOAD_V_FLAT_B32},
      {{.opcode = LCO_OPCODE_STORE_V_FLAT_B32, .num_srcs = 5,
        .srcs = {lco_fixed(LCO_REG_VGPR, 3), lco_fixed(LCO_REG_VGPR, 8),
                 lco_fixed(LCO_REG_VGPR, 9), zero, zero}},
       0x40006603, 0x70900008, LG200_FORMAT_FLAT, LG200_OPCODE_STORE_V_FLAT_B32},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct lg200_instruction word = {0};
      enum lg200_opcode row = LG200_OPCODE_INVALID;
      char error[160] = {0};
      if (!lco_pack_instruction(&cases[i].instr, &word, error, sizeof(error)) ||
          word.inst_lo != cases[i].lo || word.inst_hi != cases[i].hi ||
          lg200_unpack_raw(cases[i].format, &word, &row, NULL) != LG200_DECODE_UNIQUE ||
          row != cases[i].row) {
         fprintf(stderr, "%s: expected %08x:%08x, packed %08x:%08x %s\n",
                 lg200_opcode_infos[cases[i].row].name, cases[i].hi, cases[i].lo,
                 word.inst_hi, word.inst_lo, error);
         return false;
      }
   }
   return true;
}

/* Retrying after repairing a bad branch must produce the same binary as
 * laying out the fully repaired graph in one pass. */
static bool
pack_branches(bool repair, uint32_t *words)
{
   struct lco_instr forward = {.opcode = LCO_OPCODE_B, .num_srcs = 1};
   struct lco_instr back = {.opcode = LCO_OPCODE_B, .num_srcs = 1};
   struct lco_instr exit = {.opcode = LCO_OPCODE_EXIT};
   struct lco_instr *instrs[] = { &forward, &back, &exit };
   struct lco_block storage[ARRAY_SIZE(instrs)] = {0};
   struct lco_block *blocks[ARRAY_SIZE(instrs)];
   for (size_t i = 0; i < ARRAY_SIZE(instrs); ++i) {
      storage[i].instructions = &instrs[i];
      storage[i].instruction_count = 1;
      blocks[i] = &storage[i];
   }
   struct lco_program program = {.stage = MESA_SHADER_VERTEX, .blocks = blocks,
                                 .block_count = ARRAY_SIZE(blocks)};
   char error[160];
   forward.srcs[0] = lco_constant(2);
   if (repair) {
      back.srcs[0] = lco_constant(program.block_count);
      if (lco_layout_program(&program, error, sizeof(error)))
         return false;
   }
   back.srcs[0] = lco_constant(0);
   struct lco_binary binary = {.code = words, .instruction_count = ARRAY_SIZE(instrs),
                               .code_size = ARRAY_SIZE(instrs) * LCO_INSTRUCTION_DWORDS * sizeof(*words)};
   if (lco_pack_program(&program, &binary, false, error, sizeof(error)) ||
       !lco_layout_program(&program, error, sizeof(error)))
      return false;
   if (repair) {
      /* Moving one instruction across the block boundary changes the
       * destination even though the total number of instructions is equal. */
      storage[0].instruction_count = 2;
      storage[1].instruction_count = 0;
      if (lco_pack_program(&program, &binary, false, error, sizeof(error)) ||
          !lco_layout_program(&program, error, sizeof(error)) ||
          !lco_pack_program(&program, &binary, false, error, sizeof(error)))
         return false;
      storage[0].instruction_count = storage[1].instruction_count = 1;
      if (!lco_layout_program(&program, error, sizeof(error)))
         return false;
   }
   if (lco_pack_program(&program, &(struct lco_binary){.code = words},
                        false, error, sizeof(error)))
      return false;
   if (!lco_pack_program(&program, &binary, false, error, sizeof(error)))
      return false;
   /* LG200 IO32 is a signed displacement from the next instruction. */
   return 1 + (int32_t)words[0] == (int)forward.srcs[0].value &&
          2 + (int32_t)words[LCO_INSTRUCTION_DWORDS] == (int)back.srcs[0].value;
}

/* Place the two words in adjacent blocks with an empty block between
 * them. Only explicit branch entries can bypass or re-enter the pair. */
static bool
check_prefix_layout(void)
{
   struct lco_instr branch = {.opcode = LCO_OPCODE_B, .num_srcs = 1};
   struct lco_instr prefix = {.opcode = LCO_OPCODE_PREFIX_TP4, .num_srcs = 1};
   prefix.srcs[0] = lco_constant(0x1fe00);
   struct lco_instr move = {.opcode = LCO_OPCODE_V_MOV_B32, .num_defs = 1, .num_srcs = 1};
   move.defs[0] = lco_fixed(LCO_REG_VGPR, 2);
   move.srcs[0] = lco_fixed(LCO_REG_VGPR, 3);
   struct lco_instr exit = {.opcode = LCO_OPCODE_EXIT};
   struct lco_instr *words[] = {&branch, &prefix, &move, &exit};
   struct lco_block blocks[5] = {
      {.instructions = words, .instruction_count = 1},
      {.instructions = words + 1, .instruction_count = 1},
      {0},
      {.instructions = words + 2, .instruction_count = 1},
      {.instructions = words + 3, .instruction_count = 1},
   };
   struct lco_block *order[] = {blocks, blocks + 1, blocks + 2, blocks + 3, blocks + 4};
   struct lco_program p = {.stage = MESA_SHADER_FRAGMENT, .blocks = order, .block_count = 5};
   char error[160];
   for (unsigned target = 1; target <= 4; ++target) {
      branch.srcs[0] = lco_constant(target);
      bool valid = lco_layout_program(&p, error, sizeof(error));
      if (valid != (target == 4) || (!valid && !strstr(error, "targets TP4 pair at PC")))
         return false;
   }
   uint32_t code[4 * LCO_INSTRUCTION_DWORDS];
   struct lco_binary binary = {.code = code, .instruction_count = 4, .code_size = sizeof(code)};
   if (!lco_pack_program(&p, &binary, false, error, sizeof(error)))
      return false;
   branch.opcode = LCO_OPCODE_NOP;
   branch.num_srcs = 0;
   move.opcode = LCO_OPCODE_NOP;
   if (lco_layout_program(&p, error, sizeof(error)) || !strstr(error, "TP4 at PC 1"))
      return false;
   blocks[3].instruction_count = blocks[4].instruction_count = 0;
   return !lco_layout_program(&p, error, sizeof(error)) && strstr(error, "TP4 at PC 1");
}

/* A/B are packed one-register operands, while the accumulator occupies
 * an independent pair. Distinct bases catch accidental operand swaps. */
static bool
check_mma_8816(void)
{
   static const struct {
      enum lco_opcode opcode;
      uint32_t hi;
   } rows[] = {
      { LCO_OPCODE_V_MMA_8816_U8_U8_I32, 0x10300049 },
      { LCO_OPCODE_V_MMA_8816_U8_I8_I32, 0x10304049 },
      { LCO_OPCODE_V_MMA_8816_I8_U8_I32, 0x10308049 },
      { LCO_OPCODE_V_MMA_8816_I8_I8_I32, 0x1030c049 },
   };
   struct lg200_instruction bytes;
   char error[160];
   for (unsigned i = 0; i < ARRAY_SIZE(rows); i++) {
      struct lco_instr instr = { .opcode = rows[i].opcode, .num_defs = 2, .num_srcs = 4 };
      instr.defs[0] = lco_fixed(LCO_REG_VGPR, 8);
      instr.defs[1] = lco_fixed(LCO_REG_VGPR, 9);
      instr.srcs[0] = lco_fixed(LCO_REG_VGPR, 4);
      instr.srcs[1] = lco_fixed(LCO_REG_VGPR, 5);
      instr.srcs[2] = lco_fixed(LCO_REG_VGPR, 1);
      instr.srcs[3] = lco_fixed(LCO_REG_VGPR, 3);
      for (unsigned slot = 0; slot < LCO_PREDICATE_COUNT; ++slot) {
         instr.gate = lco_predicate(slot);
         if (!lco_instr_accepts_gate(&instr) ||
             !lco_pack_instruction(&instr, &bytes, error, sizeof(error)) ||
             bytes.inst_lo != 0x08040301 || bytes.inst_hi != (rows[i].hi | slot << 12))
            return false;
      }
      instr.srcs[1] = lco_fixed(LCO_REG_VGPR, 6);
      if (lco_pack_instruction(&instr, &bytes, error, sizeof(error)))
         return false;
      instr.srcs[1] = lco_fixed(LCO_REG_VGPR, 5);
      instr.defs[1] = lco_fixed(LCO_REG_VGPR, 10);
      if (lco_pack_instruction(&instr, &bytes, error, sizeof(error)))
         return false;
   }
   return true;
}

static bool
check_mma_323216(void)
{
   static const struct {
      enum lco_opcode opcode;
      uint32_t hi;
   } rows[] = {
      { LCO_OPCODE_V_MMA_323216_U8_U8_I32, 0x10310049 },
      { LCO_OPCODE_V_MMA_323216_U8_I8_I32, 0x10314049 },
      { LCO_OPCODE_V_MMA_323216_I8_U8_I32, 0x10318049 },
      { LCO_OPCODE_V_MMA_323216_I8_I8_I32, 0x1031c049 },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(rows); i++) {
      struct lco_instr instr = { .opcode = rows[i].opcode, .num_defs = 32, .num_srcs = 40 };
      struct lg200_instruction bytes;
      char error[160];
      for (unsigned d = 0; d < instr.num_defs; ++d)
         instr.defs[d] = lco_fixed(LCO_REG_VGPR, 44 + d);
      for (unsigned s = 0; s < 32; ++s)
         instr.srcs[s] = lco_fixed(LCO_REG_VGPR, 12 + s);
      for (unsigned s = 32; s < instr.num_srcs; ++s)
         instr.srcs[s] = lco_fixed(LCO_REG_VGPR, 4 + s - 32);
      if (!lco_pack_instruction(&instr, &bytes, error, sizeof(error)) ||
          bytes.inst_lo != 0x2c0c0804 || bytes.inst_hi != rows[i].hi)
         return false;
      instr.srcs[39] = lco_fixed(LCO_REG_VGPR, 12);
      if (lco_pack_instruction(&instr, &bytes, error, sizeof(error)))
         return false;
   }
   return true;
}

int
main(void)
{
   unsetenv("LCO_VALIDATE_PASSES");
   uint32_t clean[3 * LCO_INSTRUCTION_DWORDS], repaired[ARRAY_SIZE(clean)];
   if (!check_producer_bits()) {
      fprintf(stderr, "unexpected LCO producer field encoding\n");
      return 1;
   }
   if (!check_known_words() || !check_scalar_selectors() ||
       !check_mma_8816() || !check_mma_323216())
      return 1;
   if (!check_prefix_layout()) {
      fprintf(stderr, "incorrect TP4 layout validation\n");
      return 1;
   }
   if (!pack_branches(false, clean) || !pack_branches(true, repaired) ||
       memcmp(clean, repaired, sizeof(clean))) {
      fprintf(stderr, "repairing a branch changed another branch target\n");
      return 1;
   }
   /* Dropping the high domain bit would encode a wait on different memory operations. */
   struct lco_instr invalid_wait = { .opcode = LCO_OPCODE_CHECK, .check_domain = 1u << 4 };
   if (can_pack(MESA_SHADER_COMPUTE, &invalid_wait) || !check_immediates() || !check_registers())
      return 1;
   setenv("LCO_VALIDATE_PASSES", "1", 1);
   struct lco_instr unknown = { .opcode = LCO_OPCODE_COUNT };
   if (!check_immediates() || !check_registers() || can_pack(MESA_SHADER_VERTEX, &unknown)) {
      fprintf(stderr, "unexpected encoding validation result\n");
      return 1;
   }
   return 0;
}
