/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_streamout.h"

#include "lco_builder.h"
#include "lco_compiler.h"
#include "lco_ir.h"
#include "lco_pack.h"
#include "lco_passes.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lco_alloc_override.h"

static enum lco_status
ss_fail(struct lco_binary *out, enum lco_status status,
        enum lco_compile_stage stage, const char *message)
{
   out->status = status;
   out->completed_stage = stage;
   /* The structured reason is what the driver branches on: without it a
    * streamout failure reports LCO_FAILURE_NONE, which is indistinguishable
    * from an unclassified error. */
   out->failure = lco_failure_reason_for_status(status);
   snprintf(out->error, sizeof(out->error), "%s", message);
   return status;
}

/* The memory-payload SS record loop:
 *
 *   BB0 (header):
 *     load_s_flat_w4 s4-s7 <- s0:s1 + slot2_offset    (xfb descriptor)
 *     check
 *     load_s_flat_w4 s8-s11 <- s0:s1 + control_offset ({count, stride})
 *     check
 *     s_mov_imm s12 = 0xffffffff ; s13 = 0            (select constants)
 *     s14 = s_add_u32 s0, payload_offset              (record address lo)
 *     s15 = s_mov_imm 0                               (xfb buffer offset)
 *     s16 = s_mov_imm 0                               (record index)
 *     scc = s_cmp_lt_u32 s16, s8                      (index < count)
 *     s17 = s_select_b32 s12, s13, scc
 *     czb s17, EXIT
 *   BB1 (body):
 *     s18-s21 = load_s_flat_w4 s14:s1 + 0             (record i)
 *     check
 *     v0-v3 = v_mov s18-s21
 *     v4 = v_mov s15
 *     store_v_buff_b128_xfb v0-v3, v4, s4, 0
 *     check
 *     s16 = s_add_u32 s16, 1
 *     s14 = s_add_u32 s14, s9                         (stride bytes)
 *     s15 = s_add_u32 s15, s9
 *     scc = s_cmp_lt_u32 s16, s8
 *     s17 = s_select_b32 s12, s13, scc
 *     cb s17, BODY
 *   BB2 (exit):
 *     nop
 *     exit
 *
 * s0:s1 are the hydrated rw root (the argument BO).  The payload region
 * stays within one 4-KiB page (0xf00 + region <= 0x1000), so the record
 * address arithmetic is low-word-only.  cb jumps when the condition is
 * non-zero, czb when zero.
 */
enum lco_status
lco_compile_streamout(const struct lco_streamout_options *options,
                      struct lco_binary *out)
{
   if (!options || !out) {
      if (out)
         ss_fail(out, LCO_ERROR_INVALID_ARGUMENT, LCO_COMPILE_STAGE_NONE,
                 "streamout options and output are required");
      return LCO_ERROR_INVALID_ARGUMENT;
   }
   memset(out, 0, sizeof(*out));

   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_GEOMETRY);
   struct lco_block *header = lco_program_create_block(&program);
   struct lco_block *body = lco_program_create_block(&program);
   struct lco_block *tail = lco_program_create_block(&program);
   if (!header || !body || !tail) {
      /* The header builder below evaluates tail->index, so a failed tail block
       * must be reported here rather than dereferenced. */
      lco_program_finish(&program);
      return ss_fail(out, LCO_ERROR_OUT_OF_MEMORY, LCO_COMPILE_STAGE_NONE,
                     "out of memory creating the streamout blocks");
   }

   struct lco_index slot2[4], control[4], one, zero;
   struct lco_index addr_lo, addr_hi, buf_off, index;
   for (unsigned i = 0; i < 4; ++i) {
      slot2[i] = lco_temp(&program, LCO_REG_SGPR);
      control[i] = lco_temp(&program, LCO_REG_SGPR);
   }
   one = lco_temp(&program, LCO_REG_SGPR);
   zero = lco_temp(&program, LCO_REG_SGPR);
   /* Loop-carried phis: single definition in the header plus the
    * back-edge p_copy writes in the body. */
   addr_lo = lco_temp(&program, LCO_REG_SGPR);
   addr_hi = lco_temp(&program, LCO_REG_SGPR);
   buf_off = lco_temp(&program, LCO_REG_SGPR);
   index = lco_temp(&program, LCO_REG_SGPR);

   {
      struct lco_builder builder = lco_builder_init(&program, header);
      if (!lco_build_load_s_flat_w4(
             &builder, slot2[0], slot2[1], slot2[2], slot2[3],
             lco_fixed(LCO_REG_SGPR, 0), lco_fixed(LCO_REG_SGPR, 1),
             lco_constant(options->slot2_offset)) ||
          !lco_build_check(&builder) ||
          !lco_build_load_s_flat_w4(
             &builder, control[0], control[1], control[2], control[3],
             lco_fixed(LCO_REG_SGPR, 0), lco_fixed(LCO_REG_SGPR, 1),
             lco_constant(options->control_offset)) ||
          !lco_build_check(&builder) ||
          !lco_build_s_mov_imm_b32(&builder, one,
                                   lco_constant(UINT32_MAX)) ||
          !lco_build_s_mov_imm_b32(&builder, zero, lco_constant(0)) ||
          !lco_build_p_parallelcopy_s2(&builder, addr_lo, addr_hi,
                                        lco_fixed(LCO_REG_SGPR, 0),
                                        lco_fixed(LCO_REG_SGPR, 1)) ||
          !lco_build_s_mov_imm_b32(&builder, buf_off, lco_constant(0)) ||
          !lco_build_s_mov_imm_b32(&builder, index, lco_constant(0)) ||
          !lco_build_s_cmp_lt_u32(&builder, lco_fixed(LCO_REG_SCC, 0x80),
                                  index, control[0]) ||
          !lco_build_s_select_b32(&builder, lco_temp(&program,
                                                     LCO_REG_SGPR),
                                  one, zero,
                                  lco_fixed(LCO_REG_SCC, 0x80)) ||
          !lco_build_czb(&builder,
                         builder.block->instructions[
                            builder.block->instruction_count - 1]
                            ->defs[0],
                         lco_constant(tail->index))) {
         lco_program_finish(&program);
         return ss_fail(out, LCO_ERROR_OUT_OF_MEMORY,
                        LCO_COMPILE_STAGE_NONE,
                        "failed to build the SS header");
      }
   }

   {
      struct lco_index record[4], data[4], address;
      for (unsigned i = 0; i < 4; ++i) {
         record[i] = lco_temp(&program, LCO_REG_SGPR);
         data[i] = lco_temp(&program, LCO_REG_VGPR);
      }
      address = lco_temp(&program, LCO_REG_VGPR);
      struct lco_builder builder = lco_builder_init(&program, body);
      const struct lco_index index_next =
         lco_temp(&program, LCO_REG_SGPR);
      const struct lco_index addr_next =
         lco_temp(&program, LCO_REG_SGPR);
      const struct lco_index off_next =
         lco_temp(&program, LCO_REG_SGPR);
      /* High word of the 64-bit record address: s_addc_u32 must follow the
       * s_add_u32 that produced the carry, before the buf_off add overwrites
       * SCC. */
      const struct lco_index addr_hi_next =
         lco_temp(&program, LCO_REG_SGPR);
      if (!lco_build_load_s_flat_w4(
             &builder, record[0], record[1], record[2], record[3], addr_lo,
             addr_hi, lco_constant(options->payload_offset)) ||
          !lco_build_check(&builder) ||
          !lco_build_v_mov_b32(&builder, data[0], record[0]) ||
          !lco_build_v_mov_b32(&builder, data[1], record[1]) ||
          !lco_build_v_mov_b32(&builder, data[2], record[2]) ||
          !lco_build_v_mov_b32(&builder, data[3], record[3]) ||
          !lco_build_v_mov_b32(&builder, address, buf_off) ||
          !lco_build_store_v_buff_b128_xfb(
             &builder, data[0], data[1], data[2], data[3], address,
             slot2[0], lco_constant(0)) ||
          !lco_build_check(&builder) ||
          !lco_build_s_add_u32(&builder, index_next, index,
                               lco_constant(1)) ||
          /* The record address is a 64-bit pair (load_s_flat_w4 reads
           * addr_lo:addr_hi).  Compute the carry explicitly: s_add_u32's
           * SCC result is not represented in the LCO IR and can be stale. */
          !lco_build_s_add_u32(&builder, addr_next, addr_lo, control[1]) ||
          !lco_build_s_cmp_lt_u32(&builder,
                                  lco_fixed(LCO_REG_SCC, 0x80), addr_next,
                                  addr_lo) ||
          !lco_build_s_addc_u32(&builder, addr_hi_next, addr_hi,
                                lco_constant(0),
                                lco_fixed(LCO_REG_SCC, 0x80)) ||
          !lco_build_s_add_u32(&builder, off_next, buf_off, control[1]) ||
          !lco_build_p_copy(&builder, index, index_next) ||
          !lco_build_p_copy(&builder, addr_lo, addr_next) ||
          !lco_build_p_copy(&builder, addr_hi, addr_hi_next) ||
          !lco_build_p_copy(&builder, buf_off, off_next) ||
          !lco_build_s_cmp_lt_u32(&builder, lco_fixed(LCO_REG_SCC, 0x80),
                                  index, control[0]) ||
          !lco_build_s_select_b32(&builder, lco_temp(&program,
                                                     LCO_REG_SGPR),
                                  one, zero,
                                  lco_fixed(LCO_REG_SCC, 0x80)) ||
          !lco_build_cb(&builder,
                        builder.block->instructions[
                           builder.block->instruction_count - 1]
                           ->defs[0],
                        lco_constant(body->index))) {
         lco_program_finish(&program);
         return ss_fail(out, LCO_ERROR_OUT_OF_MEMORY,
                        LCO_COMPILE_STAGE_NONE,
                        "failed to build the SS body");
      }
   }

   {
      struct lco_builder builder = lco_builder_init(&program, tail);
      if (!lco_build_nop(&builder) || !lco_build_exit(&builder)) {
         lco_program_finish(&program);
         return ss_fail(out, LCO_ERROR_OUT_OF_MEMORY,
                        LCO_COMPILE_STAGE_NONE,
                        "failed to build the SS tail");
      }
   }

   char error[160];
   bool resource_failure = false;
   if (!lco_validate_program_classified(&program, false, &resource_failure,
                                        error, sizeof(error))) {
      lco_program_finish(&program);
      return ss_fail(out,
                     resource_failure ? LCO_ERROR_OUT_OF_MEMORY
                                      : LCO_ERROR_INVALID_IR,
                     LCO_COMPILE_STAGE_ISEL, error);
   }
   const enum lco_status schedule_status = lco_schedule_program(&program);
   if (schedule_status != LCO_SUCCESS) {
      lco_program_finish(&program);
      return ss_fail(out, schedule_status, LCO_COMPILE_STAGE_SCHEDULE,
                     schedule_status == LCO_ERROR_OUT_OF_MEMORY
                        ? "out of memory scheduling"
                        : "scheduling failed");
   }
   unsigned num_sgprs = 0, num_vgprs = 0;
   if (!lco_spill_lane_masks(&program, error, sizeof(error)) ||
       !lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                             sizeof(error))) {
      /* The passes record why they failed; a lane-mask spill that ran out of
       * memory must not be reported as invalid IR. */
      enum lco_status status = LCO_ERROR_INVALID_IR;
      switch (program.failure) {
      case LCO_FAILURE_OUT_OF_MEMORY:
         status = LCO_ERROR_OUT_OF_MEMORY;
         break;
      case LCO_FAILURE_UNSUPPORTED:
         status = LCO_ERROR_UNSUPPORTED;
         break;
      case LCO_FAILURE_UNENCODABLE:
         status = LCO_ERROR_UNENCODABLE;
         break;
      default:
         break;
      }
      lco_program_finish(&program);
      return ss_fail(out, status, LCO_COMPILE_STAGE_RA, error);
   }
   /* Same contract as the main compile path: the post-RA program must still
    * validate (no temporaries left, every index in range) before lowering. */
   if (!lco_validate_program_classified(&program, true, &resource_failure,
                                        error, sizeof(error))) {
      lco_program_finish(&program);
      return ss_fail(out,
                     resource_failure ? LCO_ERROR_OUT_OF_MEMORY
                                      : LCO_ERROR_INVALID_IR,
                     LCO_COMPILE_STAGE_RA, error);
   }
   if (!lco_lower_program(&program, error, sizeof(error)) ||
       !lco_layout_program(&program, error, sizeof(error))) {
      /* A lowering pass that ran out of instructions or table space reports
       * the structured reason; an uninstrumented failure is unencodable. */
      const enum lco_status status =
         program.failure == LCO_FAILURE_OUT_OF_MEMORY ? LCO_ERROR_OUT_OF_MEMORY
         : program.failure == LCO_FAILURE_UNSUPPORTED ? LCO_ERROR_UNSUPPORTED
                                                      : LCO_ERROR_UNENCODABLE;
      lco_program_finish(&program);
      return ss_fail(out, status, LCO_COMPILE_STAGE_LOWER, error);
   }

   size_t instruction_count = 0;
   for (size_t b = 0; b < program.block_count; ++b)
      instruction_count += program.blocks[b]->instruction_count;
   if (instruction_count > UINT32_MAX / (LCO_INSTRUCTION_DWORDS * 4)) {
      lco_program_finish(&program);
      return ss_fail(out, LCO_ERROR_OUT_OF_MEMORY,
                     LCO_COMPILE_STAGE_LOWER, "binary size overflow");
   }
   const size_t dword_count = instruction_count * LCO_INSTRUCTION_DWORDS;
   out->code = calloc(dword_count, sizeof(*out->code));
   if (dword_count && !out->code) {
      lco_program_finish(&program);
      return ss_fail(out, LCO_ERROR_OUT_OF_MEMORY,
                     LCO_COMPILE_STAGE_LOWER, "out of memory");
   }
   out->instruction_count = instruction_count;
   out->code_size = dword_count * sizeof(*out->code);

   if (!lco_pack_program(&program, out, options->dump_ir, error,
                         sizeof(error))) {
      free(out->code);
      out->code = NULL;
      out->code_size = 0;
      out->instruction_count = 0;
      lco_program_finish(&program);
      return ss_fail(out, LCO_ERROR_UNENCODABLE, LCO_COMPILE_STAGE_PACK,
                     error);
   }
   if (options->dump_ir) {
      lco_print_program(&program, stderr);
      for (size_t i = 0; i < out->instruction_count; ++i)
         fprintf(stderr, "   code[%zu] = %08x %08x\n", i,
                 out->code[i * LCO_INSTRUCTION_DWORDS],
                 out->code[i * LCO_INSTRUCTION_DWORDS + 1]);
   }

   out->info.stage = MESA_SHADER_GEOMETRY;
   out->info.num_sgprs = num_sgprs;
   out->info.num_vgprs = num_vgprs;
   out->info.binary_size = out->code_size;
   out->status = LCO_SUCCESS;
   out->completed_stage = LCO_COMPILE_STAGE_PACK;
   lco_program_finish(&program);
   return LCO_SUCCESS;
}
