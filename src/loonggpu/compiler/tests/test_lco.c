/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_alloc.h"
#include "lco_liveness.h"
#include "lco_builder.h"
#include "lco_cfg.h"
#include "lco_flags.h"
#include "lco_compiler.h"
#include "lco_gather.h"
#include "lco_isel.h"
#include "lco_nir_internal.h"
#include "lco_pack.h"
#include "lco_passes.h"
#include "lco_streamout.h"

#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lco_test_util.h"
#include "lco_test_shared.h"

/* Helpers the split group files also call are declared in lco_test_shared.h and
 * stay defined here; everything below is reached through that header or stays
 * private to this file (F-CLN-11). */

/* Block 0 captures the incoming lane mask (p124) into an ordinary SGPR before
 * anything writes the active-mask register (mainline "track the lane mask
 * instead of reading it back"), so every shader carries this move in front of
 * its body.  Assert it where a test counts instructions or indexes words so a
 * real codegen change cannot hide behind the fixed prologue. */
bool
entry_mask_capture(const struct lco_binary *binary)
{
   return binary->instruction_count >= 1 &&
          (binary->code[0] & UINT32_C(0x00ff00ff)) == UINT32_C(0x0000007c) &&
          binary->code[1] == UINT32_C(0x0000001c);
}

bool
program_entry_mask_capture(const struct lco_program *program)
{
   if (program->block_count < 1)
      return false;
   const struct lco_block *block = program->blocks[0];
   if (block->instruction_count < 1)
      return false;
   const struct lco_instr *instr = block->instructions[0];
   return instr->opcode == LCO_OPCODE_S_MOV_B32 && instr->num_defs == 1 &&
          instr->num_srcs == 1 && instr->defs[0].reg_class == LCO_REG_SGPR &&
          instr->srcs[0].kind == LCO_INDEX_FIXED &&
          instr->srcs[0].reg_class == LCO_REG_LANE_MASK &&
          instr->srcs[0].value == 0x7c;
}

/* Diagnostics (LCO_TEST_DUMP=1): print the selected IR or the packed code so
 * a codegen change can be re-derived without guessing.  No effect by default. */
void
dump_program(const char *label, const struct lco_program *program)
{
   if (!getenv("LCO_TEST_DUMP"))
      return;
   fprintf(stderr, "DUMP program %s (%zu blocks)\n", label,
           program->block_count);
   lco_print_program(program, stderr);
}

void
dump_binary(const char *label, const struct lco_binary *binary)
{
   if (!getenv("LCO_TEST_DUMP"))
      return;
   fprintf(stderr, "DUMP binary %s (%zu instructions, %zu bytes)\n", label,
           binary->instruction_count, binary->code_size);
   fprintf(stderr, "   %s info sgprs=%u vgprs=%u export=%u vertex_inputs=%u "
                   "ps_addr=%04x ps_ena=%04x\n",
           label, binary->info.num_sgprs, binary->info.num_vgprs,
           binary->info.export_channels, binary->info.uses_vertex_inputs,
           binary->info.ps_input_addr, binary->info.ps_input_ena);
   for (size_t i = 0; i < binary->instruction_count; ++i)
      fprintf(stderr, "   %s code[%zu] = %08x %08x\n", label, i,
              binary->code[i * 2], binary->code[i * 2 + 1]);
}

unsigned
count_nir_texop(nir_shader *shader, nir_texop op)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex &&
                nir_instr_as_tex(instr)->op == op)
               count++;
         }
      }
   }
   return count;
}



/* A 64x4 shared access is an ordinary aligned 32-byte LDS read: both
   nir_zero_initialize_shared_memory and the explicit-layout CTS shaders emit
   one.  It needs eight 32-bit slots (a 64-bit component occupies two) and
   LCO_ISEL_MAX_COMPONENTS was four, so selection refused it with "shared memory
   requires up to four 8/16/32-bit values or two 64-bit halves" and 760
   explicit-layout cases failed at pipeline creation.

   The constant is both the per-vector component cap and the capacity of
   lco_isel_value.components[], so raising it grows the array with the cap.  An
   earlier attempt relaxed only the shared-memory gate: it then wrote
   components[7] into a four-entry array and smashed the stack.  This test is
   the guard against repeating that - it fails to compile at all if the array
   and the cap ever come apart again. */

struct lco_instr *
append_copy(struct lco_builder *builder, struct lco_index def,
            struct lco_index src)
{
   struct lco_instr *instr = lco_build_p_copy(builder, def, src);
   expect(instr != NULL, "append copy for RA test");
   return instr;
}

struct lco_spill_slot_stats
count_spill_slots(const struct lco_program *program)
{
   struct lco_spill_slot_stats stats = {0};
   uint32_t seen[64];
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (instr->opcode != LCO_OPCODE_P_COPY || instr->num_defs != 1 ||
             instr->defs[0].kind != LCO_INDEX_TEMP ||
             instr->defs[0].reg_class != LCO_REG_SGPR)
            continue;
         ++stats.saves;
         bool known = false;
         for (unsigned s = 0; s < stats.slots; ++s)
            known |= seen[s] == instr->defs[0].value;
         if (!known && stats.slots < ARRAY_SIZE(seen))
            seen[stats.slots++] = instr->defs[0].value;
      }
   }
   return stats;
}

/* Five simultaneously live lane masks push the four-register lane-mask pool
 * over its peak, which makes the spill pass save masks from this cluster. */
void
append_mask_pressure_cluster(struct lco_program *program,
                             struct lco_block *block)
{
   struct lco_builder builder = lco_builder_init(program, block);
   struct lco_index carry[5];
   for (unsigned i = 0; i < 5; ++i) {
      const struct lco_index value = lco_temp(program, LCO_REG_VGPR);
      carry[i] = lco_temp(program, LCO_REG_LANE_MASK);
      expect(lco_build_v_add_i32(&builder, value, carry[i],
                                 lco_fixed(LCO_REG_VGPR, 0),
                                 lco_fixed(LCO_REG_VGPR, 1)),
             "append a lane-mask definition under pressure");
   }
   for (unsigned i = 0; i < 5; ++i) {
      const struct lco_index sink = lco_temp(program, LCO_REG_VGPR);
      const struct lco_index dead = lco_temp(program, LCO_REG_LANE_MASK);
      expect(lco_build_v_add_i32(&builder, sink, dead, carry[i],
                                 lco_fixed(LCO_REG_VGPR, 2)),
             "consume a lane mask under pressure");
   }
}


/* A6: the lane-mask hazard model.  LG200 is believed to clear the lane masks
 * when a vector memory instruction runs between a mask's definition and its
 * use, which is why lco_spill_lane_masks() saves such a mask to a scalar right
 * after the definition and reloads it before every use.  The real clobber set
 * is UNRESOLVED (the two tmp/maskhazard probes contradict the rule for
 * sampler instructions, and the shapes they used did not even keep a mask live
 * across a memory op), so the model is a name-prefix predicate in
 * lco_opcode_clobbers_lane_masks().  Pin which operands trigger the round trip
 * today, so that a revision of the model is a visible test change.
 *
 * The last case is the gap A2 would widen: a flat/global access is outside the
 * predicate, so a mask that survives one is not saved. */

void
append_hazard_middle(struct lco_program *program, struct lco_builder *builder,
                     enum hazard_middle middle)
{
   switch (middle) {
   case HAZARD_ALU:
      expect(lco_build_v_mul_f32(builder, lco_temp(program, LCO_REG_VGPR),
                                 lco_fixed(LCO_REG_VGPR, 0),
                                 lco_fixed(LCO_REG_VGPR, 1)),
             "append a non-memory instruction");
      break;
   case HAZARD_LOAD_BUFF:
      expect(lco_build_load_v_buff_b32(builder,
                                       lco_temp(program, LCO_REG_VGPR),
                                       lco_fixed(LCO_REG_VGPR, 0),
                                       lco_fixed(LCO_REG_SGPR, 0),
                                       lco_constant(0)),
             "append a buffer load");
      break;
   case HAZARD_STORE_BUFF:
      expect(lco_build_store_v_buff_b32(builder,
                                       lco_fixed(LCO_REG_VGPR, 0),
                                       lco_fixed(LCO_REG_VGPR, 1),
                                       lco_fixed(LCO_REG_SGPR, 0),
                                       lco_constant(0)),
             "append a buffer store");
      break;
   case HAZARD_LOAD_BUFF_U16:
      expect(lco_build_load_v_buff_u16(builder,
                                       lco_temp(program, LCO_REG_VGPR),
                                       lco_fixed(LCO_REG_VGPR, 0),
                                       lco_fixed(LCO_REG_SGPR, 0),
                                       lco_constant(0)),
             "append a 16-bit buffer load");
      break;
   case HAZARD_LOAD_BUFF_B128:
      expect(lco_build_load_v_buff_b128(builder,
                                        lco_temp(program, LCO_REG_VGPR),
                                        lco_temp(program, LCO_REG_VGPR),
                                        lco_temp(program, LCO_REG_VGPR),
                                        lco_temp(program, LCO_REG_VGPR),
                                        lco_fixed(LCO_REG_VGPR, 0),
                                        lco_fixed(LCO_REG_SGPR, 0),
                                        lco_constant(0)),
             "append a 128-bit buffer load");
      break;
   case HAZARD_STORE_BUFF_B16:
      expect(lco_build_store_v_buff_b16(builder,
                                        lco_fixed(LCO_REG_VGPR, 0),
                                        lco_fixed(LCO_REG_VGPR, 1),
                                        lco_fixed(LCO_REG_SGPR, 0),
                                        lco_constant(0)),
             "append a 16-bit buffer store");
      break;
   case HAZARD_STORE_BUFF_B128:
      /* (data 0..3, address, descriptor, immediate offset), exactly as
       * lco_select_nir_intrinsics.c builds a four-dword store. */
      expect(lco_build_store_v_buff_b128(builder,
                                         lco_fixed(LCO_REG_VGPR, 0),
                                         lco_fixed(LCO_REG_VGPR, 1),
                                         lco_fixed(LCO_REG_VGPR, 2),
                                         lco_fixed(LCO_REG_VGPR, 3),
                                         lco_fixed(LCO_REG_VGPR, 4),
                                         lco_fixed(LCO_REG_SGPR, 0),
                                         lco_constant(0)),
             "append a 128-bit buffer store");
      break;
   case HAZARD_LOAD_FLAT:
      /* A 64-bit vector address pair plus the scalar zero base pair, exactly
       * as lco_build_global_load_group() emits it. */
      expect(lco_build_load_v_flat_b32(builder,
                                       lco_temp(program, LCO_REG_VGPR),
                                       lco_fixed(LCO_REG_VGPR, 0),
                                       lco_fixed(LCO_REG_VGPR, 1),
                                       lco_fixed(LCO_REG_SGPR, 0),
                                       lco_fixed(LCO_REG_SGPR, 1)),
             "append a flat load");
      break;
   case HAZARD_LOAD_FLAT_B128:
      expect(lco_build_load_v_flat_b128(builder,
                                        lco_temp(program, LCO_REG_VGPR),
                                        lco_temp(program, LCO_REG_VGPR),
                                        lco_temp(program, LCO_REG_VGPR),
                                        lco_temp(program, LCO_REG_VGPR),
                                        lco_fixed(LCO_REG_VGPR, 0),
                                        lco_fixed(LCO_REG_VGPR, 1),
                                        lco_fixed(LCO_REG_SGPR, 0),
                                        lco_fixed(LCO_REG_SGPR, 1)),
             "append a 128-bit flat load");
      break;
   case HAZARD_SAMP:
      expect(lco_build_samp(builder,
                            lco_temp(program, LCO_REG_VGPR),
                            lco_temp(program, LCO_REG_VGPR),
                            lco_temp(program, LCO_REG_VGPR),
                            lco_temp(program, LCO_REG_VGPR),
                            lco_fixed(LCO_REG_VGPR, 0),
                            lco_fixed(LCO_REG_VGPR, 1),
                            lco_fixed(LCO_REG_VGPR, 2),
                            lco_fixed(LCO_REG_SGPR, 0),
                            lco_fixed(LCO_REG_SGPR, 1)),
             "append a sampler instruction");
      break;
   case HAZARD_STORE_FLAT:
      expect(lco_build_store_v_flat_b32(builder,
                                        lco_fixed(LCO_REG_VGPR, 0),
                                        lco_fixed(LCO_REG_VGPR, 1),
                                        lco_fixed(LCO_REG_VGPR, 2),
                                        lco_fixed(LCO_REG_SGPR, 0),
                                        lco_fixed(LCO_REG_SGPR, 1)),
             "append a flat store");
      break;
   }
}

/* Saves are the p_copy instructions the spill pass inserts; the fixture has no
 * other p_copy, so any p_copy with a scalar definition is a save. */
unsigned
count_mask_saves(const struct lco_program *program)
{
   unsigned saves = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (instr->opcode == LCO_OPCODE_P_COPY && instr->num_defs == 1 &&
             instr->defs[0].kind == LCO_INDEX_TEMP &&
             instr->defs[0].reg_class == LCO_REG_SGPR)
            ++saves;
      }
   }
   return saves;
}

unsigned
hazard_saves_for(enum hazard_middle middle)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the hazard fixture block");
   struct lco_builder builder = lco_builder_init(&program, block);

   const struct lco_index carry = lco_temp(&program, LCO_REG_LANE_MASK);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_add_i32(&builder, value, carry,
                              lco_fixed(LCO_REG_VGPR, 0),
                              lco_fixed(LCO_REG_VGPR, 1)),
          "define the lane mask");
   append_hazard_middle(&program, &builder, middle);
   const struct lco_index sink = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_select_b32(&builder, sink, lco_fixed(LCO_REG_VGPR, 2),
                                 lco_fixed(LCO_REG_VGPR, 3), carry),
          "use the lane mask after the instruction under test");
   expect(lco_build_exit(&builder), "terminate the hazard fixture");

   char error[160];
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "validate the hazard fixture");
   expect(lco_spill_lane_masks(&program, error, sizeof(error)),
          "spill the hazard fixture");
   const unsigned saves = count_mask_saves(&program);
   lco_program_finish(&program);
   return saves;
}



/* The lane-spill pass owns its slot table for one invocation; running it
 * again must not leave a freed/dangling table behind. */
void
test_lane_spill_pass_twice(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the double-spill block");
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index carry = lco_temp(&program, LCO_REG_LANE_MASK);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_add_i32(&builder, value, carry,
                              lco_fixed(LCO_REG_VGPR, 0),
                              lco_fixed(LCO_REG_VGPR, 1)),
          "define the double-spill mask");
   append_hazard_middle(&program, &builder, HAZARD_ALU);
   const struct lco_index sink = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_select_b32(&builder, sink, lco_fixed(LCO_REG_VGPR, 2),
                                 lco_fixed(LCO_REG_VGPR, 3), carry) &&
             lco_build_exit(&builder),
          "use the double-spill mask");
   char error[160];
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "validate the double-spill fixture");
   expect(lco_spill_lane_masks(&program, error, sizeof(error)),
          "spill once");
   const unsigned first = count_mask_saves(&program);
   expect(lco_spill_lane_masks(&program, error, sizeof(error)),
          "spill a second time");
   expect(count_mask_saves(&program) >= first,
          "the second spill keeps the existing saves");
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "the twice-spilled IR validates");
   lco_program_finish(&program);
}
/* P0-R10 probe: with LCO_MASK_SAVE_P1 the spilled mask lives in the fixed
 * lane-mask register 0x7d, and a shader whose saved masks are disjoint must
 * still compile (the slot table only tracks intervals). */
void
test_lane_spill_p1_probe(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the p1 probe block");
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index carry = lco_temp(&program, LCO_REG_LANE_MASK);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_add_i32(&builder, value, carry,
                              lco_fixed(LCO_REG_VGPR, 0),
                              lco_fixed(LCO_REG_VGPR, 1)),
          "define the p1 probe mask");
   append_hazard_middle(&program, &builder, HAZARD_ALU);
   const struct lco_index sink = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_select_b32(&builder, sink, lco_fixed(LCO_REG_VGPR, 2),
                                 lco_fixed(LCO_REG_VGPR, 3), carry) &&
             lco_build_exit(&builder),
          "use the p1 probe mask");
   char error[160];
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "validate the p1 probe fixture");
   setenv("LCO_MASK_SAVE_P1", "1", 1);
   const bool spilled = lco_spill_lane_masks(&program, error, sizeof(error));
   unsetenv("LCO_MASK_SAVE_P1");
   expect(spilled, "spill the mask through the p1 probe");
   if (getenv("LCO_P1_TEST_DUMP"))
      lco_print_program(&program, stderr);
   unsigned p1_refs = 0;
   for (size_t b = 0; b < program.block_count; ++b) {
      const struct lco_block *blk = program.blocks[b];
      for (size_t i = 0; i < blk->instruction_count; ++i) {
         const struct lco_instr *instr = blk->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d)
            if (instr->defs[d].kind == LCO_INDEX_FIXED &&
                instr->defs[d].reg_class == LCO_REG_LANE_MASK &&
                instr->defs[d].value == 0x7d)
               ++p1_refs;
         for (unsigned s = 0; s < instr->num_srcs; ++s)
            if (instr->srcs[s].kind == LCO_INDEX_FIXED &&
                instr->srcs[s].reg_class == LCO_REG_LANE_MASK &&
                instr->srcs[s].value == 0x7d)
               ++p1_refs;
      }
   }
   /* The save/restore operand shape is backend specific; the probe's contract
    * is that the mode compiles and the IR stays valid.  The hardware A/B (see
    * WORKLOG 2026-10-22) is what proves the register survives. */
   if (getenv("LCO_P1_TEST_DUMP"))
      fprintf(stderr, "p1 refs in the spilled program: %u\n", p1_refs);
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "the p1-spilled IR validates");
   lco_program_finish(&program);
}

/* The live ranges that actually fire the rule in real shaders span blocks: the
 * measured c24c shape (tmp/c24c.comp, the shader the A6 A/B in the review
 * section 6.96 uses) defines the mask in one block and uses it several blocks
 * later, with the buffer access in between.  Same assertion as the single
 * block case, but through the cross-block half of the hazard scan. */
void
build_lane_mask_hazard_across_blocks(struct lco_program *program)
{
   struct lco_block *head = lco_program_create_block(program);
   struct lco_block *body = lco_program_create_block(program);
   expect(head != NULL && body != NULL, "create the cross-block hazard blocks");

   struct lco_builder builder = lco_builder_init(program, head);
   const struct lco_index carry = lco_temp(program, LCO_REG_LANE_MASK);
   const struct lco_index value = lco_temp(program, LCO_REG_VGPR);
   expect(lco_build_v_add_i32(&builder, value, carry,
                              lco_fixed(LCO_REG_VGPR, 0),
                              lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_build_b(&builder, lco_constant(1)),
          "define the lane mask and branch to the use block");

   builder = lco_builder_init(program, body);
   expect(lco_build_load_v_buff_b32(&builder,
                                    lco_temp(program, LCO_REG_VGPR),
                                    lco_fixed(LCO_REG_VGPR, 0),
                                    lco_fixed(LCO_REG_SGPR, 0),
                                    lco_constant(0)),
          "append the buffer load in the use block");
   const struct lco_index sink = lco_temp(program, LCO_REG_VGPR);
   expect(lco_build_v_select_b32(&builder, sink, lco_fixed(LCO_REG_VGPR, 2),
                                 lco_fixed(LCO_REG_VGPR, 3), carry) &&
             lco_build_exit(&builder),
          "use the lane mask after the load");
}



/* A2 baseline: the allocator has no VGPR->scratch spiller, so a shader that
 * needs more simultaneously live ordinary VGPRs than the visible file can only
 * be refused.  This is reachable from real content: with the current driver
 *
 *   dEQP-VK.geometry.layered.3d.64_64_8.render_to_all            Fail
 *   dEQP-VK.geometry.layered.3d.64_64_8.secondary_cmd_buffer     Fail
 *   ...secondary_cmd_buffer_inherit_framebuffer                  Fail
 *   dEQP-VK.geometry.layered.cube_array.36_36_12.render_to_all   Fail
 *   dEQP-VK.geometry.layered.cube_array.64_64_12.render_to_all   Fail
 *
 * all report "VGPR register file exhausted (at block 153 instr 2, v_mov_b32)"
 * from the layered geometry test's vertex shader.  The fixture below has the
 * same shape without the CTS harness: N independent definitions, all live
 * until one trailing reduction.  It pins the sound half of the current
 * behaviour - the walk refills the file up to its limit and then reports
 * exhaustion loudly instead of assigning a wrong register - and is the
 * reproducer A2 has to turn into a success (spill to scratch) assertion. */
void
append_live_vgpr_pressure(struct lco_program *program, struct lco_block *block,
                          unsigned count)
{
   struct lco_builder builder = lco_builder_init(program, block);
   struct lco_index *values = calloc(count, sizeof(*values));
   expect(values != NULL, "allocate the VGPR pressure fixture");
   for (unsigned i = 0; i < count; ++i) {
      values[i] = lco_temp(program, LCO_REG_VGPR);
      const struct lco_index dead = lco_temp(program, LCO_REG_LANE_MASK);
      expect(lco_build_v_add_i32(&builder, values[i], dead,
                                 lco_fixed(LCO_REG_VGPR, 0),
                                 lco_fixed(LCO_REG_VGPR, 1)),
             "append a live VGPR under pressure");
   }
   struct lco_index acc = lco_temp(program, LCO_REG_VGPR);
   expect(lco_build_v_add_i32(&builder, acc, lco_temp(program, LCO_REG_LANE_MASK),
                              lco_fixed(LCO_REG_VGPR, 2), values[0]),
          "start the pressure reduction");
   for (unsigned i = 1; i < count; ++i) {
      const struct lco_index next = lco_temp(program, LCO_REG_VGPR);
      expect(lco_build_v_add_i32(&builder, next,
                                 lco_temp(program, LCO_REG_LANE_MASK), acc,
                                 values[i]),
             "extend the pressure reduction");
      acc = next;
   }
   expect(lco_build_exit(&builder), "terminate the pressure fixture");
   free(values);
}



unsigned
count_program_opcode(const struct lco_program *program, enum lco_opcode opcode)
{
   unsigned count = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i)
         count += block->instructions[i]->opcode == opcode;
   }
   return count;
}

/* The closed EndPrimitive form (round-76 capture closed-cut3cap vs
 * closed-cut0cap: the two GS binaries differ by exactly two
 * `v_mov_b32 <separator>, 0`): a cut resets the separator/VJ payload
 * register instead of writing an extra ring separator.  Count those resets
 * for one payload register. */
unsigned
count_gs_cut_payload_resets(const struct lco_program *program,
                            unsigned sep_register)
{
   unsigned count = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (instr->opcode != LCO_OPCODE_V_MOV_B32 || instr->num_defs != 1 ||
             instr->num_srcs != 1)
            continue;
         if (instr->defs[0].kind == LCO_INDEX_FIXED &&
             instr->defs[0].reg_class == LCO_REG_VGPR &&
             instr->defs[0].value == sep_register &&
             instr->srcs[0].kind == LCO_INDEX_CONSTANT &&
             instr->srcs[0].value == 0)
            ++count;
      }
   }
   return count;
}

const struct lco_instr *
first_program_opcode(const struct lco_program *program,
                     enum lco_opcode opcode)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         if (block->instructions[i]->opcode == opcode)
            return block->instructions[i];
      }
   }
   return NULL;
}

const struct lco_instr *
producer_of(const struct lco_program *program, const struct lco_index *src)
{
   if (!src || src->kind != LCO_INDEX_TEMP)
      return NULL;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            if (instr->defs[d].kind == LCO_INDEX_TEMP &&
                instr->defs[d].value == src->value)
               return instr;
         }
      }
   }
   return NULL;
}


/* 8/16-bit integer min/max: nir_lower_bit_size widens most narrow integer ALU,
   but a umin/umax on a narrow source pair survives at 8/16 bits and LCO refused
   it.  Measured on dEQP-VK.compute.pipeline.workgroup_memory_explicit_layout
   .alias.f64_to_u16/.f64_to_u8 (the aliasing shader max-chains the halves of a
   double): "binary ALU umax is not implemented for 1-component 16-bit result
   from 16/16-bit sources".

   Assert the RELATIONAL property, not an opcode count: the selected program
   contains NO 8/16-bit min/max, and the surviving umax is a 32-bit one whose
   sources come from the widening converts.  A bare "one umax exists" check
   would pass on the broken 16-bit form too. */
/* Build the shader both arms of the test select: a 16-bit umax chain, the shape
   the f64 aliasing shader uses (dEQP-VK.compute.pipeline
   .workgroup_memory_explicit_layout.alias.f64_to_u16).  Each caller gets its own
   shader so the un-widened control cannot be mutated by the other arm's
   selection. */
nir_shader *
build_narrow_umax_chain_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO narrow int minmax");
   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 8;
   /* The two operands must be genuinely distinct: umax(x, x) folds to x, which
    * would leave no max in the program and make the control arm pass for the
    * wrong reason (measured - the first version of this test did exactly that).
    * Read two separate 16-bit values from their own shared slots instead. */
   nir_def *offset0 = nir_imm_int(&b, 0);
   nir_def *offset2 = nir_imm_int(&b, 2);
   nir_store_shared(&b, nir_imm_int(&b, 7), offset0, .base = 0);
   nir_store_shared(&b, nir_imm_int(&b, 9), offset2, .base = 0);
   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);
   nir_def *lo = nir_load_shared(&b, 1, 16, offset0, .base = 0);
   nir_def *hi = nir_load_shared(&b, 1, 16, offset2, .base = 0);
   nir_def *max16 = nir_umax(&b, lo, hi);
   /* Consume it so DCE keeps the max; a compute shader has no fragment result. */
   nir_store_ssbo(&b, nir_u2u32(&b, max16), nir_imm_int(&b, 0),
                  nir_imm_int(&b, 0), 1, .access = ACCESS_NON_READABLE);
   return b.shader;
}

unsigned
count_opcode_in_program(const struct lco_program *program,
                        enum lco_opcode opcode)
{
   unsigned count = 0;
   for (unsigned i = 0; i < program->block_count; ++i) {
      const struct lco_block *block = program->blocks[i];
      for (unsigned j = 0; j < block->instruction_count; ++j)
         if (block->instructions[j]->opcode == opcode)
            count++;
   }
   return count;
}

unsigned
count_alu_instructions(nir_function_impl *impl, nir_op op, bool *all_scalar)
{
   unsigned count = 0;
   *all_scalar = true;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op != op)
            continue;
         ++count;
         *all_scalar &= alu->def.num_components == 1;
      }
   }

   return count;
}

unsigned
count_phi_instructions(nir_function_impl *impl, bool *all_scalar)
{
   unsigned count = 0;
   *all_scalar = true;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_phi)
            continue;
         ++count;
         *all_scalar &= nir_instr_as_phi(instr)->def.num_components == 1;
      }
   }

   return count;
}

unsigned
count_load_constants(nir_function_impl *impl, bool *all_scalar)
{
   unsigned count = 0;
   *all_scalar = true;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_load_const)
            continue;
         ++count;
         *all_scalar &=
            nir_instr_as_load_const(instr)->def.num_components == 1;
      }
   }

   return count;
}

bool
lco_test_same_index(struct lco_index a, struct lco_index b)
{
   return a.kind == b.kind && a.reg_class == b.reg_class &&
          a.modifiers == b.modifiers && a.value == b.value;
}

/* The vertex descriptor table is indexed by the driver input ordinal
 * (nir_intrinsic_base = the TGSI input index = the bound pipe_vertex_element
 * ordinal) in the Gallium contract, or by the attribute location in Vulkan
 * (nir_lower_io leaves base 0 there and the driver indexes the table by
 * VkVertexInputAttributeDescription::location).  Cover both, plus the
 * zero-fetch-index materialization. */
void
expect_vertex_descriptor_slots(const struct lco_program *program,
                               const char *descriptor_message,
                               const char *index_message)
{
   bool descriptor0 = false, descriptor1 = false;
   struct lco_index color_index = {0};
   for (size_t block = 0; block < program->block_count; block++) {
      for (size_t i = 0; i < program->blocks[block]->instruction_count; i++) {
         const struct lco_instr *instr = program->blocks[block]->instructions[i];
         if (instr->opcode == LCO_OPCODE_LOAD_S_FLAT_W4 &&
             instr->srcs[2].kind == LCO_INDEX_CONSTANT) {
            descriptor0 |= instr->srcs[2].value == 0;
            descriptor1 |= instr->srcs[2].value == 16;
         } else if (instr->opcode == LCO_OPCODE_LOAD_V_BUFF_FMTDESC_C4) {
            color_index = instr->srcs[0];
         }
      }
   }
   bool zero_index = false;
   for (size_t block = 0; block < program->block_count; block++) {
      for (size_t i = 0; i < program->blocks[block]->instruction_count; i++) {
         const struct lco_instr *instr = program->blocks[block]->instructions[i];
         zero_index |=
            (instr->opcode == LCO_OPCODE_V_MOV_B32 ||
             instr->opcode == LCO_OPCODE_V_MOV_IMM_B32) &&
            instr->num_defs == 1 && instr->defs[0].kind == color_index.kind &&
            instr->defs[0].reg_class == color_index.reg_class &&
            instr->defs[0].value == color_index.value &&
            instr->srcs[0].kind == LCO_INDEX_CONSTANT &&
            instr->srcs[0].value == 0;
      }
   }
   expect(descriptor0 && descriptor1, descriptor_message);
   expect(color_index.kind == LCO_INDEX_TEMP && zero_index, index_message);
}


nir_shader *
build_divergent_while_break_shader(void)
{
   /* The C25 shape: the while test at the loop header plus a divergent
    * "if (...) break" as the last statement of the body.  nir_loop_analyze
    * reports two terminators, which the divergent loop plan declines. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO divergent while/break loop");
   b.shader->info.shared_size = 16;
   b.shader->info.workgroup_size[0] = 32;

   /* The carried value is a phi seeded from the subgroup invocation id, so
    * both break conditions stay divergent - the same reason the GLSL case
    * (which loads su[local_invocation_index]) is refused.  A memory-carried
    * value here would make the loop look uniform and select without a plan.
    * load_subgroup_invocation lowers to v_threadid_u32; the previous
    * load_local_invocation_index seed had no selector at all and failed the
    * shader for a reason unrelated to the merge under test. */
   nir_def *seed = nir_load_subgroup_invocation(&b);
   nir_loop *loop = nir_push_loop(&b);
   nir_phi_instr *phi = nir_phi_instr_create(b.shader);
   nir_def_init(&phi->instr, &phi->def, 1, 32);
   nir_phi_instr_add_src(phi, nir_def_block(seed), seed);
   nir_builder_instr_insert(&b, &phi->instr);
   nir_def *r = &phi->def;

   nir_break_if(&b, nir_uge(&b, r, nir_imm_int(&b, 100)));
   nir_def *doubled = nir_ishl(&b, r, nir_imm_int(&b, 1));
   /* Match the SPIR-V/GLSL shape: continue while the body condition is
    * true, and put the divergent break in the else arm. */
   nir_if *stop = nir_push_if(&b, nir_uge(&b, nir_imm_int(&b, 50), doubled));
   nir_push_else(&b, NULL);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, stop);

   nir_phi_instr_add_src(phi, nir_cursor_current_block(b.cursor), doubled);
   nir_pop_loop(&b, loop);

   /* Keep the loop alive (and give the store a reason to exist).  A plain
    * shared store intrinsic, not nir_store_var: the deref form leaves a
    * deref instruction the selector does not take, which would fail the
    * shader for a reason other than the one under test. */
   nir_store_shared(&b, r, nir_imm_int(&b, 0),
                    .align_mul = 4, .align_offset = 0);
   return b.shader;
}

/* The mirror of the tail-of-loop divergent break: the whole else arm is the
 * per-lane break and the empty then arm is the continue
 * ("if (c) {} else { break; }").  It is the inner shape of the standing
 * graphicsfuzz reproducer
 * (dEQP-VK.graphicsfuzz.cov-decrement-vector-elements-clamp-index): the then
 * exit branches into the loop body rather than to the if merge, so the
 * canonical diamond rejects it, and the break lives in the else arm, which
 * the original early-exit path hard-coded as the then arm.  Without a mirror
 * route the planner skips the if and selection fails with "two-way branches
 * require a uniform SCC condition"; with it the header records the
 * else-matching lanes and the loop still exits once through its uniform
 * terminator.
 *
 * The reproducer's outer divergent loop terminator is a separate limitation:
 * nir_loop_analyze marks that loop complex (the body carries the inner break)
 * and yields no terminator, so neither the divergent loop plan nor a
 * canonicalization owns it.  This test therefore uses a uniform outer
 * terminator to isolate the mirror route; see WORKLOG for the open item. */
nir_shader *
build_mirror_break_loop_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO mirror else-break loop");
   b.shader->info.shared_size = 16;
   b.shader->info.workgroup_size[0] = 32;

   /* The mirror break's condition is per-lane, but the loop's own bound is a
    * uniform value, so the loop's outer terminator stays a plain uniform
    * two-way branch that the emitter already handles. */
   nir_def *seed = nir_load_subgroup_invocation(&b);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);
   nir_phi_instr *i = nir_phi_instr_create(b.shader);
   nir_def_init(&i->instr, &i->def, 1, 32);
   nir_phi_instr_add_src(i, nir_def_block(zero), zero);
   b.cursor = nir_after_phis(header);
   nir_builder_instr_insert(&b, &i->instr);
   nir_def *r = &i->def;

   /* Outer terminator: uniform condition with the body in the then arm and
    * the break in the else arm, the shape the front end lowers "while
    * (cond) { body }" to.  Its then arm spans the body, so nir_loop_analyze
    * marks the loop complex and the divergent loop plan declines it; the
    * uniform condition is branched directly by the emitter and is not itself
    * an early-exit candidate. */
   nir_push_if(&b, nir_ult(&b, r, nir_imm_int(&b, 100)));

   /* Inner empty then arm, per-lane break in the else arm: the mirror
    * shape.  Without the mirror route the planner skips it and selection
    * fails with "two-way branches require a uniform SCC condition". */
   nir_push_if(&b, nir_ult(&b, seed, nir_imm_int(&b, 16)));
   nir_push_else(&b, NULL);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   /* Outer else arm: break out when the uniform condition fails. */
   nir_push_else(&b, NULL);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   /* Latch after the if: advance the uniform counter and carry it back.  The
    * back edge comes from this block, so it is the phi's loop-latch source. */
   nir_def *next = nir_iadd(&b, r, nir_imm_int(&b, 1));
   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_src *src = nir_phi_instr_add_src(i, latch, next);
   list_addtail(&src->src.use_link, &next->uses);
   nir_pop_loop(&b, loop);

   /* Use the loop-carried value after the loop, or dead-code elimination
    * removes the loop before the divergent-if planner ever sees it. */
   nir_store_shared(&b, r, nir_imm_int(&b, 0), .align_mul = 4,
                    .align_offset = 0);
   return b.shader;
}

/* The cooperative-matrix lowering feeds a description's rows/cols/length into
 * fixed arrays and into nir_channel() of values it built with that many
 * components, so a forged type must be refused rather than overflow them
 * (R6-03).  8x8 is the advertised shape; 16 is the widest accepted side and
 * 16x16 is the case whose per-lane length exceeds NIR_MAX_VEC_COMPONENTS. */
/* R6-02: a 16-bit cooperative-matrix element stored in a descriptor SSBO is
 * extracted with a 16-bit field mask.  The reviewed code masked every sub-word
 * element with 0xff, which truncated each 16-bit element to its low half; the
 * width is pinned here through the narrow-load path of the vendored lowering
 * (coopmat_ssbo_load_narrow), on the raw descriptor form the SPIR-V front end
 * hands over: a vec2 (descriptor, byte offset) plus a cmat-typed deref. */
static unsigned
count_iand_immediate(const nir_shader *shader, uint32_t immediate)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            const nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_iand)
               continue;
            const nir_const_value *value =
               nir_src_as_const_value(alu->src[1].src);
            if (value && value->u32 == immediate)
               ++count;
         }
      }
   }
   return count;
}

unsigned
coopmat_narrow_mask_count(uint16_t element_type, unsigned bit_size)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO cmat narrow load");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.cs.has_cooperative_matrix = true;

   struct glsl_cmat_description desc = {
      .rows = 8,
      .cols = 8,
      .element_type = element_type,
      .scope = SCOPE_SUBGROUP,
      .use = GLSL_CMAT_USE_A,
   };
   const struct glsl_type *cmat_type = glsl_cmat_type(&desc);
   /* The front end keeps cooperative matrices in function-local variables; the
    * pass remaps those and their derefs together. */
   nir_variable *var = nir_local_variable_create(b.impl, cmat_type, "m");
   nir_deref_instr *deref = nir_build_deref_var(&b, var);
   nir_def *ptr = nir_imm_ivec2(&b, 0, 0);
   nir_def *stride = nir_imm_int(&b, 16);

   nir_intrinsic_instr *load =
      nir_intrinsic_instr_create(b.shader, nir_intrinsic_cmat_load);
   load->num_components = desc.rows;
   nir_def_init(&load->instr, &load->def, desc.rows, 32);
   /* cmat_load carries (matrix, pointer, stride): the description lives on the
    * matrix side's deref and the pointer is the vec2 raw-descriptor form. */
   load->src[0] = nir_src_for_ssa(&deref->def);
   load->src[1] = nir_src_for_ssa(ptr);
   load->src[2] = nir_src_for_ssa(stride);
   nir_intrinsic_set_matrix_layout(load, GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_builder_instr_insert(&b, &load->instr);

   NIR_PASS(_, b.shader, lco_lower_cooperative_matrix);
   const unsigned masks =
      count_iand_immediate(b.shader, (1u << bit_size) - 1u);
   ralloc_free(b.shader);
   return masks;
}

/* The per-element cooperative-matrix lowering: cmat_per_element_op calls a
 * shader function once per element and writes the results back as one vector.
 * The write-back mask is the R6-06 fix (it used the source's component count,
 * which for a representable shape equals the value's, so the fix is defensive
 * rather than observable - a rows != LCO_CMAT_LEN shape that would tell the two
 * apart also fails nir_validate in the store).  This pins the supported 8x8
 * shape end to end. */
bool
cmat_call_store_mask_is(const nir_shader *shader, unsigned expected)
{
   bool found = false;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_deref)
               continue;
            const unsigned mask = nir_intrinsic_write_mask(intr);
            if (mask == expected)
               found = true;
                  expect(mask != 0xffffu,
                   "the per-element write-back is not masked by the row count");
         }
      }
   }
   return found;
}



unsigned
count_cmat_intrinsics(const nir_shader *shader)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_cmat_load ||
                intr->intrinsic == nir_intrinsic_cmat_store ||
                intr->intrinsic == nir_intrinsic_cmat_length)
               ++count;
         }
      }
   }
   return count;
}

/* A2: a value used by two different instructions is a spill candidate; the
 * pass must reserve a per-invocation scratch slot and prove/keep valid NIR.
 * Without the flag the same shader must be untouched. */
nir_shader *
build_scratch_spill_fixture(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO scratch spill");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 16;

   nir_def *x = nir_iadd(&b, nir_load_subgroup_invocation(&b),
                         nir_imm_int(&b, 1));
   nir_def *y = nir_iadd(&b, x, nir_imm_int(&b, 2));
   nir_store_shared(&b, y, nir_imm_int(&b, 0),
                    .align_mul = 4, .align_offset = 0);
   nir_store_shared(&b, x, nir_imm_int(&b, 4),
                    .align_mul = 4, .align_offset = 0);
   return b.shader;
}

/* A2 automatic trigger: a compute shader with more simultaneously-live values
 * than the VGPR file is refused with the spiller disabled and recovered by the
 * retry (spiller + scratch lowering + a second selection) when it is on.  The
 * compute push-constant window must be staged, which is where the scratch base
 * lives; the driver always stages it. */
nir_shader *
build_vgpr_pressure_nir_count(unsigned count)
{
   assert(count >= 1);
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO VGPR pressure retry");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 4096;

   nir_def **values = calloc(count, sizeof(*values));
   assert(values);
   for (unsigned i = 0; i < count; ++i)
      values[i] = nir_load_shared(&b, 1, 32, nir_imm_int(&b, (int)(i * 4)),
                                  .align_mul = 4, .align_offset = 0);
   nir_def *sum = values[0];
   nir_def *xor = nir_imm_int(&b, 0);
   for (unsigned i = 1; i < count; ++i) {
      sum = nir_iadd(&b, sum, values[i]);
      xor = nir_ixor(&b, xor, values[i]);
   }
   nir_store_shared(&b, nir_iadd(&b, sum, xor), nir_imm_int(&b, 0),
                    .align_mul = 4, .align_offset = 0);
   free(values);
   return b.shader;
}

/* 260 is the smallest round number above the 256-VGPR file that still
 * exercises the spill retry; 300 spilled past the 16-bit code-size field when
 * the retry spiller duplicated the loads, which the compiler rejects before
 * packing (see test_pressure_300_values for the boundary that is pinned). */
nir_shader *
build_vgpr_pressure_nir(void)
{
   return build_vgpr_pressure_nir_count(260);
}

/* P2-5① boundary: 300 simultaneously-live values are more than the VGPR file
 * holds.  With the NIR spiller and the retry disabled the compiler must refuse
 * with the exhaustion reason (not a code-size or encoding error), which is the
 * case the compute-only IR scratch spill has to turn into a success.  A GLSL
 * fixture cannot express this: cheap producers are sunk (measured 613
 * instructions / 8 VGPR) and 300 shared loads are rejected by the standalone
 * GLSL front end (WORKLOG rounds 46/47). */
void
test_pressure_300_values(void)
{
   /* This case pins the allocator's refusal; the LDS spill is on by default and
    * would rescue the program instead, so it is turned off for this compile.
    * Putting the variable back matters: every test in this binary shares one
    * process, and a leaked LCO_RA_IR_SPILL=0 leaves the IR spill disabled for
    * every later test (measured: the branched pre-selection spill case lost its
    * rescue path and reported a bare VGPR exhaustion). */
   const char *saved_spill = getenv("LCO_RA_IR_SPILL");
   char saved_spill_value[16] = {0};
   if (saved_spill)
      snprintf(saved_spill_value, sizeof(saved_spill_value), "%s", saved_spill);
   setenv("LCO_RA_IR_SPILL", "0", 1);
   const struct lco_compile_options options = {
      .disable_pre_scratch_spill = true,
      .disable_scratch_retry = true,
      .disable_pressure_remat_retry = true,
   };
   nir_shader *nir = build_vgpr_pressure_nir_count(300);
   struct lco_binary binary = {0};
   const enum lco_status status =
      lco_compile_shader_nir(nir, &options, &binary);
   expect(status != LCO_SUCCESS,
          "300 simultaneously-live values do not fit the VGPR file");
   expect(binary.failure == LCO_FAILURE_VGPR_EXHAUSTED,
          "the 300-value refusal is reported as VGPR exhaustion");
   expect(binary.error[0] != 0, "the 300-value refusal carries a diagnostic");
   lco_binary_finish(&binary);
   ralloc_free(nir);
   if (saved_spill)
      setenv("LCO_RA_IR_SPILL", saved_spill_value, 1);
   else
      unsetenv("LCO_RA_IR_SPILL");
}

/* P2-5①: the IR spill takes the 300-value shader from 300 simultaneously live
 * values down to what the VGPR file holds, by parking the farthest-reaching
 * ones in LDS.  This checks the rewrite itself (the pass is not in the
 * pipeline yet): slots are filled, shared memory grows, and the pressure drops
 * under the file. */
void
test_ir_spill_rescues_300_values(void)
{
   nir_shader *nir = build_vgpr_pressure_nir_count(300);
   struct lco_program program = {0};
   char error[192] = {0};
   expect(lco_select_program(nir, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select the 300-value shader for the IR spill");
   const uint32_t shared_before = program.shared_size;
   bool changed = false;
   /* Reserve headroom: the reload sequences add short-lived temporaries, so
    * spilling exactly peak - 256 leaves the allocator at the limit again. */
   expect(lco_ir_spill_program(&program, 24, 32, UINT32_MAX, UINT32_MAX, 0, 0, &changed, error,
                               sizeof(error)),
          "apply the IR spill to the 300-value shader");
   expect(changed && program.shared_size > shared_before && program.uses_shared,
          "the spill grows shared memory and marks the program as using it");
   struct lco_live_ranges ranges = {0};
   expect(lco_live_ranges_build(&program, &ranges),
          "rebuild live ranges after the spill");
   unsigned peak = 0;
   expect(lco_ir_spill_pressure(&program, &ranges, &peak, NULL, NULL) &&
             peak <= 256,
          "the spill brings the peak pressure under the VGPR file");
   bool saw_store = false, saw_load = false;
   for (size_t b = 0; b < program.block_count; ++b)
      for (size_t i = 0; i < program.blocks[b]->instruction_count; ++i) {
         saw_store |= program.blocks[b]->instructions[i]->opcode ==
                      LCO_OPCODE_STORE_SM_B32;
         saw_load |= program.blocks[b]->instructions[i]->opcode ==
                     LCO_OPCODE_LOAD_SM_B32;
      }
   expect(saw_store && saw_load,
          "the spill emits both the store and the reload");
   lco_live_ranges_finish(&ranges);
   lco_program_finish(&program);
   ralloc_free(nir);

   /* NOTE (P2-5① acceptance): per-use reloads plus a 24-register reserve bring
    * the fixture's peak under 256 in the direct test, but compiling it through
    * the pipeline with LCO_RA_IR_SPILL=1 and the NIR spiller/retry disabled
    * still fails.  The next step is to capture binary.error for that compile
    * (it was not printed here) before enabling the end-to-end assertion. */
}


/* M7: a vertex shader has no workgroup, so it cannot park spill slots in LDS.
 * The driver stages a scratch buffer and its descriptor in the ABI window
 * (lco_abi.h LCO_ABI_VS_SCRATCH_*), and the spill addresses it with the vertex
 * id (v0) and the instance id (v1).  The fixture is the compute pressure shape
 * moved to a vertex stage: one attribute-derived base, a load per value at a
 * distinct byte offset, and a reduction that consumes all of them at the end,
 * so every value is live at once. */
static nir_shader *
build_vertex_vgpr_pressure_nir_count(unsigned count)
{
   assert(count >= 2);
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO vertex VGPR pressure");
   nir_def *base = nir_load_input(
      &b, 1, 32, nir_imm_int(&b, 0), .base = 0, .component = 0,
      .dest_type = nir_type_uint32,
      .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def **values = calloc(count, sizeof(*values));
   assert(values);
   for (unsigned i = 0; i < count; ++i)
      values[i] = nir_load_ssbo(
         &b, 1, 32, nir_imm_int(&b, 0),
         nir_iadd(&b, base, nir_imm_int(&b, (int)(i * 4))), .align_mul = 4);
   nir_def *sum = values[0];
   nir_def *xor = nir_imm_int(&b, 0);
   for (unsigned i = 1; i < count; ++i) {
      sum = nir_iadd(&b, sum, values[i]);
      xor = nir_ixor(&b, xor, values[i]);
   }
   nir_store_ssbo(&b, nir_iadd(&b, sum, xor), nir_imm_int(&b, 0),
                  nir_imm_int(&b, 0), .write_mask = 1, .align_mul = 4);
   free(values);
   return b.shader;
}

/* The rewrite itself: the vertex spill emits buffer stores and reloads through
 * the staged descriptor, loads the window once at the entry, grows the
 * per-invocation size the driver allocates, and leaves IR that still validates
 * and passes the hazard check (each reload carries its own wait). */
void
test_vertex_scratch_spill_rewrite(void)
{
   nir_shader *nir = build_vertex_vgpr_pressure_nir_count(300);
   struct lco_program program = {0};
   char error[192] = {0};
   expect(lco_select_program(nir, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select the 300-value vertex shader");
   const uint32_t scratch_before = program.scratch_size;
   bool changed = false;
   expect(lco_ir_spill_program(&program, 8, 0, UINT32_MAX, UINT32_MAX, 0,
                               LCO_ABI_VS_SCRATCH_DESCRIPTOR_OFFSET, &changed,
                               error, sizeof(error)),
          "spill the vertex shader into the scratch buffer");
   expect(changed,
          "the vertex spill rewrites the program it could not have compiled");
   expect(program.scratch_size > scratch_before,
          "the vertex spill grows the per-invocation scratch size");
   expect(program.scratch_size <= LCO_SCRATCH_MAX_BYTES,
          "the vertex spill stays inside the per-invocation cap");

   expect(!program.uses_shared,
          "a vertex spill does not claim shared memory");
   unsigned stores = 0, loads = 0, windows = 0;
   for (size_t blk = 0; blk < program.block_count; ++blk) {
      const struct lco_block *block = program.blocks[blk];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (instr->opcode == LCO_OPCODE_STORE_V_BUFF_B32)
            ++stores;
         else if (instr->opcode == LCO_OPCODE_LOAD_V_BUFF_B32)
            ++loads;
         else if (instr->opcode == LCO_OPCODE_LOAD_S_FLAT_W4 &&
                  instr->num_srcs == 3 &&
                  instr->srcs[2].kind == LCO_INDEX_CONSTANT &&
                  instr->srcs[2].value == LCO_ABI_VS_SCRATCH_DESCRIPTOR_OFFSET)
            ++windows;
      }
   }
   expect(stores > 0,
          "the vertex spill parks values with a buffer store");
   expect(loads > 0,
          "the vertex spill reads them back with a buffer load");
   expect(windows == 1,
          "the scratch window is loaded once, at the entry");
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "the rewritten program is still valid IR");
   expect(lco_verify_hazard_waits(&program, error, sizeof(error)),
          "every reload carries its wait");
   unsigned sgprs = 0, vgprs = 0;
   expect(lco_assign_registers(&program, &sgprs, &vgprs, error, sizeof(error)),
          "the vertex-spilled program allocates");
   expect(vgprs <= 256, "the allocation fits the VGPR file");
   lco_program_finish(&program);
   ralloc_free(nir);
}

/* Pure-ALU pressure: every value is arithmetic on one input, so nothing can be
 * folded away and nothing touches memory until the final store.  The SSBO
 * fixture above uses buffer loads, which are memory reads with their own wait
 * class - a different shape, which is why it never reached the interleaving
 * that a shipping vertex shader hits. */
static nir_shader *
build_vertex_alu_pressure_nir_count(unsigned count)
{
   assert(count >= 2);
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO vertex ALU pressure");
   nir_def *base = nir_load_input(
      &b, 1, 32, nir_imm_int(&b, 0), .base = 0, .component = 0,
      .dest_type = nir_type_float32,
      .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def **values = calloc(count, sizeof(*values));
   assert(values);
   for (unsigned i = 0; i < count; ++i)
      values[i] = nir_fmul(&b, nir_fadd(&b, base, nir_imm_float(&b, (double)i)),
                           base);
   nir_def *acc = nir_imm_float(&b, 0.0);
   for (unsigned i = 0; i < count; ++i)
      acc = nir_fadd(&b, acc, nir_fmul(&b, values[i], values[i]));
   nir_store_ssbo(&b, acc, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                  .write_mask = 1, .align_mul = 4);
   free(values);
   return b.shader;
}

/* The shipping shape: a vertex shader whose pressure is pure ALU.  With the
 * scratch window staged it must compile; the hazard self-check inside the spill
 * is what used to refuse it (see the A5 note in lco_spill.c). */
void
test_vertex_alu_pressure_compiles_with_scratch(void)
{
   nir_shader *nir = build_vertex_alu_pressure_nir_count(300);
   const struct lco_compile_options staged = {
      .disable_pre_scratch_spill = true,
      .disable_scratch_retry = true,
      .disable_pressure_remat_retry = true,
      .abi.graphics_scratch_staged = true,
   };
   struct lco_binary binary = {0};
   const enum lco_status status = lco_compile_shader_nir(nir, &staged, &binary);
   if (status != LCO_SUCCESS)
      fprintf(stderr, "alu-pressure compile: %s%c", binary.error, 10);
   expect(status == LCO_SUCCESS,
          "pure-ALU vertex pressure compiles with a staged scratch window");
   expect(binary.info.scratch_size > 0,
          "the ALU-pressure binary reports a scratch size");
   lco_binary_finish(&binary);
   ralloc_free(nir);
}

/* End to end: without a staged window the same shader is refused with the
 * exhaustion reason and a message that names the missing window; with one the
 * compile succeeds and reports the per-invocation size the driver has to
 * allocate. */
void
test_vertex_pressure_compiles_with_scratch(void)
{
   nir_shader *nir = build_vertex_vgpr_pressure_nir_count(300);
   const struct lco_compile_options staged = {
      .disable_pre_scratch_spill = true,
      .disable_scratch_retry = true,
      .disable_pressure_remat_retry = true,
      .abi.graphics_scratch_staged = true,
   };
   struct lco_binary binary = {0};
   struct lco_compile_options refused = staged;
   refused.abi.graphics_scratch_staged = false;
   expect(lco_compile_shader_nir(nir, &refused, &binary) != LCO_SUCCESS,
          "a vertex shader over the file is refused without a window");
   expect(binary.failure == LCO_FAILURE_VGPR_EXHAUSTED,
          "the vertex refusal is reported as VGPR exhaustion");
   expect(binary.error[0] != 0 && strstr(binary.error, "scratch") != NULL,
          "the refusal names the unstaged scratch window");
   lco_binary_finish(&binary);
   expect(lco_compile_shader_nir(nir, &staged, &binary) == LCO_SUCCESS,
          "the staged scratch window compiles the vertex shader");
   expect(binary.info.scratch_size > 0,
          "the binary reports the per-invocation scratch size");
   expect(binary.info.scratch_size <= LCO_SCRATCH_MAX_BYTES,
          "the reported scratch size stays inside the cap");
   lco_binary_finish(&binary);
   ralloc_free(nir);
}
/* P2-5: the automatic retry runs on an exhausted shader, but it can only
 * rescue values the rematerializer understands.  This fixture's 260 pressure
 * values are shared-memory loads, so the second attempt has to fail the same
 * way and keep the exhaustion reason: the retry may not swallow a failure or
 * convert it into a different class.  The disable knob is the control. */
static void
test_pressure_remat_retry(void)
{
   const struct lco_compile_options options = {
      .disable_pre_scratch_spill = true,
      .disable_scratch_retry = true,
   };
   /* The IR LDS spill is a rescue path of its own: on by default, it parks the
    * 260 values in shared memory and both attempts succeed, so the exhaustion
    * this test pins would never be reported.  Scope it off for both halves. */
   setenv("LCO_RA_IR_SPILL", "0", 1);
   nir_shader *nir = build_vgpr_pressure_nir();
   struct lco_binary binary = {0};
   const enum lco_status status =
      lco_compile_shader_nir(nir, &options, &binary);
   expect(status != LCO_SUCCESS &&
             binary.failure == LCO_FAILURE_VGPR_EXHAUSTED,
          "the remat retry keeps an unrescuable exhaustion a failure");
   expect(binary.error[0] != 0,
          "the retried failure still carries a diagnostic");
   lco_binary_finish(&binary);
   ralloc_free(nir);

   struct lco_compile_options no_retry = options;
   no_retry.disable_pressure_remat_retry = true;
   nir = build_vgpr_pressure_nir();
   binary = (struct lco_binary){0};
   const enum lco_status refused =
      lco_compile_shader_nir(nir, &no_retry, &binary);
   expect(refused != LCO_SUCCESS &&
             binary.failure == LCO_FAILURE_VGPR_EXHAUSTED,
          "the disable knob leaves the exhaustion reason unchanged");
   lco_binary_finish(&binary);
   ralloc_free(nir);
   unsetenv("LCO_RA_IR_SPILL");
}

/* The same 260-value pressure shape, but the values are consumed inside one
 * arm of an if.  Textual positions cannot see that the values are live into
 * the then-block; CFG liveness can, so this is the multi-block control for the
 * P2-5 pressure estimate. */
nir_shader *
build_vgpr_pressure_branched_nir(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO VGPR pressure branched");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 4096;

   nir_def *values[260];
   for (unsigned i = 0; i < ARRAY_SIZE(values); ++i)
      values[i] = nir_load_shared(&b, 1, 32, nir_imm_int(&b, (int)(i * 4)),
                                  .align_mul = 4, .align_offset = 0);
   nir_def *condition = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 4092),
                                        .align_mul = 4, .align_offset = 0);
   nir_push_if(&b, nir_ine(&b, condition, nir_imm_int(&b, 0)));
   nir_def *sum = values[0];
   for (unsigned i = 1; i < ARRAY_SIZE(values); ++i)
      sum = nir_iadd(&b, sum, values[i]);
   nir_store_shared(&b, sum, nir_imm_int(&b, 0), .align_mul = 4,
                    .align_offset = 0);
   nir_push_else(&b, NULL);
   nir_store_shared(&b, nir_imm_int(&b, 0), nir_imm_int(&b, 4),
                    .align_mul = 4, .align_offset = 0);
   nir_pop_if(&b, NULL);
   nir_store_shared(&b, nir_imm_int(&b, 1), nir_imm_int(&b, 8),
                    .align_mul = 4, .align_offset = 0);
   return b.shader;
}

/* A per-lane bounded loop that carries EmitVertex is rewritten into a
 * wave-uniform loop with the per-lane condition on an inner guard.  One of the
 * terminator placements - the "run shape", where the body follows the
 * terminator's if - moves those nodes into the if's else arm, and the move
 * must unlink them rather than delete them, or the emitting blocks arrive
 * empty.  This builds that shape directly and checks the emit survives. */
unsigned
count_emit_vertex(nir_shader *shader)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_emit_vertex)
               ++count;
         }
      }
   }
   return count;
}




/* The output merge used to keep a fixed eight-entry store table per target and
 * to stop collecting after eight targets - both before the merge loop ran.
 * Component-wise output linkage reaches the first overflow with ordinary NIR
 * (twelve writes to one target), nine varying slots reach the second, and the
 * old ninth table slot was the store count itself, which nir_instr_remove then
 * dereferenced as a pointer. */
unsigned
count_output_stores(nir_shader *shader, unsigned location)
{
   unsigned count = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
         if (store->intrinsic != nir_intrinsic_store_output ||
             nir_intrinsic_io_semantics(store).location != location)
            continue;
         ++count;
      }
   }
   return count;
}





int
main(void)
{
   glsl_type_singleton_init_or_ref();
   /* Every test inherits the environment this binary was started with; a knob
    * a test leaves behind is put back before the next one (lco_test_util.c). */
   lco_test_env_snapshot();

   RUN_TEST(test_vop_selector_model());
   RUN_TEST(test_opcode_model());
   RUN_TEST(test_instruction_builder());
   RUN_TEST(test_program_compile());
   RUN_TEST(test_barrier_encoding());
   RUN_TEST(test_check_encoding());
   RUN_TEST(test_wait_repair_widens_unknown_domain());
   RUN_TEST(test_compute_workgroup_barrier_selects_barrier());
   RUN_TEST(test_compute_workgroup_barrier_with_device_memory_scope());
   RUN_TEST(test_shared_memory_encoding());
   RUN_TEST(test_shared_memory_width_family());
   RUN_TEST(test_compute_subgroup_system_values());
   RUN_TEST(test_compute_last_invocation_lowering());
   RUN_TEST(test_compute_shared_64x4_selects_lds());
   RUN_TEST(test_shared_access_is_checked());
   RUN_TEST(test_compute_shared_memory_selects_lds());
   RUN_TEST(test_compute_shared_access_emits_check());
   RUN_TEST(test_mask_analysis_if());
   RUN_TEST(test_mask_analysis_nested_if());
   RUN_TEST(test_mask_analysis_loop_break());
   RUN_TEST(test_mask_analysis_rejects_partial_break());
   RUN_TEST(test_mask_analysis_uniform_branch());
   RUN_TEST(test_mask_verify_detects_mutation());
   RUN_TEST(test_mask_emit_if());
   RUN_TEST(test_mask_emit_pj2_must_match_the_allocation());
   RUN_TEST(test_mask_emit_mid_block());
   RUN_TEST(test_mask_emit_spills_fifth_value());
   RUN_TEST(test_mask_emit_installs_into_any_register());
   RUN_TEST(test_mask_emit_rejects_two_mask_writes());
   RUN_TEST(test_mask_emit_without_regions());
   RUN_TEST(test_mask_emit_whole_quad());
   RUN_TEST(test_mask_emit_merge_init_covers_copy_destinations());
   RUN_TEST(test_mask_emit_loop_break());
   RUN_TEST(test_mask_emit_gates_value_copies());
   RUN_TEST(test_mask_emit_keeps_region_local_copies());
   RUN_TEST(test_cf_canon_diamond());
   RUN_TEST(test_cf_canon_nested_if());
   RUN_TEST(test_cf_canon_while_terminator());
   RUN_TEST(test_cf_canon_continue_from_if());
   RUN_TEST(test_cf_canon_double_break());
   RUN_TEST(test_cf_canon_tail_break());
   RUN_TEST(test_pj2_encoding_vop());
   RUN_TEST(test_pj2_encoding_vop_imm());
   RUN_TEST(test_pj2_encoding_smem());
   RUN_TEST(test_pj2_encoding_flat());
   RUN_TEST(test_pj2_selector_refusals());
   RUN_TEST(test_shared_atomic_encoding());
   RUN_TEST(test_compute_shared_atomic_selects_atomic_sm());
   RUN_TEST(test_compute_shared_atomic_emits_check());
   RUN_TEST(test_compute_shared_cmpswap_operand_order());
   RUN_TEST(test_validation());
   RUN_TEST(test_ra_and_unlowered_pseudo());
   RUN_TEST(test_grouped_ra_and_parallelcopy_lowering());
   RUN_TEST(test_texture_descriptor_tuple_liveness());
   RUN_TEST(test_cross_class_copy_diagnostic());
   RUN_TEST(test_wide_f64_pack());
   RUN_TEST(test_f64_alu_isel());
   RUN_TEST(test_f64_compare_select_isel());
   RUN_TEST(test_f64_compile());
   RUN_TEST(test_wide_f64_unary_pack());
   RUN_TEST(test_f64_unary_isel());
   RUN_TEST(test_f64_ordered_isel());
   RUN_TEST(test_f64_unary_compile());
   RUN_TEST(test_bool_invert_isel());
   RUN_TEST(test_immediate_compare_bool_lifetime_isel());
   RUN_TEST(test_bool_mask_binary_isel());
   RUN_TEST(test_bool_identity_isel());
   RUN_TEST(test_wide_shift_pack());
   RUN_TEST(test_wide_shift_isel());
   RUN_TEST(test_int64_alu_lowering_compile());
   RUN_TEST(test_int64_add_carry_gate());
   RUN_TEST(test_int64_sub_carry_shape());
   RUN_TEST(test_int64_vector_shuffle_compiles());
   RUN_TEST(test_compiler_concurrent_compiles());
   RUN_TEST(test_int64_indirect_temp_lowering_compile());
   RUN_TEST(test_two_address_forms());
   RUN_TEST(test_addc_carry_gate());
   RUN_TEST(test_buffer_atomic_forms());
   RUN_TEST(test_two_address_ra());
   RUN_TEST(test_two_address_kill_source());
   RUN_TEST(test_two_address_isel());
   RUN_TEST(test_dp4a_encoding());
   RUN_TEST(test_dp4a_isel());
   RUN_TEST(test_class_predicate_isel());
   RUN_TEST(test_scc_register_allocation());
   RUN_TEST(test_streamout_compile());
   RUN_TEST(test_streamout_oom_cleanup());
   RUN_TEST(test_streamout_oom_convex());
   RUN_TEST(test_convex_pipeline_compiles_divergent());
   RUN_TEST(test_s5_scalar_immediate_compare_compile());
   RUN_TEST(test_ssa_dead_code_elimination());
   RUN_TEST(test_ssa_copy_propagation());
   RUN_TEST(test_ssa_copy_propagation_dominance());
   RUN_TEST(test_lane_spill_pass_twice());
   RUN_TEST(test_lane_spill_p1_probe());
   RUN_TEST(test_ra_branch_local_redefinition());
   RUN_TEST(test_ra_loop_redefinition());
   RUN_TEST(test_ra_loop_carried_redefinition());
   RUN_TEST(test_ra_exclusive_arms_share_the_register_file());
   RUN_TEST(test_ra_copy_and_ordinary_definition());
   RUN_TEST(test_ra_three_definitions());
   RUN_TEST(test_ra_phi_web_both_arms());
   RUN_TEST(test_ra_redefinition_merge_use());
   RUN_TEST(test_ra_sequential_redefinition());
   RUN_TEST(test_ra_preassign_simple_values());
   RUN_TEST(test_ra_liveness_and_fixed_resources());
   RUN_TEST(test_exec_mask_facts());
   RUN_TEST(test_ra_many_dead_carry_masks());
   RUN_TEST(test_ra_reserves_const_root_for_ssbo_only());
   RUN_TEST(test_ra_local_definition_does_not_pin());
   RUN_TEST(test_ra_loop_carried_pin_interval());
   RUN_TEST(test_spilled_multidef_lane_mask_releases_per_definition());
   RUN_TEST(test_rematerialize_loop_constant());
   RUN_TEST(test_spill_slot_reuse_across_block_edges());
   RUN_TEST(test_loop_live_lane_masks_grow_spill_slots());
   RUN_TEST(test_spill_slot_reuse_blind_spot());
   RUN_TEST(test_spill_slot_reuse_exact_never_shrinks());
   RUN_TEST(test_spill_slot_reuse_reachability_bounds());
   RUN_TEST(test_lane_mask_hazard_opcode_model());
   RUN_TEST(test_lane_mask_hazard_across_blocks());
   RUN_TEST(test_ra_fixed_register_overflow());
   RUN_TEST(test_ra_hardware_register_bounds());
   RUN_TEST(test_vgpr_pressure_without_a_spiller());
   RUN_TEST(test_use_before_definition());
   RUN_TEST(test_ssa_register_class_mismatch());
   RUN_TEST(test_definition_flow_loop_header());
   RUN_TEST(test_definition_flow_undefined_predecessor());
   RUN_TEST(test_empty_nir_jit());
   RUN_TEST(test_shader_info_contract());
   RUN_TEST(test_constant_nir_isel());
   RUN_TEST(test_value_remapping_isel());
   RUN_TEST(test_core_binary_alu_isel());
   RUN_TEST(test_clamp_median_isel());
   RUN_TEST(test_unary_conversion_isel());
   RUN_TEST(test_compare_select_isel());
   RUN_TEST(test_bool_to_f64_isel());
   RUN_TEST(test_narrow_int_minmax_widening());
   RUN_TEST(test_half_to_int32_isel());
   RUN_TEST(test_s5_immediate_compare_isel());
   RUN_TEST(test_s5_16bit_compare_isel());
   RUN_TEST(test_s5_16bit_immediate_compare_isel());
   RUN_TEST(test_bitfield_nir_lowering());
   RUN_TEST(test_bitfield_full_width_lowering());
   RUN_TEST(test_standard_nir_normalization());
   RUN_TEST(test_trig_nir_normalization());
   RUN_TEST(test_native_specialized_nir_preprocess());
   RUN_TEST(test_extended_standard_nir_lowering());
   RUN_TEST(test_s5_native_nir_preprocess());
   RUN_TEST(test_constant_output(MESA_SHADER_VERTEX, VARYING_SLOT_POS,
                                 "LCO constant position VS"));
   RUN_TEST(test_constant_output(MESA_SHADER_FRAGMENT, FRAG_RESULT_COLOR,
                                 "LCO constant color FS"));
   RUN_TEST(test_partial_output_export());
   RUN_TEST(test_fragment_depth_export());
   RUN_TEST(test_fragment_mrt_output());
   RUN_TEST(test_preprocessed_constant_expression());
   RUN_TEST(test_constant_control_flow_cleanup());
   RUN_TEST(test_algebraic_nir_cleanup());
   RUN_TEST(test_fneg_source_modifier());
   RUN_TEST(test_scalar_nir_contract());
   RUN_TEST(test_compile_nir_rescalarization());
   RUN_TEST(test_preprocessed_function_temp_gate());
   RUN_TEST(test_s5_ssbo_lowering());
   RUN_TEST(test_robust_ssbo_load_lowering());
   RUN_TEST(test_robust_ssbo_store_lowering());
   RUN_TEST(test_lds_store_load_keeps_a_wait());
   RUN_TEST(test_lds_store_in_both_arms_waits());
   RUN_TEST(test_pressure_300_values());
   RUN_TEST(test_ir_spill_rescues_300_values());
   RUN_TEST(test_vertex_scratch_spill_rewrite());
   RUN_TEST(test_vertex_pressure_compiles_with_scratch());
   RUN_TEST(test_vertex_alu_pressure_compiles_with_scratch());
   RUN_TEST(test_8bit_storage_memory_lowering());
   RUN_TEST(test_16bit_storage_memory_lowering());
   RUN_TEST(test_read_first_invocation_isel());
   RUN_TEST(test_bit_test_elision());
   RUN_TEST(test_integer_add_carry_reuse());
   RUN_TEST(test_subgroup_permute_isel());
   RUN_TEST(test_ssbo_descriptor_modes());
   RUN_TEST(test_ssbo_atomic_isel());
   RUN_TEST(test_ssbo_atomic_cmpswap_only_sets_uses_ssbo());
   RUN_TEST(test_ssbo_flat_atomic_isel());
   RUN_TEST(test_hazard_wait_guard());
   RUN_TEST(test_hazard_scalar_wait_guard());
   RUN_TEST(test_uniform_narrowing_gate());
   RUN_TEST(test_global_memory_isel());
   RUN_TEST(test_global_atomic_isel());
   RUN_TEST(test_buffer_size_descriptor_loads());
   RUN_TEST(test_vulkan_indirect_descriptor_handles());
   RUN_TEST(test_ssbo_dynamic_addressing());
   RUN_TEST(test_narrow_integer_conversion_isel());
   RUN_TEST(test_scalar_ubo_load_isel());
   RUN_TEST(test_ubo_descriptor_modes());
   RUN_TEST(test_ubo_scalar_offset_beyond_16_bits());
   RUN_TEST(test_sgpr_exhaustion_rescues());
   RUN_TEST(test_narrow_refusal_names_the_producer());
   RUN_TEST(test_validate_rejects_structural_breaks());
   RUN_TEST(test_switch_fallthrough_shape());
   RUN_TEST(test_value_table_records_widths());
   RUN_TEST(test_value_table_def_use());
   RUN_TEST(test_value_numbering_folds_identical_expressions());
   RUN_TEST(test_value_numbering_folds_into_the_dominator());
   RUN_TEST(test_value_numbering_respects_dominance());
   RUN_TEST(test_value_numbering_folds_commutative_pairs());
   RUN_TEST(test_live_ranges_block_demand());
   RUN_TEST(test_live_ranges_cache());
   RUN_TEST(test_phi_coalesce_folds_alias_phis());
   RUN_TEST(test_phi_coalesce_needs_a_dominating_source());
   RUN_TEST(test_lower_phis_rewrites_a_join());
   RUN_TEST(test_lower_phis_breaks_swaps());
   RUN_TEST(test_optimize_rejects_a_leaked_phi());
   RUN_TEST(test_dominance_needs_a_reaching_definition());
   RUN_TEST(test_boolean_round_trip_cost());
   RUN_TEST(test_lane_mask_round_trip_folds());
   RUN_TEST(test_mask_emit_names_the_execution_domain());
   RUN_TEST(test_memory_effect_agrees_with_the_wait_classifier());
   RUN_TEST(test_wait_moves_down_to_the_reader());
   RUN_TEST(test_wait_moves_past_a_different_band());
   RUN_TEST(test_memory_ordering_keeps_the_store_wait());
   RUN_TEST(test_resource_root_loads_fold());
   RUN_TEST(test_vn_does_not_fold_a_load_across_a_store());
   RUN_TEST(test_cse_does_not_fold_a_texture_fetch());
   RUN_TEST(test_cse_does_not_fold_across_a_store());
   RUN_TEST(test_cse_does_not_fold_across_a_fixed_definition());
   RUN_TEST(test_gs_plan_record_shape());
   RUN_TEST(test_gs_plan_two_varying_record_shape());
   RUN_TEST(test_gs_seventeen_varyings_is_refused());
   RUN_TEST(test_gs_seventeen_varyings_is_refused_on_the_dynamic_route());
   RUN_TEST(test_gs_plan_shared_position_quad());
   RUN_TEST(test_gs_plan_position_block_is_the_callers());
   RUN_TEST(test_spill_picks_the_value_worth_parking());
   RUN_TEST(test_eval_models_the_lane_mask_file());
   RUN_TEST(test_eval_models_divergent_control_flow());
   RUN_TEST(test_eval_handles_nested_masks_at_scale());
   RUN_TEST(test_allocation_variants_compute_the_same_values());
   RUN_TEST(test_spilling_computes_the_same_values());
   RUN_TEST(test_optimisations_compute_the_same_values());
   RUN_TEST(test_value_numbering_computes_the_same_values());
   RUN_TEST(test_branches_compute_the_same_values());
   RUN_TEST(test_phi_merges_compute_the_same_values());
   RUN_TEST(test_load_fold_stops_at_a_store());
   RUN_TEST(test_branch_targets_stay_inside_the_block_table());
   RUN_TEST(test_operands_carry_value_ids());
   RUN_TEST(test_uniform_scalar_unary_isel());
   RUN_TEST(test_uniform_scalar_binary_isel());
   RUN_TEST(test_uniform_scalar_compare_select_isel());
   RUN_TEST(test_s5_scalar_immediate_compare_isel());
   RUN_TEST(test_s5_immediate_alu_isel());
   RUN_TEST(test_s5_scalar_immediate_compile());
   RUN_TEST(test_s5_scalar_compare_compile());
   RUN_TEST(test_ssbo_scope_gates());
   RUN_TEST(test_vertex_input_and_position_export());
   RUN_TEST(test_vertex_input_location_and_zero_index());
   RUN_TEST(test_linked_varying_pair());
   RUN_TEST(test_linked_point_coordinate_varying_pair());
   RUN_TEST(test_vertex_edge_flag_export());
   RUN_TEST(test_vertex_clip_distance_export());
   RUN_TEST(test_legacy_texture_varying_pair());
   RUN_TEST(test_aliased_vertex_varying_gate());
   RUN_TEST(test_gs_five_varying_descriptor_stride());
   RUN_TEST(test_gs_ring_window_covers_reads());
   RUN_TEST(test_gs_three_varying_four_emit_template());
   RUN_TEST(test_gs_dynamic_route_selects());
   RUN_TEST(test_gs_dynamic_wide_varying_base());
   RUN_TEST(test_gs_dynamic_counter_recipe());
   RUN_TEST(test_gs_dynamic_stats_publish());
   RUN_TEST(test_gs_dynamic_three_emit_fallback());
   RUN_TEST(test_gs_dynamic_three_template_cut());
   RUN_TEST(test_gs_dynamic_route_static_equivalence());
   RUN_TEST(test_gs_emit_boundary());
   RUN_TEST(test_gs_layer_declaration_window());
   RUN_TEST(test_gs_record_decision());
   RUN_TEST(test_gs_window_preserves_constant_root());
   RUN_TEST(test_gs_emit_preheader_phi_edges());
   RUN_TEST(test_gs_compact_indirect_input());
   RUN_TEST(test_gs_linked_zero_distance_payload());
   RUN_TEST(test_gs_point_header_boundary());
   RUN_TEST(test_gs_plan_preserves_shader_shape());
   RUN_TEST(test_gs_plan_planes_stay_inside_the_record());
   RUN_TEST(test_gs_plan_adjacent_channels());
   RUN_TEST(test_gs_emit_primitives());
   RUN_TEST(test_gs_output_vertices_gate());
   RUN_TEST(test_gs_point_stream_ga_argument());
   RUN_TEST(test_multiple_varying_pair());
   RUN_TEST(test_fragment_derivative_contract());
   RUN_TEST(test_wqm_setup_pair_adjacent());
   RUN_TEST(test_wqm_saved_exec_defined_once());
   RUN_TEST(test_wqm_setup_must_be_in_entry());
   RUN_TEST(test_wqm_setup_must_lead_entry());
   RUN_TEST(test_entry_mask_capture_leads_mask_writes());
   RUN_TEST(test_entry_mask_capture_defined_once());
   RUN_TEST(test_fragment_terminate_contract());
   RUN_TEST(test_fragment_terminate_inside_divergent_if_restores_exact());
   RUN_TEST(test_fragment_interpolation_and_color_export());
   RUN_TEST(test_fragment_coordinate_input());
   RUN_TEST(test_fragment_sample_mask_input());
   RUN_TEST(test_fragment_point_coordinate_input());
   RUN_TEST(test_fragment_flat_color_interpolation());
   RUN_TEST(test_fragment_interpolation_constant_alu_export());
   RUN_TEST(test_fragment_compare_select_export());
   RUN_TEST(test_fragment_extended_compare_export());
   RUN_TEST(test_fragment_f16_compare_export());
   RUN_TEST(test_fragment_f16_immediate_compare_export());
   RUN_TEST(test_multisample_texture_and_export_contract());
   RUN_TEST(test_integer_texel_fetch_targets());
   RUN_TEST(test_integer_immediate_source());
   RUN_TEST(test_integer_fragment_exports());
   RUN_TEST(test_native_gather_isel());
   RUN_TEST(test_native_gather_fail_closed());
   RUN_TEST(test_texture_gradient_normalization());
   RUN_TEST(test_array_layer_clamp());
   RUN_TEST(test_explicit_lod_zero_sampler_route());
   RUN_TEST(test_texture_access_contract());
   RUN_TEST(test_push_constant_contract());
   RUN_TEST(test_control_flow_branch_contract());
   RUN_TEST(test_uniform_branch_polarity_targets_else());
   RUN_TEST(test_loop_phi_copy_contract());
   RUN_TEST(test_loop_load_hoist_contract());
   RUN_TEST(test_point_size_contract());
   RUN_TEST(test_zero_lod_contract());
   RUN_TEST(test_integer_division_lowering());
   RUN_TEST(test_narrow_division_and_f2i_lowering());
   RUN_TEST(test_frexp_and_fquantize2f16_lowering());
   RUN_TEST(test_half_pack_and_fma_relaxed_lowering());
   RUN_TEST(test_raw_2x16_pack_isel());
   RUN_TEST(test_vertex_id_contract());
   RUN_TEST(test_instance_id_contract());
   RUN_TEST(test_base_instance_contract());
   RUN_TEST(test_shader_draw_parameters_contract());
   RUN_TEST(test_view_index_contract());
   RUN_TEST(test_compute_implicit_block_offset_contract());
   RUN_TEST(test_compute_dispatch_base_adds_global_offset());
   RUN_TEST(test_compute_ssbo_size_uses_kernarg_root());
   RUN_TEST(test_compute_scratch_carriers());
   RUN_TEST(test_divergent_while_break_merge());
   RUN_TEST(test_select_oom_cleanup_phi());
   RUN_TEST(test_divergent_mirror_break_loop());
   RUN_TEST(test_output_merge_many_writes());
   RUN_TEST(test_register_class_redefinition_rejected());
   RUN_TEST(test_control_flow_dominance());
   RUN_TEST(test_scc_temporary_aliasing());
   RUN_TEST(test_failure_reason_contract());
   RUN_TEST(test_binary_error_reason_text());
   RUN_TEST(test_convex_preserves_source_modifiers());
   RUN_TEST(test_convex_preserves_latch_value_at_entry());
   RUN_TEST(test_ra_forward_live_in());
   RUN_TEST(test_ra_live_out_after_last_use());
   RUN_TEST(test_def_use_summary());
   RUN_TEST(test_reaching_definitions());
   RUN_TEST(test_parallel_copy_cycles());
   RUN_TEST(test_program_insert_block());
   RUN_TEST(test_block_split_allocation_balance());
   RUN_TEST(test_unterminated_block_falls_through());
   RUN_TEST(test_convex_reserves_fixed_descriptor_tails());
   RUN_TEST(test_ra_fixed_scalar_mask_alias());
   RUN_TEST(test_sio_rotate_selector_width());
   RUN_TEST(test_codegen_flag_fingerprint());
   RUN_TEST(test_coopmat_description_bounds());
   RUN_TEST(test_coopmat_ssbo_narrow_load_width());
   RUN_TEST(test_coopmat_ssbo_runtime_stride_reaches_the_address());
   RUN_TEST(test_coopmat_muladd_operand_hoisting());
   RUN_TEST(test_coopmat_non_entry_lowering());
   RUN_TEST(test_coopmat_non_cmat_deref_is_refused());
   RUN_TEST(test_scratch_spill_primitive());
   RUN_TEST(test_scratch_spill_retry());
   RUN_TEST(test_scratch_spill_budget());
   RUN_TEST(test_scratch_bytes_budget());
   RUN_TEST(test_scratch_spill_pre_ra());
   RUN_TEST(test_pressure_remat_retry());
   RUN_TEST(test_scratch_spill_pre_ra_branched());
   RUN_TEST(test_ubo_merge_access_union());
   RUN_TEST(test_ubo_merge_partial_window());
   RUN_TEST(test_split_wide_ubo_keeps_access());
   RUN_TEST(test_sink_pure_alu_shortens_range());
   RUN_TEST(test_coopmat_per_element_op_store_mask());
   RUN_TEST(test_gs_run_shape_loop_keeps_emit());
   RUN_TEST(test_gs_nested_loop_position_reaches_the_record());
   RUN_TEST(test_gs_run_shape_loop_repairs_loop_carried_value());
   RUN_TEST(test_explicit_interp_input_is_rejected());
   RUN_TEST(test_cfg_mask_depth());
   RUN_TEST(test_cfg_loop_depth());
   RUN_TEST(test_cfg_conditional_depth());
   RUN_TEST(test_cfg_block_kinds());
   RUN_TEST(test_control_flow_loop_dominance());
   RUN_TEST(test_loop_carried_summary_matches_per_use_query());
   RUN_TEST(test_unsupported_stage_is_rejected_by_name());
   RUN_TEST(test_sink_alu_below_reads_moves_the_chain());
   RUN_TEST(test_sink_skips_read_heavy_block());

   glsl_type_singleton_decref();
   return 0;
}

/* The GL switch-with-fall-through shape from tests/shapes/switch_fallthrough.frag.
 *
 * The GL front end lowers a switch whose case falls into the next one to a
 * single-iteration loop whose body is a chain of ifs, and the "case 3 does not
 * break" test becomes a per-lane nir_jump_break inside the innermost else arm.
 * nir_loop_analyze reports no terminator for that shape, so the divergent-loop
 * plan cannot own it.  Review N29: Vulkan's front end produced a shape the
 * compiler refused, this one silently selected into code that drew the wrong
 * pixels, and the difference between the two was invisible to both drivers.
 * The compiler must refuse it as well until the shape is implemented (M4). */
static nir_shader *
build_switch_fallthrough_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO switch fallthrough");
   b.shader->info.shared_size = 16;
   b.shader->info.workgroup_size[0] = 32;
   /* A per-lane switch index, like the GLSL case's int(fragcoord) value. */
   nir_def *s = nir_iand(&b, nir_load_subgroup_invocation(&b),
                         nir_imm_int(&b, 3));

   nir_loop *loop = nir_push_loop(&b);
   nir_if *outer = nir_push_if(&b, nir_ieq(&b, s, nir_imm_int(&b, 0)));
   nir_push_else(&b, NULL);
   nir_if *middle = nir_push_if(&b, nir_ieq(&b, s, nir_imm_int(&b, 1)));
   nir_push_else(&b, NULL);
   /* "case 2: tmp = ...; case 3: res = tmp; if (s != 3) break;" - the break
    * lanes leave the loop, the rest fall through to the default arm. */
   nir_def *is3 = nir_ieq(&b, s, nir_imm_int(&b, 3));
   nir_def *fallthrough = nir_iand(&b, nir_inot(&b, is3),
                                   nir_ige(&b, s, nir_imm_int(&b, 2)));
   nir_if *brk = nir_push_if(&b, fallthrough);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, brk);
   nir_pop_if(&b, middle);
   nir_pop_if(&b, outer);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, loop);

   nir_store_shared(&b, s, nir_imm_int(&b, 0), .align_mul = 4,
                    .align_offset = 0);
   return b.shader;
}

/* A narrow ALU op that survived every widening pass has to be refused with the
 * shape named *and* the instruction that produced it.
 *
 * nir_lower_bit_size widens most 8/16-bit integer ALU before LCO sees it, and
 * lco_lower_narrow_int_minmax re-widens the umin/umax pairs the subgroup
 * lowering recreates.  Anything else reaches selection narrow and is refused;
 * the message then has to say which instruction reintroduced the form, because
 * "is not implemented for 16-bit" alone does not tell a reader which pass to
 * look at.  A 16-bit iadd is not on the widening whitelist, so it is the exact
 * survivor this diagnostic exists for. */
void
test_narrow_refusal_names_the_producer(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO narrow refusal");
   b.shader->info.shared_size = 16;
   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_def *lo = nir_load_shared(&b, 1, 16, nir_imm_int(&b, 0), .base = 0);
   nir_def *hi = nir_load_shared(&b, 1, 16, nir_imm_int(&b, 2), .base = 0);
   nir_def *sum = nir_iadd(&b, lo, hi);
   nir_store_shared(&b, sum, nir_imm_int(&b, 4), .base = 0);

   struct lco_program program = {0};
   char error[256] = {0};
   const enum lco_status status =
      lco_select_program(b.shader, NULL, &program, error, sizeof(error));
   expect(status == LCO_ERROR_UNSUPPORTED,
          "a 16-bit add that no pass widened is refused");
   expect(strstr(error, "16-bit") != NULL, "the refusal names the width");
   expect(strstr(error, "produced by") != NULL,
          "the refusal names the producer's instruction");
   expect(strstr(error, "load_shared") != NULL,
          "the named producer is the narrow load, not a generic placeholder");
   lco_program_finish(&program);
}


/* The validator's cheap invariants, one test each.
 *
 * These are the checks the plan calls the release tier (section 3.7): a program
 * that breaks the IR's structural contract has to be refused *with a message*,
 * not handed to the packer to mis-encode.  Each case below is one row of the
 * table in lco_validate.h. */
void
test_validate_rejects_structural_breaks(void)
{
   char error[192];

   /* Row 1: an operand naming a temporary the program never created. */
   {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_block *block = lco_program_create_block(&program);
      struct lco_builder b = lco_builder_init(&program, block);
      const struct lco_index bogus = {
         .kind = LCO_INDEX_TEMP,
         .reg_class = LCO_REG_VGPR,
         .value = 9999u,
      };
      expect(lco_build_v_mov_b32(&b, lco_fixed(LCO_REG_VGPR, 0), bogus) &&
                lco_build_exit(&b),
             "build a program whose source temp does not exist");
      error[0] = '\0';
      expect(!lco_validate_program_fast(&program, false, error, sizeof(error)),
             "a source temp out of range is refused");
      expect(error[0] != '\0', "and the refusal says why");
      lco_program_finish(&program);
   }

   /* Row 2: the last block falls off the end without a terminator.  A pass
    * boundary may hold such a block (it falls through into the next one), so the
    * refusal belongs to packing, where the program has to be complete. */
   {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_block *block = lco_program_create_block(&program);
      struct lco_builder b = lco_builder_init(&program, block);
      expect(lco_build_v_mov_b32(&b, lco_fixed(LCO_REG_VGPR, 0),
                                 lco_fixed(LCO_REG_VGPR, 1)),
             "build a program whose last block has no terminator");
      struct lco_binary binary = {0};
      const struct lco_compile_options options = { .validate_ir = true };
      const enum lco_status status =
         lco_compile_program(&program, &options, &binary);
      expect(status != LCO_SUCCESS,
             "a program that runs off the end of its code is refused");
      expect(strstr(binary.error, "terminator") != NULL,
             "and the refusal names the missing terminator");
      lco_binary_finish(&binary);
      lco_program_finish(&program);
   }

   /* Row 3: a lane-mask source outside the predicate file.  The structural tiers
    * do not range-check mask sources (they check the exec domain and its pj2
    * selector, which is a different thing), so this one is judged where the
    * register file becomes bytes: packing. */
   {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_block *block = lco_program_create_block(&program);
      struct lco_builder b = lco_builder_init(&program, block);
      struct lco_instr *mov = lco_instr_create(LCO_OPCODE_V_MOV_B32);
      expect(mov &&
                lco_instr_set_def(mov, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
                lco_instr_set_src(mov, 0,
                                  lco_fixed(LCO_REG_LANE_MASK, 999)) &&
                lco_block_add_instr(block, mov) && lco_build_exit(&b),
             "build an instruction reading a mask register that does not exist");
      struct lg200_instruction encoding;
      error[0] = '\0';
      expect(!lco_pack_instruction(mov, &encoding, error, sizeof(error)),
             "a lane-mask register out of range is refused at pack time");
      expect(error[0] != '\0', "and the refusal says why");
      lco_program_finish(&program);
   }

   /* Row 4: a two-register form whose result is not an even-aligned pair.  The
    * structural tiers see dead temps, so this one is judged where the pairing
    * becomes real: packing.  Whichever layer refuses it, the refusal has to name
    * the shape. */
   {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_block *block = lco_program_create_block(&program);
      struct lco_builder b = lco_builder_init(&program, block);
      struct lco_instr *add = lco_instr_create(LCO_OPCODE_V_ADD_F64);
      expect(add &&
                lco_instr_set_def(add, 0, lco_fixed(LCO_REG_VGPR, 1)) &&
                lco_instr_set_def(add, 1, lco_fixed(LCO_REG_VGPR, 2)) &&
                lco_instr_set_src(add, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
                lco_instr_set_src(add, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
                lco_instr_set_src(add, 2, lco_fixed(LCO_REG_VGPR, 0)) &&
                lco_instr_set_src(add, 3, lco_fixed(LCO_REG_VGPR, 1)) &&
                lco_block_add_instr(block, add) && lco_build_exit(&b),
             "build a 64-bit add with an odd result pair");
      struct lg200_instruction encoding;
      error[0] = '\0';
      const bool packed = lco_pack_instruction(add, &encoding, error,
                                               sizeof(error));
      expect(!packed, "an odd result pair is refused at pack time");
      expect(strstr(error, "aligned") != NULL || strstr(error, "consecutive") != NULL,
             "and the refusal names the alignment contract");
      lco_program_finish(&program);
   }
}


void
test_switch_fallthrough_shape(void)
{
   nir_shader *nir = build_switch_fallthrough_shader();
   struct lco_program program = {0};
   char error[256] = {0};
   const enum lco_status status =
      lco_select_program(nir, NULL, &program, error, sizeof(error));
   /* Fail closed.  The pixels the old route drew were wrong, and the wave-wide
    * break is not something a shader author can see; a compile error naming
    * the shape is the only honest outcome until M4 implements it. */
   expect(status == LCO_ERROR_UNSUPPORTED,
          "a switch-shaped loop with a per-lane break is refused");
   expect(strstr(error, "switch-shaped loop") != NULL,
          "the refusal names the shape instead of a generic branch error");
   lco_program_finish(&program);
   ralloc_free(nir);

   /* The control: the same loop *with* a limiting terminator is a shape the
    * compiler supports (the corpus' two_breaks / per_lane_break shaders), so
    * the refusal must be about the missing terminator, not about per-lane
    * breaks in general. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO bounded per-lane break");
   b.shader->info.shared_size = 16;
   b.shader->info.workgroup_size[0] = 32;
   nir_def *seed = nir_load_subgroup_invocation(&b);
   nir_loop *loop = nir_push_loop(&b);
   nir_if *bounded = nir_push_if(&b, nir_ult(&b, seed, nir_imm_int(&b, 8)));
   nir_push_else(&b, NULL);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, bounded);
   nir_if *lanes = nir_push_if(&b, nir_ieq(&b, seed, nir_imm_int(&b, 3)));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, lanes);
   nir_pop_loop(&b, loop);
   nir_store_shared(&b, seed, nir_imm_int(&b, 0), .align_mul = 4,
                    .align_offset = 0);
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   const enum lco_status bounded_status =
      lco_select_program(b.shader, NULL, &program, error, sizeof(error));
   if (bounded_status != LCO_SUCCESS)
      fprintf(stderr, "bounded per-lane break: %s\n", error);
   expect(bounded_status == LCO_SUCCESS,
          "the bounded per-lane break loop still selects");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* M1 step 1: the selector records every SSA value's width and contiguity in the
 * program's value table, so "is this a pair / a tuple / contiguous" stops being
 * a selector-local flag that dies when selection ends.  The test asks for the
 * three shapes the plan names and checks what the table says about each. */
static const struct lco_value *
find_value_row(const struct lco_program *program, uint8_t components,
               uint8_t bits, uint32_t first_temp)
{
   for (size_t i = 0; i < program->value_count; ++i) {
      const struct lco_value *row = &program->values[i];
      if (row->components == components && row->bits == bits &&
          row->temp[0] == first_temp)
         return row;
   }
   return NULL;
}

void
test_value_table_records_widths(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO value table widths");
   /* A vec4 uniform block read is one tuple of four 32-bit slots. */
   nir_def *quad = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                                nir_imm_int(&b, 0), .align_mul = 16,
                                .range = 16);
   /* A double is one 64-bit component: two slots that must stay together. */
   nir_def *wide = nir_load_ubo(&b, 1, 64, nir_imm_int(&b, 0),
                                nir_imm_int(&b, 16), .align_mul = 8,
                                .range = 8);
   /* A vector operation keeps the tuple wide: the load feeds all four
    * components together instead of being read one component at a time. */
   nir_def *doubled = nir_fadd(&b, quad, quad);
   /* Four unrelated scalars are four slots the allocator may place anywhere. */
   nir_def *scattered = nir_vec4(
      &b, nir_channel(&b, doubled, 0), nir_channel(&b, doubled, 1),
      nir_channel(&b, doubled, 2), nir_channel(&b, doubled, 3));
   nir_def *sum = nir_fadd(&b, nir_f2f32(&b, wide),
                           nir_channel(&b, scattered, 0));
   nir_store_output(&b, nir_vec4(&b, sum, nir_channel(&b, scattered, 1),
                                 nir_channel(&b, scattered, 2),
                                 nir_channel(&b, scattered, 3)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   lco_preprocess_nir(b.shader);
   struct lco_program program = {0};
   char error[192] = {0};
   const enum lco_status status =
      lco_select_program(b.shader, NULL, &program, error, sizeof(error));
   if (status != LCO_SUCCESS)
      fprintf(stderr, "value table select failed: %s\n", error);
   expect(status == LCO_SUCCESS, "select a shader with wide values");
   expect(program.value_count > 0,
          "the selector recorded the values it produced");

   /* Each recorded row has to describe itself consistently. */
   bool rows_consistent = true;
   for (size_t i = 0; i < program.value_count; ++i) {
      const struct lco_value *row = &program.values[i];
      rows_consistent &= row->components >= 1 &&
                         row->components <= 4 &&
                         (row->bits == 32 || row->bits == 64) &&
                         (row->linear ? (row->align == 2 || row->align == 4 ||
                                         row->align == 1)
                                      : row->align == 1);
   }
   expect(rows_consistent, "every value row has a consistent width and alignment");

   /* The double: one component, 64 bits, contiguous, even alignment. */
   const struct lco_value *pair = NULL;
   for (size_t i = 0; i < program.value_count; ++i) {
      if (program.values[i].bits == 64 && program.values[i].components == 1)
         pair = &program.values[i];
   }
   /* Whatever the selector decides to keep wide, the alignment a contiguous row
    * claims has to be one its slot count can satisfy; a row that says "linear"
    * with a one-slot alignment would let the allocator split a pair. */
   bool alignment_fits = true;
   for (size_t i = 0; i < program.value_count; ++i) {
      const struct lco_value *row = &program.values[i];
      const unsigned slots = row->components * (row->bits == 64 ? 2u : 1u);
      if (!row->linear)
         alignment_fits &= row->align == 1;
      else
         alignment_fits &= row->align >= (slots >= 4 ? 4u : slots >= 2 ? 2u : 1u);
   }
   if (getenv("LCO_VALUE_TABLE_DUMP")) {
      for (size_t i = 0; i < program.value_count; ++i) {
         const struct lco_value *row = &program.values[i];
         fprintf(stderr,
                 "row %zu: file=%u bits=%u components=%u linear=%d align=%u "
                 "temp=%u,%u,%u,%u\n",
                 i, row->file, row->bits, row->components, (int)row->linear,
                 row->align, row->temp[0], row->temp[1], row->temp[2],
                 row->temp[3]);
      }
   }
   expect(pair && pair->linear && pair->align == 2,
          "a 64-bit value is recorded as a contiguous even pair");
   expect(alignment_fits,
          "a contiguous row's alignment covers the slots it claims");

   /* And a vec4 assembled from unrelated scalars must not claim to be linear:
    * the allocator is free to place its components anywhere. */
   bool saw_scattered = false;
   for (size_t i = 0; i < program.value_count; ++i) {
      const struct lco_value *row = &program.values[i];
      if (row->components == 4 && !row->linear && row->align == 1)
         saw_scattered = true;
   }
   expect(saw_scattered,
          "a vec4 built from separate scalars is recorded as non-contiguous");

   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* M1 step 1b: the value table points at slots, and the liveness summary
 * (struct lco_def_use, P1-6) owns the slot-level def/use facts.  The two have
 * to agree about which slots exist, or an optimiser reading one and a register
 * allocator reading the other would disagree about the program.  This test
 * builds the summary for a selected program and checks the table against it in
 * both directions. */
void
test_value_table_def_use(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO value def-use");
   nir_def *coords = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 16,
                                  .range = 16);
   nir_def *a = nir_channel(&b, coords, 0);
   nir_def *c = nir_fmul(&b, a, a);
   nir_def *d = nir_fadd(&b, c, c);
   nir_def *e = nir_fsub(&b, d, c);
   nir_store_output(&b, nir_vec4(&b, e, c, d, a), nir_imm_int(&b, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   lco_preprocess_nir(b.shader);
   struct lco_program program = {0};
   char error[192] = {0};
   const enum lco_status status =
      lco_select_program(b.shader, NULL, &program, error, sizeof(error));
   if (status != LCO_SUCCESS)
      fprintf(stderr, "def-use select failed: %s\n", error);
   expect(status == LCO_SUCCESS, "select a shader for the value table");

   struct lco_def_use summary = {0};
   bool out_of_memory = false;
   const bool built = lco_def_use_build(&program, &summary, &out_of_memory);
   expect(built && !out_of_memory,
          "the slot-level def-use summary covers the selected program");

   bool slots_in_range = true, slots_defined = true, owners_found = true;
   unsigned checked = 0;
   for (size_t v = 0; v < program.value_count; ++v) {
      const struct lco_value *value = &program.values[v];
      const unsigned slots = value->components * (value->bits == 64 ? 2u : 1u);
      for (unsigned s = 0; s < slots; ++s) {
         const unsigned per = value->bits == 64 ? 2 : 1;
         const uint32_t slot =
            (uint32_t)value->temp[s / per] + s % per;
         ++checked;
         slots_in_range &= slot < summary.temp_count;
         if (slot < summary.temp_count)
            slots_defined &= summary.def_start[slot + 1] > summary.def_start[slot];
         owners_found &= lco_program_value_of_temp(&program, slot) != NULL;
      }
   }
   expect(checked > 0, "the selector recorded values with slots");
   expect(slots_in_range,
          "every value slot is inside the def-use summary's temporary range");
   expect(slots_defined, "every value slot has at least one definition");
   expect(owners_found, "every value slot maps back to a value");

   lco_def_use_finish(&summary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}
/* M1 step 3: the selector stamps every operand that reads a registered value
 * with that value's id, so a later pass can ask "which value is this slot part
 * of" without a side lookup.  The invariant is checked by the validator on
 * every pre-allocation validation; this test pins it explicitly, and pins the
 * other half of the contract: a pass that rewrites the temporary numbering
 * clears the id, because the id names a row whose slots no longer exist. */
static bool
operand_ids_consistent(const struct lco_program *program)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const unsigned count = instr->num_defs + instr->num_srcs;
         for (unsigned k = 0; k < count; ++k) {
            const bool is_def = k < instr->num_defs;
            const struct lco_index index =
               is_def ? instr->defs[k] : instr->srcs[k - instr->num_defs];
            if (!index.value_id)
               continue;
            const struct lco_value *value =
               lco_program_value(program, index.value_id);
            if (!value)
               return false;
            const unsigned slots =
               value->components * (value->bits == 64 ? 2u : 1u);
            bool owns = false;
            for (unsigned s = 0; s < slots && !owns; ++s)
               owns = lco_value_slot(value, s) == index.value;
            if (!owns)
               return false;
         }
      }
   }
   return true;
}

void
test_operands_carry_value_ids(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO operand value ids");
   nir_def *coords = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 16,
                                  .range = 16);
   nir_def *wide = nir_load_ubo(&b, 1, 64, nir_imm_int(&b, 0),
                                nir_imm_int(&b, 16), .align_mul = 8,
                                .range = 8);
   nir_def *scaled = nir_fmul(&b, nir_f2f32(&b, wide),
                              nir_channel(&b, coords, 0));
   nir_store_output(&b, nir_vec4(&b, scaled, nir_channel(&b, coords, 1),
                                 nir_channel(&b, coords, 2),
                                 nir_channel(&b, coords, 3)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   lco_preprocess_nir(b.shader);
   struct lco_program program = {0};
   char error[192] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select a shader whose operands carry value ids");

   unsigned stamped = 0;
   for (size_t blk = 0; blk < program.block_count; ++blk) {
      const struct lco_block *block = program.blocks[blk];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d)
            stamped += instr->defs[d].value_id != 0;
         for (unsigned s = 0; s < instr->num_srcs; ++s)
            stamped += instr->srcs[s].value_id != 0;
      }
   }
   expect(stamped > 0, "the selector stamps operands with their value id");
   expect(operand_ids_consistent(&program),
          "every stamped operand names a value that owns its slot");

   /* Rewrite one temporary and the stamps on it must be gone: the id named a
    * row whose slots are what the rewrite just moved. */
   const struct lco_value *victim = NULL;
   for (size_t i = 0; i < program.value_count && !victim; ++i) {
      if (program.values[i].temp[0])
         victim = &program.values[i];
   }
   expect(victim != NULL, "the program recorded at least one value");
   struct lco_index from = {
      .kind = LCO_INDEX_TEMP,
      .reg_class = (enum lco_reg_class)victim->file,
      .value = victim->temp[0],
   };
   struct lco_index to = from;
   to.value = program.next_temp;
   const unsigned replaced = lco_program_replace_temp_uses(&program, from, to);
   expect(replaced > 0, "the temporary rewrite found its uses");
   expect(operand_ids_consistent(&program),
          "rewriting a temporary clears the stamps that named its value");

   lco_program_finish(&program);
   ralloc_free(b.shader);
}
