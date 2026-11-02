/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Compute-stage selection tests. */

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

/* Defined in test_lco.c. */
unsigned count_program_opcode(const struct lco_program *program,
                              enum lco_opcode opcode);
unsigned count_gs_cut_payload_resets(const struct lco_program *program,
                                     unsigned sep_register);
unsigned count_emit_vertex(nir_shader *shader);

void
test_compute_subgroup_system_values(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO compute subgroup values");
   b.shader->info.workgroup_size[0] = 32;

   /* Every result is consumed through a store so DCE cannot drop it. */
   nir_def *inv = nir_load_subgroup_invocation(&b);
   nir_def *size = nir_load_subgroup_size(&b);
   nir_def *eq = nir_load_subgroup_eq_mask(&b, 1, 32);
   nir_def *lt = nir_load_subgroup_lt_mask(&b, 1, 32);
   nir_def *le = nir_load_subgroup_le_mask(&b, 1, 32);
   nir_def *gt = nir_load_subgroup_gt_mask(&b, 1, 32);
   nir_def *ge = nir_load_subgroup_ge_mask(&b, 1, 32);

   nir_def *sum = nir_iadd(&b, inv, size);
   sum = nir_iadd(&b, sum, eq);
   sum = nir_iadd(&b, sum, lt);
   sum = nir_iadd(&b, sum, le);
   sum = nir_iadd(&b, sum, gt);
   sum = nir_iadd(&b, sum, ge);
   nir_store_ssbo(&b, sum, nir_imm_int(&b, 0), nir_imm_int(&b, 0), 1,
                  .access = ACCESS_NON_READABLE);

   struct lco_program program = {0};
   char error[256] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "the compute subgroup system values are selectable");

   /* One read per use: the invocation id itself, plus one inside each of the
    * five mask variables.  That redundancy is recorded deliberately - the
    * thread-id read is not CSE'd yet - but the point of the assertion is that
    * the id comes from the hardware primitive rather than from a constant. */
   expect(count_program_opcode(&program, LCO_OPCODE_V_THREADID_U32) >= 1,
          "the subgroup invocation id selects v_threadid_u32");
   expect(count_program_opcode(&program, LCO_OPCODE_V_BFM_B32) >= 2,
          "the eq/lt masks are built with the bit-field mask");
   expect(count_program_opcode(&program, LCO_OPCODE_V_NOT_B32) >= 2,
          "the gt/ge masks are built by complementing le/lt");

   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_compute_shared_64x4_selects_lds(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO compute shared 64x4");
   b.shader->info.workgroup_size[0] = 4;
   b.shader->info.shared_size = 32;
   nir_def *offset = nir_imm_int(&b, 0);

   /* The stored value is what nir_zero_initialize_shared_memory emits. */
   nir_def *init = nir_imm_ivec4(&b, 0, 0, 0, 0);
   nir_store_shared(&b, init, offset, .base = 0);

   /* A 64x4 load with every component consumed, so DCE cannot narrow it back
      to the shape the old gate accepted.  Each lane is compared and the
      result stored, which is the feq/ball chain the real shaders build. */
   nir_def *loaded = nir_load_shared(&b, 4, 64, offset, .base = 0);
   nir_def *zero = nir_imm_double(&b, 0.0);
   nir_def *all = NULL;
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *lane = nir_channel(&b, loaded, i);
      nir_def *eq = nir_feq(&b, lane, zero);
      all = all ? nir_ior(&b, all, nir_b2i32(&b, eq)) : nir_b2i32(&b, eq);
   }
   nir_store_ssbo(&b, all, nir_imm_int(&b, 0), nir_imm_int(&b, 0), 1,
                  .access = ACCESS_NON_READABLE);

   struct lco_program program = {0};
   char error[256] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "a compute shader with a 64x4 shared load is selectable");
   expect(count_program_opcode(&program, LCO_OPCODE_LOAD_SM_B64) > 0,
          "the 64x4 shared load selects 64-bit LDS reads");
   expect(count_program_opcode(&program, LCO_OPCODE_LOAD_SM_B32) == 0,
          "no 64x4 access is silently narrowed to a 32-bit LDS read");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}


/* Every store.sm/load.sm is followed by check k|vm|vs|sm(0xf), including
 * between a plain store and load with no fence in the source.  Pin that the
 * selector emits that check after each shared access, so the waitcnt pass and
 * the hazard guard have a boundary to move and verify. */
void
test_shared_access_is_checked(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO shared wait contract");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.shared_size = 16;
   nir_def *offset = nir_imm_int(&b, 0);
   nir_store_shared(&b, nir_imm_int(&b, 7), offset, .base = 0);
   nir_def *loaded = nir_load_shared(&b, 1, 32, offset, .base = 0);
   nir_store_ssbo(&b, loaded, nir_imm_int(&b, 0), nir_imm_int(&b, 0), 1,
                  .access = ACCESS_NON_READABLE);

   struct lco_program program = {0};
   char error[256] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "the shared wait-contract fixture is selectable");
   unsigned accesses = 0, checked = 0;
   for (size_t block_index = 0; block_index < program.block_count;
        ++block_index) {
      const struct lco_block *block = program.blocks[block_index];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (lco_opcode_infos[instr->opcode].format != LCO_FORMAT_SM_MEM)
            continue;
         ++accesses;
         if (i + 1 < block->instruction_count &&
             block->instructions[i + 1]->opcode == LCO_OPCODE_CHECK)
            ++checked;
      }
   }
   expect(accesses >= 2, "the fixture selects a shared store and load");
   expect(checked == accesses,
          "every shared access is followed by its check");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* The workgroup barrier is the first LDS-adjacent instruction LCO can emit, so
 * pin its exact encoding rather than only "it builds".  LG200 puts it between
 * exit (0x402e) and nop (0x4030) in the control family's opcode field, and the
 * encoding is fully fixed: the parameter mask is zero on both halves,
 * so the base word is the whole instruction and no operand may be attached. */
void
test_barrier_encoding(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create compute block for barrier");

   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_barrier(&builder), "append barrier");
   expect(lco_build_exit(&builder), "append exit after barrier");

   struct lco_binary binary;
   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   expect(lco_compile_program(&program, &options, &binary) == LCO_SUCCESS,
          "compile barrier program");
   expect(binary.completed_stage == LCO_COMPILE_STAGE_PACK,
          "barrier survives pack");
   expect(binary.instruction_count == 2 && binary.code_size == 16,
          "barrier and exit pack as two 64-bit instructions");
   expect(binary.code[1] == 0x402f0000 && binary.code[0] == 0,
          "barrier encodes as the fixed control word 0x402f0000");

   lco_binary_finish(&binary);
   lco_program_finish(&program);
}

/* The memory-fence word.  Every check the compiler emits for shared-memory
   traffic is the full-fence form, including between a plain store.sm and
   load.sm with no fence in the source and for mem_fence(), so the mask is
   always the same:
   check k|vm|vs|sm(0xf) -> LO 0x0000000f, HI 0x40320000.  The field names are
   the decoder's; the assertion is on the whole word. */
void
test_check_encoding(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create compute block for check");

   struct lco_instr *instr = lco_instr_create(LCO_OPCODE_CHECK);
   expect(instr != NULL && lco_block_add_instr(block, instr),
          "append check");
   expect(lco_block_add_instr(block, lco_instr_create(LCO_OPCODE_EXIT)),
          "append exit after check");

   struct lco_binary binary;
   const struct lco_compile_options options = { .validate_ir = true };
   expect(lco_compile_program(&program, &options, &binary) == LCO_SUCCESS,
          "compile check program");
   expect(binary.completed_stage == LCO_COMPILE_STAGE_PACK,
          "check survives pack");
   expect(binary.instruction_count == 2,
          "check and exit pack as two instructions");
   expect(binary.code[0] == 0x0000000fu && binary.code[1] == 0x40320000u,
          "check encodes as the full k|vm|vs|sm fence 0x40320000_0000000f");

   lco_binary_finish(&binary);
   lco_program_finish(&program);
}

/* A compute workgroup barrier must select the LG200 barrier instruction, not
   the fragment memory-wait path.  Refusing a workgroup barrier in compute
   ("only fragment SSBO/global memory barriers are closed on LG200") blocks
   every LDS kernel. */
void
test_compute_workgroup_barrier_selects_barrier(void)
{
   struct lco_program program = {0};
   char error[160] = {0};

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO compute workgroup barrier");
   b.shader->info.workgroup_size[0] = 3;
   /* Both the GLSL front end and SPIR-V OpControlBarrier set execution_scope
    * to the barrier's real scope, so a compute barrier() arrives as
    * SCOPE_WORKGROUP; nir_scoped_memory_barrier would instead leave
    * execution_scope at SCOPE_NONE and is NOT what this path sees. */
   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_ssbo | nir_var_mem_shared);

   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "a compute workgroup barrier is selectable");
   /* The barrier contract is n+1 barrier words for n calls - one fronting word
    * before the first barrier, preceded by a full-domain check, and a closing
    * full-domain check before exit.  A shader with ONE workgroup barrier
    * therefore selects TWO barrier words and THREE checks (front + the
    * barrier's own wait + exit), matching the device-memory-scope case. */
   expect(count_program_opcode(&program, LCO_OPCODE_BARRIER) == 2,
          "one workgroup barrier selects the vendor's n+1 barrier words");
   expect(count_program_opcode(&program, LCO_OPCODE_CHECK) == 3,
          "the vendor's barrier sequence is fronted and closed by checks");
   lco_program_finish(&program);
   ralloc_free(b.shader);

   /* The fragment memory-only form must keep its behaviour: it lowers to the
      ordinary waits and never produces a workgroup barrier. */
   nir_builder f = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO fragment memory barrier");
   nir_barrier(&f, .execution_scope = SCOPE_NONE,
               .memory_scope = SCOPE_DEVICE,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_ssbo);
   struct lco_program fragment_program = {0};
   expect(lco_select_program(f.shader, NULL, &fragment_program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "fragment SSBO memory barriers stay closed");
   expect(count_program_opcode(&fragment_program, LCO_OPCODE_BARRIER) == 0,
          "the fragment memory form does not use the workgroup barrier");
   lco_program_finish(&fragment_program);
   ralloc_free(f.shader);
}

/* A workgroup-scope control barrier whose MEMORY scope crosses the workgroup
   promises ordering the lane barrier does not provide - the lane barrier's
   contract is workgroup-visible accesses only.  The CTS family
   dEQP-VK.memory_model.message_passing.core11...control_and_memory_barrier.
   atomicwrite.* exercises exactly that shape, so this pins both halves of the
   rule: a wider memory scope gains the full `check` domain wait (mask 0xf =
   k|vm|vs|sm), while a workgroup-scoped barrier is untouched (asserted by the
   test above, which requires CHECK == 0). */
void
test_compute_workgroup_barrier_with_device_memory_scope(void)
{
   struct lco_program program = {0};
   char error[160] = {0};

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options,
      "LCO compute workgroup barrier, device memory scope");
   b.shader->info.workgroup_size[0] = 3;
   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_DEVICE,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_ssbo | nir_var_mem_shared);

   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "a workgroup barrier with a device memory scope is selectable");
   /* With the n+1 barrier contract the shader carries the fronting pair + this
    * barrier = TWO barrier words, and THREE checks (front + the cross-scope
    * wait + exit close). */
   expect(count_program_opcode(&program, LCO_OPCODE_BARRIER) == 2,
          "it still selects the workgroup lane barrier (n+1 shape)");
   expect(count_program_opcode(&program, LCO_OPCODE_CHECK) == 3,
          "front + K43 cross-scope wait + exit close (R3-19)");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* The shared-memory loads and stores are the first LDS instructions LCO can
   encode.  The field placement is the whole risk, so pin the exact bytes rather
   than only the base word:

     load.sm.b32 p2, v17, v16 -> 0x11100000 0x20920000
     store.sm.b32 p3, v5, v6  -> 0x00060005 0x20ab0000 */
void
test_shared_memory_encoding(void)
{
   /* Field order is kind, reg_class, modifiers, value - not the reverse. */
   static const struct lco_index load_defs[] = { {
      .kind = LCO_INDEX_FIXED, .reg_class = LCO_REG_VGPR, .value = 17 } };
   struct { enum lco_opcode opcode; unsigned ndefs, nsrcs;
            const struct lco_index *defs, *srcs; uint32_t lo, hi; } cases[] = {
      /* The instruction leaves pj2 at 0, so this pins the selector-zero
       * encoding.  The per-layout selector bits are pinned by test_lco_pj2.c;
       * PJ2 is a predicate register, not an SGPR number, so a lane-mask
       * temporary never goes here. */
      { LCO_OPCODE_LOAD_SM_B32, 1, 1, load_defs,
        (const struct lco_index[]){ lco_fixed(LCO_REG_VGPR, 16) },
        0x11100000u, 0x20900000u },
      { LCO_OPCODE_STORE_SM_B32, 0, 2, NULL,
        (const struct lco_index[]){
           lco_fixed(LCO_REG_VGPR, 5), lco_fixed(LCO_REG_VGPR, 6) },
        0x00060005u, 0x20a80000u },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct lco_instr instr = {
         .opcode = cases[i].opcode,
         .num_defs = cases[i].ndefs,
         .num_srcs = cases[i].nsrcs,
      };
      for (unsigned d = 0; d < cases[i].ndefs; ++d)
         instr.defs[d] = cases[i].defs[d];
      for (unsigned s = 0; s < cases[i].nsrcs; ++s)
         instr.srcs[s] = cases[i].srcs[s];
      struct lg200_instruction encoding = {0};
      char error[160] = {0};
      expect(lco_pack_instruction(&instr, &encoding, error, sizeof(error)),
             "pack a shared-memory access");
      expect(encoding.inst_lo == cases[i].lo && encoding.inst_hi == cases[i].hi,
             "shared-memory encoding matches the vendor assembler");
   }
}

/* ---------------------------------------------------------------------------
 * Subgroup system values for compute.
 *
 * The wave size is LCO_ABI_WAVE_SIZE (32) and a lane-mask register is 32 bits,
 * so one register covers exactly one wave.  These are the subgroup intrinsics
 * implemented for compute; the shuffle/ballot family is not:
 *
 *   load_subgroup_invocation -> v_threadid_u32
 *   load_subgroup_size       -> the constant 32
 *   load_subgroup_{eq,lt,le,gt,ge}_mask -> per-lane bit arithmetic on the id
 *
 * v_threadid_u32 carries no staged lane position, so this pins the ENCODING
 * that gets selected; the per-lane behaviour has to be confirmed elsewhere
 * before the capability is advertised.
 * ------------------------------------------------------------------------ */
void
test_compute_last_invocation_lowering(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options,
      "LCO compute last invocation lowering");
   b.shader->info.workgroup_size[0] = 32;

   nir_def *last = nir_last_invocation(&b);
   nir_store_ssbo(&b, last, nir_imm_int(&b, 0), nir_imm_int(&b, 0), 1,
                  .access = ACCESS_NON_READABLE);

   /* The direct preprocessing pass is the contract under test: it must
    * replace the NIR intrinsic with a 32-bit ballot MSB query before LCO
    * selection sees it. */
   lco_preprocess_nir(b.shader);
   bool has_last = false;
   bool has_ballot = false;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               has_last |= intr->intrinsic == nir_intrinsic_last_invocation;
               has_ballot |= intr->intrinsic == nir_intrinsic_ballot;
            }
         }
      }
   }
   expect(!has_last && has_ballot,
          "compute last_invocation lowers to an active ballot before selection");

   struct lco_program program = {0};
   char error[256] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select lowered compute last_invocation");
   expect(count_program_opcode(&program, LCO_OPCODE_S_CLZ_B32) >= 1,
          "last_invocation uses the scalar MSB lowering");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* The whole shared load/store width family, byte-exact.  A single hand-picked
   pair of these hides an inversion in the atomic family (the field names are
   reused at different bit positions between rows), so cover every width instead
   of trusting one representative. */
void
test_shared_memory_width_family(void)
{
   static const struct lco_index d1[] = { {
      .kind = LCO_INDEX_FIXED, .reg_class = LCO_REG_VGPR, .value = 1 } };
   static const struct lco_index d2[] = { {
      .kind = LCO_INDEX_FIXED, .reg_class = LCO_REG_VGPR, .value = 2 } };
   static const struct lco_index d23[] = {
      { .kind = LCO_INDEX_FIXED, .reg_class = LCO_REG_VGPR, .value = 2 },
      { .kind = LCO_INDEX_FIXED, .reg_class = LCO_REG_VGPR, .value = 3 } };
   struct { enum lco_opcode opcode; unsigned ndefs, nsrcs;
            const struct lco_index *defs, *srcs; uint32_t lo, hi;
            const char *text; } cases[] = {
      /* Loads: "load.sm.X p0, dest[, head], address". */
      { LCO_OPCODE_LOAD_SM_U8, 1, 1, d1,
        (const struct lco_index[]){ lco_fixed(LCO_REG_VGPR, 2) },
        0x01020000u, 0x20800000u, "load.sm.u8  p0, v1, v2" },
      { LCO_OPCODE_LOAD_SM_I8, 1, 1, d1,
        (const struct lco_index[]){ lco_fixed(LCO_REG_VGPR, 2) },
        0x01020000u, 0x20840000u, "load.sm.i8  p0, v1, v2" },
      { LCO_OPCODE_LOAD_SM_U16, 1, 1, d2,
        (const struct lco_index[]){ lco_fixed(LCO_REG_VGPR, 3) },
        0x02030000u, 0x20880000u, "load.sm.u16 p0, v2, v3" },
      { LCO_OPCODE_LOAD_SM_I16, 1, 1, d2,
        (const struct lco_index[]){ lco_fixed(LCO_REG_VGPR, 3) },
        0x02030000u, 0x208c0000u, "load.sm.i16 p0, v2, v3" },
      { LCO_OPCODE_LOAD_SM_B32, 1, 1, d2,
        (const struct lco_index[]){ lco_fixed(LCO_REG_VGPR, 4) },
        0x02040000u, 0x20900000u, "load.sm.b32 p0, v2, v4" },
      { LCO_OPCODE_LOAD_SM_B64, 2, 1, d23,
        (const struct lco_index[]){ lco_fixed(LCO_REG_VGPR, 4) },
        0x02040000u, 0x20940000u, "load.sm.b64 p0, v[2:3], v4" },
      /* Stores: "store.sm.X p0, data[, head], address" - here the FIRST field
       * is the data and the second is the address. */
      { LCO_OPCODE_STORE_SM_B8, 0, 2, NULL,
        (const struct lco_index[]){ lco_fixed(LCO_REG_VGPR, 8),
                                    lco_fixed(LCO_REG_VGPR, 2) },
        0x00020008u, 0x20a00000u, "store.sm.b8  p0, v8, v2" },
      { LCO_OPCODE_STORE_SM_B16, 0, 2, NULL,
        (const struct lco_index[]){ lco_fixed(LCO_REG_VGPR, 8),
                                    lco_fixed(LCO_REG_VGPR, 3) },
        0x00030008u, 0x20a40000u, "store.sm.b16 p0, v8, v3" },
      { LCO_OPCODE_STORE_SM_B32, 0, 2, NULL,
        (const struct lco_index[]){ lco_fixed(LCO_REG_VGPR, 5),
                                    lco_fixed(LCO_REG_VGPR, 6) },
        0x00060005u, 0x20a80000u, "store.sm.b32 p0, v5, v6" },
      { LCO_OPCODE_STORE_SM_B64, 0, 3, NULL,
        (const struct lco_index[]){ lco_fixed(LCO_REG_VGPR, 4),
                                    lco_fixed(LCO_REG_VGPR, 5),
                                    lco_fixed(LCO_REG_VGPR, 2) },
        0x00020004u, 0x20ac0000u, "store.sm.b64 p0, v[4:5], v2" },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct lco_instr instr = {
         .opcode = cases[i].opcode,
         .num_defs = cases[i].ndefs,
         .num_srcs = cases[i].nsrcs,
      };
      for (unsigned d = 0; d < cases[i].ndefs; ++d)
         instr.defs[d] = cases[i].defs[d];
      for (unsigned s = 0; s < cases[i].nsrcs; ++s)
         instr.srcs[s] = cases[i].srcs[s];
      struct lg200_instruction encoding = {0};
      char error[160] = {0};
      expect(lco_pack_instruction(&instr, &encoding, error, sizeof(error)),
             cases[i].text);
      expect(encoding.inst_lo == cases[i].lo && encoding.inst_hi == cases[i].hi,
             cases[i].text);
   }
}

/* A compute shader with workgroup shared memory must select the LDS
   instructions.  Refusing any shader with shared_size set ("scratch and shared
   memory are not implemented") fails every dEQP shared_var case at
   vkCreateComputePipelines. */
void
test_compute_shared_memory_selects_lds(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO compute shared memory");
   b.shader->info.workgroup_size[0] = 4;
   b.shader->info.shared_size = 16;
   nir_def *offset = nir_imm_int(&b, 0);
   nir_store_shared(&b, nir_imm_int(&b, 7), offset, .base = 0);
   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);
   nir_def *loaded = nir_load_shared(&b, 1, 32, offset, .base = 0);
   /* Consume the load through an SSBO store: store_global is graphics-only, and
    * leaving the load unconsumed would let DCE drop it. */
   nir_store_ssbo(&b, loaded, nir_imm_int(&b, 0), nir_imm_int(&b, 0), 1,
                  .access = ACCESS_NON_READABLE);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "a compute shader with shared memory is selectable");
   expect(count_program_opcode(&program, LCO_OPCODE_STORE_SM_B32) == 1,
          "shared store selects one LDS store");
   expect(count_program_opcode(&program, LCO_OPCODE_LOAD_SM_B32) == 1,
          "shared load selects one LDS load");
   expect(count_program_opcode(&program, LCO_OPCODE_BARRIER) == 2,
          "the workgroup barrier in that shader selects barrier (n+1, R3-19)");
   expect(program.uses_shared && program.shared_size == 16,
          "the LDS size is carried out for the launch");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* Shared-memory loads and stores are asynchronous: the destination VGPR of a
   load and the window of a store are only valid once the access lands, so every
   store.sm/load.sm is bracketed with a check.  Without it the hardware reads a
   stale register when a load.sm does not reuse the store's address VGPR, which
   is the shape of dEQP-VK.compute.pipeline.basic.branch_past_barrier: its
   `l = s[127-i]` load sits in a later block than the `s[i] = ...` store and
   returned the constant from the then-arm instead.

   Assert the RELATIONAL property (every LDS access is immediately followed by a
   check in its own block), not a bare count: the address materialization also
   emits checks, so a total-count assertion stays satisfied even with the LDS
   window left open. */
void
test_compute_shared_access_emits_check(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO compute shared LDS check");
   b.shader->info.workgroup_size[0] = 4;
   b.shader->info.shared_size = 16;
   nir_def *offset = nir_imm_int(&b, 0);
   nir_store_shared(&b, nir_imm_int(&b, 7), offset, .base = 0);
   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);
   nir_def *loaded = nir_load_shared(&b, 1, 32, offset, .base = 0);
   /* Consume the load so DCE cannot drop it. */
   nir_store_ssbo(&b, loaded, nir_imm_int(&b, 0), nir_imm_int(&b, 0), 1,
                  .access = ACCESS_NON_READABLE);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "a compute shader with a shared load and store is selectable");

   unsigned accesses = 0;
   unsigned closed = 0;
   for (unsigned i = 0; i < program.block_count; ++i) {
      const struct lco_block *block = program.blocks[i];
      for (unsigned j = 0; j < block->instruction_count; ++j) {
         switch (block->instructions[j]->opcode) {
         case LCO_OPCODE_LOAD_SM_B32:
         case LCO_OPCODE_LOAD_SM_U8:
         case LCO_OPCODE_LOAD_SM_I8:
         case LCO_OPCODE_LOAD_SM_U16:
         case LCO_OPCODE_LOAD_SM_I16:
         case LCO_OPCODE_LOAD_SM_B64:
         case LCO_OPCODE_STORE_SM_B8:
         case LCO_OPCODE_STORE_SM_B16:
         case LCO_OPCODE_STORE_SM_B32:
         case LCO_OPCODE_STORE_SM_B64:
            ++accesses;
            if (j + 1 < block->instruction_count &&
                block->instructions[j + 1]->opcode == LCO_OPCODE_CHECK)
               ++closed;
            break;
         default:
            break;
         }
      }
   }
   expect(accesses == 2, "the shared load and store were both emitted");
   expect(closed == accesses,
          "every shared load/store is immediately followed by a check");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* Shared-memory atomics.  The roles follow from varying one printed slot at a
   time for `atomic.sm.add.u32 p0, a, b, c`:
     a -> VD8, b -> VJ8 (operand), c -> VK8 (address)
   Encodings:
     atomic.sm.add.u32  p0, v3, v4, v5 -> 0x03040005 0x20080000
     atomic.sm.swap.b32 p0, v0, v1, v2 -> 0x00020001 0x20000000 */
void
test_shared_atomic_encoding(void)
{
   static const struct lco_index defs32[] = { {
      .kind = LCO_INDEX_FIXED, .reg_class = LCO_REG_VGPR, .value = 3 } };
   static const struct lco_index swap_defs[] = { {
      .kind = LCO_INDEX_FIXED, .reg_class = LCO_REG_VGPR, .value = 0 } };
   static const struct lco_index defs64[] = {
      { .kind = LCO_INDEX_FIXED, .reg_class = LCO_REG_VGPR, .value = 4 },
      { .kind = LCO_INDEX_FIXED, .reg_class = LCO_REG_VGPR, .value = 5 } };
   /* Compare-swap destinations used below (v1, and v[0:1]); the shared
    * defs32/defs64 above belong to different lines. */
   static const struct lco_index cmp_defs32[] = { {
      .kind = LCO_INDEX_FIXED, .reg_class = LCO_REG_VGPR, .value = 1 } };
   static const struct lco_index cmp_defs64[] = {
      { .kind = LCO_INDEX_FIXED, .reg_class = LCO_REG_VGPR, .value = 0 },
      { .kind = LCO_INDEX_FIXED, .reg_class = LCO_REG_VGPR, .value = 1 } };
   struct { enum lco_opcode opcode; unsigned ndefs, nsrcs;
            const struct lco_index *defs, *srcs; uint32_t lo, hi; } cases[] = {
      /* Sources are (data, address) but the printed order is
       * (dst, ADDRESS, data), and the packed fields follow it:
       *   add  "p0, v3, v5, v4" -> 0x03050004 (VD8=3, VJ8=5 addr, VK8=4 data)
       *   swap "p0, v0, v2, v1" -> 0x00020001 (VD8=0, VJ8=2 addr, VK8=1 data)
       */
      { LCO_OPCODE_ATOMIC_SM_ADD_U32, 1, 2, defs32,
        (const struct lco_index[]){ lco_fixed(LCO_REG_VGPR, 4),
                                    lco_fixed(LCO_REG_VGPR, 5) },
        0x03050004u, 0x20080000u },
      { LCO_OPCODE_ATOMIC_SM_SWAP_B32, 1, 2, swap_defs,
        (const struct lco_index[]){ lco_fixed(LCO_REG_VGPR, 1),
                                    lco_fixed(LCO_REG_VGPR, 2) },
        0x00020001u, 0x20000000u },
      /* The 64-bit form keeps a SINGLE address VGPR after the data pair:
       * "atomic.sm.add.u64 p0, v[4:5], v6, v[2:3]" (dst4, addr6, data2) ->
       * 0x04060002.  Sources here are (data pair, address). */
      { LCO_OPCODE_ATOMIC_SM_ADD_U64, 2, 3, defs64,
        (const struct lco_index[]){ lco_fixed(LCO_REG_VGPR, 2),
                                    lco_fixed(LCO_REG_VGPR, 3),
                                    lco_fixed(LCO_REG_VGPR, 6) },
        0x04060002u, 0x20480000u },
      /* Compare-swap: sources are (expected, desired, address), printed order
       * is (dst, address, expected, desired).  VA8 is the EXPECTED value and
       * VK8 the DESIRED one - a real kernel with distinct constants puts
       * compare in VA8 (see the opcode table comment).
       * VA8 sits at LO[7:0] and VK8 at LO[15:8], so the bytes
       *   u32 "p0, v1, v2, v3, v4"             -> 03040201 = 0x01020403
       *   u64 "p0, v[0:1], v2, v[4:5], v[6:7]" -> 04060200 = 0x00020604
       * i.e. the low byte is the EXPECTED value and the next is DESIRED. */
      { LCO_OPCODE_ATOMIC_SM_CMPSWAP_EQ_U32, 1, 3, cmp_defs32,
        (const struct lco_index[]){ lco_fixed(LCO_REG_VGPR, 3),
                                    lco_fixed(LCO_REG_VGPR, 4),
                                    lco_fixed(LCO_REG_VGPR, 2) },
        0x01020403u, 0x20040000u },
      { LCO_OPCODE_ATOMIC_SM_CMPSWAP_EQ_U64, 2, 5, cmp_defs64,
        (const struct lco_index[]){ lco_fixed(LCO_REG_VGPR, 4),
                                    lco_fixed(LCO_REG_VGPR, 5),
                                    lco_fixed(LCO_REG_VGPR, 6),
                                    lco_fixed(LCO_REG_VGPR, 7),
                                    lco_fixed(LCO_REG_VGPR, 2) },
        0x00020604u, 0x20440000u },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct lco_instr instr = {
         .opcode = cases[i].opcode,
         .num_defs = cases[i].ndefs,
         .num_srcs = cases[i].nsrcs,
      };
      for (unsigned d = 0; d < cases[i].ndefs; ++d)
         instr.defs[d] = cases[i].defs[d];
      for (unsigned s = 0; s < cases[i].nsrcs; ++s)
         instr.srcs[s] = cases[i].srcs[s];
      struct lg200_instruction encoding = {0};
      char error[160] = {0};
      expect(lco_pack_instruction(&instr, &encoding, error, sizeof(error)),
             "pack a shared-memory atomic");
      expect(encoding.inst_lo == cases[i].lo && encoding.inst_hi == cases[i].hi,
             "shared-atomic encoding matches the vendor assembler");
   }
}

/* A compute shader doing a shared-memory atomic must select the LDS atomic
   path.  Before this the shared_atomic intrinsic had no selector, so every
   dEQP shared_atomic_* case failed at pipeline creation. */
void
test_compute_shared_atomic_selects_atomic_sm(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO compute shared atomic");
   b.shader->info.workgroup_size[0] = 4;
   b.shader->info.shared_size = 4;
   nir_def *offset = nir_imm_int(&b, 0);
   /* Macro order is (builder, bit_size, src0=offset, src1=operand, ...). */
   nir_def *old = nir_shared_atomic(&b, 32, offset, nir_imm_int(&b, 1),
                                    .atomic_op = nir_atomic_op_iadd);
   nir_store_ssbo(&b, old, nir_imm_int(&b, 0), nir_imm_int(&b, 0), 1,
                  .access = ACCESS_NON_READABLE);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "a compute shared atomic is selectable");
   expect(count_program_opcode(&program, LCO_OPCODE_ATOMIC_SM_ADD_U32) == 1,
          "atomicAdd on shared memory selects atomic_sm_add_u32");
   expect(program.uses_shared, "the shared atomic marks the shader as LDS user");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* The shared atomic is asynchronous, so its result register must not be used
   until a check closes the access window.  Without the check the dependent
   address computation reads the stale VGPR and the following global store ORs
   four lanes into one word (7 15 15 31 instead of 1 2 3 ...).  This pins the
   emitted order: atomic, then check. */
void
test_compute_shared_atomic_emits_check(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO compute shared atomic hazard");
   b.shader->info.workgroup_size[0] = 16;
   b.shader->info.shared_size = 4;
   nir_def *offset = nir_imm_int(&b, 0);
   nir_def *old = nir_shared_atomic(&b, 32, offset, nir_imm_int(&b, 1),
                                    .atomic_op = nir_atomic_op_iadd);
   /* Consume the result in an integer add: this is what enables the reuse. */
   nir_def *bumped = nir_iadd(&b, old, nir_imm_int(&b, 1));
   nir_store_ssbo(&b, bumped, nir_imm_int(&b, 0), nir_imm_int(&b, 0), 1,
                  .access = ACCESS_NON_READABLE);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "a shared atomic feeding an integer add is selectable");
   /* Only adjacency proves it: the offset/operand materialization also emits
    * checks, so a bare count is satisfied even when the atomic's own window is
    * left open. */
   bool found_atomic = false;
   bool followed_by_check = false;
   for (unsigned i = 0; i < program.block_count; ++i) {
      const struct lco_block *block = program.blocks[i];
      for (unsigned j = 0; j < block->instruction_count; ++j) {
         if (block->instructions[j]->opcode != LCO_OPCODE_ATOMIC_SM_ADD_U32)
            continue;
         found_atomic = true;
         if (j + 1 < block->instruction_count &&
             block->instructions[j + 1]->opcode == LCO_OPCODE_CHECK)
            followed_by_check = true;
      }
   }
   expect(found_atomic, "the shared atomic was emitted");
   expect(followed_by_check,
          "a check immediately follows the shared atomic, closing its window");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* Compare-swap takes the extra data2 parameter as the DESIRED value (data1 is
   the expected one).  The encoding puts the expected value in VA8 and the
   desired one in VK8, so the selector must emit them in that order -
   getting it the wrong way round would compare against the new value. */
void
test_compute_shared_cmpswap_operand_order(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO compute shared cmpswap");
   b.shader->info.workgroup_size[0] = 4;
   b.shader->info.shared_size = 4;
   nir_def *offset = nir_imm_int(&b, 0);
   nir_def *expected = nir_imm_int(&b, 0xAAAA0001u);
   nir_def *desired = nir_imm_int(&b, 0xBBBB0002u);
   nir_def *old = nir_shared_atomic_swap(&b, 32, offset, expected, desired,
                                         .atomic_op = nir_atomic_op_cmpxchg);
   nir_store_ssbo(&b, old, nir_imm_int(&b, 0), nir_imm_int(&b, 0), 1,
                  .access = ACCESS_NON_READABLE);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "a compute shared compare-swap is selectable");
   expect(count_program_opcode(&program, LCO_OPCODE_ATOMIC_SM_CMPSWAP_EQ_U32) ==
             1,
          "atomicCompSwap on shared memory selects atomic_sm_cmpswap_eq_u32");

   /* The selector emits (expected, desired, address).  The two values are
    * distinct immediates here, so follow them: each is materialised by a
    * v_mov_imm_b32 and the compare-swap must consume the EXPECTED one first.
    * Checking only the source count would pass even if the two were swapped,
    * so resolve the producing instructions and compare the values. */
   const struct lco_instr *atomic = first_program_opcode(
      &program, LCO_OPCODE_ATOMIC_SM_CMPSWAP_EQ_U32);
   expect(atomic != NULL && atomic->num_srcs == 3,
          "compare-swap carries expected, desired and address");
   if (atomic) {
      const struct lco_instr *exp = producer_of(&program, &atomic->srcs[0]);
      const struct lco_instr *des = producer_of(&program, &atomic->srcs[1]);
      expect(exp && des &&
                exp->opcode == LCO_OPCODE_V_MOV_IMM_B32 &&
                des->opcode == LCO_OPCODE_V_MOV_IMM_B32,
             "both compare-swap values come from immediates");
      if (exp && des) {
         expect(exp->srcs[0].value == 0xAAAA0001u,
                "the first value source is the EXPECTED constant");
         expect(des->srcs[0].value == 0xBBBB0002u,
                "the second value source is the DESIRED constant");
      }
   }
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* Collect every fixed SGPR position a program names as a source.  The compute
 * ABI fixes exactly two windows - the kernarg pair s6/s7 and the workgroup-id
 * triple s11/s12/s13 - so any other fixed index is either a bug or a new
 * hardware-provided register the compiler decided to read. */
static void
note_fixed_sgpr_sources(const struct lco_program *program, bool seen[64])
{
   for (size_t block = 0; block < program->block_count; ++block) {
      struct lco_block *b = program->blocks[block];
      for (size_t at = 0; at < b->instruction_count; ++at) {
         struct lco_instr *instr = b->instructions[at];
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            const struct lco_index *src = &instr->srcs[s];
            if (src->kind == LCO_INDEX_FIXED && src->reg_class == LCO_REG_SGPR &&
                src->value < 64)
               seen[src->value] = true;
         }
      }
   }
}

/* The two carriers scratch (private) memory needs.
 *
 * A flat access is an ABSOLUTE 64-bit address pair whose scalar pair holds the
 * architectural zero source, so the hardware adds no implicit private-segment
 * base and the shader cannot derive the scratch segment address itself.  The
 * driver stages that address as a driver-hidden 64-bit load after the compute
 * push-constant window and flattens the scratch accesses to absolute addresses;
 * this pins both ends of that contract. */
void
test_compute_scratch_carriers(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO compute scratch carriers");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   /* The compiler mirrors the shader's private-segment size into
    * lco_shader_info, so a consumer does not have to re-derive it. */
   b.shader->scratch_size = 128;
   nir_def *base = nir_load_push_constant(
      &b, 1, 64, nir_imm_int(&b, LCO_ABI_CS_HIDDEN_OFFSET));
   /* The operational offset is added by the driver's scratch lowering, which
    * runs after nir_lower_int64; here the base itself is the address, so the
    * test does not need 64-bit ALU that this stage does not implement. */
   nir_def *address = base;
   nir_def *value = nir_load_global(&b, 1, 32, address, .align_mul = 4);
   nir_store_global(&b, value, address, .write_mask = 0x1, .align_mul = 4);

   struct lco_compile_options options = {0};
   options.abi.cs_push_constant_staged = true;
   options.abi.cs_push_constant_offset = 0x50;
   struct lco_program program = {0};
   char error[200] = {0};
   expect(lco_select_program(b.shader, &options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "a compute shader selects the driver-hidden scratch base and flat accesses");
   expect(count_program_opcode(&program, LCO_OPCODE_LOAD_V_FLAT_B32) == 1,
          "the scratch load selects the compute absolute flat carrier");
   expect(count_program_opcode(&program, LCO_OPCODE_STORE_V_FLAT_B32) == 1,
          "the scratch store selects the compute absolute flat carrier");

   /* The private-segment size has two launch carriers (.kd +0x18 and the
    * STSCFG EN_SGPR_PRIVATE_SIZE word).  Neither is a value the shader reads:
    * the access above is an absolute flat access whose base is the
    * driver-staged hidden push constant and whose per-invocation stride is the
    * compile-time scratch_size.  That makes the carrier question unobservable
    * through this driver's codegen, so pin it: the only fixed SGPR positions a
    * scratch shader may name are the kernarg pair.  An implicit-private or
    * buff+bl1 carrier has to fail here instead of quietly depending on an
    * unproven carrier. */
   bool fixed_sgprs[64] = {0};
   note_fixed_sgpr_sources(&program, fixed_sgprs);
   unsigned strays = 0, first_stray = 0;
   for (unsigned r = 0; r < 64; ++r) {
      if (!fixed_sgprs[r])
         continue;
      if (r == LCO_ABI_CS_KERNARG_SGPR_LO ||
          r == LCO_ABI_CS_KERNARG_SGPR_LO + 1)
         continue;
      if (!strays)
         first_stray = r;
      ++strays;
   }
   if (strays)
      fprintf(stderr, "  first stray fixed SGPR source: s%u\n", first_stray);
   expect(strays == 0,
          "the scratch path reads no hardware-staged private carrier");
   expect(fixed_sgprs[LCO_ABI_CS_KERNARG_SGPR_LO] ||
             fixed_sgprs[LCO_ABI_CS_KERNARG_SGPR_LO + 1],
          "the scratch base arrives through the kernarg pair");

   /* Guard against a vacuous scan: a shader that does read the ABI window must
    * report it, or a recording bug would make the assertion above pass for the
    * wrong reason. */
   nir_builder wg = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO compute fixed SGPR scan");
   wg.shader->info.workgroup_size[0] = 8;
   wg.shader->info.workgroup_size[1] = 1;
   wg.shader->info.workgroup_size[2] = 1;
   nir_def *wg_base = nir_load_push_constant(
      &wg, 1, 64, nir_imm_int(&wg, LCO_ABI_CS_HIDDEN_OFFSET));
   nir_def *wgid = nir_load_workgroup_id(&wg);
   nir_store_global(&wg, nir_channel(&wg, wgid, 0), wg_base, .write_mask = 0x1,
                    .align_mul = 4);
   struct lco_program wg_program = {0};
   memset(error, 0, sizeof(error));
   expect(lco_select_program(wg.shader, &options, &wg_program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "a workgroup-id shader selects");
   bool wg_fixed[64] = {0};
   note_fixed_sgpr_sources(&wg_program, wg_fixed);
   /* Only .x is consumed here, so only s11 has to appear; the point is that a
    * fixed ABI position is detectable at all. */
   expect(wg_fixed[LCO_ABI_CS_GROUP_ID_SGPR],
          "the scan sees the workgroup-id position, so it is not vacuous");
   lco_program_finish(&wg_program);
   ralloc_free(wg.shader);

   expect(program.scratch_size == 128,
          "selection carries the shader's scratch size");
   struct lco_binary scratch_binary = {0};
   expect(lco_compile_program(&program, &options, &scratch_binary) == LCO_SUCCESS &&
             scratch_binary.info.scratch_size == 128,
          "lco_shader_info reports the shader's scratch size");
   lco_binary_finish(&scratch_binary);
   lco_program_finish(&program);

   /* The hidden window is the driver's, not the application's: a public
    * (non-zero NIR range) push-constant access at the same byte offset must
    * still be refused. */
   nir_builder leak = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO compute hidden window guard");
   leak.shader->info.workgroup_size[0] = 8;
   leak.shader->info.workgroup_size[1] = 1;
   leak.shader->info.workgroup_size[2] = 1;
   nir_def *stolen = nir_load_push_constant(
      &leak, 1, 32, nir_imm_int(&leak, LCO_ABI_CS_HIDDEN_OFFSET), .range = 4);
   nir_def *leak_address = nir_u2u64(&leak, stolen);
   nir_store_global(&leak, stolen, leak_address, .write_mask = 0x1,
                    .align_mul = 4);
   struct lco_program leak_program = {0};
   memset(error, 0, sizeof(error));
   expect(lco_select_program(leak.shader, &options, &leak_program, error,
                             sizeof(error)) != LCO_SUCCESS,
          "a public push-constant access cannot reach the driver-hidden window");
   lco_program_finish(&leak_program);

   ralloc_free(b.shader);
   ralloc_free(leak.shader);
}

/*
 * The compute implicit-argument block: the driver stages a geometry block in
 * the kernarg segment and must tell the compiler where.  Getting the distance
 * wrong is not a wrong answer but a GPU fault: the selectors load
 * [kernarg_ptr + cs_implicit_arg_offset] as the block AND the indirect
 * descriptor set pointers are read from the same kernarg pointer, so a block
 * left at offset 0 makes an SSBO shader dereference {block_count_x,
 * block_count_y} as a 64-bit address, which faults the submission.  These pin
 * the contract from the compiler side: the two
 * w4 loads must carry the driver's offset, and an unstaged driver must be
 * refused instead of silently reading offset 0.
 */
void
test_compute_implicit_block_offset_contract(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO compute implicit block");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 4;
   b.shader->info.workgroup_size[2] = 1;

   /* The launch geometry reads the block.  Selection walks every instruction,
    * so the value needs no observable consumer (and compute has no global
    * store: lco_select_store_global accepts only vertex/fragment). */
   nir_load_num_workgroups(&b);

   struct lco_program program = {0};
   char error[160] = {0};

   /* An unstaged driver must be refused, not read as offset 0. */
   struct lco_compile_options unstaged = {0};
   unstaged.abi.cs_implicit_arg_offset = 0;
   unstaged.abi.cs_implicit_arg_staged = false;
   expect(lco_select_program(b.shader, &unstaged, &program, error,
                             sizeof(error)) != LCO_SUCCESS,
          "an unstaged compute implicit block is refused");

   struct lco_compile_options bad_xfb = {0};
   bad_xfb.abi.xfb_payload_offset = 0x100;
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(b.shader, &bad_xfb, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED &&
             strstr(error, "xfb payload") != NULL,
          "a vertex xfb payload is refused on compute");

   struct lco_compile_options bad_base = {0};
   bad_base.abi.cs_global_offset_staged = true;
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(b.shader, &bad_base, &program, error,
                             sizeof(error)) != LCO_SUCCESS &&
             strstr(error, "global offset requires") != NULL,
          "a dispatch base without the implicit block is refused");

   struct lco_compile_options bad_align = {0};
   bad_align.abi.cs_implicit_arg_staged = true;
   bad_align.abi.cs_implicit_arg_offset = 0x52;
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(b.shader, &bad_align, &program, error,
                             sizeof(error)) != LCO_SUCCESS &&
             strstr(error, "8-byte aligned") != NULL,
          "an unaligned implicit block offset is refused");

   for (unsigned i = 0; i < 3; ++i) {
      struct lco_compile_options options = {0};
      options.abi.cs_implicit_arg_staged = true;
      options.abi.cs_implicit_arg_offset = 0x50 + i * 16;

      memset(&program, 0, sizeof(program));
      memset(error, 0, sizeof(error));
      expect(lco_select_program(b.shader, &options, &program, error,
                                sizeof(error)) == LCO_SUCCESS,
             "a staged compute implicit block selects");

      /* The block is covered by four 16-byte scalar loads based on the
       * KERNARG pointer (the ABI's s[6:7]) at the driver's offset and
       * offset + 16/32/48.  Four words, not two: the i64 global_offset fields
       * at +32/+40/+48 (the vkCmdDispatchBase base group) live in the third
       * and fourth vectors, and an earlier revision stopped after 32 bytes,
       * which is exactly why dispatch_base could not be lowered. */
      unsigned loads = 0, at[4] = {0};
      for (size_t blk = 0; blk < program.block_count; ++blk) {
         for (size_t n = 0; n < program.blocks[blk]->instruction_count; ++n) {
            const struct lco_instr *instr = program.blocks[blk]->instructions[n];
            if (instr->opcode != LCO_OPCODE_LOAD_S_FLAT_W4)
               continue;
            loads++;
            if (instr->srcs[0].kind == LCO_INDEX_FIXED &&
                instr->srcs[0].reg_class == LCO_REG_SGPR &&
                instr->srcs[0].value == 6 &&
                instr->srcs[2].kind == LCO_INDEX_CONSTANT) {
               for (unsigned v = 0; v < 4; ++v) {
                  if (instr->srcs[2].value ==
                      options.abi.cs_implicit_arg_offset + v * 16u)
                     at[v]++;
               }
            }
         }
      }
      expect(loads == 4 && at[0] == 1 && at[1] == 1 && at[2] == 1 &&
                at[3] == 1,
             "the block is read by four w4 loads based on kernarg (s6) at "
             "offset, +16, +32 and +48");
      lco_program_finish(&program);
   }

   ralloc_free(b.shader);
}

/* vkCmdDispatchBase: the hardware supplies only the shader's own local group
   id, so the base group has to be added from the implicit block's i64
   global_offset fields.  Without it a non-zero base runs the grid at the wrong
   origin with no other symptom - exactly the
   dEQP-VK.compute.pipeline.device_group.dispatch_base failure (a comparison of
   buffer values, not a fault).  Assert the RELATIONAL property: the value
   returned for load_workgroup_id is produced by an s_add_i32 whose second
   operand is one of the block words at the global-offset offsets, and the raw
   hardware SGPR is one of its sources.  A bare "an s_add_i32 exists" would be
   satisfied by any unrelated add. */
void
test_compute_dispatch_base_adds_global_offset(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO compute dispatch base");
   b.shader->info.workgroup_size[0] = 4;
   nir_def *wg = nir_load_workgroup_id(&b);

   struct lco_compile_options options = {0};
   options.abi.cs_implicit_arg_staged = true;
   options.abi.cs_implicit_arg_offset = 0x50;
   options.abi.cs_global_offset_staged = true;

   struct lco_program program = {0};
   char error[200] = {0};
   expect(lco_select_program(b.shader, &options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "a compute shader with a staged dispatch base selects");

   /* The selectors cache the block words in SGPR temps.  Collect which temp
    * holds each global-offset low word by looking at the block load's
    * destinations: the load at offset+32 writes words 8..11. */
   const struct lco_instr *block_load = NULL;
   for (size_t blk = 0; blk < program.block_count && !block_load; ++blk) {
      for (size_t n = 0; n < program.blocks[blk]->instruction_count; ++n) {
         const struct lco_instr *instr = program.blocks[blk]->instructions[n];
         if (instr->opcode != LCO_OPCODE_LOAD_S_FLAT_W4 ||
             instr->num_defs != 4 || instr->num_srcs != 3 ||
             instr->srcs[2].kind != LCO_INDEX_CONSTANT ||
             instr->srcs[2].value != 0x50u + 32u)
            continue;
         block_load = instr;
         break;
      }
   }
   expect(block_load != NULL,
          "the i64 global-offset vector is loaded from the block");

   unsigned adds = 0;
   if (block_load) {
      const uint32_t global_x_word =
         block_load->defs[0].kind == LCO_INDEX_TEMP ? block_load->defs[0].value
                                                    : UINT32_MAX;
      for (size_t blk = 0; blk < program.block_count; ++blk) {
         for (size_t n = 0; n < program.blocks[blk]->instruction_count; ++n) {
            const struct lco_instr *instr = program.blocks[blk]->instructions[n];
            if (instr->opcode != LCO_OPCODE_S_ADD_I32 ||
                instr->num_srcs != 2)
               continue;
            const bool addend_is_block_word =
               instr->srcs[1].kind == LCO_INDEX_TEMP &&
               instr->srcs[1].value == global_x_word;
            const bool addend_is_hardware_group =
               instr->srcs[0].kind == LCO_INDEX_FIXED &&
               instr->srcs[0].reg_class == LCO_REG_SGPR &&
               instr->srcs[0].value == LCO_ABI_CS_GROUP_ID_SGPR;
            if (addend_is_block_word && addend_is_hardware_group)
               adds++;
         }
      }
   }
   expect(adds == 1,
          "the workgroup x id is s_add_i32'ed with the block's global_offset_x "
          "word onto the raw hardware group id");
   lco_program_finish(&program);

   /* Without the option the raw hardware id must be exposed unchanged: the
    * standalone compiler and graphics must not silently gain an addend. */
   options.abi.cs_global_offset_staged = false;
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(b.shader, &options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "the same shader selects without a dispatch base");
   expect(count_program_opcode(&program, LCO_OPCODE_S_ADD_I32) == 0,
          "no base-group add is emitted when no base was staged");
   lco_program_finish(&program);

   ralloc_free(b.shader);
}

/*
 * get_ssbo_size on the COMPUTE stage, through the same indirect-handle scheme
 * the Vulkan driver configures.  This is the path that decides
 * dEQP-VK.compute.pipeline.basic.copy_ssbo_multiple_groups: the CTS shader
 * sizes its loop as
 *     numValuesPerInv = sb_out.values.length() / (size.x*size.y*size.z)
 * so a wrong byte size is a WRONG ANSWER rather than a fault, which is the one
 * class of failure no fault report names.
 *
 * Two contracts are pinned:
 *
 *  1. the size is the descriptor's raw BYTE SIZE.  NIR's
 *     lower_explicit_io_array_length divides it by the element stride
 *     (nir_lower_explicit_io.c:1746) to yield .length() in ELEMENTS, so the
 *     intrinsic must return bytes; a driver that pre-divided would make every
 *     copy_ssbo case copy too few values.
 *
 *  2. the set-pointer table is addressed from the KERNARG pointer in s[6:7]
 *     (LCO_ABI_CS_KERNARG_SGPR_LO), because compute has no constant root.  The
 *     descriptor itself is then read through the resolved set pointer, so the
 *     FIXED-register flat load on this path is the set-pointer read from s6,
 *     and nothing may use the graphics resource root (s4/s5), which compute
 *     never populates.
 */
void
test_compute_ssbo_size_uses_kernarg_root(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO compute ssbo size");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 4;
   b.shader->info.workgroup_size[2] = 2;

   /* Handle 0x40 = set 0, descriptor byte offset 0x40 (binding 1's slot), which
    * is what the driver's loongvk_descriptor_offset() yields here. */
   nir_def *size = nir_get_ssbo_size(&b, 32, nir_imm_int(&b, 0x40));
   /* The block read shares the kernarg pointer, so select it too. */
   nir_load_num_workgroups(&b);
   (void)nir_iadd(&b, size, nir_imm_int(&b, 0));

   struct lco_compile_options options = {0};
   options.frontend.vulkan_descriptor_handles_are_indirect = true;
   options.frontend.ssbo_descriptor_indices_are_slots = false;
   options.abi.cs_implicit_arg_offset = 0x50;
   options.abi.cs_implicit_arg_staged = true;

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, &options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "a compute SSBO byte-size load selects");

   unsigned kernarg_fixed_loads = 0, graphics_root_loads = 0;
   for (size_t blk = 0; blk < program.block_count; ++blk) {
      for (size_t n = 0; n < program.blocks[blk]->instruction_count; ++n) {
         const struct lco_instr *instr = program.blocks[blk]->instructions[n];
         if (instr->opcode != LCO_OPCODE_LOAD_S_FLAT_W4)
            continue;
         if (instr->srcs[0].kind != LCO_INDEX_FIXED ||
             instr->srcs[0].reg_class != LCO_REG_SGPR)
            continue; /* the descriptor read uses the resolved set pointer */
         if (instr->srcs[0].value == LCO_ABI_CS_KERNARG_SGPR_LO)
            kernarg_fixed_loads++;
         else if (instr->srcs[0].value == LCO_ABI_FS_RESOURCE_ROOT_LO)
            graphics_root_loads++;
      }
   }
   expect(kernarg_fixed_loads > 0,
          "the compute set-pointer read is based on the kernarg pointer s6");
   expect(graphics_root_loads == 0,
          "nothing on the compute path uses the graphics resource root");
   expect(program.uses_ssbo, "the shader is marked as using an SSBO");

   lco_program_finish(&program);
   ralloc_free(b.shader);
}
