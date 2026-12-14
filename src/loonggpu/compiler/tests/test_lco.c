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

#include "lco_eval.h"
#include "lco_test_util.h"
#include "lco_test_shared.h"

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

nir_shader *
build_divergent_while_break_shader(void)
{
   /* A lane can leave at the header or after the body has computed a
    * candidate value for the following iteration. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "divergent loop exit values");
   b.shader->info.workgroup_size[0] = LCO_EVAL_LANES;
   nir_def *lane = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *offset = nir_ishl_imm(&b, lane, 2);
   nir_def *seed = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0), offset, .align_mul = 4);
   nir_loop *loop = nir_push_loop(&b);
   nir_phi_instr *phi = nir_phi_instr_create(b.shader);
   nir_def_init(&phi->instr, &phi->def, 1, 32);
   nir_phi_instr_add_src(phi, nir_def_block(seed), seed);
   nir_block *header = nir_cursor_current_block(b.cursor);
   nir_def *r = &phi->def;

   /* LCSSA must preserve this constant descriptor across both exits. */
   nir_def *output_descriptor = nir_imm_int(&b, 0);
   nir_break_if(&b, nir_uge(&b, r, nir_imm_int(&b, 100)));
   nir_def *doubled = nir_ishl(&b, r, nir_imm_int(&b, 1));
   /* Match the SPIR-V/GLSL shape: continue while the body condition is
    * true, and put the divergent break in the else arm. */
   nir_if *stop = nir_push_if(&b, nir_uge(&b, nir_imm_int(&b, 50), doubled));
   nir_push_else(&b, NULL);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, stop);

   nir_phi_instr_add_src(phi, nir_cursor_current_block(b.cursor), doubled);
   nir_instr_insert(nir_before_block(header), &phi->instr);
   nir_pop_loop(&b, loop);

   nir_store_ssbo(&b, r, output_descriptor, offset, .align_mul = 4, .write_mask = 1);
   nir_validate_shader(b.shader, "divergent loop input");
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
      .test_options = &(const struct lco_test_options){
         .disable_pre_scratch_spill = true,
         .disable_scratch_retry = true,
         .disable_pressure_remat_retry = true,
      },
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

/* Export the incoming position directly. All four words already have a
 * physical register, so the driver need not provision private spill storage. */
static void
test_vertex_export_without_scratch(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_VERTEX);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_siowrrot_imm_c4(&builder, lco_fixed(LCO_REG_VGPR, 0),
                                    lco_fixed(LCO_REG_VGPR, 1), lco_fixed(LCO_REG_VGPR, 2),
                                    lco_fixed(LCO_REG_VGPR, 3), lco_constant(0),
                                    lco_constant(4), lco_constant(0), lco_constant(0)) &&
             lco_build_sioexport(&builder, lco_constant(0), lco_constant(4)) &&
             lco_build_exit(&builder), "build a direct vertex export");

   setenv("LCO_IR_SPILL_FORCE", "1", 1);
   struct lco_binary binary = {0};
   const struct lco_compile_options options = {
      .abi.graphics_scratch_staged = true,
   };
   expect(lco_compile_program(&program, &options, &binary) == LCO_SUCCESS,
          binary.error);
   expect(binary.info.scratch_size == 0,
          "a direct export needs no private spill allocation");
   lco_binary_finish(&binary);
   lco_program_finish(&program);
}

/* The shipping shape: a vertex shader whose pressure is pure ALU.  With the
 * scratch window staged it must compile; the hazard self-check inside the spill
 * is what used to refuse it (see the A5 note in lco_spill.c). */
void
test_vertex_alu_pressure_compiles_with_scratch(void)
{
   nir_shader *nir = build_vertex_alu_pressure_nir_count(300);
   const struct lco_compile_options staged = {
      .test_options = &(const struct lco_test_options){
         .disable_pre_scratch_spill = true,
         .disable_scratch_retry = true,
         .disable_pressure_remat_retry = true,
      },
      .abi.graphics_scratch_staged = true,
   };
   struct lco_binary binary = {0};
   const enum lco_status status = lco_compile_shader_nir(nir, &staged, &binary);
   if (status != LCO_SUCCESS)
      fprintf(stderr, "alu-pressure compile: %s%c", binary.error, 10);
   expect(status == LCO_SUCCESS,
          "pure-ALU vertex pressure compiles with a staged scratch window");
   expect(binary.info.scratch_size <= LCO_SCRATCH_MAX_BYTES,
          "the vertex driver can provision any scratch used by this schedule");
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
   nir_shader *staged_nir = nir_shader_clone(NULL, nir);
   expect(staged_nir != NULL, "clone the pressure shader for the staged retry");
   const struct lco_compile_options staged = {
      .test_options = &(const struct lco_test_options){
         .disable_pre_scratch_spill = true,
         .disable_scratch_retry = true,
         .disable_pressure_remat_retry = true,
      },
      .abi.graphics_scratch_staged = true,
   };
   struct lco_binary binary = {0};
   struct lco_compile_options refused = staged;
   refused.abi.graphics_scratch_staged = false;
   expect(lco_compile_shader_nir(nir, &refused, &binary) != LCO_SUCCESS,
          "a vertex shader over the file is refused without a window");
   expect(binary.failure == LCO_FAILURE_VGPR_EXHAUSTED,
          "the vertex refusal is reported as VGPR exhaustion");
   expect(strstr(binary.error, "scratch window") && strstr(binary.error, "did not stage"),
          "the diagnostic identifies the unstaged vertex scratch window");
   expect(!binary.code && !binary.code_size, "the failed request leaves no vertex binary");
   lco_binary_finish(&binary);
   const enum lco_status staged_status =
      lco_compile_shader_nir(staged_nir, &staged, &binary);
   if (staged_status != LCO_SUCCESS)
      fprintf(stderr, "staged vertex pressure compile: %s%c", binary.error, 10);
   expect(staged_status == LCO_SUCCESS,
          "the staged scratch window compiles the vertex shader");
   expect(binary.info.scratch_size > 0,
          "the binary reports the per-invocation scratch size");
   expect(binary.info.scratch_size <= LCO_SCRATCH_MAX_BYTES,
          "the reported scratch size stays inside the cap");
   lco_binary_finish(&binary);
   ralloc_free(nir);
   ralloc_free(staged_nir);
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
      .test_options = &(const struct lco_test_options){
         .disable_pre_scratch_spill = true,
         .disable_scratch_retry = true,
      },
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
   struct lco_test_options controls = *options.test_options;
   controls.disable_pressure_remat_retry = true;
   no_retry.test_options = &controls;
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

/* P4/WP-31 (tests/corpus/local2d_spill.comp): a 2D workgroup whose lane word
 * cannot be encoded inline.
 *
 * The lane index is v0 + local_x * (v1 + local_y * v2).  With local_x = 128 the
 * multiplier is 128 and local_x * local_y is 256; both are outside the inline
 * VOP constant set (lco_vop_constant_selector takes 0..64, -16..-1 and the
 * eleven specials, and test_lco_isel.c pins that 65 is unencodable).  The
 * spill's lane word used to leave them as raw VOP3 sources, so the packer
 * refused the whole shader with "v_mad_u32 requires an 8-bit VGPR destination
 * and three VOP sources".  Materialising the dimension first makes the same
 * shape pack.
 *
 * The spill is forced through the debug knob on purpose: only a shader that
 * actually spills reaches the lane word, so a shape that happens to fit the
 * register file would prove nothing.  The corpus file is the same shape through
 * the GLSL frontend; this test pins the packer gate in the unit suite.
 *
 * Pre-fix: "MESA_SHADER_COMPUTE: unencodable: v_mad_u32 requires an 8-bit VGPR
 * destination and three VOP sources" (verified with a HEAD-source build). */
static void
test_s1_2d_workgroup_spill(void)
{
   const struct lco_compile_options options = {
      .test_options = &(const struct lco_test_options){
         .disable_pressure_remat_retry = true,
      },
      .validate_ir = true,
      .abi.cs_implicit_arg_staged = true,
      .abi.cs_push_constant_staged = true,
   };
   unsetenv("LOONG_SCRATCH_SPILL");
   /* The value is the number of values the pre-selection spill parks. */
   setenv("LOONGVK_PROBE_FORCE_SCRATCH_SPILL", "16", 1);
   setenv("LCO_RA_IR_SPILL", "0", 1);

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO 2D workgroup spill shape");
   b.shader->info.workgroup_size[0] = 128;
   b.shader->info.workgroup_size[1] = 2;
   nir_def *index = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 4);
   /* A chain that keeps every value live at the store, so the forced spill has
    * something to park. */
   nir_def *values[40];
   values[0] = nir_i2f32(&b, index);
   for (unsigned i = 1; i < 40; ++i) {
      nir_def *scaled =
         nir_fmul(&b, values[i - 1], nir_imm_float(&b, 1.0001f));
      values[i] = nir_fadd(&b, scaled, nir_imm_float(&b, (float)i));
   }
   nir_def *sum = values[0];
   for (unsigned i = 1; i < 40; ++i)
      sum = nir_fadd(&b, sum, values[i]);
   nir_store_ssbo(&b, nir_f2u32(&b, sum), nir_imm_int(&b, 0),
                  nir_imm_int(&b, 4), .write_mask = 1, .align_mul = 4);

   struct lco_binary binary = {0};
   const enum lco_status status =
      lco_compile_shader_nir(b.shader, &options, &binary);
   if (status != LCO_SUCCESS)
      fprintf(stderr, "2D workgroup spill compile failed: %s\n", binary.error);
   expect(status == LCO_SUCCESS,
          "a 2D workgroup with a spill packs its lane word");
   expect(binary.info.scratch_size > 0,
          "the forced spill really uses the scratch segment");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);

   unsetenv("LOONGVK_PROBE_FORCE_SCRATCH_SPILL");
   unsetenv("LCO_RA_IR_SPILL");
}

/* F2: a temporary that is read but never written is invalid IR.  The
 * dominance pass covers temporary operands only, so this is where the
 * contract "every temporary read has a definition that reaches it" is
 * pinned.  Fixed registers are deliberately out of scope: the ABI supplies
 * them and they may be defined in another block, which is why the pass does
 * not require them to be dominated.
 */
static void
test_dominance_rejects_a_temporary_read_with_no_definition(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index undefined = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index result = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_add_f32(&builder, result, undefined,
                              lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_exit(&builder),
          "build a read of a temporary nothing defines");
   char error[192] = {0};
   expect(!lco_validate_dominance(&program, NULL, error, sizeof(error)),
          "a temporary read with no definition is rejected");
   lco_program_finish(&program);
}

/* The other half of F2: the relaxations that make de-SSA IR legal have to
 * stay.  A value defined once per incoming edge (the copies a phi lowers to)
 * is read in the merge where neither edge dominates, and that is correct
 * code; the pass has to accept it. */
static void
test_dominance_accepts_phi_edge_copies(void)
{
   const struct lco_index predicate = lco_fixed(LCO_REG_LANE_MASK, 0);
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *entry = lco_program_create_block(&program);
   struct lco_block *left = lco_program_create_block(&program);
   struct lco_block *right = lco_program_create_block(&program);
   struct lco_block *merge = lco_program_create_block(&program);
   expect(entry && left && right && merge, "create the diamond");
   const struct lco_index shared = lco_temp(&program, LCO_REG_VGPR);
   struct lco_instr *branch = lco_instr_create(LCO_OPCODE_CB);
   expect(branch && lco_instr_set_src(branch, 0, predicate) &&
             lco_instr_set_src(branch, 1, lco_constant(2)) &&
             lco_block_add_instr(entry, branch),
          "branch to the right arm");
   struct lco_block *arms[2] = {left, right};
   for (unsigned i = 0; i < 2; ++i) {
      struct lco_instr *define = lco_instr_create(LCO_OPCODE_V_ADD_F32);
      struct lco_instr *jump = lco_instr_create(LCO_OPCODE_B);
      expect(define && jump && lco_instr_set_def(define, 0, shared) &&
                lco_instr_set_src(define, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
                lco_instr_set_src(define, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
                lco_block_add_instr(arms[i], define) &&
                lco_instr_set_src(jump, 0, lco_constant(3)) &&
                lco_block_add_instr(arms[i], jump),
             "define the value on each edge");
   }
   struct lco_instr *use = lco_instr_create(LCO_OPCODE_V_ADD_F32);
   struct lco_instr *exit = lco_instr_create(LCO_OPCODE_EXIT);
   expect(use && exit &&
             lco_instr_set_def(use, 0, lco_temp(&program, LCO_REG_VGPR)) &&
             lco_instr_set_src(use, 0, shared) &&
             lco_instr_set_src(use, 1, lco_fixed(LCO_REG_VGPR, 2)) &&
             lco_block_add_instr(merge, use) && lco_block_add_instr(merge, exit),
          "read the merged value");
   char error[192] = {0};
   expect(lco_validate_dominance(&program, NULL, error, sizeof(error)),
          "a phi edge copy is accepted: every path defines the value");
   lco_program_finish(&program);
}

#define RUN_TEST(fn) \
   do { \
      if (!filter || strcmp(filter, #fn) == 0) { \
         lco_test_current_name = #fn; \
         fn; \
         ++ran; \
         lco_test_env_restore(); \
      } \
   } while (0)

int
main(int argc, char **argv)
{
   if (argc > 2)
      return 2;
   const char *filter = argc == 2 ? argv[1] : NULL;
   unsigned ran = 0;
   glsl_type_singleton_init_or_ref();
   /* Every test inherits the environment this binary was started with; a knob
    * a test leaves behind is put back before the next one (lco_test_util.c). */
   lco_test_env_snapshot();

   RUN_TEST(test_pack_operand_refusals());
   RUN_TEST(test_wait_repair_widens_unknown_domain());
   RUN_TEST(test_compute_shared_exchange());
   RUN_TEST(test_compute_shared_partial_store());
   RUN_TEST(test_compute_shared_vector_load());
   RUN_TEST(test_compute_workgroup_private_array());
   RUN_TEST(test_compute_subgroup_gather());
   RUN_TEST(test_compute_invocation_endpoints());
   RUN_TEST(test_compute_shuffle_branches());
   RUN_TEST(test_compute_barrier_execution_scope());
   RUN_TEST(test_compute_boolean_phi());
   RUN_TEST(test_live_predicate_full_scalar_file());
   RUN_TEST(test_memory_predicate_effects());
   RUN_TEST(test_selected_and_allocated_arm_gates());
   RUN_TEST(test_loop_gate_arguments());
   RUN_TEST(test_lane_coverage());
   RUN_TEST(test_scalar_value_effects());
   RUN_TEST(test_mask_emit_pj2_must_match_the_allocation());
   RUN_TEST(test_mask_emit_explicit_exec_read());
   RUN_TEST(test_mask_emit_edge_arguments());
   RUN_TEST(test_mask_emit_preserves_sio_mask_at_join());
   RUN_TEST(test_mask_emit_rejects_two_mask_writes());
   RUN_TEST(test_mask_emit_parallel_swap());
   RUN_TEST(test_mask_emit_copies_tied_merge_input());
   RUN_TEST(test_mask_emit_places_merge_initializers());
   RUN_TEST(test_six_word_sampler_transfer());
   RUN_TEST(test_masked_rd8());
   RUN_TEST(test_mask_emit_retry());
   RUN_TEST(test_pj2_selector_refusals());
   RUN_TEST(test_validation());
   RUN_TEST(test_ra_and_unlowered_pseudo());
   RUN_TEST(test_texture_descriptor_tuple_liveness());
   RUN_TEST(test_cross_class_copy_diagnostic());
   RUN_TEST(test_f64_pair_refusals());
   RUN_TEST(test_f64_compile());
   RUN_TEST(test_f64_unary_compile());
   RUN_TEST(test_bool_invert_isel());
   RUN_TEST(test_lco_fold_redundant_flush());
   RUN_TEST(test_bool_lane_results());
   RUN_TEST(test_bool_round_trip_reaching_mask());
   RUN_TEST(test_int64_alu_lowering_compile());
   RUN_TEST(test_geometry_int64_divmod_size());
   RUN_TEST(test_int64_add_rd8_carry());
   RUN_TEST(test_int64_subtract());
   RUN_TEST(test_int64_vector_shuffle_compiles());
   RUN_TEST(test_compiler_concurrent_compiles());
   RUN_TEST(test_int64_indirect_temp_lowering_compile());
   RUN_TEST(test_split_two_address_refused());
   RUN_TEST(test_rd8_scalar_word());
   RUN_TEST(test_buffer_atomic_operand_refusals());
   RUN_TEST(test_dp4a_isel());
   RUN_TEST(test_park_ir_spill_parks_pressure());
   RUN_TEST(test_park_unparkable_shape_fails_structured());
   RUN_TEST(test_park_disabled_carriers());
   RUN_TEST(test_streamout_compile());
   RUN_TEST(test_streamout_oom_cleanup());
   RUN_TEST(test_divergent_break_values());
   RUN_TEST(test_loop_header_exit_values());
   RUN_TEST(test_break_after_inner_loop());
   RUN_TEST(test_early_exit_phi_sources());
   RUN_TEST(test_two_exit_loop());
   RUN_TEST(test_dominance_rejects_a_temporary_read_with_no_definition());
   RUN_TEST(test_dominance_accepts_phi_edge_copies());
   RUN_TEST(test_ssa_phi_swap_is_per_edge());
   RUN_TEST(test_copy_loop_carried_value());
   RUN_TEST(test_loop_phi_rotation());
   RUN_TEST(test_ra_loop_redefinition());
   RUN_TEST(test_ra_scattered_source_group());
   RUN_TEST(test_ra_copy_and_ordinary_definition());
   RUN_TEST(test_ra_liveness_and_fixed_resources());
   RUN_TEST(test_post_ra_scalar_mask_uses());
   RUN_TEST(test_ra_reserves_const_root_for_ssbo_only());
   RUN_TEST(test_spill_slot_reuse_blind_spot());
   RUN_TEST(test_mirrored_loop_stores());
   RUN_TEST(test_ir_spill_parks_a_loop_carried_value());
   RUN_TEST(test_ra_fixed_register_overflow());
   RUN_TEST(test_ra_hardware_register_bounds());
   RUN_TEST(test_stage_scalar_windows());
   RUN_TEST(test_vgpr_pressure_without_a_spiller());
   RUN_TEST(test_use_before_definition());
   RUN_TEST(test_ssa_register_class_mismatch());
   RUN_TEST(test_definition_flow_loop_header());
   RUN_TEST(test_definition_flow_undefined_predecessor());
   RUN_TEST(test_compile_target());
   RUN_TEST(test_grouped_ra_and_parallelcopy_lowering());
   RUN_TEST(test_constant_control_flow_cleanup());
   RUN_TEST(test_bitfield_nir_lowering());
   RUN_TEST(test_bitfield_full_width_lowering());
   RUN_TEST(test_quad_broadcast_write_mask());
   RUN_TEST(test_post_ra_quad_partial_write());
   RUN_TEST(test_fragment_derivative_contract());
   RUN_TEST(test_fragment_derivative_export_order());
   RUN_TEST(test_phi_conditional_edges());
   RUN_TEST(test_phi_conditional_backedge());
   RUN_TEST(test_compare_results());
   RUN_TEST(test_native_specialized_nir_preprocess());
   RUN_TEST(test_s5_native_nir_preprocess());
   RUN_TEST(test_constant_output(MESA_SHADER_VERTEX, VARYING_SLOT_POS,
                                 "LCO constant position VS"));
   RUN_TEST(test_constant_output(MESA_SHADER_FRAGMENT, FRAG_RESULT_COLOR,
                                 "LCO constant color FS"));
   RUN_TEST(test_partial_output_export());
   RUN_TEST(test_preprocessed_constant_expression());
   RUN_TEST(test_preprocessed_function_temp_gate());
   RUN_TEST(test_ssbo_copy_and_partial_store());
   RUN_TEST(test_pressure_300_values());
   RUN_TEST(test_vertex_export_without_scratch());
   RUN_TEST(test_vertex_pressure_compiles_with_scratch());
   RUN_TEST(test_vertex_alu_pressure_compiles_with_scratch());
   RUN_TEST(test_ssbo_descriptor_modes());
   RUN_TEST(test_ssbo_atomic_isel());
   RUN_TEST(test_ssbo_atomic_cmpswap_only_sets_uses_ssbo());
   RUN_TEST(test_ssbo_flat_atomic_isel());
   RUN_TEST(test_atomic_wait_consumers());
   RUN_TEST(test_wait_before_workgroup_barrier());
   RUN_TEST(test_acquire_between_loads());
   RUN_TEST(test_physical_loop_store_wait());
   RUN_TEST(test_hazard_wait_guard());
   RUN_TEST(test_divergent_if_role_owners());
   RUN_TEST(test_loop_dispatch_edges());
   RUN_TEST(test_dag_gate_contract());
   RUN_TEST(test_dag_permutation_contract());
   RUN_TEST(test_hazard_verifier_across_blocks());
   RUN_TEST(test_hazard_scalar_wait_guard());
   RUN_TEST(test_uniform_narrowing_gate());
   RUN_TEST(test_uniform_reaching_reload());
   RUN_TEST(test_masked_lds_spill_reload());
   RUN_TEST(test_ssbo_dynamic_addressing());
   RUN_TEST(test_ubo_dynamic_address_contract());
   RUN_TEST(test_ubo_select_table());
   RUN_TEST(test_ubo_uniform_dynamic_row());
   RUN_TEST(test_ubo_window_read_values());
   RUN_TEST(test_ubo_scalar_offset_beyond_16_bits());
   RUN_TEST(test_robust_ubo_constant_end_address());
   RUN_TEST(test_validate_rejects_structural_breaks());
   RUN_TEST(test_switch_fallthrough_shape());
   RUN_TEST(test_switch_series_and_late_width());
   RUN_TEST(test_optimize_rejects_a_leaked_phi());
   RUN_TEST(test_dominance_needs_a_reaching_definition());
   RUN_TEST(test_boolean_branch_stores());
   RUN_TEST(test_gs_varying_window_limit());
   RUN_TEST(test_gs_varying_limit_in_loop());
   RUN_TEST(test_eval_models_the_lane_mask_file());
   RUN_TEST(test_eval_models_divergent_control_flow());
   RUN_TEST(test_eval_handles_nested_masks_at_scale());
   RUN_TEST(test_nested_if_parent_writes());
   RUN_TEST(test_allocation_variants_compute_the_same_values());
   RUN_TEST(test_scalar_parallel_copy_cycle());
   RUN_TEST(test_parallel_copy_file_end());
   RUN_TEST(test_parallel_copy_sio_descriptor());
   RUN_TEST(test_parallel_copy_full_file());
   RUN_TEST(test_parallel_copy_source_matrix());
   RUN_TEST(test_branches_compute_the_same_values());
   RUN_TEST(test_phi_merges_compute_the_same_values());
   RUN_TEST(test_load_fold_stops_at_a_store());
   RUN_TEST(test_vn_conditional_operand());
   RUN_TEST(test_vn_changed_gate());
   RUN_TEST(test_vn_predicate_home());
   RUN_TEST(test_optimizer_rounds());
   RUN_TEST(test_optimizer_round_limit());
   RUN_TEST(test_root_fetch_reads_current_address());
   RUN_TEST(test_dead_private_records());
   RUN_TEST(test_load_cse_failure_reason());
   RUN_TEST(test_branch_targets_stay_inside_the_block_table());
   RUN_TEST(test_ssbo_scope_gates());
   RUN_TEST(test_linked_varying_pair());
   RUN_TEST(test_linked_point_coordinate_varying_pair());
   RUN_TEST(test_vertex_edge_flag_export());
   RUN_TEST(test_vertex_attribute_table_bounds());
   RUN_TEST(test_vertex_clip_distance_export());
   RUN_TEST(test_legacy_texture_varying_pair());
   RUN_TEST(test_aliased_vertex_varying_gate());
   RUN_TEST(test_gs_large_input_reductions());
   RUN_TEST(test_gs_distance_input_read_dedup());
   RUN_TEST(test_gs_large_static_emit_indices());
   RUN_TEST(test_gs_position_only_route_capacity());
   RUN_TEST(test_gs_dynamic_three_emit_fallback());
   RUN_TEST(test_gs_emit_boundary());
   RUN_TEST(test_gs_invocation_input());
   RUN_TEST(test_cross_block_scc_writer());
   RUN_TEST(test_adjacent_condition_branch());
   RUN_TEST(test_partial_write_at_join());
   RUN_TEST(test_mask_install_snapshot());
   RUN_TEST(test_mask_refill_join());
   RUN_TEST(test_mask_residency_boundary());
   RUN_TEST(test_linear_tuple_subviews());
   RUN_TEST(test_tuple_copy_affinity());
   RUN_TEST(test_flat_cmpswap_tuple());
   RUN_TEST(test_nested_loop_pins());
   RUN_TEST(test_scalar_tuple_capacity());
   RUN_TEST(test_gs_window_preserves_constant_root());
   RUN_TEST(test_gs_compatibility_outputs());
   RUN_TEST(test_gs_emit_primitives());
   RUN_TEST(test_gs_output_vertices_gate());
   RUN_TEST(test_multiple_varying_pair());
   RUN_TEST(test_fragment_terminate_contract());
   RUN_TEST(test_fragment_terminate_lane_stores());
   RUN_TEST(test_gate_pressure_admission());
   RUN_TEST(test_mask_gate_dominating_definition());
   RUN_TEST(test_fragment_uniform_loop_restores_exact_mask());
   RUN_TEST(test_fragment_wqm_loop_parents());
   RUN_TEST(test_fragment_divergent_loop_derivative());
   RUN_TEST(test_fragment_read_first_in_divergent_loop());
   RUN_TEST(test_fragment_divergent_loop_terminate());
   RUN_TEST(test_fragment_point_coordinate_input());
   RUN_TEST(test_integer_texel_fetch_targets());
   RUN_TEST(test_integer_fragment_exports());
   RUN_TEST(test_narrow_integer_shifts());
   RUN_TEST(test_integer_alu_selection());
   RUN_TEST(test_narrow_boolean_to_integer());
   RUN_TEST(test_repeated_integer_additions());
   RUN_TEST(test_native_gather_isel());
   RUN_TEST(test_native_gather_fail_closed());
   RUN_TEST(test_texture_size_results());
   RUN_TEST(test_texture_access_contract());
   RUN_TEST(test_volume_filter_format_branch());
   RUN_TEST(test_anisotropic_query_lod());
   RUN_TEST(test_cube_filter_branches());
   RUN_TEST(test_shadow_gradient_offset_tuple());
   RUN_TEST(test_sampler_lod_table_bounds());
   RUN_TEST(test_geometry_cube_sampling_loops());
   RUN_TEST(test_push_constant_contract());
   RUN_TEST(test_instance_id_contract());
   RUN_TEST(test_base_instance_contract());
   RUN_TEST(test_shader_draw_parameters_contract());
   RUN_TEST(test_view_index_contract());
   RUN_TEST(test_compute_implicit_block_offset_contract());
   RUN_TEST(test_select_oom_cleanup_phi());
   RUN_TEST(test_register_class_redefinition_rejected());
   RUN_TEST(test_completed_merge_load());
   RUN_TEST(test_control_flow_dominance());
   RUN_TEST(test_cfg_repeated_dominance());
   RUN_TEST(test_scc_temporary_aliasing());
   RUN_TEST(test_scc_conflict_placement());
   RUN_TEST(test_scalar_park_across_lane_change());
   RUN_TEST(test_scalar_park_vector_capacity());
   RUN_TEST(test_scalar_park_allocation_failure());
   RUN_TEST(test_convex_preserves_source_modifiers());
   RUN_TEST(test_convex_preserves_latch_value_at_entry());
   RUN_TEST(test_ra_forward_live_in());
   RUN_TEST(test_ra_live_out_after_last_use());
   RUN_TEST(test_ra_verify_accepts_an_allocated_program());
   RUN_TEST(test_ra_verify_reaching_words());
   RUN_TEST(test_ra_verify_mask_and_scc());
   RUN_TEST(test_ra_verify_tied_mask());
   RUN_TEST(test_ra_verify_rejects_a_leftover_temporary());
   RUN_TEST(test_ra_verify_rejects_an_uncodable_selector_and_group());
   RUN_TEST(test_ra_verify_rejects_a_split_definition_group());
   RUN_TEST(test_ra_verify_interference_reports_a_shared_register());
   RUN_TEST(test_reaching_definitions());
   RUN_TEST(test_block_split_allocation_balance());
   RUN_TEST(test_unterminated_block_falls_through());
   RUN_TEST(test_ra_fixed_descriptor_footprint());
   RUN_TEST(test_ra_fixed_scalar_mask_alias());
   RUN_TEST(test_sio_rotate_selector_width());
   RUN_TEST(test_coopmat_elementwise_results());
   RUN_TEST(test_coopmat_ssbo_byte_access());
   RUN_TEST(test_coopmat_8816_wrapping_accumulator());
   RUN_TEST(test_coopmat_323216_native());
   RUN_TEST(test_coopmat_non_cmat_deref_is_refused());
   RUN_TEST(test_scratch_spill_retry());
   RUN_TEST(test_compute_scratch_spill_requires_staged_push_constants());
   RUN_TEST(test_compute_spill_launch_limit());
   RUN_TEST(test_s1_2d_workgroup_spill());
   RUN_TEST(test_scratch_spill_budget());
   RUN_TEST(test_scratch_bytes_budget());
   RUN_TEST(test_scratch_spill_pre_ra());
   RUN_TEST(test_pressure_remat_retry());
   RUN_TEST(test_scratch_spill_pre_ra_branched());
   RUN_TEST(test_explicit_interp_input_is_rejected());
   RUN_TEST(test_loop_carried_summary_matches_per_use_query());

   glsl_type_singleton_decref();
   if (!ran)
      return 2;
   return lco_test_run_failed() ? 1 : 0;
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
      lco_program_finish(&program);
   }
}


void
test_switch_fallthrough_shape(void)
{
   /* A nested break exits one invocation before the trailing store.
    * Both paths carry a different value into the merge after the loop. */
   nir_builder sw = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "per-lane fallthrough");
   sw.shader->info.workgroup_size[0] = LCO_EVAL_LANES;
   nir_def *lane = nir_channel(&sw, nir_load_local_invocation_id(&sw), 0);
   nir_def *offset = nir_ishl_imm(&sw, lane, 2);
   nir_def *selector = nir_iand_imm(&sw, lane, 3);
   nir_def *value = nir_decl_reg(&sw, 1, 32, 0);
   nir_store_reg(&sw, lane, value);
   nir_loop *wrapper = nir_push_loop(&sw);
   nir_if *upper = nir_push_if(&sw, nir_uge_imm(&sw, selector, 2));
   nir_store_reg(&sw, nir_iadd_imm(&sw, lane, 10), value);
   nir_if *early = nir_push_if(&sw, nir_ieq_imm(&sw, selector, 2));
   nir_jump(&sw, nir_jump_break);
   nir_pop_if(&sw, early);
   nir_pop_if(&sw, upper);
   nir_store_reg(&sw, nir_iadd_imm(&sw, nir_load_reg(&sw, value), 20), value);
   nir_store_ssbo(&sw, lane, nir_imm_int(&sw, 0),
                  nir_iadd_imm(&sw, offset, LCO_EVAL_LANES * 4),
                  .align_mul = 4, .write_mask = 1);
   nir_jump(&sw, nir_jump_break);
   nir_pop_loop(&sw, wrapper);
   nir_store_ssbo(&sw, nir_load_reg(&sw, value), nir_imm_int(&sw, 0), offset,
                  .align_mul = 4, .write_mask = 1);
   nir_lower_reg_intrinsics_to_ssa_impl(nir_shader_get_entrypoint(sw.shader));
   lco_preprocess_nir(sw.shader);
   struct lco_program program = {0};
   char error[256] = {0};
   expect(lco_select_program(sw.shader, NULL, &program, error, sizeof(error)) ==
          LCO_SUCCESS, error);
   const struct lco_compile_options options = { .validate_ir = true };
   struct lco_binary binary = {0};
   expect(lco_compile_program(&program, &options, &binary) == LCO_SUCCESS, binary.error);
   struct lco_eval state;
   lco_eval_init(&state, 0);
   for (unsigned i = 0; i < ARRAY_SIZE(state.memory); ++i)
      state.memory[i] = UINT32_MAX;
   for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
      state.vgpr[0][lane] = lane;
   expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
   for (unsigned i = 0; i < ARRAY_SIZE(state.memory); ++i) {
      const unsigned lane = i % LCO_EVAL_LANES;
      const unsigned arm = lane % 4;
      uint32_t expected = UINT32_MAX;
      if (i < LCO_EVAL_LANES)
         expected = lane + (arm >= 2 ? 10 : 0) + (arm == 2 ? 0 : 20);
      else if (i < 2 * LCO_EVAL_LANES && arm != 2)
         expected = lane;
      expect(state.memory[i] == expected, "switch exit value and guarded store");
   }
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(sw.shader);

   /* A loop with a reachable back edge still uses the loop selector. */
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
