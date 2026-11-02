/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_nir_internal.h"
#include "lco_debug.h"
#include "lco_compiler.h"
#include "lco_flags.h"
#include "lco_isel.h"
#include "instruction_selection/lco_instruction_selection.h"
#include "lco_mask.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builtin_builder.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_builder_opcodes.h"
#include "compiler/nir/nir_control_flow.h"
#include "compiler/nir/nir_loop_analyze.h"
#include "nir_intrinsics.h"
#include <stdio.h>
#include <string.h>


const nir_shader_compiler_options lco_nir_options = {
   .lower_fdiv = true,
   /* LG200's v_mac_f32 and v_fma_f64 are fused operations.  Set
    * NIR's fuse capability so ordinary fadd(fmul()) trees can reach the same
    * selectors as explicit nir_ffma, while keep_weak_ffma preserves the
    * existing relaxed-precision policy. */
   .float_mul_add32 = nir_float_muladd_support_has_ffma |
                      nir_float_muladd_support_fuse |
                      nir_float_muladd_support_keep_weak_ffma,
   .float_mul_add64 = nir_float_muladd_support_has_ffma |
                      nir_float_muladd_support_fuse |
                      nir_float_muladd_support_keep_weak_ffma,
   .lower_flrp32 = true,
   .lower_flrp64 = true,
   /* lower_fpow turns fpow(a, b) into exp2(b * log2(a)).  That is NaN for
    * a < 0, which lco_lower_fpow_signed repairs in the driver after
    * gl_nir_opts() has already lowered the fpow; the option stays on because
    * its algebraic counterpart (exp2(log2(a) * b) -> fpow) is what would
    * otherwise undo the repair.  See lco_lower_fpow_signed. */
   .lower_fpow = true,
   .lower_fsat = true,
   .lower_fmod = true,
   .lower_bitfield_extract = true,
   .lower_bitfield_insert = true,
   .lower_uadd_carry = true,
   .lower_usub_borrow = true,
   .lower_scmp = true,
   .lower_isign = true,
   .lower_fsign = true,
   .lower_extract_byte = true,
   .lower_extract_word = true,
   .lower_insert_byte = true,
   .lower_insert_word = true,
   .lower_unpack_32_2x16_split = true,
   .lower_pack_half_2x16 = true,
   /* GLSL packUnorm/packSnorm/unpackUnorm/unpackSnorm (the 4x8 and 2x16
    * families) have no LCO selector.  Lower them to the generic
    * clamp/scale/round/convert sequence plus a lane concatenation, which
    * the selector covers (lco_select_pack_uvec_to_uint).  unpack_unorm_4x8
    * keeps its own native selector, so it is deliberately not in this list. */
   .lower_pack_unorm_2x16 = true,
   .lower_pack_snorm_2x16 = true,
   .lower_pack_unorm_4x8 = true,
   .lower_pack_snorm_4x8 = true,
   .lower_unpack_unorm_2x16 = true,
   .lower_unpack_snorm_2x16 = true,
   .lower_unpack_unorm_4x8 = true,
   .lower_unpack_snorm_4x8 = true,
   /* Keep the raw 2x16 pack and the 64-bit split forms native; the LG200
    * v_pack_u16/u32 family and the 64-bit split helpers have selectors.
    * Lowering them to 16-bit shifts and ors re-creates narrow ALU nodes that
    * LCO's 32-bit binary ALU cannot select.  The 2x16 unpack has no selector
    * and is lowered to 32-bit extracts below. */
   .skip_lower_packing_ops =
      BITFIELD_BIT(nir_lower_packing_op_pack_32_2x16) |
      BITFIELD_BIT(nir_lower_packing_op_pack_64_2x32) |
      BITFIELD_BIT(nir_lower_packing_op_unpack_64_2x32) |
      BITFIELD_BIT(nir_lower_packing_op_pack_64_4x16) |
      BITFIELD_BIT(nir_lower_packing_op_unpack_64_4x16),
   .has_pack_half_2x16_rtz = true,
   .lower_hadd = true,
   .lower_uadd_sat = true,
   .lower_usub_sat = true,
   .lower_iadd_sat = true,
   .lower_ifind_msb = true,
   .lower_ufind_msb = true,
   .lower_find_lsb = false,
   .lower_device_index_to_zero = true,
   .has_imul24 = true,
   .has_umul24 = true,
   .has_umad24 = true,
   .has_imad32 = true,
   .has_bfe = true,
   /* v_bfi_b32 behaves as a bitfield select: it does not align the insert
    * with the mask's lowest set bit.  Declaring has_bfi selects the lowering
    * rule that feeds v_bfi_b32 the unshifted insert, which miscompiles
    * bitfieldinsert for every nonzero field offset.  has_bitfield_select +
    * lower_bitfield_insert instead expands bitfield_insert into
    * bfm/ishl/bitfield_select, so v_bfi_b32 only ever receives an
    * already-aligned insert. */
   .has_bfi = false,
   .has_bitfield_select = true,
   .has_bfm = true,
   .has_uclz = true,
   .has_rotate32 = true,
   .has_sdot_4x8 = true,
   .has_udot_4x8 = true,
   .has_sudot_4x8 = true,
   .has_fsub = true,
   .has_isub = true,
   .has_fneo_fcmpu = true,
   .has_ford_funord = true,
   /* Keep the pair compare and shift operations native.  The remaining int64
    * surface is legalized to ordinary 32-bit arithmetic around pack/unpack
    * pairs before instruction selection. */
   .lower_int64_options =
      nir_lower_imul64 | nir_lower_isign64 | nir_lower_divmod64 |
      nir_lower_imul_high64 | nir_lower_bcsel64 | nir_lower_iadd64 |
      nir_lower_iabs64 | nir_lower_ineg64 | nir_lower_logic64 |
      nir_lower_minmax64 | nir_lower_imul_2x32_64 | nir_lower_extract64 |
      nir_lower_ufind_msb64 | nir_lower_bit_count64 |
      nir_lower_usub_sat64 | nir_lower_iadd_sat64 |
      nir_lower_find_lsb64 | nir_lower_conv64 | nir_lower_uadd_sat64 |
      nir_lower_iadd3_64 | nir_lower_bitfield_reverse64 |
      nir_lower_bitfield_extract64,
   .lower_doubles_options = nir_lower_ddiv | nir_lower_dmod,
   .lower_to_scalar = true,
   .lower_uniforms_to_ubo = true,
   .max_unroll_iterations = 32,
   /* Never let nir_opt_varyings reuse VARYING_SLOT_POS for a user
    * varying when it thinks the position output is unused (GS links
    * otherwise move the user varying into the position slot). */
   .io_options = nir_io_dont_use_pos_for_non_fs_varyings |
                  nir_io_dont_optimize_pos,
};


/* shaderInt8/shaderInt16 int->float conversions: after the mem-access and
 * pack lowering re-materializes narrow integer sources (u2u8/u2u16/i2i8/
 * i2i16 ALU trees feeding the value), an int->float op (i2f32/u2f32/i2f64/
 * u2f64) can still hold an 8/16-bit source.  LCO's unary selector only
 * accepts 32-bit sources, so widen the narrow integer source (sign extend
 * for the signed i2f forms, zero extend for unsigned) before conversion.
 * Runs at the very end of preprocessing, after every NIR pass that could
 * recreate the narrow source. */
static bool
lco_lower_narrow_i2f(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   /* LG200 has no integer-to-f16 instruction.  Widen the integer to
    * the supported f32 conversion first, then use the native f32->f16
    * converter.  This also covers the common 32-bit source form emitted by
    * subgroup vote/equality tests. */
   if (alu->op == nir_op_i2f16 || alu->op == nir_op_u2f16) {
      if (alu->def.num_components == 0 ||
          alu->def.num_components > 4)
         return false;
      nir_def *isrc = alu->src[0].src.ssa;
      if (isrc->num_components != alu->def.num_components ||
          (isrc->bit_size != 8 && isrc->bit_size != 16 &&
           isrc->bit_size != 32))
         return false;
      const bool is_signed = alu->op == nir_op_i2f16;
      b->cursor = nir_before_instr(instr);
      nir_def *widen = isrc;
      if (isrc->bit_size != 32)
         widen = is_signed ? nir_i2i32(b, isrc) : nir_u2u32(b, isrc);
      nir_def *wide_float = is_signed ? nir_i2f32(b, widen)
                                      : nir_u2f32(b, widen);
      nir_def *repl = nir_f2f16(b, wide_float);
      nir_def_rewrite_uses(&alu->def, repl);
      nir_instr_remove(instr);
      return true;
   }
   switch (alu->op) {
   case nir_op_i2f32:
   case nir_op_i2f64:
   case nir_op_u2f32:
   case nir_op_u2f64:
      break;
   default:
      return false;
   }
   if (alu->def.num_components == 0 ||
       alu->def.num_components > 4)
      return false;
   nir_def *isrc = alu->src[0].src.ssa;
   if (isrc->num_components != alu->def.num_components ||
       (isrc->bit_size != 8 && isrc->bit_size != 16))
      return false;
   const bool is_signed = alu->op == nir_op_i2f32 || alu->op == nir_op_i2f64;
   b->cursor = nir_before_instr(instr);
   nir_def *widen = is_signed ? nir_i2i32(b, isrc) : nir_u2u32(b, isrc);
   nir_def *repl = is_signed ? (alu->op == nir_op_i2f64
                                   ? nir_i2f64(b, widen)
                                   : nir_i2f32(b, widen))
                             : (alu->op == nir_op_u2f64
                                   ? nir_u2f64(b, widen)
                                   : nir_u2f32(b, widen));
   nir_def_rewrite_uses(&alu->def, repl);
   nir_instr_remove(instr);
   return true;
}

/* shaderInt8/shaderInt16 float->int conversions: nir_lower_idiv's narrow path
 * divides through float and converts the result back, which materialises an
 * 8/16-bit float->int op.  LCO's unary selector only takes 32-bit results -
 * the same restriction lco_lower_narrow_i2f handles on the other side - so
 * convert at 32 bits and truncate.  Truncation is the only difference from
 * the 32-bit op and the value already comes from an 8/16-bit division, so the
 * wide conversion is exact and the truncation restores the operand's own
 * width. */
static bool
lco_lower_narrow_f2i(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   bool is_signed;
   switch (alu->op) {
   case nir_op_f2i8:
   case nir_op_f2i16:
      is_signed = true;
      break;
   case nir_op_f2u8:
   case nir_op_f2u16:
      is_signed = false;
      break;
   default:
      return false;
   }
   b->cursor = nir_before_instr(instr);
   nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *wide = is_signed ? nir_f2i32(b, src) : nir_f2u32(b, src);
   nir_def *narrow;
   if (alu->def.bit_size == 8)
      narrow = is_signed ? nir_i2i8(b, wide) : nir_u2u8(b, wide);
   else
      narrow = is_signed ? nir_i2i16(b, wide) : nir_u2u16(b, wide);
   nir_def_rewrite_uses(&alu->def, narrow);
   nir_instr_remove(instr);
   return true;
}

/* shaderInt8/shaderInt16 8/16-bit integer min/max: nir_lower_bit_size (run by
 * the driver) widens most narrow integer ALU, but umin/umax on a narrow
 * source pair can still reach selection at 8/16 bits, where LCO refuses with
 * "binary ALU umax is not implemented for 1-component 16-bit result from
 * 16/16-bit sources".
 *
 * LCO's binary selector only takes 32-bit operands, so widen BOTH sources to
 * 32 bits and do the min/max there, then narrow the result back.  This is
 * value-correct for both signednesses: widening is exact, and the ordering of
 * equal-width integers is preserved by sign/zero extension, so the 32-bit
 * min/max selects the same operand the narrow one would; the final narrow
 * truncation then restores the operand's own width.
 *
 * Only umin/umax are handled here on purpose.  Keeping the pass to an explicit
 * whitelist means it cannot silently mask a genuinely missing 8/16-bit path
 * elsewhere - the unary/binary selectors still name the opcode and widths when
 * they refuse (see lco_select_nir_alu.c), so any further survivor is
 * diagnosed, not hidden.  Runs at the very end of preprocessing, after every
 * pass that could recreate the narrow form. */
bool
lco_lower_narrow_int_minmax(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_umin && alu->op != nir_op_umax)
      return false;
   if (alu->def.num_components == 0 || alu->def.num_components > 4 ||
       (alu->def.bit_size != 8 && alu->def.bit_size != 16))
      return false;
   b->cursor = nir_before_instr(instr);
   /* Apply each source's swizzle.  A subgroup @reduce over a narrow vector
    * can give the def one component while a source has three (the swizzle
    * selects the one the def reads), so widening the raw source operands never
    * matches; the swizzle-applied form has the def's own component count. */
   nir_def *a = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *c = nir_ssa_for_alu_src(b, alu, 1);
   if (a->bit_size != alu->def.bit_size || c->bit_size != alu->def.bit_size ||
       a->num_components != alu->def.num_components ||
       c->num_components != alu->def.num_components)
      return false;

   nir_def *wa = nir_u2u32(b, a);
   nir_def *wc = nir_u2u32(b, c);
   nir_def *wide = (alu->op == nir_op_umax) ? nir_umax(b, wa, wc)
                                            : nir_umin(b, wa, wc);
   /* nir_u2uN truncates to a named width; there is no runtime-width form. */
   nir_def *narrow = alu->def.bit_size == 8 ? nir_u2u8(b, wide)
                                            : nir_u2u16(b, wide);
   nir_def_rewrite_uses(&alu->def, narrow);
   nir_instr_remove(instr);
   return true;
}

void
lco_driver_prepare_io(nir_shader *nir)
{
   if (!nir)
      return;
   /* Mirrors the front of lco_preprocess_nir_with_sample_v_flip so the driver
    * can derive the inter-stage varying mask from the LOWERED shader.
    * Interface blocks (SPIR-V struct-typed varyings) collapse to a single
    * slot variable before lowering, so scanning the pre-lowered shader loses
    * every member past the first and the later varyings collide on one
    * VARYING_SLOT_VAR0.  Every pass below is idempotent on already-processed
    * NIR, so lco_preprocess_nir re-running it afterwards is harmless. */
   if (nir->info.io_lowered)
      return;

   NIR_PASS(_, nir, nir_lower_variable_initializers,
            nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_system_values);
   NIR_PASS(_, nir, nir_lower_io_vars_to_temporaries,
            nir_shader_get_entrypoint(nir), nir_var_shader_out);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_opt_combine_stores, nir_var_shader_out);
   /* Compact arrays use component offsets, which nir_lower_io can only
    * preserve for direct dereferences. With no modes selected, this pass
    * lowers only compact arrays unsupported by the compiler options.
    */
   NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees, 0, UINT32_MAX);
   NIR_PASS(_, nir, nir_lower_io,
            nir_var_shader_in | nir_var_shader_out, lco_io_type_size,
            nir_lower_io_use_interpolated_input_intrinsics |
               nir_lower_io_lower_64bit_to_32);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   nir->info.io_lowered = true;
}

/* True when a control-flow list contains a loop (recursing into if bodies).
 * A loop-carried emit needs the counter-keyed dynamic recipe, which does not
 * survive the hardware invocation loop: a runtime emit count wedges the ring,
 * so those shaders keep the software invocation unroll. */
static bool
lco_cf_list_has_loop(struct exec_list *cf_list)
{
   foreach_list_typed (nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_loop)
         return true;
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (lco_cf_list_has_loop(&nif->then_list) ||
             lco_cf_list_has_loop(&nif->else_list))
            return true;
      }
   }
   return false;
}

static bool
lco_gs_body_has_loop(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   return impl ? lco_cf_list_has_loop(&impl->body) : false;
}

/* @load_subgroup_id is the index of the subgroup within the workgroup.  NIR
 * has no lowering for it (unlike load_local_invocation_index, which
 * nir_lower_system_values rewrites from the hardware local-id VGPRs and the
 * implicit-block sizes), so rewrite it here into terms the existing selectors
 * already cover:
 *
 *    @load_subgroup_id  ->  @load_local_invocation_index >> log2(WAVE_SIZE)
 *
 * Waves are assumed to be formed from consecutive linear local invocation
 * indices, so the subgroup index is the linear index divided by the wave size;
 * the wave size is a power of two, so the division is a shift.  The ISA does
 * not establish the wave-to-lane mapping of a multi-dimensional workgroup, so
 * the subgroup tests have to confirm this order.
 *
 * This must run while nir_lower_compute_system_values still has
 * lower_local_invocation_index to do - the index it produces is what LCO
 * selects (v0/v1/v2 plus the implicit-block sizes), so no new opcode is
 * needed. */
static bool
lco_rewrite_subgroup_id_to_index(nir_builder *b, nir_intrinsic_instr *intr,
                                 void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_subgroup_id)
      return false;

   /* LCO_ABI_WAVE_SIZE is 32, so the shift is 5.  Asserted rather than
    * assumed: a non-power-of-two wave size would silently produce a wrong
    * subgroup index here. */
   _Static_assert((LCO_ABI_WAVE_SIZE & (LCO_ABI_WAVE_SIZE - 1)) == 0,
                  "subgroup-id lowering assumes a power-of-two wave size");

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *index = nir_load_local_invocation_index(b);
   nir_def *id = nir_ushr(b, index,
                          nir_imm_int(b, __builtin_ctz(LCO_ABI_WAVE_SIZE)));
   nir_def_replace(&intr->def, id);
   return true;
}


/* @num_subgroups is how many subgroups the workgroup is split into, which is
 * ceil(workgroup_size / wave_size).  Like load_subgroup_id this has no NIR
 * lowering, and like it the answer is a shift because the wave size is a power
 * of two: (x*y*z + (wave_size-1)) >> log2(wave_size). */
static bool
lco_rewrite_num_subgroups(nir_builder *b, nir_intrinsic_instr *intr,
                          void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_num_subgroups)
      return false;

   const unsigned shift = __builtin_ctz(LCO_ABI_WAVE_SIZE);
   const unsigned mask = LCO_ABI_WAVE_SIZE - 1;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *size = nir_load_workgroup_size(b);
   nir_def *total = nir_imul(b, nir_channel(b, size, 0),
                             nir_channel(b, size, 1));
   total = nir_imul(b, total, nir_channel(b, size, 2));
   nir_def *rounded = nir_iadd(b, total, nir_imm_int(b, mask));
   nir_def *n = nir_ushr(b, rounded, nir_imm_int(b, shift));
   nir_def_replace(&intr->def, n);
   return true;
}

/* Lift large private (scratch) memory onto the absolute flat carriers.
 *
 * This must run BEFORE the two passes below: they expand indirect function-temp
 * accesses into if-else trees and then SSA them, which turns an array into one
 * branch and one register per element (a 1 KiB uint[256] becomes 256
 * loop-carried phis and exhausts the register file).
 *
 * A flat access is an ABSOLUTE 64-bit address pair whose scalar pair position
 * holds the architectural zero source, so the hardware adds no implicit
 * private-segment base and the shader cannot derive the segment address
 * itself.  The driver stages it as a zero-range, driver-hidden push-constant
 * load right after the public compute push-constant window
 * (LCO_ABI_CS_HIDDEN_OFFSET), and each scratch access becomes an absolute flat
 * load/store.
 *
 * The index is the one the driver's allocation already assumes: the segment is
 * scratch_size * group_count_{x,y,z} * local_{x,y,z} bytes and
 *
 *   byte = offset
 *        + ((wg.x + Gx*(wg.y + Gy*wg.z)) * local_total + lane) * scratch_size
 *
 * is bounded by that product (lane is the linear local index).  Gx/Gy come from
 * load_num_workgroups, which reads the same implicit block the driver stages.
 *
 * Operand order matters: nir_load_scratch carries the offset in src[0], while
 * nir_store_scratch is built as (value, offset) - its src[0] is the value and
 * src[1] the offset.  Using the store's src[0] as an address puts the stored
 * value into the address and the offset into the data, which compiles and runs
 * but writes to the wrong place.
 *
 * The 256-byte threshold leaves every shader that fits the register/if-else
 * path on it, so this can only move shaders that do not compile today. */


/* A first VGPR->scratch spill.  RA has no general spiller, so a shader whose
 * live VGPR set exceeds the file fails with "register file exhausted".  Spill
 * selected single-component values into the per-invocation private segment: a
 * store right after the definition and a load before every use (the single
 * long-range use is the main target).  The scratch lowering below turns
 * load_scratch/store_scratch into absolute flat accesses and sizes the
 * per-invocation stride from scratch_size, so appending the spill slots to
 * scratch_size is all the address plumbing this needs.
 * LOONG_SCRATCH_SPILL=<n> spills at most n values. */
struct lco_scratch_src_match {
   nir_def *def;
   bool *found;
};

static bool
lco_scratch_src_is_def(nir_src *src, void *data)
{
   struct lco_scratch_src_match *match = data;
   if (src->ssa == match->def)
      *match->found = true;
   return true;
}

struct lco_scratch_src_rewrite {
   nir_def *def;
   nir_def *load;
};

static bool
lco_scratch_src_rewrite(nir_src *src, void *data)
{
   struct lco_scratch_src_rewrite *rewrite = data;
   if (src->ssa == rewrite->def)
      nir_src_rewrite(src, rewrite->load);
   return true;
}

/* The early spill budget is an argument of the preprocessing call, not a
 * process/thread global: the Vulkan VGPR-exhaustion retry re-runs
 * preprocessing with a larger budget while other pipeline creations may be
 * running on other threads.  A zero argument keeps the LCO_FLAG_SCRATCH_SPILL
 * environment value (the offline/tooling path). */
static unsigned
lco_scratch_spill_budget_from_env(void)
{
   const char *value = lco_flag_value(LCO_FLAG_SCRATCH_SPILL);
   return value ? (unsigned)strtoul(value, NULL, 10) : 0u;
}



struct lco_scratch_candidate {
   nir_instr *instr;
   nir_def *def;
   unsigned range;
};

static int
lco_scratch_candidate_cmp(const void *a, const void *b)
{
   const struct lco_scratch_candidate *ca = a;
   const struct lco_scratch_candidate *cb = b;
   if (ca->range == cb->range)
      return 0;
   return ca->range < cb->range ? 1 : -1;
}

struct lco_scratch_use_pos {
   unsigned pos;
   unsigned ssa_alloc;
   unsigned *max_use_pos;
};

static bool
lco_scratch_record_use(nir_src *src, void *data)
{
   struct lco_scratch_use_pos *use = data;
   if (src->ssa && src->ssa->index < use->ssa_alloc &&
       use->pos > use->max_use_pos[src->ssa->index])
      use->max_use_pos[src->ssa->index] = use->pos;
   return true;
}

static bool
lco_scratch_intrinsic_is_descriptor(const nir_intrinsic_instr *intrin)
{
   switch (intrin->intrinsic) {
   case nir_intrinsic_get_ssbo_size:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_load_ubo:
      return true;
   default:
      return false;
   }
}


struct lco_uniform_walk {
   bool *mark;
   unsigned ssa_alloc;
};


static bool
lco_scratch_mark_uniform_src(nir_src *src, void *data)
{
   struct lco_uniform_walk *w = data;
   nir_def *def = src->ssa;
   if (!def || def->index >= w->ssa_alloc || w->mark[def->index])
      return true;
   w->mark[def->index] = true;
   nir_instr *def_instr = nir_def_instr(def);
   if (def_instr)
      nir_foreach_src(def_instr, lco_scratch_mark_uniform_src, w);
   return true;
}


static bool
lco_scratch_is_descriptor_use(nir_instr *instr, nir_def *def)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
   switch (intrin->intrinsic) {
   case nir_intrinsic_get_ssbo_size:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_load_ubo:
      return intrin->src[0].ssa == def;
   default:
      return false;
   }
}

static bool
lco_spill_nir_to_scratch(nir_shader *nir, unsigned budget)
{
   if (nir->info.stage != MESA_SHADER_COMPUTE || !budget)
      return false;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl || !impl->ssa_alloc)
      return false;

   const unsigned ssa_alloc = impl->ssa_alloc;
   unsigned *def_pos = calloc(ssa_alloc, sizeof(*def_pos));
   unsigned *max_use_pos = calloc(ssa_alloc, sizeof(*max_use_pos));
   bool *uniform_required = calloc(ssa_alloc, sizeof(*uniform_required));
   struct lco_scratch_candidate *candidates = NULL;
   bool progress = false;
   if (!def_pos || !max_use_pos || !uniform_required)
      goto out;

   /* One scan records where each def is defined and the latest instruction
    * that reads it, so a candidate can be ranked by its live range.  Layout
    * order would pick short-lived load results and leave the long values
    * live. */
   unsigned pos = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (def && def->index < ssa_alloc)
            def_pos[def->index] = pos;
         struct lco_scratch_use_pos use = { pos, ssa_alloc, max_use_pos };
         nir_foreach_src(instr, lco_scratch_record_use, &use);
         ++pos;
      }
   }

   /* A value that feeds an SSBO/UBO descriptor source must stay uniform
    * (SGPR); spilling it makes the reloaded descriptor per-lane and the
    * selector rejects it.  Mark that set transitively. */
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
         if (!lco_scratch_intrinsic_is_descriptor(intrin))
            continue;
         struct lco_uniform_walk walk = { uniform_required, ssa_alloc };
         lco_scratch_mark_uniform_src(&intrin->src[0], &walk);
      }
   }

   size_t candidate_count = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         /* 32- and 64-bit scalars: the BDA addresses and pointers that dominate
          * register pressure on real shaders are 64-bit, and spilling only
          * 32-bit values left that pressure untouched. */
         if (!def || (def->bit_size != 32 && def->bit_size != 64) ||
             def->num_components != 1 || def->index >= ssa_alloc ||
             uniform_required[def->index] ||
             instr->type == nir_instr_type_deref)
            continue;
         if (max_use_pos[def->index] <= def_pos[def->index])
            continue;
         struct lco_scratch_candidate *grown =
            realloc(candidates, (candidate_count + 1) * sizeof(*grown));
         if (!grown)
            goto out;
         candidates = grown;
         candidates[candidate_count++] = (struct lco_scratch_candidate){
            .instr = instr,
            .def = def,
            .range = max_use_pos[def->index] - def_pos[def->index],
         };
      }
   }
   qsort(candidates, candidate_count, sizeof(*candidates),
         lco_scratch_candidate_cmp);

   nir_builder b = nir_builder_create(impl);
   unsigned spilled = 0;
   for (size_t c = 0; c < candidate_count && spilled < budget; ++c) {
      nir_instr *instr = candidates[c].instr;
      nir_def *def = candidates[c].def;
      /* A phi source must stay in its predecessor block, so a value any phi
       * reads is not a candidate: a load inserted in the phi's block would not
       * dominate the predecessor.  A value with very many uses is usually a
       * shared uniform descriptor or loop index; spilling it adds one reload
       * per use, and a reloaded uniform becomes per-lane, which the descriptor
       * selectors reject. */
      const size_t max_uses = 16;
      nir_instr **users = NULL;
      size_t user_count = 0, user_capacity = 0;
      bool rejected = false;
      nir_foreach_block(use_block, impl) {
         nir_foreach_instr(use, use_block) {
            if (use == instr)
               continue;
            bool found = false;
            struct lco_scratch_src_match match = { .def = def, .found = &found };
            nir_foreach_src(use, lco_scratch_src_is_def, &match);
            if (!found)
               continue;
            /* A descriptor source reloaded from scratch becomes per-lane and
             * the SSBO/UBO selectors reject it ("SSBO descriptor index must
             * be a scalar 32-bit SGPR").  Reject the candidate so
             * the spiller picks a real value instead. */
            if (lco_scratch_is_descriptor_use(use, def)) {
               rejected = true;
               break;
            }
            if (use->type == nir_instr_type_phi || use->type == nir_instr_type_deref ||
                user_count >= max_uses) {
               rejected = true;
               break;
            }
            if (user_count == user_capacity) {
               size_t capacity = user_capacity ? user_capacity * 2 : 8;
               nir_instr **grown = realloc(users, capacity * sizeof(*grown));
               if (!grown) {
                  free(users);
                  goto out;
               }
               users = grown;
               user_capacity = capacity;
            }
            users[user_count++] = use;
         }
         if (rejected)
            break;
      }
      if (rejected || !user_count) {
         free(users);
         continue;
      }

      const unsigned slot = def->bit_size / 8u;
      nir->scratch_size = (nir->scratch_size + slot - 1u) & ~(slot - 1u);
      const unsigned offset = nir->scratch_size;
      nir->scratch_size += slot;
      b.cursor = nir_after_instr(instr);
      nir_store_scratch(&b, def, nir_imm_int(&b, (int)offset),
                        .align_mul = slot, .align_offset = 0);
      for (size_t i = 0; i < user_count; ++i) {
         nir_instr *use = users[i];
         b.cursor = nir_before_instr(use);
         nir_def *load = nir_load_scratch(&b, 1, def->bit_size,
                                          nir_imm_int(&b, (int)offset),
                                          .align_mul = slot, .align_offset = 0);
         struct lco_scratch_src_rewrite rewrite = { .def = def, .load = load };
         nir_foreach_src(use, lco_scratch_src_rewrite, &rewrite);
      }
      free(users);
      ++spilled;
      progress = true;
   }

out:
   free(candidates);
   free(def_pos);
   free(max_use_pos);
   free(uniform_required);
   return progress;
}


/* Give every load_scratch/store_scratch its absolute flat address.  The
 * per-invocation part of the address is built once at the function entry
 * instead of once per access: a chain per access stays live across the block
 * and swamps the register file.  nir->scratch_size must already cover every
 * slot. */
static bool
lco_lower_scratch_intrinsics(nir_shader *nir)
{
   /* The per-invocation index below is built from the local invocation id, so
    * it needs the workgroup size - and it must be the size the launch actually
    * uses, not the one the SPIR-V module happened to carry.  A shader that
    * takes its local size as a specialization constant has workgroup_size == 0
    * here, and a constant fallback would make every invocation share one
    * scratch slot.  Load it at runtime instead: the same intrinsic
    * lco_rewrite_num_subgroups already uses. */
   const unsigned scratch_size = nir->scratch_size;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl)
      return false;

   bool any_access = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
         if (intrin->intrinsic == nir_intrinsic_load_scratch ||
             intrin->intrinsic == nir_intrinsic_store_scratch) {
            any_access = true;
            break;
         }
      }
      if (any_access)
         break;
   }
   if (!any_access)
      return false;

   nir_builder b = nir_builder_create(impl);
   /* Everything except the slot offset is the same for every access, so build
    * it once.  Rebuilding the whole chain per access leaves its temporaries
    * live across the block and swamps the register file on spill-heavy
    * shaders. */
   b.cursor = nir_before_cf_list(&impl->body);
   nir_def *base = nir_load_push_constant(
      &b, 1, 64, nir_imm_int(&b, LCO_ABI_CS_HIDDEN_OFFSET));
   nir_def *nwg = nir_load_num_workgroups(&b);
   nir_def *wg = nir_load_workgroup_id(&b);
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *wgsize = nir_load_workgroup_size(&b);
   nir_def *sx = nir_channel(&b, wgsize, 0);
   nir_def *sy = nir_channel(&b, wgsize, 1);
   nir_def *sz = nir_channel(&b, wgsize, 2);

   nir_def *lane = nir_iadd(
      &b, nir_channel(&b, lid, 0),
      nir_imul(&b, nir_iadd(
         &b, nir_channel(&b, lid, 1),
         nir_imul(&b, nir_channel(&b, lid, 2), sy)), sx));
   nir_def *group = nir_iadd(
      &b, nir_channel(&b, wg, 0),
      nir_imul(&b, nir_channel(&b, nwg, 0),
               nir_iadd(&b, nir_channel(&b, wg, 1),
                        nir_imul(&b, nir_channel(&b, nwg, 1),
                                 nir_channel(&b, wg, 2)))));
   nir_def *invocations = nir_imul(&b, nir_imul(&b, sx, sy), sz);
   nir_def *index = nir_iadd(&b, lane, nir_imul(&b, group, invocations));
   nir_def *index_scaled = nir_imul_imm(&b, index, (int64_t)scratch_size);

   bool progress = false;
   nir_foreach_block_safe(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
         if (intrin->intrinsic != nir_intrinsic_load_scratch &&
             intrin->intrinsic != nir_intrinsic_store_scratch)
            continue;

         const bool is_load = intrin->intrinsic == nir_intrinsic_load_scratch;
         nir_def *offset = is_load ? intrin->src[0].ssa : intrin->src[1].ssa;
         nir_def *stored = is_load ? NULL : intrin->src[0].ssa;

         b.cursor = nir_before_instr(instr);
         nir_def *byte = nir_iadd(&b, offset, index_scaled);
         nir_def *address = nir_iadd(&b, base, nir_u2u64(&b, byte));

         const unsigned align_mul = nir_intrinsic_align_mul(intrin);
         const unsigned align_offset = nir_intrinsic_align_offset(intrin);
         if (is_load) {
            nir_def *value = nir_load_global(
               &b, intrin->def.num_components, intrin->def.bit_size, address,
               .align_mul = align_mul, .align_offset = align_offset);
            nir_def_rewrite_uses(&intrin->def, value);
         } else {
            nir_store_global(&b, stored, address,
                             .write_mask = nir_intrinsic_write_mask(intrin),
                             .align_mul = align_mul,
                             .align_offset = align_offset);
         }
         nir_instr_remove(instr);
         progress = true;
      }
   }
   return progress;
}


/* One scratch-spill attempt: spill `budget` long-range scalar values, turn
 * the scratch intrinsics into absolute flat accesses, and legalize the 64-bit
 * address arithmetic they introduce.  Shared by the pre-selection path and the
 * post-RA retry so both exercise exactly the same sequence. */
static bool
lco_scratch_spill_attempt(nir_shader *shader, unsigned budget)
{
   if (!lco_spill_nir_to_scratch(shader, budget))
      return false;
   if (!lco_lower_scratch_intrinsics(shader))
      return false;
   bool progress;
   unsigned rounds = 0;
   do {
      progress = false;
      NIR_PASS(progress, shader, nir_lower_int64);
      /* Same bound as the other int64 fixed points. */
      if (++rounds >= 64 && progress) {
         fprintf(stderr,
                 "lco: scratch-spill 64-bit legalization did not converge "
                 "after %u rounds\n",
                 rounds);
         break;
      }
   } while (progress);
   return true;
}

/* Estimate the simultaneously-live scalar count before selection so a
 * pressure shader can spill *before* the first RA attempt instead of failing
 * and being retried.  CFG liveness is exact, so branches and loops are covered;
 * only 32/64-bit single-component defs are counted because those are the
 * values lco_spill_nir_to_scratch accepts. */
#define LCO_SCRATCH_PRESSURE_TARGET 230u
#define LCO_SCRATCH_PRESSURE_MAX_BUDGET 128u

struct lco_pressure_walk {
   const bool *scalar;
   bool *live;
   unsigned *count;
   unsigned ssa_alloc;
};

static bool
lco_pressure_remove_def(nir_def *def, void *data)
{
   struct lco_pressure_walk *walk = data;
   if (def->index < walk->ssa_alloc && walk->scalar[def->index] &&
       walk->live[def->index]) {
      walk->live[def->index] = false;
      --*walk->count;
   }
   return true;
}

static bool
lco_pressure_add_src(nir_src *src, void *data)
{
   struct lco_pressure_walk *walk = data;
   if (!src->ssa || src->ssa->index >= walk->ssa_alloc ||
       !walk->scalar[src->ssa->index] || walk->live[src->ssa->index])
      return true;
   walk->live[src->ssa->index] = true;
   ++*walk->count;
   return true;
}

static unsigned
lco_scratch_pressure_budget(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_COMPUTE)
      return 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl || !impl->ssa_alloc)
      return 0;

   const unsigned ssa_alloc = impl->ssa_alloc;
   /* A function with at most 230 defs cannot exceed the target even if every
    * def were scalar and live at once; skip the liveness fixed point. */
   if (ssa_alloc <= LCO_SCRATCH_PRESSURE_TARGET)
      return 0;
   bool *scalar = calloc(ssa_alloc, sizeof(*scalar));
   bool *live = calloc(ssa_alloc, sizeof(*live));
   if (!scalar || !live) {
      free(scalar);
      free(live);
      /* Fail open: the post-RA retry still has a chance. */
      return 0;
   }
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (def && def->index < ssa_alloc &&
             (def->bit_size == 32 || def->bit_size == 64) &&
             def->num_components == 1 &&
             instr->type != nir_instr_type_deref)
            scalar[def->index] = true;
      }
   }

   /* Exact scalar liveness over the CFG: block live_out plus a backward walk
    * gives the peak for a straight-line block and a correct one around
    * branches and loops. */
   nir_live_defs_impl(impl);
   unsigned peak = 0;
   nir_foreach_block(block, impl) {
      memset(live, 0, ssa_alloc * sizeof(*live));
      unsigned count = 0;
      for (unsigned i = 0; i < ssa_alloc; ++i) {
         if (scalar[i] && u_sparse_bitset_test(&block->live_out, i)) {
            live[i] = true;
            ++count;
         }
      }
      if (count > peak)
         peak = count;
      nir_foreach_instr_reverse(instr, block) {
         struct lco_pressure_walk walk = { scalar, live, &count, ssa_alloc };
         nir_foreach_def(instr, lco_pressure_remove_def, &walk);
         nir_foreach_src(instr, lco_pressure_add_src, &walk);
         if (count > peak)
            peak = count;
      }
   }
   free(scalar);
   free(live);

   if (peak <= LCO_SCRATCH_PRESSURE_TARGET)
      return 0;
   unsigned budget = peak - LCO_SCRATCH_PRESSURE_TARGET;
   if (budget > LCO_SCRATCH_PRESSURE_MAX_BUDGET)
      budget = LCO_SCRATCH_PRESSURE_MAX_BUDGET;
   return budget;
}

static bool
lco_lower_private_to_scratch(nir_shader *nir, unsigned scratch_spill_budget)
{
   if (nir->info.stage != MESA_SHADER_COMPUTE)
      return false;

   bool progress = false;
   NIR_PASS(progress, nir, nir_lower_vars_to_scratch, 256,
            glsl_get_natural_size_align_bytes,
            glsl_get_natural_size_align_bytes);
   /* Append the register-spill slots after the variable slots; the
    * lowering below rewrites both. */
   const unsigned budget = scratch_spill_budget
                              ? scratch_spill_budget
                              : lco_scratch_spill_budget_from_env();
   progress |= lco_spill_nir_to_scratch(nir, budget);
   if (!nir->scratch_size)
      return progress;

   progress |= lco_lower_scratch_intrinsics(nir);
   return progress;
}

/* The LG200 has no floating-point atomic row that the producer establishes.
 * Report only the integer atomic ops as supported so nir_lower_atomics
 * rewrites fadd/fmin/fmax into an integer compare-and-swap loop, which LCO
 * already selects for 32- and 64-bit values. */
static bool
lco_atomic_is_supported(const nir_instr *instr, const void *data)
{
   (void)data;
   nir_intrinsic_instr *intrinsic =
      nir_instr_as_intrinsic((nir_instr *)(uintptr_t)instr);
   switch (nir_intrinsic_atomic_op(intrinsic)) {
   case nir_atomic_op_fadd:
   case nir_atomic_op_fmin:
   case nir_atomic_op_fmax:
      return false;
   default:
      return true;
   }
}

/* nir_lower_bit_size runs in the driver before this preprocessing, so any
 * 8/16-bit ALU that nir_lower_subgroups creates afterwards - the narrow
 * min/max/add/and/or/xor pairs of a @reduce or @scan butterfly, or the phis
 * that merge them - is never widened and reaches selection narrow.  Re-run the
 * same widening here, after the subgroup lowering.  Mirrors
 * loongvk_lower_8bit_alu_cb. */
/* A permissive companion to lco_lower_narrow_alu_cb(): widen any remaining
 * 8/16-bit ALU or phi to 32-bit even when one of its sources is already wide.
 * The strict callback declines exactly those, which is right before the 16-bit
 * IO widening and wrong after it. */
static unsigned
lco_lower_mixed_width_cb(const nir_instr *instr, void *data)
{
   (void)data;
   if (instr->type == nir_instr_type_alu) {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->def.bit_size == 8 || alu->def.bit_size == 16)
         return 32;
   } else if (instr->type == nir_instr_type_phi) {
      const nir_phi_instr *phi = nir_instr_as_phi(instr);
      if (phi->def.bit_size == 8 || phi->def.bit_size == 16)
         return 32;
   }
   return 0;
}

static unsigned
lco_lower_narrow_alu_cb(const nir_instr *instr, void *data)
{
   (void)data;
   if (instr->type == nir_instr_type_alu) {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->def.bit_size == 8 || alu->def.bit_size == 16) {
         for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++)
            if (alu->src[i].src.ssa->bit_size >= 32)
               return 0;
         return 32;
      }
   } else if (instr->type == nir_instr_type_phi) {
      const nir_phi_instr *phi = nir_instr_as_phi(instr);
      if (phi->def.bit_size == 8 || phi->def.bit_size == 16) {
         bool all_narrow = true;
         nir_foreach_phi_src(src, phi)
            if (src->src.ssa->bit_size >= 32)
               all_narrow = false;
         return all_narrow ? 32 : 0;
      }
   }
   return 0;
}

/* A comparison's def is one bit, so nir_lower_bit_size never widens its
 * 8/16-bit sources and LCO's compare selector has no narrow form ("failed to
 * build compare instruction").  Extend both sources to 32 bits - sign for the
 * signed predicates, zero for the unsigned ones and for equality - and build
 * the same comparison on the wide operands. */
static bool
lco_lower_narrow_compare(nir_builder *b, nir_instr *instr, void *data)
{
   (void)data;
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->def.bit_size != 1)
      return false;

   bool is_signed;
   switch (alu->op) {
   case nir_op_ieq:
   case nir_op_ine:
   case nir_op_ult:
   case nir_op_uge:
      is_signed = false;
      break;
   case nir_op_ilt:
   case nir_op_ige:
      is_signed = true;
      break;
   default:
      return false;
   }

   b->cursor = nir_before_instr(instr);
   nir_def *a = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *c = nir_ssa_for_alu_src(b, alu, 1);
   /* 8/16-bit sources only: a 1-bit boolean compare must keep its shape
    * (widening it would ask for a 1-bit integer conversion, which LCO cannot
    * select), and an already-32-bit one needs nothing. */
   if ((a->bit_size != 8 && a->bit_size != 16) ||
       (c->bit_size != 8 && c->bit_size != 16) ||
       a->bit_size != c->bit_size ||
       a->num_components != alu->def.num_components ||
       c->num_components != alu->def.num_components)
      return false;

   a = is_signed ? nir_i2i32(b, a) : nir_u2u32(b, a);
   c = is_signed ? nir_i2i32(b, c) : nir_u2u32(b, c);
   nir_def *cmp = nir_build_alu2(b, alu->op, a, c);
   nir_def_rewrite_uses(&alu->def, cmp);
   nir_instr_remove(instr);
   return true;
}

/* The subgroup lowering.  Called from preprocessing, and again from
 * lco_compile_shader_nir after the cooperative-matrix lowering, which builds
 * a @reduce of its own and so has to re-establish the fixed point.
 *
 * The flags that differ from the defaults and why:
 *  - lower_elect rewrites @elect to ieq(@load_subgroup_invocation,
 *    @first_invocation), and LCO selects both halves (v_threadid_u32 and
 *    v_firstv2s_b32).
 *  - ballot_components/ballot_bit_size must be pinned to the 32-lane shape:
 *    left at zero, the reference lowering builds a zero-sized ballot def and
 *    corrupts memory when an @ballot reaches it.
 *  - shuffle and shuffle_xor are selected natively, and @ballot is rewritten
 *    into that same shuffle-xor butterfly (lco_lower_ballot), so the
 *    ballot-derived lowerings are on.
 *  - lower_to_scalar: a multi-component boolean subgroup op (@subgroupOr over
 *    a bvec3) otherwise reaches @ballot as an N-component predicate with a
 *    one-component def; scalarize it first so every ballot sees a one-bit
 *    predicate.
 *
 * The narrow ALU the lowering creates is widened right after. */

/* NIR keeps last_invocation as an intrinsic because the common subgroup
 * lowering has no option for it.  LG200's wave is one 32-lane ballot, so the
 * most-significant active bit is the last active invocation.  Compute only:
 * a graphics helper/WQM carrier is not established. */
static bool
lco_rewrite_last_invocation(nir_builder *b, nir_intrinsic_instr *intr,
                            void *data)
{
   if (intr->intrinsic != nir_intrinsic_last_invocation ||
       b->shader->info.stage != MESA_SHADER_COMPUTE)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *active_mask = nir_ballot(b, 1, LCO_ABI_WAVE_SIZE,
                                     nir_imm_true(b));
   nir_def *last = nir_ufind_msb(b, active_mask);
   nir_def_replace(&intr->def, last);
   return true;
}

/* nir_lower_subgroups inserts as_uniform on the index of a non-constant
 * subgroupBroadcast/Shuffle and nothing later removes it, so it reaches
 * selection as "NIR intrinsic as_uniform is not implemented".
 *
 * It has to be removed HERE and not in the selector: lco_select_nir walks with
 * nir_foreach_instr, so removing an instruction there corrupts the walk.  The
 * intrinsic is a uniformity assertion, not an operation - its result is its
 * source - so a def replace is exact. */
static bool
lco_lower_as_uniform(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_as_uniform)
      return false;
   nir_def_replace(&intr->def, intr->src[0].ssa);
   return true;
}

static void
lco_lower_subgroups_passes(nir_shader *nir)
{
   const nir_lower_subgroups_options subgroup_opts = {
      .subgroup_size = LCO_ABI_WAVE_SIZE,
      .ballot_bit_size = 32,
      .ballot_components = 1,
      .lower_elect = true,
      .lower_vote = true,
      .lower_vote_bool_eq = true,
      .lower_vote_feq = true,
      .lower_vote_ieq = true,
      .lower_inverse_ballot = true,
      .lower_reduce = true,
      .lower_boolean_reduce = true,
      .lower_boolean_shuffle = true,
      .lower_relative_shuffle = true,
      .lower_to_scalar = true,
   };
   NIR_PASS(_, nir, nir_lower_subgroups, &subgroup_opts);
   /* Remove the as_uniform hints that lowering just inserted (see above). */
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lco_lower_as_uniform,
            nir_metadata_control_flow, NULL);
   /* nir_lower_subgroups has no last_invocation option.  Lower it after the
    * ballot shape is fixed so the generated ballot uses LCO's ballot path. */
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lco_rewrite_last_invocation,
            nir_metadata_control_flow, NULL);
   /* Widen the narrow ALU the subgroup lowering just created. */
   NIR_PASS(_, nir, nir_lower_bit_size, lco_lower_narrow_alu_cb, NULL);
}


/* Steps-driven variant of the position scale, callable by the frontend
 * before it creates the VARYING_SLOT_VAR1 position mirror: that mirror copies
 * the position store's source, so a scale applied later (inside the backend,
 * after the mirror) never reaches the value the rasterizer consumes. */
static bool
lco_scale_position_store(nir_builder *b, nir_instr *instr, void *data)
{
   const unsigned steps = *(const unsigned *)data;
   if (steps == 0 || instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;
   if (nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_POS)
      return false;
   if (intr->num_components != 4 || intr->src[0].ssa->num_components != 4)
      return false;
   if (nir_intrinsic_component(intr) != 0)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *value = intr->src[0].ssa;
   for (unsigned s = 0; s < steps; ++s)
      value = nir_fmul(b, value, nir_imm_float(b, 0.5f));
   nir_src_rewrite(&intr->src[0], value);
   return true;
}

/* The LG200 point path does not run the full clip test: a point whose clip
 * coordinates are outside |x| <= w, |y| <= w or 0 <= z <= w still rasterizes
 * when only one side fails (dEQP-VK.clipping.clip_volume.outside.point_list
 * draws w = 0 points and expects an empty image, but the negative-x points
 * survived while the positive-x ones were clipped).  Emulate the test for
 * point topologies by moving out-of-range vertices far outside the clip
 * volume so the rasterizer's own one-sided test discards them. */
static bool
lco_point_clip_store(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;
   if (nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_POS)
      return false;
   if (intr->num_components != 4 || nir_intrinsic_component(intr) != 0)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *pos = intr->src[0].ssa;
   nir_def *w = nir_channel(b, pos, 3);
   nir_def *z = nir_channel(b, pos, 2);
   nir_def *ndc_z = nir_fdiv(b, z, w);
   nir_def *bad = nir_ior(
      b, nir_fge(b, nir_imm_float(b, 0.0f), w),
      nir_ior(b, nir_flt(b, ndc_z, nir_imm_float(b, 0.0f)),
              nir_flt(b, nir_imm_float(b, 1.0f), ndc_z)));
   nir_def *shoved = nir_bcsel(
      b, bad, nir_imm_vec4(b, 1e30f, 1e30f, 0.0f, 1.0f), pos);
   nir_src_rewrite(&intr->src[0], shoved);
   return true;
}

void
lco_point_clip_nir(nir_shader *nir)
{
   if (!nir || nir->info.stage != MESA_SHADER_VERTEX)
      return;
   nir_shader_instructions_pass(nir, lco_point_clip_store,
                                nir_metadata_control_flow |
                                   nir_metadata_dominance,
                                NULL);
}

void
lco_scale_vertex_position_nir(nir_shader *nir, unsigned steps)
{
   if (!nir || nir->info.stage != MESA_SHADER_VERTEX || steps == 0)
      return;
   nir_shader_instructions_pass(nir, lco_scale_position_store,
                                nir_metadata_control_flow |
                                   nir_metadata_dominance,
                                &steps);
}




/* Defined with the entry points below; declared here because the pipeline
 * function above calls it. */
static void lco_nir_op_histogram(nir_shader *nir);

/* LOONG_GS_TRACE_ORDER=1 (lco_select_gs.c): print the geometry shader's emit /
 * cut / gl_Layer-store sequence.  Printing it before and after preprocessing
 * separates the order the front end produced from the order a pass moved it
 * into. */
void lco_gs_trace_emit_order(nir_shader *nir, const char *tag);


/* Whether any emit still sits inside a loop at this point of preprocessing,
 * i.e. after lco_uniformize_emit_loops had its chance.  The prefix quirk keys
 * on this: a loop the uniformiser unrolled leaves its emits as distinct static
 * sites, which need the prefix, while a loop it declined keeps them inside the
 * loop and takes the per-site dynamic recipe, where the prefix makes the whole
 * SIO1 stream go away. */
static bool
lco_gs_emit_inside_loop(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_instr *intrinsic = nir_instr_as_intrinsic(instr);
            if (intrinsic->intrinsic != nir_intrinsic_emit_vertex &&
                intrinsic->intrinsic != nir_intrinsic_emit_vertex_with_counter)
               continue;
            for (const nir_cf_node *node = block->cf_node.parent; node;
                 node = node->parent) {
               if (node->type == nir_cf_node_loop)
                  return true;
            }
         }
      }
   }
   return false;
}


void
lco_preprocess_nir_with_sample_v_flip(nir_shader *nir, bool sample_v_flip,
                                      unsigned scratch_spill_budget,
                                      bool promote_implicit_gradients)
{
   if (!nir)
      return;

   lco_gs_trace_emit_order(nir, "preprocess-in");

   /* Cube samples become 2D-array fetches with the projected face as the layer
    * (LOONG_CUBE_PROJECT=1; see lco_nir_lower_cube.c).  The view has to be
    * described as an array for that layer to be addressable, which the Gallium
    * driver does under LOONG_CUBE_FACE_RANGE=2. */
   if (lco_cube_project_enabled())
      lco_nir_lower_cube_to_array(nir);

   /* GL_TEXTURE_EXTERNAL_OES (OES_EGL_image_external, i.e. every dma-buf
    * import) is a 2D texture with normalized coordinates: the sampler
    * dimension only exists to say that, so rewrite it here and let every
    * downstream stage switch keep working on 2D; the selector has no
    * external-dimension form. */
   {
      nir_foreach_function_impl(impl, nir) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
               if (instr->type != nir_instr_type_tex)
                  continue;
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               if (tex->sampler_dim == GLSL_SAMPLER_DIM_EXTERNAL)
                  tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
            }
         }
      }
   }

   NIR_PASS(_, nir, nir_lower_variable_initializers,
            nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_system_values);
   NIR_PASS(_, nir, nir_lower_atomics, lco_atomic_is_supported);
   /* The subgroup lowering needs no new selector: the lowerings it runs are
    * the ones LCO already selects.  @elect, for one, becomes
    *
    *    @elect  ->  ieq(@load_subgroup_invocation, @first_invocation)
    *
    * and LCO selects both halves (v_threadid_u32 for the id, and
    * v_firstv2s_b32 in lco_select_read_first_invocation). */
   {
      lco_lower_subgroups_passes(nir);
   }
   if (nir->info.stage == MESA_SHADER_COMPUTE) {
      /* Compute dispatch geometry (LG200 CPIPE ABI, see lco_abi.h):
       *   - workgroup_id is hardware-provided in s11/s12/s13,
       *   - local_invocation_id is hardware-provided in v0/v1/v2,
       *   - num_workgroups / workgroup_size come from the implicit-arg block.
       * The LG200 has no global_invocation_id register, so NIR must derive it
       * as (workgroup_id + base_workgroup_id) * workgroup_size +
       * local_invocation_id.  That derivation is gated on the compiler option
       * has_cs_global_id (a nir_shader_compiler_options bit that
       * lco_nir_options leaves false), so this pass always rewrites
       * load_global_invocation_id and LCO never needs a selector for it.
       * global_id_is_32bit would narrow a 64-bit global id, but LCO has no
       * 64-bit system value either, so it stays zero and a 64-bit request is
       * rejected by the selector. */
      const nir_lower_compute_system_values_options opts = {
         .has_base_global_invocation_id = false,
         .has_base_workgroup_id = false,
         .has_global_size = false,
         .shuffle_local_ids_for_quad_derivatives = false,
         /* gl_LocalInvocationIndex has no hardware register either; the
          * documented NIR lowering (nir_lower_system_values.c) rewrites it as
          * local_id.z * size_x * size_y + local_id.y * size_x + local_id.x
          * from the hardware local-id VGPRs and the workgroup-size values in
          * the implicit-argument block.  Both selectors exist for compute, so
          * deriving the index needs no new opcode. */
         .lower_local_invocation_index = true,
         .lower_cs_local_id_to_index = false,
         .lower_workgroup_id_to_index = false,
         .global_id_is_32bit = false,
         .shortcut_1d_workgroup_id = false,
      };
      /* Must precede the index lowering below: this turns
       * load_subgroup_id into a shift of load_local_invocation_index, and that
       * pass is what turns the index into the arithmetic LCO selects. */
      NIR_PASS(_, nir, nir_shader_intrinsics_pass,
               lco_rewrite_subgroup_id_to_index, nir_metadata_control_flow,
               NULL);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lco_rewrite_num_subgroups,
               nir_metadata_control_flow, NULL);
      NIR_PASS(_, nir, nir_lower_compute_system_values, &opts);
   }
   if (nir->info.stage == MESA_SHADER_GEOMETRY &&
       nir->info.gs.invocations > 1) {
      /* Hardware GS invocations: GEOMETRY_STAGE_CONFIG.Invocations = N-1 with
       * Input Invocation ID runs the shader N times per input primitive and
       * supplies gl_InvocationID in v1 (LCO_ABI_INSTANCE_ID_VGPR); each
       * invocation keeps its own max_vertices ordinal space inside its own
       * SIO1 window, so vertices_out stays at max_vertices instead of
       * N*max_vertices, which is what keeps an instanced shader inside the
       * ring's capacity.
       *
       * The gate is the lowering itself: lco_uniformize_emit_loops runs before
       * this pass and removes every per-lane-bounded emit loop, so the
       * remaining loops either carry no emitter (safe on either path) or keep
       * their emitters conditional (lco_gs_list_has_unconditional_emit) and
       * still take the software unroll.
       * LOONG_GS_SW_INVOC_UNROLL=1 forces the software path; the same knob is
       * honoured by the gl_InvocationID selection.
       * LOONG_GS_HW_INVOC_LOOP=0 restores the loop-free-only gate. */
      const bool gs_loop_blocks_hw_invoc =
         lco_gs_body_has_loop(nir) &&
         !debug_get_bool_option(lco_flag_env_name(LCO_FLAG_GS_HW_INVOC_LOOP),
                                true);
      /* The software unroll stays opt-in: making it the default fixes one
       * layered shape but regresses the instanced output-varying cases, which
       * need the hardware path.  The two groups therefore differ in something
       * other than the invocation count. */
      if (lco_debug_enabled(LCO_DEBUG_GSINVDEC))
         fprintf(stderr,
                 "loongc: invdec inv=%u vin=%u vout=%u has_loop=%d "
                 "flag=%d loop_blocks_hw=%d\n",
                 (unsigned)nir->info.gs.invocations,
                 (unsigned)nir->info.gs.vertices_in,
                 (unsigned)nir->info.gs.vertices_out,
                 (int)lco_gs_body_has_loop(nir),

                 (int)(lco_flag_value(LCO_FLAG_GS_SW_INVOC_UNROLL) != NULL),
                 (int)gs_loop_blocks_hw_invoc);
      if (!lco_flag_value(LCO_FLAG_GS_SW_INVOC_UNROLL) &&
          !gs_loop_blocks_hw_invoc) {
         /* Hardware invocations: leave gl_InvocationID and vertices_out
          * alone; the driver programmes Invocations = N-1 and Input
          * Invocation ID. */
      } else
         lco_lower_gs_instancing(nir);
   } else if (nir->info.stage == MESA_SHADER_GEOMETRY) {
      /* Bounded GS loops can be lowered to the exact window templates.  Opt-in
       * until the counter-keyed ABI is proven for arbitrary loop bounds. */
      if (lco_flag_value(LCO_FLAG_GS_UNROLL))
         NIR_PASS(_, nir, nir_opt_loop_unroll);
      /* One hardware invocation: make gl_InvocationID constant in NIR so
       * unconditional-emit branches fold before instruction selection.  The GS
       * stream window only covers static emit CFGs, and a runtime
       * gl_InvocationID test leaves a conditional emit CFG that the window
       * recipes do not model. */
      if (nir_shader_intrinsics_pass(nir, lco_rewrite_invocation_id_zero,
                                     nir_metadata_control_flow, NULL)) {
         NIR_PASS(_, nir, nir_opt_constant_folding);
         NIR_PASS(_, nir, nir_opt_if, 0);
      }
   }
   lco_gs_trace_emit_order(nir, "before-vars-to-temporaries");
   NIR_PASS(_, nir, nir_lower_io_vars_to_temporaries,
            nir_shader_get_entrypoint(nir), nir_var_shader_out);
   lco_gs_trace_emit_order(nir, "after-vars-to-temporaries-only");
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_split_var_copies);
   lco_gs_trace_emit_order(nir, "after-split-var-copies");
   NIR_PASS(_, nir, nir_lower_var_copies);
   lco_gs_trace_emit_order(nir, "after-lower-var-copies");
   NIR_PASS(_, nir, nir_opt_combine_stores, nir_var_shader_out);
   lco_gs_trace_emit_order(nir, "after-combine-stores");
   if (!nir->info.io_lowered) {
      /* Keep compact clip/cull arrays component-addressed, as in the driver
       * IO preparation entry point above.
       */
      NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees, 0,
               UINT32_MAX);
      NIR_PASS(_, nir, nir_lower_io,
               nir_var_shader_in | nir_var_shader_out, lco_io_type_size,
               nir_lower_io_use_interpolated_input_intrinsics |
                  nir_lower_io_lower_64bit_to_32);
      /* Match RADV's Vulkan IO sequence: constant folding canonicalizes
       * interface-block slot offsets into semantics.location/base, resets
       * the offset source to zero, and narrows num_slots to the intrinsic's
       * actual location before LCO's per-location vec4 merge. */
      NIR_PASS(_, nir, nir_opt_constant_folding);
      nir->info.io_lowered = true;
      lco_gs_trace_emit_order(nir, "after-lower-io");
   }
   NIR_PASS(_, nir, nir_lower_explicit_io,
            nir_var_mem_ubo | nir_var_mem_ssbo,
            nir_address_format_32bit_index_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
            nir_address_format_64bit_global);
   const bool lco_narrow_storage = lco_has_narrow_memory_access(nir);
   if (lco_narrow_storage) {
      /* The 8-bit load form carries no index operand (see the ISA's "Sub-word
       * access"), so the width callback can only keep it narrow when the byte
       * offset is a folded constant.  nir_lower_explicit_io just built that
       * offset as a fresh iadd, so fold it before the width question is asked;
       * the selector already requires a constant offset for this form. */
      NIR_PASS(_, nir, nir_opt_constant_folding);
      const nir_lower_mem_access_bit_sizes_options options = {
         .callback = lco_narrow_mem_access_size_align,
         .modes = nir_var_mem_ubo | nir_var_mem_ssbo |
                  nir_var_mem_push_const | nir_var_mem_global,
         .may_lower_unaligned_stores_to_atomics = true,
      };
      NIR_PASS(_, nir, nir_lower_mem_access_bit_sizes, &options);
      NIR_PASS(_, nir, nir_lower_pack);
      NIR_PASS(_, nir, nir_lower_atomics, lco_narrow_atomic_supported);
   }
   /* The memory-width pass packs adjacent 8-bit values with a 16-bit
    * ishl/ior combine.  LCO has only 32-bit binary ALU, so rewrite that
    * narrow combine to 32-bit arithmetic after every pack-lowering pass
    * (including the atomics normalization) has run.  The
    * lco_has_narrow_memory_access() gate only looks at load/store
    * intrinsics, so it cannot be used here: the combine appears around the
    * already-widened 32-bit SSBO/UBO accesses. */
   nir_shader_instructions_pass(nir, lco_lower_narrow_combine,
                                nir_metadata_control_flow, NULL);
   if (sample_v_flip)
      nir_shader_instructions_pass(nir, lco_flip_sample_v,
                                   nir_metadata_control_flow, NULL);
   /* Round the array-layer coordinate before selection: the LG200 sampler
    * addresses with the fractional part (see lco_round_array_coord). */
   nir_shader_instructions_pass(nir, lco_round_array_coord,
                                nir_metadata_control_flow, NULL);
   /* Share the explicit-gradient LOD metric with ordinary implicit samples.
    * The promotion duplicates gradient work per sample, so a pathological
    * shader (fp-indirections2's 128 indirections) is left on the native
    * implicit metric rather than overflowing the 16-bit code_size field. */
   const bool promote_implicit =
      promote_implicit_gradients &&
      lco_count_promotable_implicit_samples(nir) <=
         LCO_MAX_PROMOTED_IMPLICIT_SAMPLES;
   nir_shader_instructions_pass(nir, lco_explicit_implicit_gradients,
                                nir_metadata_control_flow,
                                (void *)&promote_implicit);
   nir_shader_instructions_pass(nir, lco_normalize_txd_gradients,
                                nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_lower_tex,
            &(nir_lower_tex_options){
               .lower_txp = ~0u,
               /* LG200 load_v_tex_mip has no offset operand.  Lower integer
                * texel-fetch offsets into the coordinate tuple before LCO
                * selection; nir_lower_tex preserves layers. */
               .lower_txf_offset = true,
               /* A cube gradient sample needs a seven-slot
                * {ddx.s, ddx.t, ddy.s, ddy.t, s, t, face} carrier whose
                * derivatives are the quotient-rule projection onto the face,
                * not the raw GLSL direction derivatives.  LCO's cube path
                * (lco_tex_cube_coords) only produces {s, t, face}, so a native
                * txd would drop ddx/ddy entirely and sample the wrong face.
                * Lower cube txd to txl with Mesa's reference LOD metric. */
               .lower_txd_cube_map = true,
            });
   nir_shader_instructions_pass(nir, lco_lower_point_size,
                                nir_metadata_control_flow, NULL);
   nir_shader_instructions_pass(nir, lco_lower_fquantize2f16_instr,
                                nir_metadata_control_flow, NULL);
   /* The 64-bit source has to be rounded once before anything steps on the
    * half grid, or the directed pass would step from a doubly rounded value. */
   nir_shader_instructions_pass(nir, lco_lower_f2f16_from_f64_instr,
                                nir_metadata_control_flow, NULL);
   nir_shader_instructions_pass(nir, lco_lower_f2f16_directed_instr,
                                nir_metadata_control_flow, NULL);
   nir_shader_instructions_pass(nir, lco_split_wide_ubo_loads,
                                nir_metadata_control_flow, NULL);
   lco_merge_ubo_vec4_loads(nir);
   NIR_PASS(_, nir, nir_opt_deref);
   /* A large private array must become scratch BEFORE the two passes below,
    * which would otherwise turn it into one branch and one register per
    * element. */
   lco_lower_private_to_scratch(nir, scratch_spill_budget);
   if (nir->info.stage == MESA_SHADER_VERTEX &&
       nir->info.next_stage == MESA_SHADER_GEOMETRY) {
      /* Unroll bounded indirect output-array writes before they become
       * per-element select trees. Those trees keep an array of scalar
       * predicates live and can exhaust SGPRs before the GS is compiled.
       */
      const nir_shader_compiler_options *saved_options = nir->options;
      nir_shader_compiler_options unroll_options = *saved_options;
      unroll_options.max_unroll_iterations = 128;
      unroll_options.force_indirect_unrolling |= nir_var_function_temp;
      nir->options = &unroll_options;
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_opt_copy_prop_vars);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_loop_unroll);
      nir->options = saved_options;
   }
   /* Indirect function-temp array writes cannot be SSA-lowered; expand them
    * into if-else trees so the register model sees only direct accesses. */
   NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_function_temp, UINT32_MAX);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   /* Output temporaries are now scalarized into store_output intrinsics;
    * remove unit PointSize again after that canonicalization. */
   NIR_PASS(_, nir, nir_opt_constant_folding);
   nir_shader_instructions_pass(nir, lco_lower_point_size,
                                nir_metadata_control_flow, NULL);
   if (nir->info.stage != MESA_SHADER_GEOMETRY) {
      /* Geometry stores carry per-emitted-vertex state: merging same-slot
       * stores would collapse every EmitVertex to the last vertex. */
      nir_function_impl *impl = nir_shader_get_entrypoint(nir);
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block_safe(block, impl) {
         lco_merge_outputs_in_block(&b, block);
      }
   }
   lco_hoist_fragment_depth_stores(nir);
   NIR_PASS(_, nir, nir_lower_flrp, 32 | 64, false);
   NIR_PASS(_, nir, nir_normalize_sin_cos);
   lco_scalarize_nir(nir);
   nir_shader_instructions_pass(nir, lco_lower_64bit_pack,
                                nir_metadata_control_flow, NULL);
   nir_shader_instructions_pass(nir, lco_lower_int64_to_f64,
                                nir_metadata_control_flow, NULL);
   /* Temp-to-SSA and peephole-select optimization may both create new
    * 64-bit selects.  Legalize wide arithmetic after those producers and
    * run to a fixed point because int64 lowering can itself create wide
    * helper operations.  Lower introduced 32-bit division last. */
   NIR_PASS(_, nir, nir_lower_doubles, NULL,
            nir->options->lower_doubles_options);
   bool lower_int64_progress;
   unsigned int64_rounds = 0;
   do {
      lower_int64_progress = false;
      NIR_PASS(lower_int64_progress, nir, nir_lower_int64);
      /* A pass that keeps reporting progress without converging would spin the
       * compiler forever; bound the iteration and say so instead. */
      if (++int64_rounds >= 64 && lower_int64_progress) {
         fprintf(stderr,
                 "lco: 64-bit legalization did not converge after %u rounds\n",
                 int64_rounds);
         break;
      }
   } while (lower_int64_progress);
   NIR_PASS(_, nir, nir_lower_idiv,
            &(nir_lower_idiv_options){.allow_fp16 = false});
   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_var_function_temp | nir_var_shader_in | nir_var_shader_out,
            NULL);
   lco_sink_alu_below_reads(nir, lco_narrow_storage);
   lco_gs_trace_emit_order(nir, "preprocess-out");
   /* The drivers call this function directly, not the lco_preprocess_nir()
    * wrapper, so the histogram has to hang off the common path or it only ever
    * fires for the compilers under tests/. */
   lco_nir_op_histogram(nir);
}

/* Diagnostic (LCO_NIR_OP_HISTOGRAM=1): every NIR opcode the selector is about
 * to receive, one line per instruction.
 *
 * This says which ops a real shader contains, as opposed to which ops the
 * selector and the lowering handle, so an unsupported op can be split into one
 * that reached the selector and is not handled and one the front end never
 * produced.  One line per instruction rather than a per-shader histogram: the
 * caller aggregates, and a script counting lines cannot get the bookkeeping
 * wrong. */
static void
lco_nir_op_histogram(nir_shader *nir)
{
   /* "1" writes to stderr; any other value is a file to append to.  The file
    * form survives a harness that keeps only a case's own result line and drops
    * the rest of the process output. */
   static FILE *sink;
   static bool sink_ready;
   if (!sink_ready) {
      sink_ready = true;
      const char *value = lco_flag_value(LCO_FLAG_NIR_OP_HISTOGRAM);
      if (!value || !*value)
         return;
      sink = strcmp(value, "1") == 0 ? stderr : fopen(value, "a");
      if (!sink)
         return;
   }
   if (!sink)
      return;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu) {
               fprintf(sink, "op %s\n",
                       nir_op_infos[nir_instr_as_alu(instr)->op].name);
            } else if (instr->type == nir_instr_type_intrinsic) {
               fprintf(sink, "intrinsic %s\n",
                       nir_intrinsic_infos
                          [nir_instr_as_intrinsic(instr)->intrinsic]
                             .name);
            }
         }
      }
   }
}

void
lco_preprocess_nir(nir_shader *nir)
{
   /* The gallium path uploads textures top-down (transfer row 0 at the base
    * address) and renders top-down framebuffers, exactly like the Vulkan path:
    * the hardware sampler maps v=0 to the first memory row, so a normalized-v
    * flip would mirror the image.  The flip belongs to bottom-up uploads and
    * stays off here. */
   lco_preprocess_nir_with_sample_v_flip(nir, false, 0, true);
}

void
lco_preprocess_nir_gradients(nir_shader *nir, bool promote_implicit)
{
   lco_preprocess_nir_with_sample_v_flip(nir, false, 0, promote_implicit);
}

/* See lco_compile.h: the frontend decides per variant, because only it knows
 * whether every sampler bound to the stage is single-level. */
void
lco_promote_implicit_gradients(nir_shader *nir)
{
   if (!nir || nir->info.stage != MESA_SHADER_FRAGMENT)
      return;
   if (lco_count_promotable_implicit_samples(nir) >
       LCO_MAX_PROMOTED_IMPLICIT_SAMPLES)
      return;
   bool promote = true;
   nir_shader_instructions_pass(nir, lco_explicit_implicit_gradients,
                                nir_metadata_control_flow, (void *)&promote);
}

/* See lco_compile.h: the Vulkan frontends own this policy, because only they
 * advertise a fixed point size range.  Kept out of the shared preprocessing so
 * the gallium/GL path keeps the vertex PointSize store (it rides the
 * miscellaneous vector of the position record). */
void
lco_drop_unobservable_vertex_point_size(nir_shader *nir)
{
   if (!nir)
      return;
   nir_shader_instructions_pass(nir, lco_lower_unobservable_vertex_point_size,
                                nir_metadata_control_flow, NULL);
}


static enum lco_status
lco_nir_fail(struct lco_binary *out, enum lco_status status,
             const char *message)
{
   memset(out, 0, sizeof(*out));
   out->status = status;
   out->completed_stage = LCO_COMPILE_STAGE_ISEL;
   /* The driver branches on the structured reason, not the message, so a
    * failure reported from here must fill it like lco_fail does. */
   out->failure = lco_failure_reason_for_status(status);
   snprintf(out->error, sizeof(out->error), "%s", message);
   return status;
}


/* GLSL pow(a, b) is only defined for a >= 0.  Mesa's driver-independent
 * lowering for the "no native fpow" case (options->lower_fpow) turns
 * fpow(a, b) into exp2(b * log2(a)); for a < 0 that is log2 of a negative
 * number, i.e. NaN.  That lowering runs in gl_nir_opts() while the state
 * tracker still owns the shader, so the fpow instruction is already gone by
 * the time this backend is entered: the repair below matches the *lowered*
 * shape exp2(y * log2(x)) instead of fpow itself.  lower_fpow has to stay
 * enabled - the reverse algebraic rule (exp2(log2(a) * b) -> fpow) is gated on
 * it being disabled and would otherwise undo the rewrite and hand the selector
 * an fpow it cannot implement.
 *
 * |x|^y agrees with x^y for every x >= 0, and for x < 0 it is the only branch
 * of the power function that is defined at all; negate it exactly when x < 0
 * and y is an odd integer, which is the shape a series with a negative base
 * and odd exponents has.  For x >= 0 the value is unchanged. */
static bool
lco_lower_fpow_signed(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_fexp2)
      return false;

   b->cursor = nir_before_instr(instr);

   /* Match exp2(y * log2(x)), accepting either multiply operand order. */
   nir_def *arg = nir_ssa_for_alu_src(b, alu, 0);
   if (!nir_def_is_alu(arg))
      return false;

   nir_alu_instr *mul = nir_def_as_alu(arg);
   if (mul->op != nir_op_fmul && mul->op != nir_op_fmulz)
      return false;

   nir_def *log2_def = NULL;
   nir_def *exponent = NULL;
   for (unsigned i = 0; i < 2 && !log2_def; ++i) {
      nir_def *op = nir_ssa_for_alu_src(b, mul, i);
      if (!nir_def_is_alu(op))
         continue;
      if (nir_def_as_alu(op)->op != nir_op_flog2)
         continue;
      log2_def = op;
      exponent = nir_ssa_for_alu_src(b, mul, 1 - i);
   }
   if (!log2_def)
      return false;

   nir_def *base = nir_ssa_for_alu_src(b, nir_def_as_alu(log2_def), 0);

   /* Idempotence guard: the rewritten form feeds exp2 from log2(|x|). */
   if (nir_def_is_alu(base) && nir_def_as_alu(base)->op == nir_op_fabs)
      return false;

   const unsigned bit_size = alu->def.bit_size;
   nir_def *zero = nir_imm_floatN_t(b, 0.0, bit_size);
   nir_def *half = nir_imm_floatN_t(b, 0.5, bit_size);

   /* |x|^y = 2^(y * log2(|x|)) */
   nir_def *magnitude =
      nir_fexp2(b, nir_fmul(b, nir_flog2(b, nir_fabs(b, base)), exponent));

   /* y is an odd integer: fract(y) == 0 and fract(y / 2) != 0. */
   nir_def *is_integer = nir_feq(b, nir_ffract(b, exponent), zero);
   nir_def *is_odd =
      nir_fneo(b, nir_ffract(b, nir_fmul(b, exponent, half)), zero);
   nir_def *negate =
      nir_iand(b, nir_flt(b, base, zero), nir_iand(b, is_integer, is_odd));

   nir_def_replace(&alu->def,
                   nir_bcsel(b, negate, nir_fneg(b, magnitude), magnitude));
   return true;
}



/* Record that a rescue path ran, and whether it produced the binary.
 * lco_compile_program() clears the binary it writes, so a caller has to record
 * the attempt again after the retry's compile returns; the record made before
 * the attempt covers the paths where selection fails and the compile is never
 * reached. */
static void
lco_note_rescue(enum lco_rescue *attempted, enum lco_rescue *succeeded,
                enum lco_rescue rescue, bool rescued)
{
   /* The record lives in locals, not in the binary: every retry's compile
    * clears the binary it writes, so a later attempt would erase an earlier
    * attempt's record.  It is copied out once, at the end. */
   *attempted |= rescue;
   if (rescued)
      *succeeded |= rescue;
}

enum lco_status
lco_compile_shader_nir(nir_shader *nir,
                       const struct lco_compile_options *options,
                       struct lco_binary *out)
{
   if (!out)
      return LCO_ERROR_INVALID_ARGUMENT;
   if (!nir)
      return lco_nir_fail(out, LCO_ERROR_INVALID_ARGUMENT, "NIR is NULL");

   /* Which rescue paths this compile tried, and which of them produced the
    * binary.  They live here because every retry's lco_compile_program() clears
    * the binary it writes; they are copied out at the end. */
   enum lco_rescue rescues_attempted = LCO_RESCUE_NONE;
   enum lco_rescue rescues_succeeded = LCO_RESCUE_NONE;

   /* Repair the exp2(y * log2(x)) that gl_nir_opts() built for pow(x, y)
    * when x can be negative.  See lco_lower_fpow_signed. */
   nir_shader_instructions_pass(nir, lco_lower_fpow_signed,
                                nir_metadata_block_index |
                                   nir_metadata_dominance,
                                NULL);

   /* The backend has no cooperative-matrix support, so lower it to ordinary
    * NIR here, before scalarization.  Compute-only: the pass consults the
    * info.cs union member, which is meaningless for other stages.  The pass
    * itself bails out unless the shader actually uses cooperative matrices. */
   if (nir->info.stage == MESA_SHADER_COMPUTE &&
       nir->info.cs.has_cooperative_matrix) {
      NIR_PASS(_, nir, lco_lower_cooperative_matrix);
      /* The lowering works on function_temp variables (the SPIR-V front end
       * creates cmat_bitcast/cmat_ssa/cmat_binary) and copies between them, so
       * both the var copies and the variables themselves have to be lowered to
       * SSA here: the driver ran vars_to_ssa before this preprocessing. */
      NIR_PASS(_, nir, nir_lower_var_copies);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      /* The binary-op path builds plain ALU ops over the per-invocation
       * vectors, and integer division is one of them.  Preprocessing already
       * ran nir_lower_idiv, but that was before this lowering, so an 8-bit
       * OpSDiv on a cooperative matrix reaches selection as "NIR ALU idiv is
       * not implemented".  Lower the divisions this pass introduces here; the
       * re-run is a no-op for anything already lowered. */
      NIR_PASS(_, nir, nir_lower_idiv,
               &(nir_lower_idiv_options){.allow_fp16 = false});
      /* The physical-storage-buffer path addresses the matrix with
       * ptr + u2u64(byte_offset), an i64 add created after preprocessing's
       * 64-bit legalization; an int8 physical_buffer case reached selection
       * as "64-bit binary ALU opcode is not implemented".  Legalize to a
       * fixed point here, exactly as preprocessing does. */
      bool int64_progress;
      unsigned coop_int64_rounds = 0;
      do {
         int64_progress = false;
         NIR_PASS(int64_progress, nir, nir_lower_int64);
         if (++coop_int64_rounds >= 64 && int64_progress) {
            fprintf(stderr,
                    "lco: cooperative-matrix 64-bit legalization did not "
                    "converge after %u rounds\n",
                    coop_int64_rounds);
            break;
         }
      } while (int64_progress);
      /* The matrix-multiply-accumulate path reduces the per-lane products
       * across the subgroup with @reduce, which preprocessing's subgroup
       * lowering had already passed by; re-establish that fixed point here, or
       * an int8 OpCooperativeMatrixMulAddKHR reaches selection as
       * "NIR intrinsic reduce is not implemented". */
      lco_lower_subgroups_passes(nir);
   }
   /* Shader-key specialization may expose new vector ALU or phi nodes. */
   lco_scalarize_nir(nir);

   /* VK_KHR_16bit_storage storageInputOutput16: widen 16-bit shader IO to
    * 32-bit first, so the narrow-ALU widening below does not have to bridge
    * the interface (values convert at the boundary, exactly like the narrow
    * memory contract).  No-op unless the shader declares narrow IO, which
    * requires the feature to be advertised. */
   bool have_narrow_io = false;
   NIR_PASS(have_narrow_io, nir, nir_shader_intrinsics_pass,
            lco_lower_narrow_io, nir_metadata_control_flow, NULL);
   /* Widening the 16-bit IO can leave an op with a narrow def but an
    * already-wide source (a 16-bit vec4 built from a 32-bit zero constant).
    * lco_lower_narrow_alu_cb declines those on purpose, and selection then
    * rejects the mixed op ("NIR vector source bit size does not match"), so
    * widen them here: nir_lower_bit_size promotes the narrow sources up
    * (lossless for the float/integer forms the interface produces).  Gated on
    * the IO rewrite having fired. */
   if (have_narrow_io)
      NIR_PASS(_, nir, nir_lower_bit_size, lco_lower_mixed_width_cb, NULL);
   /* Scalarization and the later rewrites can create 8/16-bit ALU and phis
    * again (an 8-bit @subgroupMin phi reaches selection as "phi requires a
    * supported scalar bit size"), so widen once more here, immediately before
    * selection. */
   NIR_PASS(_, nir, nir_lower_bit_size, lco_lower_narrow_alu_cb, NULL);
   nir_shader_instructions_pass(nir, lco_lower_narrow_compare,
                                nir_metadata_control_flow, NULL);

   /* Scalarization/optimization can re-materialize int->float conversions
    * with narrow integer sources; widen them again immediately before
    * selection (LCO's unary selector only takes 32-bit sources). */
   nir_shader_instructions_pass(nir, lco_lower_narrow_i2f,
                                nir_metadata_control_flow, NULL);

   /* The same late-recreated narrow-source problem for integer min/max. */
   nir_shader_instructions_pass(nir, lco_lower_narrow_int_minmax,
                                nir_metadata_control_flow, NULL);

   /* ... and for float->int conversions whose narrow form nir_lower_idiv
    * creates above. */
   nir_shader_instructions_pass(nir, lco_lower_narrow_f2i,
                                nir_metadata_control_flow, NULL);

   /* Last CFG canonicalization before selection.  Two mutually exclusive
    * paths: the four-mask model proves the shapes it can express (and swaps a
    * mirrored loop terminator), while the default single-exec pipeline keeps
    * the terminator canonicalization and the while-break merge.  LCO_CF_CANON
    * selects the mask-model path. */
   if (lco_flag_value(LCO_FLAG_CF_CANON)) {
      struct lco_cf_canon_stats cf_stats = {0};
      char cf_error[160] = {0};
      if (!lco_nir_canonicalize_cf(nir, &cf_stats, cf_error,
                                   sizeof(cf_error)))
         return lco_nir_fail(out, LCO_ERROR_INVALID_IR, cf_error);
      if (lco_debug_enabled(LCO_DEBUG_LOOPS))
         lco_nir_canonicalize_cf_stats_print(&cf_stats, stderr);
   } else {
      if (lco_flag_value(LCO_FLAG_ENABLE_DIVERGENT_WHILE_BREAK))
         NIR_PASS(_, nir, nir_opt_loop);
      lco_canonicalize_divergent_terminators(nir);
   }

   /* A per-lane bounded loop that carries EmitVertex must not reach the
    * divergent-loop plan: that combination wedges the gfx ring.  Rewrite it as
    * a wave-uniform loop with the per-lane condition on an inner guard, which
    * the entry lane mask tracked through the GS prologue turns into the right
    * per-lane emit count. */
   lco_uniformize_emit_loops(nir);

   /* Injected AFTER the emit-loop uniformiser on purpose: only then is the
    * shape known.  A loop the uniformiser unrolls becomes distinct static
    * sites, which need the prefix, while a nested loop it declines keeps its
    * emits in the loop and takes the per-site dynamic recipe, where the prefix
    * makes the whole SIO1 stream go away. */
   const bool looped_emits = lco_gs_emit_inside_loop(nir);
   if (lco_flag_enabled(LCO_FLAG_GS_TRACE_PREFIX))
      fprintf(stderr,
              "PREFIX stage=%d per_site=%d layer=%d emits_out=%u\n",
              (int)nir->info.stage, (int)looped_emits,
              (int)((nir->info.outputs_written &
                     BITFIELD64_BIT(VARYING_SLOT_LAYER)) != 0),
              (unsigned)nir->info.gs.vertices_out);
   /* See LCO_QUIRK_GS_COUNTER_PREFIX_LOSS (lco_quirk.h).
    *
    * A gl_Layer-writing geometry stage that declares more than the compact
    * ring's 32 emitted vertices loses a FIXED eight-record prefix on the
    * counter-keyed loop recipe: the rotating SIO1 window clobbers the first
    * records before the rasterizer drains them.  Two leading degenerate
    * primitives absorb the loss.  The declaration is raised with them so the
    * runtime clamp, the ring/window arithmetic and the host ABI (which all read
    * vertices_out) stay in sync; the prefix vertices carry no gl_Position (the
    * emit recipe substitutes zeros, which rasterize nothing). */
   if (nir->info.stage == MESA_SHADER_GEOMETRY &&
       !looped_emits &&
       (nir->info.outputs_written & BITFIELD64_BIT(VARYING_SLOT_LAYER)) &&
       nir->info.gs.vertices_out <= 247 &&
       nir->xfb_info == NULL &&
       lco_flag_value(LCO_FLAG_GS_NO_PREFIX) == NULL) {
      nir->info.gs.vertices_out += 8;
      nir_function_impl *entry = nir_shader_get_entrypoint(nir);
      nir_builder prefix = nir_builder_at(nir_before_impl(entry));
      /* The prefix emits carry no gl_Position, and the selector's
       * missing-position substitute cannot see them because the counter-keyed
       * recipe is built once from the shader's merged output validity.  A
       * direct store to the gl_Position variable from here is NOT a fix: that
       * variable's IO is already lowered at this point, so the store survives
       * as a deref and the selector rejects the shader ('NIR instruction type
       * 1 is not implemented').  The prefix is applied to every layer-writing
       * geometry stage, not only the >32-vertex ones the loss starts at; the
       * <=247 bound and LOONG_GS_NO_PREFIX stay as the escape hatch. */
      for (unsigned prim = 0; prim < 2; ++prim) {
         for (unsigned v = 0; v < 4; ++v) {
            nir_intrinsic_instr *emit = nir_intrinsic_instr_create(
               prefix.shader, nir_intrinsic_emit_vertex);
            nir_builder_instr_insert(&prefix, &emit->instr);
         }
         nir_intrinsic_instr *end = nir_intrinsic_instr_create(
            prefix.shader, nir_intrinsic_end_primitive);
         nir_builder_instr_insert(&prefix, &end->instr);
      }
   }

   if (lco_debug_enabled(LCO_DEBUG_NIR)) {
      fprintf(stderr, "loong: NIR stage=%u\n", (unsigned)nir->info.stage);
      nir_print_shader(nir, stderr);
   }

   /* Spill before the first selection when the estimated pressure is
    * over the VGPR file.  Selection runs on a clone; the original NIR stays
    * untouched so the post-RA retry can still start from it. */
   nir_shader *proactive = NULL;
   nir_shader *selection_nir = nir;
   if (nir->info.stage == MESA_SHADER_COMPUTE &&
       (!options || !options->disable_pre_scratch_spill)) {
      const char *spill_env = lco_flag_value(LCO_FLAG_SCRATCH_SPILL);
      const bool disabled = spill_env && strtoul(spill_env, NULL, 10) == 0;
      /* Debug: force a scratch spill so a private-segment carrier has a shader
       * that touches it.  Only user shaders reach this path; the value is the
       * number of values to spill. */
      const char *force_env = lco_flag_value(LCO_FLAG_PROBE_FORCE_SCRATCH_SPILL);
      const unsigned forced_budget =
         force_env ? (unsigned)strtoul(force_env, NULL, 10) : 0;
      const unsigned budget =
         forced_budget
            ? forced_budget
            : (spill_env ? (unsigned)strtoul(spill_env, NULL, 10)
                         : lco_scratch_pressure_budget(nir));
      if (forced_budget || (!disabled && budget)) {
         proactive = nir_shader_clone(NULL, nir);
         if (proactive) {
            const bool forced_spilled =
               lco_scratch_spill_attempt(proactive, budget);
            if (forced_budget)
               fprintf(stderr,
                       "loongvk: probe forced scratch spill budget=%u -> %s\n",
                       budget, forced_spilled ? "ok" : "failed");
            if (lco_debug_enabled(LCO_DEBUG_SPILL_RETRY))
               fprintf(stderr,
                       "lco: pre-selection spill budget %u -> %s "
                       "(scratch_size %u)\n",
                       budget, forced_spilled ? "ok" : "failed",
                       proactive->scratch_size);
            if (forced_spilled) {
               selection_nir = proactive;
            } else {
               ralloc_free(proactive);
               proactive = NULL;
            }
         }
      }
   }

   struct lco_program program = {0};
   char error[160] = {0};
   enum lco_status status =
      lco_select_program(selection_nir, options, &program, error,
                         sizeof(error));
   if (status != LCO_SUCCESS) {
      lco_program_finish(&program);
      ralloc_free(proactive);
      return lco_nir_fail(out, status, error);
   }

   /* LCO_MASK_MODEL: the P2 diagnostic.  Derives the per-block mask plan from
    * the canonicalized tree, then re-derives it to check the plan.  Analysis
    * only: a rejection is printed, never turned into a compile failure, so the
    * coverage of the model is measurable on the corpus before P3 emits. */
   if (lco_debug_enabled(LCO_DEBUG_MASK_MODEL)) {
      struct lco_mask_plan mask_plan = {0};
      struct lco_mask_stats mask_stats = {0};
      char mask_error[160] = {0};
      if (lco_mask_analyze(selection_nir, &program, &mask_plan, &mask_stats,
                           mask_error, sizeof(mask_error))) {
         const bool verified =
            lco_mask_verify(selection_nir, &program, &mask_plan, mask_error,
                            sizeof(mask_error));
         fprintf(stderr,
                 "mask-model: blocks=%u regions=%u loops=%u breaks=%u "
                 "phis=%u depth=%u uniform=%u verify=%s%s%c",
                 mask_stats.blocks, mask_stats.regions, mask_stats.loops,
                 mask_stats.breaks, mask_stats.phis, mask_stats.max_depth,
                 mask_stats.uniform_branches, verified ? "ok" : "FAILED",
                 verified ? "" : ": ", 10);
         if (!verified)
            fprintf(stderr, "mask-model: %s%c", mask_error, 10);
         lco_mask_plan_finish(&mask_plan);
      } else {
         fprintf(stderr, "mask-model: analysis failed: %s%c", mask_error, 10);
      }
   }

   status = lco_compile_program(&program, options, out);
   lco_program_finish(&program);
   if (proactive && status != LCO_SUCCESS &&
       lco_debug_enabled(LCO_DEBUG_SPILL_RETRY))
      fprintf(stderr,
              "lco: pre-selection spill attempt failed: status %d failure %d"
              " (%s)\n",
              (int)status, (int)out->failure, out->error);
   /* A2: a VGPR-exhausted compute shader gets another attempt with the NIR
    * spiller enabled.  The first attempt above is unchanged, so this can only
    * turn a failure into a success; the spiller and the scratch lowering run
    * on a clone and the retry is abandoned if the shader still does not fit.
    * A compute shader stages its push-constant window, which is where the
    * scratch base lives, so the retry is compute-only. */
   if (status != LCO_SUCCESS && nir->info.stage == MESA_SHADER_COMPUTE &&
       out->failure == LCO_FAILURE_VGPR_EXHAUSTED &&
       (!options || !options->disable_scratch_retry)) {
      const char *spill_env = lco_flag_value(LCO_FLAG_SCRATCH_SPILL);
      const bool disabled = spill_env && strtoul(spill_env, NULL, 10) == 0;
      /* Size the first attempt from what RA said it needed instead of
       * guessing, then escalate geometrically so a shader that is far over
       * budget still converges.  The explicit flag keeps its one-shot
       * budget. */
      unsigned budgets[] = { 8, 32, 128 };
      if (out->ra_demand.valid &&
          out->ra_demand.required > out->ra_demand.available) {
         const unsigned deficit =
            out->ra_demand.required - out->ra_demand.available;
         budgets[0] = deficit > 1 ? deficit * 4 : 8;
         if (budgets[1] < budgets[0] * 4)
            budgets[1] = budgets[0] * 4;
         if (budgets[2] < budgets[1] * 4)
            budgets[2] = budgets[1] * 4;
      }
      const unsigned configured =
         options ? options->scratch_spill_budget : 0;
      if (configured)
         budgets[0] = configured;
      const unsigned attempts =
         (spill_env || configured) ? 1 : ARRAY_SIZE(budgets);
      for (unsigned attempt = 0;
           !disabled && attempt < attempts && status != LCO_SUCCESS;
           ++attempt) {
         lco_note_rescue(&rescues_attempted, &rescues_succeeded,
                        LCO_RESCUE_SCRATCH_SPILL, false);
         const unsigned budget = spill_env
                                    ? (unsigned)strtoul(spill_env, NULL, 10)
                                    : configured ? configured : budgets[attempt];
         nir_shader *retry = nir_shader_clone(NULL, nir);
         if (!retry)
            break;
         /* The scratch address chain is 64-bit and is created after the
          * preprocessing legalization, so the helper legalizes it again. */
         if (!lco_scratch_spill_attempt(retry, budget)) {
            ralloc_free(retry);
            continue;
         }
         struct lco_program retry_program = {0};
         char retry_error[160] = {0};
         enum lco_status retry_status = lco_select_program(
            retry, options, &retry_program, retry_error, sizeof(retry_error));
         if (retry_status == LCO_SUCCESS)
            retry_status = lco_compile_program(&retry_program, options, out);
         if (lco_debug_enabled(LCO_DEBUG_SPILL_RETRY))
            fprintf(stderr,
                    "lco: spill retry attempt %u budget %u status %d (%s)\n",
                    attempt, budget, (int)retry_status,
                    retry_status == LCO_SUCCESS ? "ok" : retry_error);
         lco_program_finish(&retry_program);
         ralloc_free(retry);
         lco_note_rescue(&rescues_attempted, &rescues_succeeded,
                        LCO_RESCUE_SCRATCH_SPILL, retry_status == LCO_SUCCESS);
         if (retry_status == LCO_SUCCESS)
            status = LCO_SUCCESS;
         else if (spill_env || configured)
            break; /* an explicit budget gets exactly one attempt */
      }
      if (status != LCO_SUCCESS && configured &&
          out->failure == LCO_FAILURE_VGPR_EXHAUSTED) {
         out->failure = LCO_FAILURE_SCRATCH_BUDGET;
         snprintf(out->error, sizeof(out->error),
                  "scratch spill budget %u was insufficient for the "
                  "register pressure", configured);
      }
   }
   /* An SGPR-exhausted shader gets one retry that emits every 32-bit
    * constant-buffer row as four scalar load_s_buff_w1 operations instead of
    * one four-register load_s_buff_w4 group.  The wide form must occupy four
    * consecutive 4-aligned slots, but the consumer reads a row's four words
    * one component at a time (a vec4 FMA chain is emitted component-major), so
    * each row pins three slots for the whole component wave and the 102-slot
    * file fragments until no aligned group fits while only ~70 slots are live.
    * The scalar rows carry no group and no alignment, and the scalar-load sink
    * already places each word next to its reader.  The first attempt above is
    * unchanged, so this can only turn a failure into a success. */
   if (status != LCO_SUCCESS && options &&
       out->failure == LCO_FAILURE_SGPR_EXHAUSTED) {
      lco_note_rescue(&rescues_attempted, &rescues_succeeded,
                      LCO_RESCUE_SCALAR_UBO_ROWS, false);
      nir_shader *retry = nir_shader_clone(NULL, nir);
      if (retry) {
         struct lco_compile_options retry_options = *options;
         retry_options.target.scalar_ubo_rows = true;
         struct lco_program retry_program = {0};
         char retry_error[160] = {0};
         enum lco_status retry_status = lco_select_program(
            retry, &retry_options, &retry_program, retry_error,
            sizeof(retry_error));
         if (retry_status == LCO_SUCCESS)
            retry_status =
               lco_compile_program(&retry_program, &retry_options, out);
         if (lco_debug_enabled(LCO_DEBUG_SPILL_RETRY))
            fprintf(stderr,
                    "lco: scalar-ubo retry status %d (%s)\n",
                    (int)retry_status, retry_error);
         lco_program_finish(&retry_program);
         ralloc_free(retry);
         lco_note_rescue(&rescues_attempted, &rescues_succeeded,
                      LCO_RESCUE_SCALAR_UBO_ROWS,
                      retry_status == LCO_SUCCESS);
         if (retry_status == LCO_SUCCESS)
            status = LCO_SUCCESS;
      }
   }
   /* A shader that exhausted a register file on the first attempt gets
    * one more selection+compile with the IR pressure rematerializer forced on.
    * Unlike the compute scratch retry above this needs no private-segment
    * carrier, so it covers every stage.  The first attempt is unchanged, so a
    * successful compile never pays for the retry; a non-exhaustion failure
    * (OOM, invalid IR) keeps its own path. */
   if (status != LCO_SUCCESS &&
       (out->failure == LCO_FAILURE_VGPR_EXHAUSTED ||
        out->failure == LCO_FAILURE_SGPR_EXHAUSTED) &&
       (!options || !options->disable_pressure_remat_retry)) {
      lco_note_rescue(&rescues_attempted, &rescues_succeeded,
                      LCO_RESCUE_PRESSURE_REMAT, false);
      nir_shader *retry = nir_shader_clone(NULL, nir);
      if (retry) {
         struct lco_compile_options retry_options =
            options ? *options : (struct lco_compile_options){0};
         retry_options.enable_pressure_remat = true;
         struct lco_program retry_program = {0};
         char retry_error[160] = {0};
         enum lco_status retry_status = lco_select_program(
            retry, &retry_options, &retry_program, retry_error,
            sizeof(retry_error));
         if (retry_status == LCO_SUCCESS)
            retry_status =
               lco_compile_program(&retry_program, &retry_options, out);
         if (lco_debug_enabled(LCO_DEBUG_SPILL_RETRY))
            fprintf(stderr, "lco: pressure-remat retry status %d (%s)\n",
                    (int)retry_status, retry_error);
         lco_program_finish(&retry_program);
         ralloc_free(retry);
         lco_note_rescue(&rescues_attempted, &rescues_succeeded,
                      LCO_RESCUE_PRESSURE_REMAT,
                      retry_status == LCO_SUCCESS);
         if (retry_status == LCO_SUCCESS)
            status = LCO_SUCCESS;
      }
   }
   if (status == LCO_SUCCESS) {
      out->info.inputs_read = nir->info.inputs_read;
      out->info.outputs_written = nir->info.outputs_written;
      out->info.early_fragment_tests =
         nir->info.stage == MESA_SHADER_FRAGMENT &&
         nir->info.fs.early_fragment_tests;
      out->info.writes_depth |=
         nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DEPTH);
      out->info.writes_layer |=
         nir->info.outputs_written & BITFIELD64_BIT(VARYING_SLOT_LAYER);
      out->info.writes_viewport_index |=
         nir->info.outputs_written & BITFIELD64_BIT(VARYING_SLOT_VIEWPORT);
      /* The geometry stage produces the distance payload the rasterizer
       * clips against whenever a GS is present (loongvk_submit.c reads the
       * plane counts from draw->gs), so the counts below have to be computed
       * for GEOMETRY as well as VERTEX.  Gating them to the vertex stage left
       * every VS+GS user clip/cull distance pipeline with clip_plane_count 0
       * and cull_distance_count 0: no plane was raised at all, so the
       * clipped half of the CTS bars was drawn unclipped. */
      const bool distance_stage =
         nir->info.stage == MESA_SHADER_VERTEX ||
         nir->info.stage == MESA_SHADER_GEOMETRY;
      /* Vulkan packs the cull distances into the CLIP_DIST slots unless the
       * shader declares dedicated CULL_DIST outputs (lco_isel.h).  The
       * helper is vertex-only because it also feeds the VS channel base, so
       * repeat the predicate here for both distance stages. */
      const bool cull_merged_here =
         nir->info.cull_distance_array_size > 0 &&
         !(nir->info.outputs_written &
           (BITFIELD64_BIT(VARYING_SLOT_CULL_DIST0) |
            BITFIELD64_BIT(VARYING_SLOT_CULL_DIST1)));
      const unsigned user_clip_count =
         distance_stage ? nir->info.clip_distance_array_size : 0;
      const unsigned clip_payload_count =
         distance_stage ? nir->info.clip_distance_array_size +
                             (cull_merged_here
                                 ? nir->info.cull_distance_array_size
                                 : 0u)
                        : 0;
      out->info.cull_distance_count =
         distance_stage ? nir->info.cull_distance_array_size : 0;
      /* The synthetic near-plane value extends the clip payload (the VS
       * exports NDC z as the last clip channel) and the driver raises one
       * more clip-plane bit.  A merged clip+cull payload has no spare channel,
       * so the emulation is off there (see
       * lco_isel.h:lco_cull_distances_merged) and no plane may claim the extra
       * channel. */
      out->info.near_plane =
         nir->info.stage == MESA_SHADER_VERTEX && options &&
         options->target.near_plane_clip && !lco_cull_distances_merged(nir) &&
         clip_payload_count < 8;
      /* Clip planes the rasterizer raises. */
      out->info.clip_plane_count =
         user_clip_count + (out->info.near_plane ? 1u : 0u);
      /* Payload the VS stage config advertises: Output Clip Distance Count
       * and Position Size follow this, and the merged clip+cull array makes
       * it larger than the clip plane count. */
      out->info.clip_distance_count =
         clip_payload_count + (out->info.near_plane ? 1u : 0u);
   }
   ralloc_free(proactive);
   out->rescues_attempted = rescues_attempted;
   out->rescues_succeeded = rescues_succeeded;
   return status;
}
