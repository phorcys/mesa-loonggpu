/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_alloc.h"
#include "lco_nir_internal.h"
#include "lco_debug.h"
#include "lco_compiler.h"
#include "lco_flags.h"
#include "lco_isel.h"
#include "instruction_selection/lco_instruction_selection.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builtin_builder.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_builder_opcodes.h"
#include "compiler/nir/nir_control_flow.h"
#include "compiler/nir/nir_loop_analyze.h"
#include "compiler/nir/nir_range_analysis.h"
#include "nir_intrinsics.h"
#include "util/hash_table.h"
#include "util/u_call_once.h"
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
   .lower_scmp = true,
   .has_uabs_sub32 = true,
   .lower_extract_byte = true,
   .lower_extract_word = true,
   .lower_insert_byte = true,
   .lower_insert_word = true,
   .lower_unpack_32_2x16_split = true,
   /* The split pack has no native LCO selector.  NIR's algebraic lowering
    * expands it to 32-bit conversion, shift and OR operations. */
   .lower_pack_32_2x16_split = true,
   .lower_pack_half_2x16 = true,
   /* Lower the normalized packs that lack a dedicated selector. */
   .lower_pack_snorm_4x8 = true,
   .lower_unpack_unorm_2x16 = true,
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
   .lower_iadd_sat = true,
   .lower_mul_32x16 = true,
   .lower_ifind_msb = true,
   .lower_ufind_msb = true,
   .lower_find_lsb = false,
   .lower_device_index_to_zero = true,
   .has_imul24 = true,
   .has_umul24 = true,
   .has_umad24 = true,
   .has_imad32 = true,
   .has_ldexp = true,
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
      nir_lower_imul_high64 | nir_lower_bcsel64 |
      nir_lower_iabs64 | nir_lower_ineg64 | nir_lower_logic64 |
      nir_lower_minmax64 | nir_lower_imul_2x32_64 | nir_lower_extract64 |
      nir_lower_ufind_msb64 | nir_lower_bit_count64 |
      nir_lower_usub_sat64 | nir_lower_iadd_sat64 |
      nir_lower_find_lsb64 | nir_lower_conv64 | nir_lower_uadd_sat64 |
      nir_lower_iadd3_64 | nir_lower_bitfield_reverse64 |
      nir_lower_bitfield_extract64,
   /* The reciprocal and root instructions only supply approximate results. */
   .lower_doubles_options = nir_lower_ddiv | nir_lower_dmod |
                            nir_lower_drcp | nir_lower_dsqrt | nir_lower_drsq |
                            nir_lower_dsign,
   .lower_to_scalar = true,
   .lower_uniforms_to_ubo = true,
   .max_unroll_iterations = 32,
   /* Never let nir_opt_varyings reuse VARYING_SLOT_POS for a user
    * varying when it thinks the position output is unused (GS links
    * otherwise move the user varying into the position slot). */
   .io_options = nir_io_dont_use_pos_for_non_fs_varyings |
                  nir_io_dont_optimize_pos,
};


static nir_shader_compiler_options lco_gs_nir_options;
static util_once_flag lco_gs_nir_options_once = UTIL_ONCE_FLAG_INIT;

static void
lco_init_gs_nir_options(void)
{
   lco_gs_nir_options = lco_nir_options;
   /* lco_unroll_gs_inputs raises the limit while resolving indirect IO.
    * Keep ordinary geometry loops within the common unroll budget. */
   lco_gs_nir_options.force_indirect_unrolling |= nir_var_shader_in;
}

const nir_shader_compiler_options *
lco_get_nir_options(mesa_shader_stage stage)
{
   if (stage != MESA_SHADER_GEOMETRY)
      return &lco_nir_options;

   util_call_once(&lco_gs_nir_options_once, lco_init_gs_nir_options);
   return &lco_gs_nir_options;
}


/* Count additions of the same SSA component to a running sum. */
static unsigned
lco_count_repeated_adds(nir_block *block, nir_scalar term, nir_scalar *base)
{
   unsigned count = 1;
   while (nir_scalar_is_alu(*base) && nir_scalar_alu_op(*base) == nir_op_iadd &&
          nir_def_instr(base->def)->block == block &&
          list_is_singular(&base->def->uses)) {
      nir_scalar left = nir_scalar_chase_alu_src(*base, 0);
      nir_scalar right = nir_scalar_chase_alu_src(*base, 1);
      if (nir_scalar_equal(left, term))
         *base = right;
      else if (nir_scalar_equal(right, term))
         *base = left;
      else
         break;
      count++;
   }
   return count;
}

/* Replace repeated 32-bit additions with a multiply and an add. Integer
 * arithmetic wraps modulo 2^32. Walk backwards to remove the dead chain. */
static bool
lco_opt_repeated_adds(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_reverse_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op != nir_op_iadd || alu->def.bit_size != 32 ||
             alu->def.num_components != 1)
            continue;
         if (nir_def_is_unused(&alu->def)) {
            nir_instr_remove(instr);
            progress = true;
            continue;
         }

         nir_scalar sum = nir_get_scalar(&alu->def, 0);
         nir_scalar left = nir_scalar_chase_alu_src(sum, 0);
         nir_scalar right = nir_scalar_chase_alu_src(sum, 1);
         nir_scalar term = right;
         nir_scalar base = left;
         unsigned count = lco_count_repeated_adds(block, term, &base);
         if (count < 3) {
            term = left;
            base = right;
            count = lco_count_repeated_adds(block, term, &base);
         }
         if (count < 3)
            continue;

         nir_builder b = nir_builder_at(nir_before_instr(instr));
         nir_def *scaled = nir_imul_imm(&b, nir_mov_scalar(&b, term), count);
         nir_def *combined = nir_iadd(&b, nir_mov_scalar(&b, base), scaled);
         nir_def_rewrite_uses(&alu->def, combined);
         nir_instr_remove(instr);
         progress = true;
      }
   }

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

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
      unsigned src_bits = alu->src[0].src.ssa->bit_size;
      if (src_bits != 8 && src_bits != 16 && src_bits != 32)
         return false;
      const bool is_signed = alu->op == nir_op_i2f16;
      b->cursor = nir_before_instr(instr);
      nir_def *isrc = nir_ssa_for_alu_src(b, alu, 0);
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
   unsigned src_bits = alu->src[0].src.ssa->bit_size;
   if (src_bits != 8 && src_bits != 16)
      return false;
   const bool is_signed = alu->op == nir_op_i2f32 || alu->op == nir_op_i2f64;
   b->cursor = nir_before_instr(instr);
   nir_def *isrc = nir_ssa_for_alu_src(b, alu, 0);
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

/* Every finite binary16 value fits in a signed 32-bit integer after
 * truncation. Convert through that range before generic int64 lowering. */
static bool
lco_lower_half_to_int(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->src[0].src.ssa->bit_size != 16)
      return false;

   switch (alu->op) {
   case nir_op_f2i8:
   case nir_op_f2i16:
   case nir_op_f2i32:
   case nir_op_f2i64:
   case nir_op_f2u8:
   case nir_op_f2u16:
   case nir_op_f2u32:
   case nir_op_f2u64:
      break;
   default:
      return false;
   }

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *src = nir_f2f32(b, nir_ssa_for_alu_src(b, alu, 0));
   nir_def *word = nir_f2i32(b, src);
   nir_def_replace(&alu->def, nir_i2iN(b, word, alu->def.bit_size));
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
static bool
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

static void
lco_unroll_gs_inputs(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_GEOMETRY)
      return;
   bool indirect_inputs = false;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_deref)
               continue;
            nir_deref_instr *deref = nir_instr_as_deref(instr);
            indirect_inputs |= nir_deref_mode_is(deref, nir_var_shader_in) &&
                               nir_deref_instr_has_indirect(deref);
         }
      }
   }
   if (!indirect_inputs)
      return;

   const nir_shader_compiler_options *saved = nir->options;
   nir_shader_compiler_options opts = *saved;
   opts.max_unroll_iterations = 128;
   opts.force_indirect_unrolling |= nir_var_shader_in;
   nir->options = &opts;
   for (unsigned i = 0; i < 8; ++i) {
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_dead_cf);
      NIR_PASS(_, nir, nir_opt_dce);
      bool progress = false;
      NIR_PASS(progress, nir, nir_opt_loop_unroll);
      if (!progress)
         break;
   }
   nir->options = saved;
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
   const shader_info *info = &b->shader->info;
   const uint64_t invocations =
      (uint64_t)info->workgroup_size[0] * info->workgroup_size[1] *
      info->workgroup_size[2];
   if (!info->workgroup_size_variable && invocations &&
       invocations <= LCO_ABI_WAVE_SIZE) {
      nir_def_replace(&intr->def, nir_imm_int(b, 0));
      return true;
   }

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
 * The driver backs the byte interval of the current hardware dispatch. The
 * shader uses the original group counts to compute the byte offset:
 *
 *   byte = offset
 *        + ((wg.x + Gx*(wg.y + Gy*wg.z)) * local_total + lane) * scratch_size
 *
 * The driver also stages the first group's byte offset. Subtracting it before
 * widening gives the offset within the hardware dispatch's allocation, even
 * when the absolute byte offset wraps at 4 GiB. The lane is the linear local
 * index, and Gx/Gy come from the staged implicit block via load_num_workgroups.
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

static int
lco_scratch_descriptor_src_index(const nir_intrinsic_instr *intrin)
{
   switch (intrin->intrinsic) {
   case nir_intrinsic_get_ssbo_size:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_buffer_atomic_loonggpu:
   case nir_intrinsic_buffer_atomic_swap_loonggpu:
      return 0;
   case nir_intrinsic_store_ssbo:
      /* store_ssbo uses src[0] for the stored value and src[1] for its
       * resource index. */
      return 1;
   default:
      return -1;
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
   const int descriptor_src = lco_scratch_descriptor_src_index(intrin);
   return descriptor_src >= 0 && intrin->src[descriptor_src].ssa == def;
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
         const int descriptor_src = lco_scratch_descriptor_src_index(intrin);
         if (descriptor_src < 0)
            continue;
         struct lco_uniform_walk walk = { uniform_required, ssa_alloc };
         lco_scratch_mark_uniform_src(&intrin->src[descriptor_src], &walk);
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
      /* Keep every phi at the head of its block.  Placing a store directly
       * after one phi can split the phi run and make the NIR invalid when the
       * block carries several loop values. */
      b.cursor = instr->type == nir_instr_type_phi
                    ? nir_after_phis(instr->block)
                    : nir_after_instr(instr);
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
   nir_def *origin = nir_load_push_constant(
      &b, 1, 32, nir_imm_int(&b, LCO_ABI_CS_SCRATCH_ORIGIN_OFFSET));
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
   /* Cancel the tile origin in 32 bits before widening. The dispatch
    * allocator bounds the tile's span, including any gaps between rows. */
   nir_def *index_scaled =
      nir_isub(&b, nir_imul_imm(&b, index, (int64_t)scratch_size), origin);

   bool progress = false;
   nir_foreach_block_safe(block, impl) {
      nir_src previous_offset = {0};
      nir_def *previous_address = NULL;
      unsigned distance = 0;
      nir_foreach_instr_safe(instr, block) {
         ++distance;
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
         if (intrin->intrinsic != nir_intrinsic_load_scratch &&
             intrin->intrinsic != nir_intrinsic_store_scratch)
            continue;

         const bool is_load = intrin->intrinsic == nir_intrinsic_load_scratch;
         const nir_src offset = intrin->src[is_load ? 0 : 1];
         nir_def *stored = is_load ? NULL : intrin->src[0].ssa;

         b.cursor = nir_before_instr(instr);
         /* Reuse a nearby address within one block. Keep the tuple's live
          * range short, especially when this is a register-spill retry. */
         const bool reuse = previous_address && distance <= 8 &&
            (offset.ssa == previous_offset.ssa ||
             (nir_src_is_const(offset) && nir_src_is_const(previous_offset) &&
              nir_src_as_uint(offset) == nir_src_as_uint(previous_offset)));
         nir_def *address = previous_address;
         if (!reuse) {
            nir_def *byte = nir_iadd(&b, offset.ssa, index_scaled);
            address = nir_iadd(&b, base, nir_u2u64(&b, byte));
            previous_address = address;
            previous_offset = offset;
            distance = 0;
         }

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


/* Geometry programs can exceed the shader-info limit when NIR unrolls every
 * bit of several wide divisions. Keep a wave-uniform 64-step loop instead. */
static bool
lco_lower_gs_divmod64(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->def.bit_size != 64 || alu->def.num_components != 1)
      return false;

   const bool quotient = alu->op == nir_op_udiv || alu->op == nir_op_idiv;
   const bool signed_math = alu->op == nir_op_idiv || alu->op == nir_op_irem ||
                            alu->op == nir_op_imod;
   if (!quotient && !signed_math && alu->op != nir_op_umod)
      return false;

   b->cursor = nir_before_instr(instr);
   nir_def *num = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *den = nir_ssa_for_alu_src(b, alu, 1);
   nir_def *num_neg = NULL;
   nir_def *den_neg = NULL;
   if (signed_math) {
      num_neg = nir_ilt_imm(b, nir_unpack_64_2x32_split_y(b, num), 0);
      den_neg = nir_ilt_imm(b, nir_unpack_64_2x32_split_y(b, den), 0);
      num = nir_iabs(b, num);
   }
   nir_def *divisor = signed_math ? nir_iabs(b, den) : den;
   nir_variable *bits = nir_local_variable_create(b->impl, glsl_uint64_t_type(), "dividend");
   nir_variable *rem = nir_local_variable_create(b->impl, glsl_uint64_t_type(), "remainder");
   nir_variable *step = nir_local_variable_create(b->impl, glsl_uint_type(), "step");
   nir_store_var(b, bits, num, 1);
   nir_store_var(b, rem, nir_imm_int64(b, 0), 1);
   nir_store_var(b, step, nir_imm_int(b, 0), 1);

   nir_loop *loop = nir_push_loop(b);
   loop->control = nir_loop_control_dont_unroll;
   nir_def *i = nir_load_var(b, step);
   nir_push_if(b, nir_ieq_imm(b, i, 64));
   nir_jump(b, nir_jump_break);
   nir_pop_if(b, NULL);

   /* Each processed bit extends the numerator prefix by one bit. Its
    * remainder fits in 64 bits, including the shift in the last round. */
   nir_def *pending = nir_load_var(b, bits);
   nir_def *next = nir_ior(b, nir_ishl_imm(b, nir_load_var(b, rem), 1),
                           nir_ushr_imm(b, pending, 63));
   nir_def *subtract = nir_uge(b, next, divisor);
   nir_store_var(b, rem, nir_bcsel(b, subtract, nir_isub(b, next, divisor), next), 1);
   nir_def *low_bit = quotient ? nir_b2i64(b, subtract) : nir_imm_int64(b, 0);
   nir_store_var(b, bits, nir_ior(b, nir_ishl_imm(b, pending, 1), low_bit), 1);
   nir_store_var(b, step, nir_iadd_imm(b, i, 1), 1);
   nir_pop_loop(b, loop);

   nir_def *result = nir_load_var(b, quotient ? bits : rem);
   if (signed_math) {
      nir_def *different_signs = nir_ine(b, num_neg, den_neg);
      nir_def *negative = quotient ? different_signs : num_neg;
      result = nir_bcsel(b, negative, nir_ineg(b, result), result);
      if (alu->op == nir_op_imod) {
         nir_def *adjust = nir_iand(b, different_signs, nir_ine_imm(b, result, 0));
         result = nir_bcsel(b, adjust, nir_iadd(b, result, den), result);
      }
   }
   nir_def_replace(&alu->def, result);
   return true;
}

/* Int64 expansion can introduce further wide helper operations. All callers
 * must finish legalization before handing newly created addresses to isel. */
static bool
lco_legalize_int64(nir_shader *nir)
{
   if (nir->info.stage == MESA_SHADER_GEOMETRY &&
       nir_shader_instructions_pass(nir, lco_lower_gs_divmod64, nir_metadata_none, NULL))
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);

   for (unsigned round = 0; round < 64; ++round) {
      bool progress = false;
      NIR_PASS(progress, nir, nir_lower_int64);
      if (!progress)
         return true;
   }
   return false;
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
   return lco_legalize_int64(shader);
}

/* Estimate the simultaneously-live scalar count before selection so a
 * pressure shader can spill *before* the first RA attempt instead of failing
 * and being retried.  CFG liveness is exact, so branches and loops are covered;
 * only 32/64-bit single-component defs are counted because those are the
 * values lco_spill_nir_to_scratch accepts. */
#define LCO_SCRATCH_PRESSURE_TARGET 230u
#define LCO_SCRATCH_PRESSURE_MAX_BUDGET 128u
/* The pre-selection spill is the *last* carrier, not the first one.  The IR
 * spill parks scalars in the workgroup's LDS window (lco_spill.c).
 * Parking one costs a store plus a
 * reload per use with no address arithmetic -- against seven instructions per
 * access for the private scratch segment, whose every access is a 64-bit
 * absolute flat address (review round3 section R5, measured on
 * pressure_spill.comp: 225 accesses x 7 = 1575 instructions, 55.2% of the
 * shader).
 *
 * So the budget below subtracts what LDS can park before it spills anything to
 * scratch: an LDS slot is four bytes per lane (76 parked values on
 * pressure_spill.comp with a 8-lane workgroup measured 2432 of the 2464 bytes
 * reported), so a workgroup of N lanes parks floor(window / (4 * N)) values.
 * Count only the space after application LDS that the launch can reserve.
 * The estimate credits at most half the physical 128 KiB because the mask spill
 * and the allocator's reserve share it (lco_compile.c: "accounts for its own
 * 128 KiB reservation"), and a fraction that is too small only means we spill
 * slightly earlier than necessary -- the safe direction, since a shader the
 * model underestimates still reaches the post-RA retry. */
#define LCO_SCRATCH_LDS_PARK_BYTES (64u * 1024u)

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
lco_scratch_pressure_budget(nir_shader *nir, unsigned launch_limit)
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

   /* Values the workgroup's LDS window can park: four bytes per lane each.  A
    * workgroup whose size comes from a specialization constant has no number
    * here; fall back to the VGPR-only target, which keeps the old (eager)
    * behaviour instead of guessing a lane count.  Only credit LDS when the request permits IR spilling. */
   unsigned lds_parkable = 0;
   if (lco_flag_enabled(LCO_FLAG_RA_IR_SPILL) && !nir->info.workgroup_size_variable) {
      const unsigned wy = nir->info.workgroup_size[1] ? nir->info.workgroup_size[1] : 1u;
      const unsigned wz = nir->info.workgroup_size[2] ? nir->info.workgroup_size[2] : 1u;
      const uint64_t lanes = (uint64_t)nir->info.workgroup_size[0] * wy * wz;
      const uint64_t base = ALIGN_POT((uint64_t)nir->info.shared_size, 16);
      const unsigned limit = lco_compute_lds_limit(launch_limit);
      if (lanes && base < limit)
         lds_parkable = MIN2(LCO_SCRATCH_LDS_PARK_BYTES, limit - base) / (4u * lanes);
   }
   const unsigned target = LCO_SCRATCH_PRESSURE_TARGET + lds_parkable;
   if (peak <= target)
      return 0;
   unsigned budget = peak - target;
   if (budget > LCO_SCRATCH_PRESSURE_MAX_BUDGET)
      budget = LCO_SCRATCH_PRESSURE_MAX_BUDGET;
   return budget;
}

static bool
lco_lower_private_to_scratch(nir_shader *nir, unsigned scratch_spill_budget,
                             bool spill_small_arrays)
{
   if (nir->info.stage != MESA_SHADER_COMPUTE)
      return false;

   bool progress = false;
   NIR_PASS(progress, nir, nir_lower_vars_to_scratch, spill_small_arrays ? 0 : 256,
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

/* On CPIPE an ordinary word store followed by a flat atomic on that word
 * can expose stale data when other workgroups update adjacent words.
 * Use the flat exchange path for stores to the same aligned SSBO word.
 */
static bool
lco_lower_atomic_word_store(nir_builder *b, nir_intrinsic_instr *store,
                            void *data)
{
   if (store->intrinsic != nir_intrinsic_store_ssbo ||
       store->num_components != 1 || store->src[0].ssa->bit_size != 32 ||
       nir_intrinsic_write_mask(store) != 1 || nir_intrinsic_align(store) < 4 ||
       nir_intrinsic_offset_shift(store))
      return false;

   nir_def *handle = store->src[1].ssa;
   nir_def *offset = store->src[2].ssa;
   nir_foreach_use(use, offset) {
      nir_instr *user = nir_src_use_instr(use);
      if (user->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *atomic = nir_instr_as_intrinsic(user);
      if ((atomic->intrinsic != nir_intrinsic_ssbo_atomic &&
           atomic->intrinsic != nir_intrinsic_ssbo_atomic_swap) ||
          atomic->def.bit_size != 32 || use != &atomic->src[1] ||
          atomic->src[0].ssa != handle || nir_intrinsic_offset_shift(atomic))
         continue;

      b->cursor = nir_before_instr(&store->instr);
      nir_ssbo_atomic(b, 32, handle, offset, store->src[0].ssa,
                      .access = nir_intrinsic_access(store),
                      .atomic_op = nir_atomic_op_xchg);
      nir_instr_remove(&store->instr);
      return true;
   }
   return false;
}

/* Graphics lanes can update different bytes of the same aligned word.
 * Preserve that distinction before legalization discards the low bits. */
static bool
lco_mark_divergent_byte_store(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_ssbo ||
       intr->src[0].ssa->bit_size != 8 || !nir_src_is_divergent(&intr->src[2]))
      return false;

   nir_intrinsic_set_access(intr, nir_intrinsic_access(intr) |
                                  LCO_ACCESS_DIVERGENT_BYTE_STORE);
   return true;
}

/* Widening a byte access can cross the end of a descriptor even when the
 * original access fits. Guard the bytes selected by the application before
 * the memory-width pass replaces them with aligned loads or masked updates. */
static bool
lco_guard_byte_buffer_access(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const bool store = intr->intrinsic == nir_intrinsic_store_ssbo;
   if (!store && intr->intrinsic != nir_intrinsic_load_ssbo &&
       intr->intrinsic != nir_intrinsic_load_ubo)
      return false;
   const nir_def *value = store ? intr->src[0].ssa : &intr->def;
   if (value->bit_size != 8 ||
       (nir_intrinsic_has_offset_shift(intr) && nir_intrinsic_offset_shift(intr)))
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *handle = intr->src[store ? 1 : 0].ssa;
   nir_def *offset = intr->src[store ? 2 : 1].ssa;
   nir_def *size = intr->intrinsic == nir_intrinsic_load_ubo
                      ? nir_get_ubo_size(b, 32, handle)
                      : nir_get_ssbo_size(b, 32, handle, .access = ACCESS_NON_WRITEABLE);
   const unsigned bytes = store ? util_last_bit(nir_intrinsic_write_mask(intr))
                                : value->num_components;
   nir_def *valid = nir_iand(b, nir_uge_imm(b, size, bytes),
                             nir_uge(b, nir_iadd_imm(b, size, -(int)bytes), offset));
   nir_intrinsic_set_access(intr, nir_intrinsic_access(intr) |
                                  LCO_ACCESS_CHECKED_BYTE_RANGE);
   if (store) {
      nir_push_if(b, valid);
      nir_instr_remove(&intr->instr);
      nir_builder_instr_insert(b, &intr->instr);
      nir_pop_if(b, NULL);
   } else {
      nir_def *safe_offset = nir_bcsel(b, valid, offset, nir_imm_int(b, 0));
      nir_src_rewrite(&intr->src[1], safe_offset);
      b->cursor = nir_after_instr(&intr->instr);
      nir_def *zero = nir_imm_zero(b, value->num_components, 8);
      nir_def *safe = nir_bcsel(b, valid, &intr->def, zero);
      nir_def_rewrite_uses_after(&intr->def, safe);
   }
   return true;
}

static nir_def *
lco_emit_buffer_atomic(nir_builder *b, nir_intrinsic_instr *atomic,
                        nir_def *handle, nir_def *offset)
{
   const nir_atomic_op op = nir_intrinsic_atomic_op(atomic);
   const enum gl_access_qualifier access = nir_intrinsic_access(atomic);
   if (atomic->intrinsic == nir_intrinsic_ssbo_atomic_swap)
      return nir_buffer_atomic_swap_loonggpu(
         b, atomic->def.bit_size, handle, offset, atomic->src[2].ssa,
         atomic->src[3].ssa, .access = access, .atomic_op = op);
   return nir_buffer_atomic_loonggpu(b, atomic->def.bit_size, handle, offset,
                                     atomic->src[2].ssa, .access = access,
                                     .atomic_op = op);
}

static bool
lco_lower_vulkan_ssbo_atomic(nir_builder *b, nir_intrinsic_instr *atomic,
                             void *data)
{
   if ((atomic->intrinsic != nir_intrinsic_ssbo_atomic &&
        atomic->intrinsic != nir_intrinsic_ssbo_atomic_swap) ||
       (atomic->def.bit_size != 32 && atomic->def.bit_size != 64) ||
       nir_intrinsic_offset_shift(atomic))
      return false;

   nir_def *handle = atomic->src[0].ssa;
   nir_def *offset = atomic->src[1].ssa;
   nir_loop *outer_loop = NULL;
   if (nir_src_is_const(atomic->src[0])) {
      for (nir_cf_node *node = atomic->instr.block->cf_node.parent; node;
           node = node->parent) {
         if (node->type == nir_cf_node_loop)
            outer_loop = nir_cf_node_as_loop(node);
      }
   }
   b->cursor = outer_loop
      ? nir_before_cf_node(&outer_loop->cf_node)
      : nir_before_instr(&atomic->instr);
   nir_def *size_handle = outer_loop ?
      nir_imm_int(b, nir_src_as_uint(atomic->src[0])) : handle;
   nir_def *size = nir_get_ssbo_size(b, 32, size_handle, .access = ACCESS_NON_WRITEABLE);

   b->cursor = nir_before_instr(&atomic->instr);
   const unsigned bytes = (nir_intrinsic_access(atomic) & LCO_ACCESS_CHECKED_BYTE_RANGE)
                             ? 1 : atomic->def.bit_size / 8;
   nir_push_if(b, nir_iand(b, nir_uge_imm(b, size, bytes),
                          nir_uge(b, nir_iadd_imm(b, size, -(int)bytes), offset)));
   nir_def *old;
   if (nir_src_is_const(atomic->src[1])) {
      old = lco_emit_buffer_atomic(b, atomic, handle, offset);
   } else {
      /* RK8 is shared by the wave. Narrow each iteration to the lanes
       * using its byte offset, then remove those lanes from the loop. */
      nir_push_loop(b);
      nir_def *first = nir_read_first_invocation(b, offset);
      nir_push_if(b, nir_ieq(b, offset, first))->control =
         nir_selection_control_divergent_always_taken;
      old = lco_emit_buffer_atomic(b, atomic, handle, first);
      nir_jump(b, nir_jump_break);
      nir_pop_if(b, NULL);
      nir_pop_loop(b, NULL);
   }
   nir_push_else(b, NULL);
   nir_def *zero = nir_imm_intN_t(b, 0, atomic->def.bit_size);
   nir_pop_if(b, NULL);
   nir_def_replace(&atomic->def, nir_if_phi(b, old, zero));
   return true;
}

/* nir_lower_bit_size runs in the driver before this preprocessing, so any
 * 8/16-bit ALU that nir_lower_subgroups creates afterwards - the narrow
 * min/max/add/and/or/xor pairs of a @reduce or @scan butterfly, or the phis
 * that merge them - is never widened and reaches selection narrow.  Re-run the
 * same widening here, after the subgroup lowering.  Mirrors
 * loongvk_lower_8bit_alu_cb. */
static unsigned
lco_lower_narrow_alu_cb(const nir_instr *instr, void *data)
{
   (void)data;
   if (instr->type == nir_instr_type_alu) {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      /* frexp always returns a 32-bit exponent. Its input precision
       * determines whether the exponent instruction needs widening. */
      if (alu->op == nir_op_frexp_exp && alu->src[0].src.ssa->bit_size == 16)
         return 32;
      /* b2f16 takes a predicate and already produces the exact half bits.
       * Widening its input introduces a word-sized boolean. */
      if (alu->op == nir_op_b2f16)
         return 0;
      if (alu->def.bit_size == 8 || alu->def.bit_size == 16) {
         /* NIR uses a 32-bit shift count even for a narrow value. */
         if (alu->op == nir_op_ishl || alu->op == nir_op_ishr ||
             alu->op == nir_op_ushr)
            return 32;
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

static bool
lco_lower_narrow_bool_to_int(nir_builder *b, nir_instr *instr, void *data)
{
   (void)data;
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_b2i8 && alu->op != nir_op_b2i16)
      return false;

   b->cursor = nir_before_instr(instr);
   nir_def *condition = nir_ssa_for_alu_src(b, alu, 0);
   if (condition->bit_size != 1)
      condition = nir_ine_imm(b, condition, 0);
   nir_def *word = nir_b2i32(b, condition);
   nir_def *narrow = alu->op == nir_op_b2i8 ? nir_u2u8(b, word)
                                            : nir_u2u16(b, word);
   nir_def_rewrite_uses(&alu->def, narrow);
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
 *  - shuffle and shuffle_xor use the native byte-indexed lane gather.
 *    Ballot-derived operations use a native compare with a scalar destination
 *    that receives the per-lane predicate bits.
 *  - lower_to_scalar: a multi-component boolean subgroup op (@subgroupOr over
 *    a bvec3) otherwise reaches @ballot as an N-component predicate with a
 *    one-component def; scalarize it first so every ballot sees a one-bit
 *    predicate.
 *
 * The narrow ALU the lowering creates is widened right after. */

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
      .lower_quad = true,
      .lower_quad_vote = true,
      .lower_to_scalar = true,
   };
   NIR_PASS(_, nir, nir_lower_subgroups, &subgroup_opts);
   /* Remove the as_uniform hints that lowering just inserted (see above). */
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lco_lower_as_uniform,
            nir_metadata_control_flow, NULL);
   /* Widen the narrow ALU the subgroup lowering just created. */
   lco_lower_fp16_rounding(nir);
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



/*
 * SPIR-V names a buffer with vulkan_resource_index (desc_set, binding) plus
 * load_vulkan_descriptor; the backend's buffer selection instead wants the
 * scalar Vulkan descriptor handle, whose low 25 bits are the byte offset of
 * the slot inside its set (binding * 64) and whose bits 25..26 are the set.
 * The pair carries no information the handle does not, so fold it here, while
 * the deref chains that consume it are still intact; this runs before the
 * IO lowering so those chains see a constant index and archive the same
 * load_ssbo/store_ssbo shape the GLSL frontend produces.
 */
static bool
lco_lower_vulkan_descriptor_handles(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *descriptor = nir_instr_as_intrinsic(instr);
            if (descriptor->intrinsic != nir_intrinsic_load_vulkan_descriptor)
               continue;

            if (!descriptor->src[0].ssa ||
                nir_def_instr(descriptor->src[0].ssa)->type !=
                   nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *index = nir_instr_as_intrinsic(
               nir_def_instr(descriptor->src[0].ssa));
            if (index->intrinsic != nir_intrinsic_vulkan_resource_index)
               continue;

            /* The set and binding are intrinsic constants; the source is the
             * array element index, which Vulkan requires to be constant for an
             * unspecialised descriptor array.  A runtime index has no handle to
             * fold (the backend cannot index the table), so leave it alone
             * rather than inventing element zero. */
            if (!nir_src_is_const(index->src[0])) {
               /* A runtime descriptor-array index cannot be folded into a
                * handle; say so once instead of leaving the backend's generic
                * "intrinsic not implemented" as the only trace. */
               static _Thread_local bool warned;
               if (!warned) {
                  warned = true;
                  fprintf(stderr,
                          "loonggpu: runtime descriptor array index is not supported\n");
               }
               continue;
            }

            const uint32_t set = nir_intrinsic_desc_set(index);
            const uint32_t binding = nir_intrinsic_binding(index);
            const uint32_t element = nir_src_as_uint(index->src[0]);
            const uint32_t handle =
               (set << LCO_ABI_VK_DESCRIPTOR_SET_SHIFT) |
               ((binding + element) * LCO_ABI_VK_DESCRIPTOR_SLOT_SIZE);

            nir_builder b = nir_builder_at(nir_before_instr(instr));
            nir_def_replace(&descriptor->def,
                            nir_imm_ivec2(&b, (int)handle, 0));
            progress = true;
         }
      }

   }

   /* Both intrinsics are folded away; selection has no case for either. */
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intrinsic = nir_instr_as_intrinsic(instr);
            if (intrinsic->intrinsic != nir_intrinsic_load_vulkan_descriptor &&
                intrinsic->intrinsic != nir_intrinsic_vulkan_resource_index)
               continue;

            if (nir_def_is_unused(&intrinsic->def)) {
               nir_instr_remove(instr);
               progress = true;
            }
         }
      }

      /* Invalidate metadata here, after both loops: deleting a leftover
       * intrinsic changes the instruction stream even when nothing folded. */
      if (progress)
         nir_progress(true, impl, nir_metadata_none);
   }

   return progress;
}

static bool lco_flatten_switch_loops(struct exec_list *list);

static nir_def *
lco_divide_fp64(nir_builder *b, nir_def *numerator, nir_def *denominator)
{
   /* Keep the reciprocal normal for a large finite divisor. Scaling by a
    * power of two preserves the quotient and the signs of the operands. */
   nir_def *large = nir_flt(b, nir_imm_double(b, 0x1p1022),
                             nir_fabs(b, denominator));
   nir_def *scale = nir_bcsel(b, large, nir_imm_double(b, 0.25),
                                        nir_imm_double(b, 1.0));
   return nir_fmul(b, nir_fmul(b, numerator, scale),
                     nir_frcp(b, nir_fmul(b, denominator, scale)));
}

static bool
lco_scale_fp64_math(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->def.bit_size != 64)
      return false;

   const bool divide = alu->op == nir_op_fdiv || alu->op == nir_op_fmod ||
                       alu->op == nir_op_frem;
   const bool sqrt = alu->op == nir_op_fsqrt;
   if (!divide && !sqrt && alu->op != nir_op_frsq)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   b->fp_math_ctrl = alu->fp_math_ctrl;
   if (divide) {
      nir_def *numerator = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *denominator = nir_ssa_for_alu_src(b, alu, 1);
      nir_def *result = lco_divide_fp64(b, numerator, denominator);
      if (alu->op != nir_op_fdiv) {
         nir_def *quotient = alu->op == nir_op_fmod ? nir_ffloor(b, result) :
                                                     nir_ftrunc(b, result);
         result = nir_ffma(b, nir_fneg(b, quotient), denominator, numerator);
      }
      nir_def_replace(&alu->def, result);
      return true;
   }

   nir_def *value = nir_ssa_for_alu_src(b, alu, 0);
   /* Keep the refinement residual away from the denormal range. */
   nir_def *small = nir_flt(b, nir_fabs(b, value), nir_imm_double(b, 0x1p-512));
   nir_def *scale = nir_bcsel(b, small, nir_imm_double(b, 0x1p512),
                                        nir_imm_double(b, 1.0));
   value = nir_fmul(b, value, scale);
   nir_def *root = sqrt ? nir_fsqrt(b, value) : nir_frsq(b, value);
   nir_def *undo = nir_bcsel(b, small, nir_imm_double(b, sqrt ? 0x1p-256 : 0x1p256),
                                       nir_imm_double(b, 1.0));
   nir_def_replace(&alu->def, nir_fmul(b, root, undo));
   return true;
}

static bool
lco_lower_exact_helper_query(nir_builder *b, nir_intrinsic_instr *intr,
                             void *data)
{
   if (intr->intrinsic != nir_intrinsic_is_helper_invocation &&
       intr->intrinsic != nir_intrinsic_load_helper_invocation)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_imm_intN_t(b, 0, intr->def.bit_size));
   return true;
}

static bool
lco_fold_terminated_fragment_condition(nir_builder *b, nir_intrinsic_instr *intr,
                                       void *data)
{
   if (intr->intrinsic != nir_intrinsic_terminate_if)
      return false;

   nir_def *condition = intr->src[0].ssa;
   nir_def *condition_false = NULL;
   bool progress = false;
   nir_foreach_use_safe(use, condition) {
      nir_instr *user = nir_src_use_instr(use);
      if (nir_instr_is_before(&intr->instr, user)) {
         if (!condition_false) {
            b->cursor = nir_after_instr(&intr->instr);
            condition_false = nir_imm_false(b);
         }
         nir_src_rewrite(use, condition_false);
         progress = true;
         continue;
      }

      if (user->type != nir_instr_type_alu ||
          !nir_instr_is_before(user, &intr->instr))
         continue;
      nir_alu_instr *select = nir_instr_as_alu(user);
      if (select->op != nir_op_bcsel || use != &select->src[0].src ||
          !nir_alu_has_trivial_src(select, 2))
         continue;

      /* A select computed before terminate may still feed an access after
       * it. Only those later uses can discard the terminated alternative. */
      nir_foreach_use_safe(selected, &select->def) {
         if (nir_instr_is_before(&intr->instr, nir_src_use_instr(selected))) {
            nir_src_rewrite(selected, select->src[2].src.ssa);
            progress = true;
         }
      }
   }
   return progress;
}

/* Return lowering can retest a termination flag in the very block where
 * terminate_if consumed it. Dropping that edge still needs a wave exit
 * when the last active lane dies. The loop selector supplies one at an
 * independent header break, including when the pending mask becomes zero. */
static bool
fold_loop_survivors(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_terminate_if)
      return false;
   bool in_loop = false;
   for (nir_cf_node *node = intr->instr.block->cf_node.parent; node; node = node->parent) {
      if (node->type != nir_cf_node_loop)
         continue;
      in_loop = true;
      nir_block *head = nir_loop_first_block(nir_cf_node_as_loop(node));
      nir_if *test = nir_block_get_following_if(head);
      if (head == intr->instr.block || !test ||
          !(nir_block_ends_in_break(nir_if_first_then_block(test)) ||
            nir_block_ends_in_break(nir_if_first_else_block(test))))
         return false;
   }
   return in_loop && lco_fold_terminated_fragment_condition(b, intr, data);
}

bool
lco_opt_fragment_loop_survivors(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_FRAGMENT || !nir->info.fs.uses_discard ||
       lco_shader_needs_wqm(nir, nir_shader_get_entrypoint(nir), true))
      return false;
   if (!nir_shader_intrinsics_pass(nir, fold_loop_survivors, nir_metadata_control_flow, NULL))
      return false;
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_dead_cf);
   NIR_PASS(_, nir, nir_opt_dce);
   return true;
}

static bool
lco_lower_shadow_array_offset_to_gradients(nir_builder *b, nir_instr *instr,
                                          void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;

   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (!tex->is_array || !tex->is_shadow ||
       tex->sampler_dim != GLSL_SAMPLER_DIM_2D ||
       nir_tex_instr_src_index(tex, nir_tex_src_projector) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_offset) < 0)
      return false;

   nir_def *coord = nir_get_tex_src(tex, nir_tex_src_coord);
   if (!coord)
      return false;

   const int lod = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   const bool vertex_level_zero =
      b->shader->info.stage == MESA_SHADER_VERTEX && tex->op == nir_texop_txl &&
      lod >= 0 && nir_src_is_const(tex->src[lod].src) &&
      nir_src_as_float(tex->src[lod].src) == 0.0f;
   const bool fragment_implicit = b->shader->info.stage == MESA_SHADER_FRAGMENT &&
                                  tex->op == nir_texop_tex;
   if (!vertex_level_zero && !fragment_implicit)
      return false;

   b->cursor = nir_before_instr(instr);
   nir_def *dx, *dy;
   if (vertex_level_zero) {
      /* Orthogonal one-texel gradients give a base LOD of zero. The sampler
       * still applies its bias and clamps before selecting the mip level. */
      nir_def *size = nir_get_texture_size(b, tex);
      nir_def *step = nir_frcp(b, nir_i2f32(b, nir_trim_vector(b, size, 2)));
      nir_def *zero = nir_imm_float(b, 0.0f);
      dx = nir_vec2(b, nir_channel(b, step, 0), zero);
      dy = nir_vec2(b, zero, nir_channel(b, step, 1));
      nir_tex_instr_remove_src(tex, lod);
      tex->backend_flags |= LCO_TEX_BACKEND_GRADIENT_NORMALIZED;
   } else {
      /* The offset shifts the sample location after the LOD calculation. */
      nir_def *uv = nir_trim_vector(b, coord, 2);
      dx = nir_ddx(b, uv);
      dy = nir_ddy(b, uv);
   }
   nir_tex_instr_add_src(tex, nir_tex_src_ddx, dx);
   nir_tex_instr_add_src(tex, nir_tex_src_ddy, dy);
   tex->op = nir_texop_txd;
   return true;
}

static bool
lco_vectorize_address_reads(unsigned align_mul, unsigned align_offset,
                            unsigned bit_size, unsigned components, int64_t hole_size,
                            nir_intrinsic_instr *low, nir_intrinsic_instr *high,
                            void *data)
{
   return low->intrinsic == high->intrinsic &&
          (low->intrinsic == nir_intrinsic_load_global ||
           low->intrinsic == nir_intrinsic_load_ssbo) &&
          /* Keep each original scalar width. Packing two narrow reads into
           * a dword introduces unpack operations after narrow legalization. */
          bit_size >= 32 && low->def.bit_size == bit_size &&
          high->def.bit_size == bit_size && components * bit_size <= 128 &&
          align_mul >= 4 && align_offset % 4 == 0 && hole_size <= 0;
}

static nir_variable_mode
lco_address_read_modes(nir_shader *nir)
{
   nir_variable_mode modes = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         const nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if (op == nir_intrinsic_load_ssbo)
            modes |= nir_var_mem_ssbo;
         if (op == nir_intrinsic_load_global &&
             nir->info.stage != MESA_SHADER_COMPUTE)
            modes |= nir_var_mem_global;
      }
   }
   return modes;
}

static bool
lco_fold_global_constant_offset(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const bool load = intr->intrinsic == nir_intrinsic_load_global;
   if (!load && intr->intrinsic != nir_intrinsic_store_global)
      return false;

   nir_scalar address = nir_get_scalar(intr->src[load ? 0 : 1].ssa, 0);
   nir_alu_instr *add = nir_scalar_as_alu(address);
   if (!add || add->op != nir_op_iadd || add->def.bit_size != 64)
      return false;

   const unsigned constant = nir_src_is_const(add->src[0].src) ? 0 : 1;
   if (!nir_src_is_const(add->src[constant].src))
      return false;

   nir_scalar offset = nir_scalar_chase_alu_src(address, constant);
   const uint64_t bytes = nir_scalar_as_uint(offset);
   if (bytes > INT32_MAX)
      return false;

   /* Let selection form the full address at the load or store. This keeps
    * only the base live when both a load and a later store use the address. */
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *base = nir_ssa_for_alu_src(b, add, constant ^ 1);
   nir_def *offset32 = nir_imm_int(b, bytes);
   if (load) {
      nir_def *folded = nir_load_global_offset(
         b, intr->def.num_components, intr->def.bit_size, base, offset32,
         .access = nir_intrinsic_access(intr),
         .align_mul = nir_intrinsic_align_mul(intr),
         .align_offset = nir_intrinsic_align_offset(intr));
      nir_def_replace(&intr->def, folded);
   } else {
      nir_store_global_offset(
         b, intr->src[0].ssa, base, offset32,
         .access = nir_intrinsic_access(intr),
         .align_mul = nir_intrinsic_align_mul(intr),
         .align_offset = nir_intrinsic_align_offset(intr),
         .write_mask = nir_intrinsic_write_mask(intr));
      nir_instr_remove(&intr->instr);
   }
   return true;
}

/* Keep bytes in their original word when a shader unpacks them and later
 * packs the same lanes again. Only explicitly zero bytes need a mask. */
static bool
lco_fold_byte_repack(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_pack_32_4x8)
      return false;

   nir_scalar word = {0};
   uint32_t mask = UINT32_MAX;
   for (unsigned c = 0; c < 4; c++) {
      nir_scalar byte = nir_scalar_resolved(alu->src[0].src.ssa,
                                            alu->src[0].swizzle[c]);
      if (nir_scalar_is_zero(byte)) {
         mask &= ~(UINT32_C(0xff) << (8 * c));
         continue;
      }
      if (nir_scalar_is_undef(byte))
         continue;
      if (!nir_scalar_as_alu(byte) || nir_scalar_alu_op(byte) != nir_op_unpack_32_4x8 ||
          byte.comp != c)
         return false;
      nir_scalar src = nir_scalar_chase_movs(nir_scalar_chase_alu_src(byte, 0));
      if (word.def && !nir_scalar_equal(src, word))
         return false;
      word = src;
   }
   if (!word.def)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *packed = nir_channel(b, word.def, word.comp);
   if (mask != UINT32_MAX)
      packed = nir_iand_imm(b, packed, mask);
   nir_def_replace(&alu->def, packed);
   return true;
}

static bool
lco_is_byte_dot(nir_op op)
{
   return op == nir_op_sdot_4x8_iadd || op == nir_op_udot_4x8_uadd ||
          op == nir_op_sudot_4x8_iadd;
}

/* NIR can fold an add back into a dot even when the plain dot is also
 * needed for overflow detection. LCO emits the variable addend separately.
 * Expose that add after algebraic optimization so CSE can share the dot. */
static bool
lco_split_byte_dot_add(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (!lco_is_byte_dot(alu->op))
      return false;
   if (nir_src_is_zero(alu->src[2].src))
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *lhs = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *rhs = nir_ssa_for_alu_src(b, alu, 1);
   nir_def *addend = nir_ssa_for_alu_src(b, alu, 2);
   nir_def *dot = nir_build_alu3(b, alu->op, lhs, rhs, nir_imm_int(b, 0));
   nir_def_replace(&alu->def, nir_iadd(b, dot, addend));
   return true;
}

/* Buffer resource indices remain per-lane until the access, where SPIR-V's
 * NonUniform decoration applies. The hardware consumes a scalar descriptor
 * and can still apply a different byte offset in each lane. */
static bool
lco_scalarize_uniform_buffer_handle(nir_builder *b, nir_intrinsic_instr *intr,
                                    void *data)
{
   unsigned handle_src = 0;
   switch (intr->intrinsic) {
   case nir_intrinsic_store_ssbo:
      handle_src = 1;
      break;
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_get_ssbo_size:
      break;
   default:
      return false;
   }

   nir_src *src = &intr->src[handle_src];
   if (nir_src_is_const(*src) || (nir_intrinsic_access(intr) & ACCESS_NON_UNIFORM))
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_src_rewrite(src, nir_read_first_invocation(b, src->ssa));
   return true;
}

static bool
lco_should_unroll_private_arrays(nir_shader *nir)
{
   bool has_byte_dot = false;
   bool has_indirect_private_deref = false;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu)
               has_byte_dot |= lco_is_byte_dot(nir_instr_as_alu(instr)->op);
            if (instr->type == nir_instr_type_deref) {
               nir_deref_instr *deref = nir_instr_as_deref(instr);
               has_indirect_private_deref |=
                  nir_deref_mode_is(deref, nir_var_function_temp) &&
                  nir_deref_instr_has_indirect(deref);
            }
            if (has_byte_dot && has_indirect_private_deref)
               return true;
         }
      }
   }
   return false;
}

bool
lco_flushes_f32_result(nir_scalar x)
{
   if (x.def->bit_size != 32 || !nir_scalar_is_alu(x))
      return false;

   /* These vector operations flush subnormal results to signed zero.
    * See the f32 add, sub, mul, and fma rows in u-l-i-g. */
   switch (nir_scalar_alu_op(x)) {
   case nir_op_fadd:
   case nir_op_fsub:
   case nir_op_fmul:
   case nir_op_ffma:
   case nir_op_ffma_weak:
   case nir_op_frcp:
   case nir_op_frsq:
      return true;
   default:
      return false;
   }
}

/* DXVK wraps D3D9 values before using them:
 *   r = (|x| < 0x00800000) ? (x & 0x80000000) : x
 * A consumer whose FP32 instruction already flushes its inputs cannot
 * distinguish r from x. Stores and exports can observe the difference. */
static bool
lco_match_flush(nir_scalar value, nir_scalar *source)
{
   nir_alu_instr *alu = nir_def_as_alu_or_null(value.def);
   if (!alu || alu->op != nir_op_bcsel || value.def->bit_size != 32)
      return false;
   nir_alu_instr *cond = nir_def_as_alu_or_null(alu->src[0].src.ssa);
   nir_alu_instr *sign = nir_def_as_alu_or_null(alu->src[1].src.ssa);
   if (!cond || !sign || cond->op != nir_op_ult || sign->op != nir_op_iand)
      return false;
   nir_alu_instr *mag = nir_def_as_alu_or_null(cond->src[0].src.ssa);
   if (!mag || mag->op != nir_op_iand)
      return false;
   uint64_t bound, mask;
   nir_scalar cmp = nir_scalar_chase_alu_src(value, 0);
   nir_scalar zero = nir_scalar_chase_alu_src(value, 1);
   nir_scalar magnitude = nir_scalar_chase_alu_src(cmp, 0);
   if (!nir_alu_src_comp_get_uint(cond->src[1], cmp.comp, &bound) ||
       bound != 0x00800000u ||
       !nir_alu_src_comp_get_uint(sign->src[1], zero.comp, &mask) ||
       mask != 0x80000000u ||
       !nir_alu_src_comp_get_uint(mag->src[1], magnitude.comp, &mask) ||
       mask != 0x7fffffffu)
      return false;
   nir_scalar x = nir_scalar_chase_alu_src(magnitude, 0);
   if (!nir_scalar_equal(nir_scalar_chase_alu_src(zero, 0), x) ||
       !nir_scalar_equal(nir_scalar_chase_alu_src(value, 2), x))
      return false;
   *source = x;
   return true;
}

static bool
lco_fold_redundant_flush(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->def.num_components != 1 ||
       nir_is_denorm_preserve(b->shader->info.float_controls_execution_mode, 32))
      return false;

   nir_scalar x, inner;
   if (!lco_match_flush(nir_get_scalar(&alu->def, 0), &x))
      return false;
   if (lco_match_flush(x, &inner))
      goto replace;
   /* Only use the producer after NIR algebraic lowering. An earlier
    * simplification can turn an arithmetic producer into a bitwise copy. */
   if (data && lco_flushes_f32_result(x))
      goto replace;
   nir_foreach_use_including_if(use, &alu->def) {
      if (nir_src_is_if(use))
         return false;
      nir_instr *user = nir_src_use_instr(use);
      if (user->type != nir_instr_type_alu)
         return false;
      switch (nir_instr_as_alu(user)->op) {
      case nir_op_fmul:
      case nir_op_ffma:
      case nir_op_ffma_weak:
      case nir_op_fadd:
      case nir_op_fsub:
      case nir_op_fmin:
      case nir_op_fmax:
      case nir_op_fabs:
      case nir_op_frcp:
      case nir_op_frsq:
      case nir_op_fsqrt:
      case nir_op_ffloor:
      case nir_op_fceil:
      case nir_op_ffract:
      case nir_op_flt:
      case nir_op_fge:
      case nir_op_feq:
      case nir_op_fneu:
         break;
      default:
         return false;
      }
   }
replace:
   b->cursor = nir_before_instr(&alu->instr);
   nir_def_replace(&alu->def, nir_channel(b, x.def, x.comp));
   return true;
}

static bool
lco_preprocess_nir_internal(nir_shader *nir, bool sample_v_flip,
                             unsigned scratch_spill_budget,
                             bool promote_implicit_gradients,
                             bool project_cubes, bool vulkan, bool sampler_minmax,
                             bool spill_small_arrays, bool *attempted_private_unroll)
{
   if (attempted_private_unroll)
      *attempted_private_unroll = false;
   if (!nir)
      return false;

   nir_shader_alu_pass(nir, lco_fold_byte_repack, nir_metadata_control_flow, NULL);
   if (vulkan)
      nir_shader_alu_pass(nir, lco_scale_fp64_math, nir_metadata_control_flow, NULL);

   /* Fold the SPIR-V descriptor pair into the scalar handle before any
    * deref/IO lowering looks at it. */
   lco_lower_vulkan_descriptor_handles(nir);

   lco_gs_trace_emit_order(nir, "preprocess-in");

   /*
    * Every later control-flow pass here runs nir_divergence_analysis(), which
    * asserts on a return instruction: it is defined for structured control
    * flow only.  Lower returns to breaks first (idempotent for NIR that has
    * none), the same order the NIR docs prescribe.
    */
   NIR_PASS(_, nir, nir_lower_returns);

   /*
    * The selector has no call instruction.  GLSL and SPIR-V both hand over
    * helper functions with pointer arguments (vkcube's linearToSrgb takes a
    * vec4 out-parameter), so inline every call before any deref or SSA pass:
    * after inlining the callee body is ordinary control flow on locals that
    * nir_lower_vars_to_ssa can promote.
    */
   NIR_PASS(_, nir, nir_inline_functions);
   if (vulkan)
      nir_remove_non_entrypoints(nir);
   if (nir_shader_alu_pass(nir, lco_fold_redundant_flush,
                           nir_metadata_control_flow, NULL)) {
      NIR_PASS(_, nir, nir_opt_dce);
   }

   /* Cube samples become 2D-array fetches with the projected face as the layer
    * (LOONG_CUBE_PROJECT=1; see lco_nir_lower_cube.c).  The view has to be
    * described as an array for that layer to be addressable, which the Gallium
    * driver does under LOONG_CUBE_FACE_RANGE=2. */
   if (project_cubes)
      lco_nir_lower_cube_to_array(nir, vulkan, sampler_minmax);
   if (vulkan)
      nir_shader_tex_pass(nir, lco_vulkan_lower_sample_lod, nir_metadata_control_flow, NULL);
   if (sampler_minmax)
      nir_shader_tex_pass(nir, lco_vulkan_lower_reduction, nir_metadata_none, NULL);
   if (vulkan && (nir->info.stage == MESA_SHADER_VERTEX ||
                  nir->info.stage == MESA_SHADER_FRAGMENT))
      nir_shader_tex_pass(nir, lco_vulkan_lower_snorm8_volume, nir_metadata_none, NULL);
   if (vulkan && nir_shader_supports_implicit_lod(nir))
      nir_shader_instructions_pass(nir, lco_vulkan_lower_texture_query_lod,
                                   nir_metadata_control_flow, NULL);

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
   NIR_PASS(_, nir, nir_shader_alu_pass, lco_lower_half_to_int,
            nir_metadata_control_flow, NULL);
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
      /* Assign API local IDs in 2x2 tiles before deriving the hardware
       * subgroup ID from the unshuffled linear invocation index. */
      if (nir->info.derivative_group == DERIVATIVE_GROUP_QUADS) {
         nir_lower_compute_system_values_options quad_opts = opts;
         quad_opts.shuffle_local_ids_for_quad_derivatives = true;
         NIR_PASS(_, nir, nir_lower_compute_system_values, &quad_opts);
      }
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
       * supplies gl_InvocationID after the optional primitive ID. Each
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
         !lco_flag_enabled(LCO_FLAG_GS_HW_INVOC_LOOP);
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
      /* A single GS invocation always observes gl_InvocationID == 0. */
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
   lco_unroll_gs_inputs(nir);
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
                  (vulkan ? nir_lower_io_lower_64bit_to_32_new |
                               nir_lower_io_preserve_64bit_vertex_locations :
                            nir_lower_io_lower_64bit_to_32));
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
   if (vulkan) {
      const nir_lower_non_uniform_access_options buffers = {
         .types = nir_lower_non_uniform_ubo_access | nir_lower_non_uniform_ssbo_access |
                  nir_lower_non_uniform_get_ssbo_size,
      };
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      nir_shader_intrinsics_pass(nir, lco_scalarize_uniform_buffer_handle,
                                 nir_metadata_control_flow, NULL);
      if (nir_has_non_uniform_access(nir, buffers.types))
         NIR_PASS(_, nir, nir_lower_non_uniform_access, &buffers);
   }
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
            nir_address_format_64bit_global);

   /*
    * Push constants are a deref-based uniform block in SPIR-V, and the selector
    * only knows nir_intrinsic_load_push_constant: without this the deref reaches
    * instruction selection, which has no case for a deref instruction at all and
    * fails the whole shader with "NIR instruction type 1 is not implemented" - a
    * message that names neither the mode nor the shader.  Every Vulkan shader
    * that declares a push constant block hit it.
    */
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);

   /* Compute chooses a flat scratch allocation for large private arrays
    * before expanding the remaining indirect temporaries below. */
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   if (nir->info.stage != MESA_SHADER_COMPUTE)
      NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
               nir_var_function_temp, UINT32_MAX);
   NIR_PASS(_, nir, nir_opt_deref);
   const bool lco_narrow_storage = lco_has_narrow_memory_access(nir);
   if (lco_narrow_storage) {
      /* The 8-bit load form carries no index operand (see the ISA's "Sub-word
       * access"), so the width callback can only keep it narrow when the byte
       * offset is a folded constant.  nir_lower_explicit_io just built that
       * offset as a fresh iadd, so fold it before the width question is asked;
       * the selector already requires a constant offset for this form. */
      NIR_PASS(_, nir, nir_opt_constant_folding);
      if (vulkan && nir->info.stage != MESA_SHADER_COMPUTE) {
         nir_divergence_analysis(nir);
         nir_shader_intrinsics_pass(nir, lco_mark_divergent_byte_store,
                                    nir_metadata_all, NULL);
      }
      if (vulkan)
         nir_shader_intrinsics_pass(nir, lco_guard_byte_buffer_access,
                                    nir_metadata_none, NULL);
      const nir_lower_mem_access_bit_sizes_options options = {
         .callback = lco_narrow_mem_access_size_align,
         .modes = nir_var_mem_ubo | nir_var_mem_ssbo |
                  nir_var_mem_push_const | nir_var_mem_global,
         .may_lower_unaligned_stores_to_atomics = true,
      };
      NIR_PASS(_, nir, nir_lower_mem_access_bit_sizes, &options);
   }
   /* SPIR-V bitcasts can unpack a word even without narrow memory access. */
   NIR_PASS(_, nir, nir_lower_pack);
   if (lco_narrow_storage)
      NIR_PASS(_, nir, nir_lower_atomics, lco_narrow_atomic_supported);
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
   if (vulkan)
      nir_shader_instructions_pass(nir, lco_lower_shadow_array_offset_to_gradients,
                                   nir_metadata_control_flow, NULL);
   /* Round the array-layer coordinate before selection: the LG200 sampler
    * addresses with the fractional part (see lco_round_array_coord). */
   nir_shader_instructions_pass(nir, lco_round_array_coord,
                                nir_metadata_control_flow, NULL);
   /* Share the explicit-gradient LOD metric with ordinary implicit samples.
    * The promotion duplicates gradient work per sample, so a pathological
    * shader (fp-indirections2's 128 indirections) is left on the native
    * implicit metric rather than overflowing the 16-bit code_size field. */
   if (promote_implicit_gradients)
      lco_promote_implicit_gradients(nir, 0);
   nir_shader_instructions_pass(nir, lco_normalize_txd_gradients,
                                nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_lower_tex,
            &(nir_lower_tex_options){
               .lower_txp = ~0u,
               /* Query the view dimensions once and minify them per lane.
                * The LOD operand of textureSize may be divergent. */
               .lower_txs_lod = true,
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
   nir_shader_instructions_pass(nir, lco_lower_f2f16_instr,
                                nir_metadata_control_flow, NULL);
   nir_shader_instructions_pass(nir, lco_split_wide_ubo_loads,
                                nir_metadata_control_flow, NULL);
   lco_merge_ubo_vec4_loads(nir);
   NIR_PASS(_, nir, nir_opt_deref);
   if (attempted_private_unroll && nir->info.stage == MESA_SHADER_COMPUTE &&
       lco_should_unroll_private_arrays(nir)) {
      /* Packed-dot kernels use private arrays for cached operands and
       * accumulators. Resolve constant-trip array indexing before choosing
       * between registers and flat scratch. Nested loops can expose new
       * constants after unrolling. */
      *attempted_private_unroll = true;
      bool progress;
      do {
         NIR_PASS(_, nir, nir_lower_vars_to_ssa);
         NIR_PASS(_, nir, nir_opt_copy_prop);
         NIR_PASS(_, nir, nir_opt_algebraic);
         NIR_PASS(_, nir, nir_opt_constant_folding);
         NIR_PASS(_, nir, nir_opt_dead_cf);
         NIR_PASS(_, nir, nir_opt_dce);
         NIR_PASS(_, nir, nir_opt_loop);
         progress = false;
         NIR_PASS(progress, nir, nir_opt_loop_unroll);
      } while (progress);
   }
   /* A large private array must become scratch BEFORE the two passes below,
    * which would otherwise turn it into one branch and one register per
    * element. */
   lco_lower_private_to_scratch(nir, scratch_spill_budget, spill_small_arrays);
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
   /* Stage IO occupies 32-bit slots. Widen before combining partial stores
    * with the 32-bit defaults for unwritten output components. */
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lco_lower_narrow_io,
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
   const nir_variable_mode address_reads = vulkan ? lco_address_read_modes(nir) : 0;
   if (address_reads) {
      /* Deduplicate the descriptor loads and then the global loads derived
       * from them. Each merge can expose another shared level of addresses.
       * The vectorizer orders reads against potentially aliasing writes. */
      const nir_load_store_vectorize_options vectorize = {
         .callback = lco_vectorize_address_reads,
         .modes = address_reads,
         .robust_modes = nir_var_mem_ssbo,
      };
      for (;;) {
         bool progress = false;
         NIR_PASS(progress, nir, nir_opt_load_store_vectorize, &vectorize);
         if (!progress)
            break;
         lco_scalarize_nir(nir);
      }
   }
   NIR_PASS(_, nir, lco_opt_repeated_adds);
   if (vulkan && nir->info.stage == MESA_SHADER_COMPUTE) {
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lco_lower_atomic_word_store,
               nir_metadata_control_flow, NULL);
      bool folded = false;
      NIR_PASS(folded, nir, nir_shader_intrinsics_pass,
               lco_fold_global_constant_offset, nir_metadata_control_flow, NULL);
      if (folded)
         NIR_PASS(_, nir, nir_opt_dce);
   }
   if (vulkan && nir->info.stage == MESA_SHADER_FRAGMENT &&
       nir->info.fs.uses_discard &&
       !lco_shader_needs_wqm(nir, nir_shader_get_entrypoint(nir), false)) {
      /* All invocations executing later instructions in the block
       * survived terminate_if, so its predicate is false for them. */
      bool progress = false;
      NIR_PASS(progress, nir, nir_shader_intrinsics_pass,
               lco_fold_terminated_fragment_condition, nir_metadata_control_flow, NULL);
      if (progress) {
         NIR_PASS(_, nir, nir_opt_constant_folding);
         NIR_PASS(_, nir, nir_opt_dce);
      }
   }
   /* On LG200 the Vulkan geometry carrier updates SSBOs through the same
    * bounded buffer atomic path as the vertex and fragment carriers. */
   if (vulkan && (nir->info.stage == MESA_SHADER_VERTEX ||
                  nir->info.stage == MESA_SHADER_GEOMETRY ||
                  nir->info.stage == MESA_SHADER_FRAGMENT)) {
      /* Scalarization and copy propagation expose fixed descriptor handles
       * even when an address uses a dynamic array element. */
      nir_shader_intrinsics_pass(nir, lco_lower_vulkan_ssbo_atomic,
                                 nir_metadata_none, NULL);
   }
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
   if (!lco_legalize_int64(nir))
      return false;
   NIR_PASS(_, nir, nir_lower_idiv,
            &(nir_lower_idiv_options){.allow_fp16 = false});
   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_var_function_temp | nir_var_shader_in | nir_var_shader_out,
            NULL);
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   /* Exact fragment shaders only execute covered lanes. Fold helper queries
    * before divergence analysis so they do not introduce whole-quad control
    * flow around operations that use the active subgroup. */
   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       !lco_shader_needs_wqm(nir, impl, false) &&
       nir_function_intrinsics_pass(impl, lco_lower_exact_helper_query,
                                    nir_metadata_control_flow, NULL)) {
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_if, 0);
      NIR_PASS(_, nir, nir_opt_dce);
   }
   if (lco_nir_flatten_switch_loops(impl))
      lco_scalarize_nir(nir);
   lco_sink_alu_below_reads(nir, lco_narrow_storage);
   lco_gs_trace_emit_order(nir, "preprocess-out");
   /* The drivers call this function directly, not the lco_preprocess_nir()
    * wrapper, so the histogram has to hang off the common path or it only ever
    * fires for the compilers under tests/. */
   lco_nir_op_histogram(nir);
   return true;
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

bool
lco_preprocess_nir_with_sample_v_flip(nir_shader *nir, bool sample_v_flip,
                                      unsigned scratch_spill_budget,
                                      bool promote_implicit_gradients)
{
   return lco_preprocess_nir_internal(nir, sample_v_flip, scratch_spill_budget,
                               promote_implicit_gradients,
                               lco_cube_project_enabled(), false, false, false, NULL);
}

static bool
lco_flatten_switch_loops(struct exec_list *list)
{
   foreach_list_typed_safe(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (lco_flatten_switch_loops(&nif->then_list) ||
             lco_flatten_switch_loops(&nif->else_list))
            return true;
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (lco_flatten_switch_loops(&loop->body))
            return true;
         nir_block *header = nir_loop_first_block(loop);
         nir_block *preheader = nir_cf_node_as_block(nir_cf_node_prev(node));
         nir_block *exit = nir_cf_node_as_block(nir_cf_node_next(node));
         if (nir_loop_has_continue_construct(loop) ||
             !nir_block_has_pred(header, preheader) || nir_block_num_preds(exit) < 2)
            continue;

         nir_function_impl *impl = nir_cf_node_get_function(node);
         nir_block *latch = nir_loop_last_block(loop);
         if (!nir_block_ends_in_break(latch)) {
            nir_metadata_require(impl, nir_metadata_dominance);
            if (nir_block_is_reachable(latch) || latch->successors[0] != header)
               continue;
         }
         bool has_back_edge = false;
         nir_foreach_pred(pred, header) {
            if (pred != preheader && pred != latch)
               has_back_edge = true;
         }
         if (has_back_edge)
            continue;

         /* Switch fallthrough and inlined returns can leave a loop whose
          * body has no reachable back edge.
          * Preserve exit values and turn early breaks into guards. When
          * the body is inlined, every path naturally reaches the exit. */
         nir_rematerialize_derefs_in_use_blocks_impl(impl);
         lco_convert_loop_to_lcssa(loop);
         nir_lower_phis_to_regs_block(exit, false);
         if (nir_block_ends_in_break(latch))
            nir_instr_remove(nir_block_last_instr(latch));
         nir_simplify_loop(loop, nir_jump_break);
         nir_cf_node_remove(nir_cf_node_prev(&nir_loop_last_block(loop)->cf_node));

         nir_cf_list body;
         nir_cf_list_extract(&body, &loop->body);
         nir_cf_reinsert(&body, nir_after_cf_node(node));
         nir_cf_node_remove(node);
         return true;
      }
   }
   return false;
}

unsigned
lco_nir_flatten_switch_loops(nir_function_impl *impl)
{
   unsigned removed = 0;
   /* Each successful walk removes one loop and creates none. A valid series
    * of independent switch wrappers can therefore be arbitrarily long. */
   while (lco_flatten_switch_loops(&impl->body)) {
      nir_progress(true, impl, nir_metadata_none);
      nir_lower_reg_intrinsics_to_ssa_impl(impl);
      /* Predicating the tail adds a CFG path around definitions from a
       * fallthrough arm. Rebuild SSA at the new joins before the next loop
       * transformation consumes those definitions. */
      nir_repair_ssa_impl(impl);
      ++removed;
   }
   return removed;
}

bool
lco_preprocess_vulkan_nir_with_scratch(nir_shader *nir, bool sampler_minmax,
                                      bool spill_small_arrays,
                                      bool *attempted_private_unroll)
{
   if (!lco_preprocess_nir_internal(nir, false, 0, true, true, true, sampler_minmax,
                                    spill_small_arrays, attempted_private_unroll))
      return false;
   if (nir->info.stage == MESA_SHADER_VERTEX &&
       nir_lower_io_indirect_loads(nir, nir_var_shader_in, false)) {
      NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
               nir_var_function_temp, UINT32_MAX);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      lco_scalarize_nir(nir);
   }
   if (nir->info.stage == MESA_SHADER_FRAGMENT && nir->info.fs.uses_discard) {
      /* Leave each enclosing loop before terminating the lane. A loop with
       * an unconditional back edge otherwise keeps running with no lanes
       * after its last invocation terminates. */
      while (nir_lower_discard_if(nir, nir_move_terminate_out_of_loops))
         lco_scalarize_nir(nir);
   }
   return true;
}

bool
lco_preprocess_vulkan_nir(nir_shader *nir, bool sampler_minmax)
{
   return lco_preprocess_vulkan_nir_with_scratch(nir, sampler_minmax, false, NULL);
}

bool
lco_preprocess_nir(nir_shader *nir)
{
   /* The gallium path uploads textures top-down (transfer row 0 at the base
    * address) and renders top-down framebuffers, exactly like the Vulkan path:
    * the hardware sampler maps v=0 to the first memory row, so a normalized-v
    * flip would mirror the image.  The flip belongs to bottom-up uploads and
    * stays off here. */
   return lco_preprocess_nir_with_sample_v_flip(nir, false, 0, true);
}

bool
lco_preprocess_nir_gradients(nir_shader *nir, bool promote_implicit)
{
   return lco_preprocess_nir_with_sample_v_flip(nir, false, 0, promote_implicit);
}

void
lco_promote_implicit_gradients(nir_shader *nir, uint32_t native_samplers)
{
   if (!nir || !nir_shader_supports_implicit_lod(nir) ||
       lco_count_promotable_implicit_samples(nir, native_samplers) >
          LCO_MAX_PROMOTED_IMPLICIT_SAMPLES)
      return;
   nir_shader_instructions_pass(nir, lco_explicit_implicit_gradients,
                                nir_metadata_control_flow, &native_samplers);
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
lco_nir_fail(struct lco_binary *out, enum lco_compile_stage stage, enum lco_status status,
             const char *message)
{
   memset(out, 0, sizeof(*out));
   out->status = status;
   out->completed_stage = stage;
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
   nir_fp_analysis_state *fp = data;
   if (fp->impl != b->impl) {
      nir_free_fp_analysis_state(fp);
      *fp = nir_create_fp_analysis_state(b->impl);
   }
   if (base->index >= fp->size)
      nir_invalidate_fp_analysis_state(fp);
   if (!(nir_analyze_fp_class(fp, base) &
         (FP_CLASS_ANY_NEG | FP_CLASS_NEG_ZERO | FP_CLASS_NAN)))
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
   nir_invalidate_fp_analysis_state(fp);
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

static enum lco_status
lco_nir_work_failure(struct lco_work_budget *work, struct lco_binary *out)
{
   const enum lco_failure_reason reason = lco_failure_reason_for_status(work->status);
   return lco_nir_fail(out, LCO_COMPILE_STAGE_NONE, work->status, lco_failure_reason_name(reason));
}

/* Algebraic optimization can distribute a nonzero test over a parallel
 * chain of selects. Verify both arms before sharing the integer result. */
static bool
lco_is_nonzero_test(nir_scalar test, nir_scalar value)
{
   return nir_scalar_is_alu(test) && nir_scalar_alu_op(test) == nir_op_ine &&
          nir_scalar_equal(nir_scalar_chase_alu_src(test, 0), value) &&
          nir_scalar_is_zero(nir_scalar_chase_alu_src(test, 1));
}

static bool
lco_matches_nonzero_chain(nir_scalar test, nir_scalar value)
{
   while (nir_scalar_is_alu(value) && nir_scalar_alu_op(value) == nir_op_bcsel) {
      if (nir_scalar_is_alu(test) && nir_scalar_alu_op(test) == nir_op_iand)
         return nir_scalar_is_zero(nir_scalar_chase_alu_src(value, 2)) &&
                nir_scalar_equal(nir_scalar_chase_alu_src(test, 0), nir_scalar_chase_alu_src(value, 0)) &&
                lco_is_nonzero_test(nir_scalar_chase_alu_src(test, 1), nir_scalar_chase_alu_src(value, 1));
      if (!nir_scalar_is_alu(test) || nir_scalar_alu_op(test) != nir_op_bcsel ||
          !nir_scalar_equal(nir_scalar_chase_alu_src(test, 0), nir_scalar_chase_alu_src(value, 0)) ||
          !lco_is_nonzero_test(nir_scalar_chase_alu_src(test, 1), nir_scalar_chase_alu_src(value, 1)))
         return false;
      test = nir_scalar_chase_alu_src(test, 2);
      value = nir_scalar_chase_alu_src(value, 2);
   }
   return lco_is_nonzero_test(test, value);
}

/* Some frontends expand a uniform table lookup into a chain of
 *    acc = index == k ? acc | ubo[base + stride*k] : acc
 * for each component. Sharing the rows across chains keeps the entire
 * table live. Consecutive keys are exclusive, so one bounded load suffices.
 * Walk from the last select so long chains need only one lookup. */
bool
lco_fold_ubo_table(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_bcsel || alu->def.bit_size != 32 ||
       alu->def.num_components != 1)
      return false;

   nir_foreach_use(use, &alu->def) {
      nir_instr *user = nir_src_use_instr(use);
      if (user->type == nir_instr_type_alu) {
         nir_alu_instr *next = nir_instr_as_alu(user);
         if (next->op == nir_op_bcsel && use == &next->src[2].src)
            return false;
      }
   }
   unsigned rows = 0;
   nir_scalar acc = nir_get_scalar(&alu->def, 0);
   nir_def *index = NULL, *buffer = NULL;
   uint32_t key = 0, offset = 0, stride = 0;
   for (; rows < 256; rows++) {
      if (!nir_scalar_is_alu(acc) || nir_scalar_alu_op(acc) != nir_op_bcsel)
         break;
      nir_scalar test = nir_scalar_chase_alu_src(acc, 0);
      nir_scalar sum = nir_scalar_chase_alu_src(acc, 1);
      nir_scalar prev = nir_scalar_chase_alu_src(acc, 2);
      if (!nir_scalar_is_alu(test) || nir_scalar_alu_op(test) != nir_op_ieq ||
          !nir_scalar_is_alu(sum) || nir_scalar_alu_op(sum) != nir_op_ior)
         break;
      nir_scalar x = nir_scalar_chase_alu_src(test, 0);
      nir_scalar k = nir_scalar_chase_alu_src(test, 1);
      if (x.def->bit_size != 32 || x.def->num_components != 1 ||
          !nir_scalar_is_const(k))
         break;
      nir_scalar a = nir_scalar_chase_alu_src(sum, 0);
      nir_scalar v = nir_scalar_chase_alu_src(sum, 1);
      if (nir_scalar_equal(v, prev))
         v = a;
      else if (!nir_scalar_equal(a, prev))
         break;
      if (!nir_scalar_is_intrinsic(v) || nir_scalar_intrinsic_op(v) != nir_intrinsic_load_ubo)
         break;
      nir_intrinsic_instr *load = nir_def_as_intrinsic(v.def);
      if (!nir_src_is_const(load->src[1]) || load->src[1].ssa->bit_size != 32 ||
          nir_intrinsic_access(load) || !nir_intrinsic_can_reorder(load))
         break;
      uint64_t byte = nir_src_as_uint(load->src[1]) + 4ull * v.comp;
      if (byte > UINT32_MAX - 3 || byte % 4)
         break;
      if (rows == 1 && byte < offset)
         stride = offset - byte;
      if (rows && (index != x.def || buffer != load->src[0].ssa ||
                   !key || nir_scalar_as_uint(k) != key - 1 || !stride ||
                   byte + stride != offset))
         break;
      acc = prev;
      index = x.def;
      buffer = load->src[0].ssa;
      key = nir_scalar_as_uint(k);
      offset = byte;
   }
   /* Avoid replacing short chains with address arithmetic. Require the
    * full byte range, including its last word, to fit NIR's range field. */
   if (rows < 8 || (uint64_t)(rows - 1) * stride + 4 > UINT32_MAX)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *row = nir_iadd_imm(b, index, -(int64_t)key);
   nir_def *hit = nir_ult_imm(b, row, rows);
   /* Even on a miss the speculative read must use an original address. */
   nir_def *safe = nir_umin_imm(b, row, rows - 1);
   nir_def *addr = nir_iadd_imm(b, nir_imul_imm(b, safe, stride), offset);
   nir_def *word = nir_load_ubo(b, 1, 32, buffer, addr, .align_mul = 4,
                                .range_base = offset, .range = (rows - 1) * stride + 4);
   nir_def *result = nir_ior(b, nir_channel(b, acc.def, acc.comp),
                             nir_bcsel(b, hit, word, nir_imm_int(b, 0)));
   nir_scalar root = nir_get_scalar(&alu->def, 0);
   nir_scalar last = nir_scalar_chase_alu_src(root, 1);
   nir_foreach_use(use, last.def) {
      nir_instr *cmp = nir_src_use_instr(use);
      if (cmp->type != nir_instr_type_alu || nir_instr_as_alu(cmp)->op != nir_op_ine)
         continue;
      nir_foreach_use(reader, &nir_instr_as_alu(cmp)->def) {
         nir_instr *user = nir_src_use_instr(reader);
         if (user->type != nir_instr_type_alu || user->block != alu->instr.block)
            continue;
         nir_alu_instr *sel = nir_instr_as_alu(user);
         if (sel->op == nir_op_bcsel && sel->def.num_components == 1 &&
             nir_instr_is_before(&alu->instr, user) &&
             lco_matches_nonzero_chain(nir_get_scalar(&sel->def, 0), root))
            nir_def_rewrite_uses(&sel->def, nir_ine_imm(b, result, 0));
      }
   }
   nir_def_rewrite_uses(&alu->def, result);
   return true;
}

static bool
lco_has_dynamic_ubo_load(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
            if (load->intrinsic == nir_intrinsic_load_ubo &&
                !nir_src_is_const(load->src[1]) &&
                nir_intrinsic_can_reorder(load))
               return true;
         }
      }
   }
   return false;
}

/* Selection and allocation failures both replace the preceding diagnosis. */
static enum lco_status
lco_compile_rescue(nir_shader *nir, const struct lco_compile_options *options,
                   unsigned gs_prefix, struct lco_work_budget *work,
                   struct lco_binary *out)
{
   struct lco_program program = {0};
   char error[160] = {0};
   enum lco_status status = lco_select_prepared_program(nir, options, gs_prefix,
                                                        &program, error, sizeof(error));
   if (status == LCO_SUCCESS)
      status = lco_compile_program_with_budget(&program, options, work, out);
   else
      lco_nir_fail(out, LCO_COMPILE_STAGE_ISEL, status, error);
   lco_program_finish(&program);
   return status;
}

static enum lco_status
lco_legalize_cooperative_matrix(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_COMPUTE || !nir->info.cs.has_cooperative_matrix)
      return LCO_SUCCESS;

   bool supported;
   NIR_PASS(_, nir, lco_lower_cooperative_matrix, &supported);
   if (!supported)
      return LCO_ERROR_UNSUPPORTED;
   NIR_PASS(_, nir, nir_opt_deref);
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
   if (!lco_legalize_int64(nir))
      return LCO_ERROR_INVALID_IR;
   /* The matrix-multiply-accumulate path reduces the per-lane products
    * across the subgroup with @reduce, which preprocessing's subgroup
    * lowering had already passed by; re-establish that fixed point here, or
    * an int8 OpCooperativeMatrixMulAddKHR reaches selection as
    * "NIR intrinsic reduce is not implemented". */
   lco_lower_subgroups_passes(nir);
   return LCO_SUCCESS;
}

static void
lco_schedule_fragment_broadcasts(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_FRAGMENT || nir->info.fs.uses_discard)
      return;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (lco_shader_needs_wqm(nir, impl, false))
      return;

   nir_block *entry = nir_start_block(impl);
   struct hash_table *ballots = NULL;
   bool moved = false;
   bool shared_ballot = false;
   bool analyzed = false;
   nir_foreach_instr_safe(instr, entry) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_ballot_relaxed &&
          intr->def.num_components == 1 && intr->def.bit_size == 32) {
         /* Boolean broadcasts generated from the same predicate can share
          * the entry block's ballot and extract different bits from it. */
         if (!ballots)
            ballots = _mesa_pointer_hash_table_create(NULL);
         if (!ballots)
            continue;
         const struct hash_entry *match = _mesa_hash_table_search(ballots, intr->src[0].ssa);
         if (match) {
            nir_def_replace(&intr->def, match->data);
            shared_ballot = true;
         } else {
            _mesa_hash_table_insert(ballots, intr->src[0].ssa, &intr->def);
         }
         continue;
      }
      if (intr->intrinsic != nir_intrinsic_read_invocation ||
          !nir_src_is_const(intr->src[1]) ||
          !list_is_singular(&intr->def.uses))
         continue;
      nir_src *use = list_first_entry(&intr->def.uses, nir_src, use_link);
      if (nir_src_is_if(use))
         continue;
      nir_instr *user = nir_src_use_instr(use);
      if (user->block == entry || user->type == nir_instr_type_phi)
         continue;

      /* Only sink into a uniform branch outside loops. Every invocation
       * active at the original broadcast is still available there. */
      if (!analyzed) {
         nir_metadata_require(impl, nir_metadata_divergence);
         analyzed = true;
      }
      if (user->block->divergent)
         continue;
      nir_cf_node *parent = user->block->cf_node.parent;
      while (parent->type == nir_cf_node_if)
         parent = parent->parent;
      if (parent->type == nir_cf_node_function)
         moved |= nir_instr_move(nir_before_instr(user), instr);
   }
   if (ballots)
      _mesa_hash_table_destroy(ballots, NULL);
   nir_progress(moved || shared_ballot, impl, nir_metadata_control_flow);
   if (shared_ballot)
      NIR_PASS(_, nir, nir_opt_sink, nir_move_alu | nir_move_comparisons);
}

/* Graphics half conversions can flush subnormal operands. Their bit
 * pattern represents an integer multiple of 2^-24, exactly representable
 * as a normal f32. The native conversion handles all other encodings. */
static nir_def *
lco_widen_half_preserve(nir_builder *b, nir_def *half)
{
   nir_def *bits = nir_u2u32(b, half);
   nir_def *mag = nir_iand_imm(b, bits, 0x7fff);
   nir_def *sub = nir_fmul_imm(b, nir_u2f32(b, mag), 0x1p-24f);
   nir_def *sign = nir_ishl_imm(b, nir_iand_imm(b, bits, 0x8000), 16);
   return nir_bcsel(b, nir_ult_imm(b, mag, 0x400), nir_ior(b, sign, sub),
                    nir_f2f32(b, half));
}

static bool
lco_lower_gfx_half_conversion(nir_builder *b, nir_alu_instr *alu, void *data)
{
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *result;
   switch (alu->op) {
   case nir_op_f2f32:
   case nir_op_f2f64: {
      if (alu->src[0].src.ssa->bit_size != 16)
         return false;
      nir_def *wide = lco_widen_half_preserve(b, nir_ssa_for_alu_src(b, alu, 0));
      result = alu->op == nir_op_f2f64 ? nir_f2f64(b, wide) : wide;
      break;
   }
   case nir_op_unpack_half_2x16: {
      nir_def *word = nir_ssa_for_alu_src(b, alu, 0);
      result = nir_vec2(b, lco_widen_half_preserve(b, nir_u2u16(b, word)),
                        lco_widen_half_preserve(b, nir_u2u16(b, nir_ushr_imm(b, word, 16))));
      break;
   }
   case nir_op_pack_half_2x16_rtz_split: {
      nir_def *lo = nir_f2f16_rtz(b, nir_ssa_for_alu_src(b, alu, 0));
      nir_def *hi = nir_f2f16_rtz(b, nir_ssa_for_alu_src(b, alu, 1));
      result = nir_ior(b, nir_u2u32(b, lo), nir_ishl_imm(b, nir_u2u32(b, hi), 16));
      break;
   }
   default:
      return false;
   }
   nir_def_replace(&alu->def, result);
   return true;
}

/* In binary64 even the smallest binary32 subnormal is normal. Build its
 * magnitude from the fraction field before restoring the sign. */
static nir_def *
lco_widen_float_preserve(nir_builder *b, nir_def *x)
{
   nir_def *mag = nir_iand_imm(b, x, 0x7fffffff);
   nir_def *sub = nir_fmul_imm(b, nir_u2f64(b, mag), 0x1p-149);
   nir_def *hi = nir_ior(b, nir_unpack_64_2x32_split_y(b, sub),
                         nir_iand_imm(b, x, 0x80000000));
   sub = nir_pack_64_2x32_split(b, nir_unpack_64_2x32_split_x(b, sub), hi);
   return nir_bcsel(b, nir_ult_imm(b, mag, 0x00800000), sub, nir_f2f64(b, x));
}

/* Truncate the binary64 significand directly. The first 24 bits suffice
 * both for normals and for truncation on the binary32 subnormal grid. */
static nir_def *
lco_narrow_float_rtz(nir_builder *b, nir_def *x)
{
   nir_def *hi = nir_unpack_64_2x32_split_y(b, x);
   nir_def *lo = nir_unpack_64_2x32_split_x(b, x);
   nir_def *exp = nir_ushr_imm(b, nir_iand_imm(b, hi, 0x7fffffff), 20);
   nir_def *frac = nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, hi, 0xfffff), 3),
                           nir_ushr_imm(b, lo, 29));
   nir_def *normal = nir_ior(b, nir_ishl_imm(b, nir_iadd_imm(b, exp, 127 - 1023), 23), frac);
   nir_def *shift = nir_umin(b, nir_isub_imm(b, 1023 - 126, exp), nir_imm_int(b, 24));
   nir_def *sub = nir_ushr(b, nir_ior_imm(b, frac, 1u << 23), shift);
   nir_def *mag = nir_bcsel(b, nir_ult_imm(b, exp, 1023 - 126), sub, normal);
   mag = nir_bcsel(b, nir_uge_imm(b, exp, 1023 + 128), nir_imm_int(b, 0x7f7fffff), mag);
   nir_def *nan = nir_ine_imm(b, nir_ior(b, nir_iand_imm(b, hi, 0xfffff), lo), 0);
   nir_def *special = nir_bcsel(b, nan, nir_ior_imm(b, frac, 0x7fc00000),
                                nir_imm_int(b, 0x7f800000));
   return nir_ior(b, nir_iand_imm(b, hi, 0x80000000),
                  nir_bcsel(b, nir_ieq_imm(b, exp, 2047), special, mag));
}

static nir_def *
lco_narrow_float_preserve(nir_builder *b, nir_def *x)
{
   /* The binary64 spacing at 2^-97 is 2^-149. Adding a tiny positive
    * magnitude rounds it directly onto the binary32 subnormal grid. The
    * low word also holds 0x00800000 when rounding up to the first normal. */
   nir_def *hi = nir_unpack_64_2x32_split_y(b, x);
   nir_def *biased = nir_fadd_imm(b, nir_fabs(b, x), 0x1p-97);
   nir_def *sub = nir_ior(b, nir_unpack_64_2x32_split_x(b, biased),
                          nir_iand_imm(b, hi, 0x80000000));
   return nir_bcsel(b, nir_ult_imm(b, nir_iand_imm(b, hi, 0x7fffffff), 0x38100000),
                    sub, nir_f2f32(b, x));
}

static nir_def *
lco_wide_sum_to_odd(nir_builder *b, nir_def *a, nir_def *c)
{
   nir_def *sum = nir_fadd(b, a, c);

   /* Recover the residual of the addition with
    * FastTwoSum, so an intermediate binary64 midpoint cannot make the
    * final binary32 rounding go the wrong way. */
   nir_def *larger = nir_fge(b, nir_fabs(b, a), nir_fabs(b, c));
   nir_def *big = nir_bcsel(b, larger, a, c);
   nir_def *small = nir_bcsel(b, larger, c, a);
   nir_def *residual = nir_fsub(b, small, nir_fsub(b, sum, big));
   nir_def *zero = nir_imm_double(b, 0);
   nir_def *below = nir_flt(b, residual, zero);
   nir_def *above = nir_flt(b, zero, residual);
   nir_def *lo = nir_unpack_64_2x32_split_x(b, sum);
   nir_def *hi = nir_unpack_64_2x32_split_y(b, sum);
   nir_def *even = nir_ieq_imm(b, nir_iand_imm(b, lo, 1), 0);
   nir_def *down = nir_ixor(b, below, nir_ilt_imm(b, hi, 0));
   nir_def *step = nir_bcsel(b, down, nir_imm_int(b, -1), nir_imm_int(b, 1));
   /* The adjusted word is even, so only subtraction can cross a word boundary. */
   nir_def *borrow = nir_iand(b, down, nir_ieq_imm(b, lo, 0));
   nir_def *odd = nir_pack_64_2x32_split(b, nir_iadd(b, lo, step),
                                         nir_isub(b, hi, nir_b2i32(b, borrow)));
   return nir_bcsel(b, nir_iand(b, even, nir_ior(b, below, above)), odd, sum);
}

static bool
lco_lower_float_controls32(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (!nir_op_infos[alu->op].num_inputs)
      return false;

   bool rtz = nir_is_rounding_mode_rtz(b->shader->info.float_controls_execution_mode, 32);
   unsigned width = alu->src[0].src.ssa->bit_size;
   b->cursor = nir_before_instr(&alu->instr);
   b->fp_math_ctrl = nir_fp_exact | nir_fp_preserve_signed_zero |
                     nir_fp_preserve_nan | nir_fp_preserve_inf;
   nir_def *result;
   switch (alu->op) {
   case nir_op_f2f64:
      if (width != 32)
         return false;
      result = lco_widen_float_preserve(b, nir_ssa_for_alu_src(b, alu, 0));
      break;
   case nir_op_f2f32:
      if (width != 64)
         return false;
      result = rtz ? lco_narrow_float_rtz(b, nir_ssa_for_alu_src(b, alu, 0)) :
                     lco_narrow_float_preserve(b, nir_ssa_for_alu_src(b, alu, 0));
      break;
   case nir_op_i2f32:
   case nir_op_u2f32: {
      if (!rtz || width != 32)
         return false;
      nir_def *x = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *wide = alu->op == nir_op_i2f32 ? nir_i2f64(b, x) : nir_u2f64(b, x);
      result = lco_narrow_float_rtz(b, wide);
      break;
   }
   case nir_op_fabs:
   case nir_op_fneg: {
      if (width != 32)
         return false;
      nir_def *x = nir_ssa_for_alu_src(b, alu, 0);
      result = alu->op == nir_op_fabs ? nir_iand_imm(b, x, 0x7fffffff) :
                                       nir_ixor(b, x, nir_imm_int(b, 0x80000000));
      break;
   }
   case nir_op_fadd:
   case nir_op_fsub:
   case nir_op_fmul:
   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_flt:
   case nir_op_fge:
   case nir_op_feq:
   case nir_op_fneu:
   case nir_op_fltu:
   case nir_op_fgeu:
   case nir_op_fequ:
   case nir_op_fneo: {
      if (width != 32)
         return false;
      nir_def *a = lco_widen_float_preserve(b, nir_ssa_for_alu_src(b, alu, 0));
      nir_def *c = lco_widen_float_preserve(b, nir_ssa_for_alu_src(b, alu, 1));
      if (rtz && (alu->op == nir_op_fadd || alu->op == nir_op_fsub))
         result = lco_wide_sum_to_odd(b, a, alu->op == nir_op_fsub ? nir_fneg(b, c) : c);
      else
         result = nir_build_alu2(b, alu->op, a, c);
      if (alu->def.bit_size == 32)
         result = rtz ? lco_narrow_float_rtz(b, result) : lco_narrow_float_preserve(b, result);
      break;
   }
   case nir_op_ffma:
   case nir_op_ffma_weak: {
      if (width != 32)
         return false;
      nir_def *a = lco_widen_float_preserve(b, nir_ssa_for_alu_src(b, alu, 0));
      nir_def *c = lco_widen_float_preserve(b, nir_ssa_for_alu_src(b, alu, 1));
      nir_def *addend = lco_widen_float_preserve(b, nir_ssa_for_alu_src(b, alu, 2));
      nir_def *product = nir_fmul(b, a, c);
      nir_def *sum = lco_wide_sum_to_odd(b, product, addend);
      result = rtz ? lco_narrow_float_rtz(b, sum) : lco_narrow_float_preserve(b, sum);
      break;
   }
   default:
      return false;
   }
   nir_def_replace(&alu->def, result);
   return true;
}

static bool
lco_lower_float_control_derivative(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   unsigned lower, upper;
   if (!lco_derivative_swizzles(intr->intrinsic, &lower, &upper) || intr->def.bit_size != 32)
      return false;

   /* Exchange the original bits in whole-quad mode. Exposing the actual
    * subtraction lets it use the shader's FP32 rounding and denorm modes. */
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *src = intr->src[0].ssa;
   nir_def *lo = nir_quad_swizzle_amd(b, src, .swizzle_mask = lower, .fetch_inactive = true);
   nir_def *hi = nir_quad_swizzle_amd(b, src, .swizzle_mask = upper, .fetch_inactive = true);
   nir_def *channels[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < src->num_components; ++i)
      channels[i] = nir_fsub(b, nir_channel(b, hi, i), nir_channel(b, lo, i));
   nir_def_replace(&intr->def, nir_vec(b, channels, src->num_components));
   return true;
}

/* RD8 contains the carry of a 32-bit operation. Compute overflow at the
 * original precision for NIR widths without that machine result. */
static bool
lower_nonword_carry(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if ((alu->op != nir_op_uadd_carry && alu->op != nir_op_usub_borrow) ||
       alu->def.bit_size == 32)
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *a = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *c = nir_ssa_for_alu_src(b, alu, 1);
   nir_def *bit = alu->op == nir_op_usub_borrow ? nir_ult(b, a, c)
                                                : nir_ult(b, nir_iadd(b, a, c), a);
   nir_def_replace(&alu->def, nir_b2iN(b, bit, alu->def.bit_size));
   return true;
}

/* A divergent break with two comparisons needs two ballots and their
 * sibling. An invariant guard can instead choose the strict comparison's
 * bound once, outside the loop. Restrict speculative motion to comparisons
 * and cheap bit tests whose operands are available at the preheader. */
static bool
movable_bound_guard(nir_def *def, nir_block *preheader, unsigned depth)
{
   if (nir_block_dominates(nir_def_block(def), preheader))
      return true;
   nir_alu_instr *alu = nir_def_as_alu_or_null(def);
   if (!depth || !alu || alu->def.num_components != 1 ||
       !(nir_alu_instr_is_comparison(alu) || alu->op == nir_op_iand) ||
       nir_alu_instr_no_transform(alu))
      return false;
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
      if (!movable_bound_guard(alu->src[i].src.ssa, preheader, depth - 1))
         return false;
   }
   return true;
}

static void
move_bound_guard(nir_def *def, nir_block *preheader)
{
   if (nir_block_dominates(nir_def_block(def), preheader))
      return;
   nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(def));
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i)
      move_bound_guard(alu->src[i].src.ssa, preheader);
   nir_instr_move(nir_after_block_before_jump(preheader), &alu->instr);
}

static bool
fold_guarded_loop_bound(nir_builder *b, nir_alu_instr *both, void *data)
{
   if (both->op != nir_op_iand || both->def.bit_size != 1 ||
       both->def.num_components != 1 || !nir_def_only_used_by_if(&both->def))
      return false;
   nir_block *block = both->instr.block;
   nir_if *test = nir_block_get_following_if(block);
   if (!test || test->condition.ssa != &both->def ||
       block->cf_node.parent->type != nir_cf_node_loop ||
       !nir_block_ends_in_break(nir_if_first_then_block(test)))
      return false;
   nir_loop *loop = nir_cf_node_as_loop(block->cf_node.parent);
   if (block == nir_loop_first_block(loop))
      return false;
   nir_block *preheader = nir_loop_predecessor_block(loop);
   nir_metadata_require(b->impl, nir_metadata_dominance | nir_metadata_divergence);
   if (!both->def.divergent)
      return false;
   for (unsigned side = 0; side < 2; ++side) {
      nir_alu_instr *cmp = nir_def_as_alu_or_null(both->src[side].src.ssa);
      nir_def *guard = both->src[1 - side].src.ssa;
      if (!cmp || cmp->def.num_components != 1 || guard->num_components != 1 || !guard->divergent ||
          cmp->instr.block != block || !list_is_singular(&cmp->def.uses) ||
          nir_alu_instr_no_transform(cmp) ||
          (cmp->op != nir_op_ult && cmp->op != nir_op_ilt && cmp->op != nir_op_flt) ||
          cmp->src[0].src.ssa->bit_size != 32 || !movable_bound_guard(guard, preheader, 2))
         continue;
      unsigned k = nir_src_is_const(cmp->src[0].src) ? 0 : 1;
      if (!nir_src_is_const(cmp->src[k].src) ||
          nir_block_dominates(nir_def_block(cmp->src[1 - k].src.ssa), preheader))
         continue;
      /* disabled < x and x < disabled must both be false for every x,
       * including the representable endpoints, infinities and NaNs. */
      uint32_t disabled;
      if (cmp->op == nir_op_flt) {
         /* All ones is an inline literal and a quiet NaN in binary32. */
         disabled = UINT32_MAX;
         cmp->fp_math_ctrl |= nir_fp_preserve_nan;
      } else if (cmp->op == nir_op_ilt) {
         disabled = k ? (uint32_t)INT32_MIN : INT32_MAX;
      } else {
         disabled = k ? 0 : UINT32_MAX;
      }
      move_bound_guard(guard, preheader);
      b->cursor = nir_after_block_before_jump(preheader);
      nir_def *limit = nir_imm_int(b, nir_alu_src_as_uint(cmp->src[k]));
      nir_def *bound = nir_bcsel(b, guard, limit, nir_imm_int(b, disabled));
      nir_alu_src_rewrite_scalar(&cmp->src[k], nir_get_scalar(bound, 0));
      nir_def_replace(&both->def, &cmp->def);
      return true;
   }
   return false;
}

/* A select can consume either polarity of its condition by exchanging its
 * data operands. Choose the polarity another consumer needs as a value, so
 * all users share the compare instead of constructing a gated complement. */
static bool
lco_fold_compare_negation(nir_builder *b, nir_alu_instr *neg, void *data)
{
   if (neg->op != nir_op_inot || neg->def.bit_size != 1 || neg->def.num_components != 1)
      return false;
   nir_alu_instr *cmp = nir_def_as_alu_or_null(neg->src[0].src.ssa);
   if (!cmp || cmp->def.num_components != 1 || cmp->instr.block != neg->instr.block)
      return false;
   nir_op inverse = lco_inverse_comparison(cmp->op);
   if (inverse == nir_num_opcodes || cmp->src[0].src.ssa->bit_size != 32 ||
       nir_alu_instr_no_transform(cmp) ||
       nir_op_valid_fp_math_ctrl(inverse, cmp->fp_math_ctrl) != cmp->fp_math_ctrl)
      return false;

   nir_foreach_use_including_if(use, &cmp->def) {
      if (use == &neg->src[0].src)
         continue;
      if (nir_src_is_if(use) || nir_src_use_instr(use)->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *sel = nir_instr_as_alu(nir_src_use_instr(use));
      if (sel->op != nir_op_bcsel || use != &sel->src[0].src || sel->def.num_components != 1)
         return false;
   }

   cmp->op = inverse;
   nir_foreach_use(use, &cmp->def) {
      if (use == &neg->src[0].src)
         continue;
      nir_alu_instr *sel = nir_instr_as_alu(nir_src_use_instr(use));
      nir_scalar result = nir_get_scalar(&sel->def, 0);
      nir_scalar then_value = nir_scalar_chase_alu_src(result, 1);
      nir_scalar else_value = nir_scalar_chase_alu_src(result, 2);
      nir_alu_src_rewrite_scalar(&sel->src[1], else_value);
      nir_alu_src_rewrite_scalar(&sel->src[2], then_value);
   }
   nir_def_replace(&neg->def, &cmp->def);
   return true;
}

static void
lco_schedule_sample_accumulations(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_FRAGMENT || nir->info.fs.uses_discard)
      return;

   nir_foreach_function_impl(impl, nir) {
      nir_metadata_require(impl, nir_metadata_instr_index);
      bool progress = false;
      nir_foreach_block(block, impl) {
         nir_instr *last_sample = NULL;
         nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_tex) {
               if (!nir_tex_instr_is_query(nir_instr_as_tex(instr)))
                  last_sample = instr;
               continue;
            }
            if (!last_sample || instr->type != nir_instr_type_alu)
               continue;

            const nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->def.bit_size != 32 || alu->def.num_components != 1 ||
                (alu->op != nir_op_ffma && alu->op != nir_op_ffma_weak &&
                 alu->op != nir_op_fmul))
               continue;

            nir_instr *anchor = NULL;
            bool reads_sample = false;
            for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
               nir_instr *src = nir_def_instr(alu->src[i].src.ssa);
               if (src->block != block)
                  continue;
               if (i < 2 && src->type == nir_instr_type_tex)
                  reads_sample |= nir_tex_instr_has_implicit_derivative(nir_instr_as_tex(src)) ||
                                  nir_instr_as_tex(src)->op == nir_texop_txd;
               if (!anchor || anchor->index < src->index ||
                   (anchor->index == src->index && nir_instr_is_before(anchor, src)))
                  anchor = src;
            }

            /* Retire the sample before subsequent samples fill the live
             * register window. Keep the accumulation's original SSA order. */
            if (reads_sample && anchor && anchor->index < last_sample->index &&
                nir_instr_move(nir_after_instr(anchor), instr)) {
               instr->index = anchor->index;
               progress = true;
            }
         }
      }
      nir_progress(progress, impl, nir_metadata_control_flow);
   }
}

static bool
lco_scalarize_fragment_derivative(nir_builder *b, nir_intrinsic_instr *intr,
                                  void *data)
{
   unsigned lower, upper;
   if (intr->def.num_components < 2 ||
       !lco_derivative_swizzles(intr->intrinsic, &lower, &upper))
      return false;

   /* Expose identical input components to NIR CSE. Keep the original
    * derivative site and FP controls on every component. */
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *dx[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < intr->def.num_components; i++) {
      dx[i] = nir_build_deriv(b, nir_channel(b, intr->src[0].ssa, i),
                             intr->intrinsic);
      nir_intrinsic_set_fp_math_ctrl(nir_def_as_intrinsic(dx[i]),
                                     nir_intrinsic_fp_math_ctrl(intr));
   }
   nir_def_replace(&intr->def, nir_vec(b, dx, intr->def.num_components));
   return true;
}

static void
lco_legalize_selector_widths(nir_shader *nir)
{
   /* Specialization and cooperative-matrix lowering can also introduce
    * conversions after the front end's preprocessing. */
   nir_shader_instructions_pass(nir, lco_lower_f2f16_instr,
                                nir_metadata_control_flow, NULL);
   nir_shader_alu_pass(nir, lower_nonword_carry, nir_metadata_control_flow, NULL);
   /* Shader-key specialization may expose new vector ALU or phi nodes. */
   lco_scalarize_nir(nir);

   /* Scalarization and the later rewrites can create 8/16-bit ALU and phis
    * again (an 8-bit @subgroupMin phi reaches selection as "phi requires a
    * supported scalar bit size"), so widen once more here, immediately before
    * selection. */
   lco_lower_fp16_rounding(nir);
   NIR_PASS(_, nir, nir_lower_bit_size, lco_lower_narrow_alu_cb, NULL);
   nir_shader_instructions_pass(nir, lco_lower_narrow_compare,
                                nir_metadata_control_flow, NULL);
   nir_shader_instructions_pass(nir, lco_lower_narrow_bool_to_int,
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

   if (nir->info.stage != MESA_SHADER_COMPUTE &&
       nir_is_denorm_preserve(nir->info.float_controls_execution_mode, 16)) {
      nir_shader_alu_pass(nir, lco_lower_gfx_half_conversion, nir_metadata_control_flow, NULL);
      nir_shader_instructions_pass(nir, lco_lower_f2f16_instr, nir_metadata_control_flow, NULL);
   }
   if ((nir_is_denorm_preserve(nir->info.float_controls_execution_mode, 64) ||
        nir_is_rounding_mode_rtz(nir->info.float_controls_execution_mode, 64)) &&
       lco_lower_fp64_controls(nir)) {
      /* Arithmetic now implements RTZ explicitly. Its exact residuals
       * require native round-to-nearest for the intermediate operations. */
      nir->info.float_controls_execution_mode &= ~FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP64;
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_cse);
      NIR_PASS(_, nir, nir_opt_dce);
   }
   if (nir_is_rounding_mode_rtz(nir->info.float_controls_execution_mode, 32) ||
       (nir->info.stage != MESA_SHADER_COMPUTE &&
        nir_is_denorm_preserve(nir->info.float_controls_execution_mode, 32))) {
      if (nir->info.stage == MESA_SHADER_FRAGMENT)
         nir_shader_intrinsics_pass(nir, lco_lower_float_control_derivative,
                                    nir_metadata_control_flow, NULL);
      bool progress = nir_shader_alu_pass(nir, lco_lower_float_controls32,
                                          nir_metadata_control_flow, NULL);
      if (progress) {
         NIR_PASS(_, nir, nir_opt_constant_folding);
         NIR_PASS(_, nir, nir_opt_cse);
         NIR_PASS(_, nir, nir_opt_dce);
      }
   }
   if (nir_shader_alu_pass(nir, lco_split_byte_dot_add, nir_metadata_control_flow, NULL))
      NIR_PASS(_, nir, nir_opt_cse);

   /* Later passes (the alpha-test and interpolation helpers among them) build
    * the same wrapper again after inlining, so fold it once more before the
    * selector sees it. */
   bool late = true;
   if (nir_shader_alu_pass(nir, lco_fold_redundant_flush, nir_metadata_control_flow, &late)) {
      NIR_PASS(_, nir, nir_opt_cse);
      NIR_PASS(_, nir, nir_opt_dce);
   }
}

static bool
lco_lower_shadow_gradient_to_zero_offset(nir_builder *b, nir_instr *instr,
                                        void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->op != nir_texop_txd || !tex->is_shadow || tex->is_sparse ||
       tex->sampler_dim != GLSL_SAMPLER_DIM_2D ||
       nir_tex_instr_src_index(tex, nir_tex_src_offset) >= 0)
      return false;

   /* On LG200, samp_c_d can return intermittent comparison errors in
    * fragment shaders. samp_c_d_o with a zero texel offset keeps the
    * original gradients, comparison reference and array layer. */
   b->cursor = nir_before_instr(instr);
   nir_tex_instr_add_src(tex, nir_tex_src_offset, nir_imm_ivec2(b, 0, 0));
   return true;
}

static unsigned
lco_prepare_gs_emits(nir_shader *nir, uint8_t *prefix_primitives)
{
   if (nir->info.stage != MESA_SHADER_GEOMETRY)
      return 0;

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
   unsigned gs_prefix_vertices = 0;
   const bool looped_emits = lco_gs_emit_inside_loop(nir);
   if (lco_flag_enabled(LCO_FLAG_GS_TRACE_PREFIX))
      fprintf(stderr,
              "PREFIX stage=%d per_site=%d layer=%d emits_out=%u\n",
              (int)nir->info.stage, (int)looped_emits,
              (int)((nir->info.outputs_written &
                     BITFIELD64_BIT(VARYING_SLOT_LAYER)) != 0),
              (unsigned)nir->info.gs.vertices_out);
   /* Prime layer-writing streams with two degenerate primitives; removing
    * these records loses output on some rotating-window shapes. Keep the
    * declaration in step with the added emits. See
    * LCO_QUIRK_GS_COUNTER_PREFIX_LOSS in lco_quirk.h.
    */
   if (!looped_emits &&
       (nir->info.outputs_written & BITFIELD64_BIT(VARYING_SLOT_LAYER)) &&
       nir->info.gs.vertices_out <= 247 &&
       nir->xfb_info == NULL &&
       lco_flag_value(LCO_FLAG_GS_NO_PREFIX) == NULL) {
      const unsigned user_vertices = nir->info.gs.vertices_out;

      const unsigned runs = 2, vertices_per_run = 4;
      gs_prefix_vertices = runs * vertices_per_run;
      *prefix_primitives = runs * u_decomposed_prims_for_vertices(nir->info.gs.output_primitive,
                                                                  vertices_per_run);
      nir->info.gs.vertices_out += gs_prefix_vertices;
      if (lco_flag_enabled(LCO_FLAG_GS_TRACE_PREFIX))
         fprintf(stderr,
                  "PREFIX declared=%u = %u user + %u quirk prefix "
                  "(LCO_QUIRK_GS_COUNTER_PREFIX_LOSS)\n",
                  (unsigned)nir->info.gs.vertices_out, user_vertices,
                  gs_prefix_vertices);
      nir_function_impl *entry = nir_shader_get_entrypoint(nir);
      nir_builder prefix = nir_builder_at(nir_before_impl(entry));
      /* IO is already lowered here. Define the complete homogeneous position
       * through store_output before each emit, rather than relying on the
       * selector's substitute for an unwritten application output.
       */
      for (unsigned prim = 0; prim < runs; ++prim) {
         for (unsigned v = 0; v < vertices_per_run; ++v) {
            nir_store_output(&prefix, nir_imm_vec4(&prefix, 0, 0, 0, 0),
                             nir_imm_int(&prefix, 0), .write_mask = 0xf,
                             .src_type = nir_type_float32,
                             .io_semantics = {.location = VARYING_SLOT_POS,
                                              .num_slots = 1});
            nir_intrinsic_instr *emit = nir_intrinsic_instr_create(
               prefix.shader, nir_intrinsic_emit_vertex);
            nir_builder_instr_insert(&prefix, &emit->instr);
         }
         nir_intrinsic_instr *end = nir_intrinsic_instr_create(
            prefix.shader, nir_intrinsic_end_primitive);
         nir_builder_instr_insert(&prefix, &end->instr);
      }
   }
   return gs_prefix_vertices;
}

static enum lco_status
lco_compile_shader_nir_inner(nir_shader *nir,
                       struct lco_work_budget *work, struct lco_binary *out)
{
   const struct lco_compile_options *options = work->options;
   const struct lco_test_options *test = options ? options->test_options : NULL;
   if (!out)
      return LCO_ERROR_INVALID_ARGUMENT;
   if (!nir)
      return lco_nir_fail(out, LCO_COMPILE_STAGE_NONE, LCO_ERROR_INVALID_ARGUMENT, "NIR is NULL");
   if (options && !lco_target_request_supported(options->target))
      return lco_nir_fail(out, LCO_COMPILE_STAGE_NONE, LCO_ERROR_UNSUPPORTED,
                          "unsupported LCO target, ISA schema or ABI version");

   if (lco_check_work(work, true) != LCO_SUCCESS)
      return lco_nir_work_failure(work, out);

   /* Which rescue paths this compile tried, and which of them produced the
    * binary.  They live here because every retry's lco_compile_program() clears
    * the binary it writes; they are copied out at the end. */
   enum lco_rescue rescues_attempted = LCO_RESCUE_NONE;
   enum lco_rescue rescues_succeeded = LCO_RESCUE_NONE;

   /* Repair the exp2(y * log2(x)) that gl_nir_opts() built for pow(x, y)
    * when x can be negative.  See lco_lower_fpow_signed. */
   nir_fp_analysis_state pow_analysis = {0};
   nir_shader_instructions_pass(nir, lco_lower_fpow_signed,
                                nir_metadata_block_index |
                                   nir_metadata_dominance,
                                &pow_analysis);
   nir_free_fp_analysis_state(&pow_analysis);

   enum lco_status matrix_status = lco_legalize_cooperative_matrix(nir);
   if (matrix_status != LCO_SUCCESS)
      return lco_nir_fail(out, LCO_COMPILE_STAGE_PREPARE_NIR, matrix_status,
                          matrix_status == LCO_ERROR_UNSUPPORTED ? "unsupported cooperative matrix tile or operation" :
                          "cooperative matrix address legalization did not converge");
   lco_legalize_selector_widths(nir);

   if (options && options->frontend.vulkan_descriptor_handles_are_indirect &&
       (nir->info.stage == MESA_SHADER_VERTEX || nir->info.stage == MESA_SHADER_FRAGMENT))
      NIR_PASS(_, nir, lco_lower_vulkan_loop_tail_tests);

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
         return lco_nir_fail(out, LCO_COMPILE_STAGE_PREPARE_NIR, LCO_ERROR_INVALID_IR, cf_error);
      if (lco_debug_enabled(LCO_DEBUG_LOOPS))
         lco_nir_canonicalize_cf_stats_print(&cf_stats, stderr);
   } else {
      /* Fragment return lowering can introduce divergent breaks into an
       * otherwise bounded loop. Simplify that CFG before building the
       * per-lane loop plan. */
      bool loop_progress = false;
      if (nir->info.stage == MESA_SHADER_COMPUTE ||
          nir->info.stage == MESA_SHADER_FRAGMENT ||
          lco_flag_value(LCO_FLAG_ENABLE_DIVERGENT_WHILE_BREAK))
         NIR_PASS(loop_progress, nir, nir_opt_loop);
      /* Loop optimization can leave an empty conditional around the phi
       * that carries a termination flag. Fold it so instruction selection
       * can handle the enclosing branch as a single per-lane break arm. */
      if (loop_progress && nir->info.stage == MESA_SHADER_FRAGMENT &&
          nir->info.fs.uses_discard)
         NIR_PASS(_, nir, nir_opt_peephole_select, &(nir_opt_peephole_select_options){0});
      if (loop_progress) {
         /* Rotating a loop can leave its constant first-iteration test
          * in front of the loop. Fold that edge before CFG selection. */
         NIR_PASS(_, nir, nir_opt_dead_cf);
      }
      lco_opt_fragment_loop_survivors(nir);
      lco_canonicalize_divergent_terminators(nir);
   }

   uint8_t gs_prefix_primitives = 0;
   unsigned gs_prefix_vertices = lco_prepare_gs_emits(nir, &gs_prefix_primitives);

   nir_shader_alu_pass(nir, fold_guarded_loop_bound, nir_metadata_control_flow, NULL);
   nir_shader_alu_pass(nir, lco_fold_compare_negation, nir_metadata_control_flow, NULL);
   lco_schedule_fragment_broadcasts(nir);
   /* Preserve the explicit zero through selection. */
   if (nir->info.stage == MESA_SHADER_FRAGMENT && options &&
       options->frontend.vulkan_descriptor_handles_are_indirect)
      nir_shader_instructions_pass(nir, lco_lower_shadow_gradient_to_zero_offset,
                                   nir_metadata_control_flow, NULL);
   /* Keep derivative scalarization out of the loop-unroll cost model. */
   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       nir_shader_intrinsics_pass(nir, lco_scalarize_fragment_derivative,
                                  nir_metadata_control_flow, NULL)) {
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_cse);
      NIR_PASS(_, nir, nir_opt_dce);
   }
   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       nir_shader_alu_pass(nir, lco_fold_ubo_table, nir_metadata_control_flow, NULL)) {
      NIR_PASS(_, nir, nir_opt_cse);
      NIR_PASS(_, nir, nir_opt_dce);
   }
   lco_schedule_sample_accumulations(nir);
   if (lco_debug_enabled(LCO_DEBUG_NIR)) {
      fprintf(stderr, "lco: NIR stage=%u\n", (unsigned)nir->info.stage);
      nir_print_shader(nir, stderr);
   }

   /* Spill before the first selection when the estimated pressure is
    * over the VGPR file.  Selection runs on a clone; the original NIR stays
    * untouched so the post-RA retry can still start from it. */
   nir_shader *proactive = NULL;
   nir_shader *selection_nir = nir;
   /* What the pre-selection spill already parked.  A retry that spills
    * less than this is guaranteed to fail the same way, so the ladder
    * starts above it instead of at 8. */
   unsigned spent_spill_budget = 0;
   if (nir->info.stage == MESA_SHADER_COMPUTE && options &&
       options->abi.cs_push_constant_staged &&
       (!test || !test->disable_pre_scratch_spill)) {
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
                         : lco_scratch_pressure_budget(nir, options->abi.cs_lds_limit));
      if (forced_budget || (!disabled && budget)) {
         if (lco_check_work(work, true) != LCO_SUCCESS)
            return lco_nir_work_failure(work, out);
         proactive = nir_shader_clone(NULL, nir);
         if (proactive) {
            const bool forced_spilled =
               lco_scratch_spill_attempt(proactive, budget);
            if (!forced_budget)
               spent_spill_budget = budget;
            if (forced_budget)
               fprintf(stderr,
                       "lco: probe forced scratch spill budget=%u -> %s\n",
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
      lco_select_prepared_program(selection_nir, options, gs_prefix_vertices,
                                  &program, error, sizeof(error));
   if (status != LCO_SUCCESS) {
      lco_program_finish(&program);
      ralloc_free(proactive);
      return lco_nir_fail(out, LCO_COMPILE_STAGE_ISEL, status, error);
   }

   if (options && options->stats && options->stats->collect_coverage && options->stats->stream)
      lco_stats_program(options->stats->stream, &program, NULL);

   status = lco_compile_program_with_budget(&program, options, work, out);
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
       options && options->abi.cs_push_constant_staged &&
       (out->failure == LCO_FAILURE_VGPR_EXHAUSTED ||
        out->failure == LCO_FAILURE_SPILL_LDS_CAPACITY) &&
       (!test || !test->disable_scratch_retry)) {
      const char *spill_env = lco_flag_value(LCO_FLAG_SCRATCH_SPILL);
      const bool disabled = spill_env && strtoul(spill_env, NULL, 10) == 0;
      /* Size the first attempt from what RA said it needed instead of
       * guessing, then escalate geometrically so a shader that is far over
       * budget still converges.  The explicit flag keeps its one-shot
       * budget. */
      unsigned budgets[] = { 8, 32, 128 };
      if (spent_spill_budget) {
         const unsigned floor = spent_spill_budget * 2;
         if (budgets[0] < floor)
            budgets[0] = floor;
      }
      if (out->ra_demand.valid &&
          out->ra_demand.required > out->ra_demand.available) {
         const unsigned deficit =
            out->ra_demand.required - out->ra_demand.available;
         /* The refusal names the register the allocator could not place, not
          * how much has to be parked to make room for it, so this is a floor
          * rather than the answer. */
         const unsigned demand = deficit > 1 ? deficit * 4 : 8;
         if (budgets[0] < demand)
            budgets[0] = demand;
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
         if (lco_check_work(work, true) != LCO_SUCCESS)
            break;
         lco_note_rescue(&rescues_attempted, &rescues_succeeded,
                        LCO_RESCUE_SCRATCH_SPILL, false);
         const unsigned budget = spill_env
                                    ? (unsigned)strtoul(spill_env, NULL, 10)
                                    : configured ? configured : budgets[attempt];
         nir_shader *retry = nir_shader_clone(NULL, nir);
         if (!retry) {
            status = lco_nir_fail(out, LCO_COMPILE_STAGE_PREPARE_NIR, LCO_ERROR_OUT_OF_MEMORY, "cloning NIR for scratch spill");
            break;
         }
         /* The scratch address chain is 64-bit and is created after the
          * preprocessing legalization, so the helper legalizes it again. */
         if (!lco_scratch_spill_attempt(retry, budget)) {
            ralloc_free(retry);
            continue;
         }
         status = lco_compile_rescue(retry, options, gs_prefix_vertices, work, out);
         ralloc_free(retry);
         lco_note_rescue(&rescues_attempted, &rescues_succeeded,
                         LCO_RESCUE_SCRATCH_SPILL, status == LCO_SUCCESS);
         if (lco_debug_enabled(LCO_DEBUG_SPILL_RETRY))
            fprintf(stderr, "lco: scratch retry %u slots %u status %d (%s)\n",
                    attempt, budget, (int)status, out->error);
         if (out->failure != LCO_FAILURE_VGPR_EXHAUSTED &&
             out->failure != LCO_FAILURE_SPILL_LDS_CAPACITY)
            break;
      }
      if (status != LCO_SUCCESS && configured &&
          out->failure == LCO_FAILURE_VGPR_EXHAUSTED) {
         out->failure = LCO_FAILURE_SCRATCH_BUDGET;
         snprintf(out->error, sizeof(out->error),
                  "scratch spill budget %u was insufficient for the "
                  "register pressure", configured);
      }
   }
   /* An SGPR-exhausted shader gets one retry that emits a 32-bit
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
      if (lco_check_work(work, true) == LCO_SUCCESS) {
         struct lco_compile_options retry_options = options ? *options : (struct lco_compile_options){0};
         retry_options.scalar_ubo_rows = true;
         nir_shader *retry = nir_shader_clone(NULL, nir);
         if (retry) {
            /* Dynamic UBO offsets build a descriptor for each read. Move
             * reorderable loads and their address calculations closer to
             * first use to shorten the SGPR live ranges. */
            if (lco_has_dynamic_ubo_load(retry))
               NIR_PASS(_, retry, nir_opt_move,
                        nir_move_load_ubo | nir_move_copies | nir_move_alu |
                        nir_move_comparisons);
            status = lco_compile_rescue(retry, &retry_options, gs_prefix_vertices, work, out);
            ralloc_free(retry);
         } else {
            status = lco_nir_fail(out, LCO_COMPILE_STAGE_PREPARE_NIR, LCO_ERROR_OUT_OF_MEMORY, "cloning NIR for register recovery");
         }
         lco_note_rescue(&rescues_attempted, &rescues_succeeded,
                         LCO_RESCUE_SCALAR_UBO_ROWS, status == LCO_SUCCESS);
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
       (!test || !test->disable_pressure_remat_retry)) {
      if (lco_check_work(work, true) == LCO_SUCCESS) {
         struct lco_compile_options retry_options = options ? *options : (struct lco_compile_options){0};
         retry_options.enable_pressure_remat = true;
         nir_shader *retry = nir_shader_clone(NULL, nir);
         if (retry) {
            /* Keep large filter kernels from retaining every lookup and
             * coefficient until the final multiply-add chain. */
            if (retry->info.stage == MESA_SHADER_FRAGMENT &&
                out->failure == LCO_FAILURE_VGPR_EXHAUSTED) {
               NIR_PASS(_, retry, nir_opt_move, nir_move_load_ubo | nir_move_load_input |
                        nir_move_alu | nir_move_copies | nir_move_comparisons |
                        nir_move_tex_sample | nir_move_const_undef);
            }
            status = lco_compile_rescue(retry, &retry_options, gs_prefix_vertices, work, out);
            ralloc_free(retry);
         } else {
            status = lco_nir_fail(out, LCO_COMPILE_STAGE_PREPARE_NIR, LCO_ERROR_OUT_OF_MEMORY, "cloning NIR for register recovery");
         }
         lco_note_rescue(&rescues_attempted, &rescues_succeeded,
                         LCO_RESCUE_PRESSURE_REMAT, status == LCO_SUCCESS);
      }
   }
   if (work->status != LCO_SUCCESS && status != work->status)
      status = lco_nir_work_failure(work, out);
   if (status == LCO_SUCCESS) {
      out->info.gs_prefix_primitives = gs_prefix_primitives;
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
      const unsigned user_clip_count = distance_stage ? nir->info.clip_distance_array_size : 0;
      const unsigned clip_payload_count = lco_clip_cull_payload_count(nir);
      out->info.cull_distance_count = distance_stage ? nir->info.cull_distance_array_size : 0;
      out->info.appended_depth_planes = lco_appended_depth_planes(nir, options);
      /* Clip planes the rasterizer raises. */
      out->info.clip_plane_count =
         user_clip_count + out->info.appended_depth_planes;
      /* Payload the VS stage config advertises: Output Clip Distance Count
       * and Position Size follow this, and the merged clip+cull array makes
       * it larger than the clip plane count. */
      out->info.clip_distance_count =
         clip_payload_count + out->info.appended_depth_planes;
   }
   ralloc_free(proactive);
   out->rescues_attempted = rescues_attempted;
   out->rescues_succeeded = rescues_succeeded;
   return status;
}

static enum lco_status
lco_compile_nir_request(nir_shader *nir, struct lco_work_budget *work,
                        struct lco_binary *out, bool preprocess)
{
   if (!out)
      return LCO_ERROR_INVALID_ARGUMENT;
   const struct lco_compile_options *options = work->options;
   struct lco_compile_stats *stats = options ? options->stats : NULL;
   struct lco_alloc_scope allocations;
   lco_stats_begin(stats, &allocations);
   /* An outer graphics retry can fail its first budget poll. Preserve work
    * already charged to this request even when no new unit can start. */
   if (stats)
      stats->work_units = work->used;
   const unsigned stage = nir ? (unsigned)nir->info.stage : MESA_SHADER_NONE;
   struct lco_flag_scope scope;
   if (!lco_flag_scope_begin(&scope)) {
      enum lco_status status = lco_nir_fail(out, LCO_COMPILE_STAGE_NONE, LCO_ERROR_OUT_OF_MEMORY,
                                            "out of memory copying compiler options");
      lco_stats_end(stats, &allocations, stage, out);
      return status;
   }
   lco_stats_nir_input(stats, nir, options);
   const enum lco_status status =
      preprocess && nir &&
      !lco_preprocess_nir_gradients(nir, !options || !options->native_implicit_gradients)
         ? lco_nir_fail(out, LCO_COMPILE_STAGE_PREPARE_NIR, LCO_ERROR_INVALID_IR, "NIR legalization did not converge")
         : lco_compile_shader_nir_inner(nir, work, out);
   lco_stats_end(stats, &allocations, stage, out);
   lco_flag_scope_end(&scope);
   return status;
}

enum lco_status
lco_compile_shader_nir(nir_shader *nir, const struct lco_compile_options *options,
                       struct lco_binary *out)
{
   struct lco_work_budget work = {.options = options};
   return lco_compile_shader_nir_with_budget(nir, &work, out);
}

enum lco_status
lco_compile_shader_nir_with_budget(nir_shader *nir, struct lco_work_budget *work,
                                   struct lco_binary *out)
{
   return lco_compile_nir_request(nir, work, out, false);
}

enum lco_status
lco_preprocess_and_compile_nir(nir_shader *nir, const struct lco_compile_options *options,
                               struct lco_binary *out)
{
   struct lco_work_budget work = {.options = options};
   return lco_compile_nir_request(nir, &work, out, true);
}
