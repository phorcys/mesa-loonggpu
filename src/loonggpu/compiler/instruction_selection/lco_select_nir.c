/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include <stdlib.h>

#include "lco_alloc_override.h"

#include "lco_compile.h"
#include "lco_debug.h"
#include "lco_flags.h"
#include "lco_gs_plan.h"
#include "lco_instruction_selection.h"
#include "lco_passes.h"


static enum lco_status
lco_select_load_const(struct lco_isel_context *ctx,
                      nir_load_const_instr *load, char *error,
                      size_t error_size)
{
   if (!load->def.num_components ||
       load->def.num_components > LCO_ISEL_MAX_COMPONENTS ||
       (load->def.bit_size != 1 && load->def.bit_size != 8 &&
        load->def.bit_size != 16 && load->def.bit_size != 32 &&
        load->def.bit_size != 64)) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "load_const must be 1-4 component 8/16/32/64-bit NIR");
   }
   if (load->def.bit_size == 64 &&
       load->def.num_components * 2 > LCO_ISEL_MAX_COMPONENTS) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "64-bit load_const exceeds the component slots");
   }

   struct lco_isel_value value = {
      .num_components = load->def.num_components,
      .bit_size = load->def.bit_size,
   };
   for (unsigned i = 0; i < value.num_components; ++i) {
      if (load->def.bit_size == 64) {
         const uint64_t bits =
            nir_const_value_as_uint(load->value[i], 64);
         value.components[i * 2] = lco_constant(bits & UINT32_MAX);
         value.components[i * 2 + 1] = lco_constant(bits >> 32);
      } else if (load->def.bit_size == 1) {
         /* One-bit constants are folded by boolean consumers; keep the
          * canonical 0/1 value so boolean materialization can compare it. */
         value.components[i] = lco_constant(
            nir_const_value_as_uint(load->value[i], 32));
      } else {
         value.components[i] = lco_constant(
            nir_const_value_as_uint(load->value[i], load->def.bit_size));
      }
   }

   if (!lco_set_ssa(ctx, &load->def, value)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid load_const SSA definition");
   }

   return LCO_SUCCESS;
}


static enum lco_status
lco_select_undef(struct lco_isel_context *ctx, nir_undef_instr *undef,
                 char *error, size_t error_size)
{
   if (!undef->def.num_components ||
       undef->def.num_components > LCO_ISEL_MAX_COMPONENTS) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "undef must have 1-4 components");
   }

   struct lco_isel_value value = {
      .num_components = undef->def.num_components,
      .bit_size = undef->def.bit_size,
   };
   const unsigned slots = undef->def.bit_size == 64 ? 2 : 1;
   if (value.num_components * slots > LCO_ISEL_MAX_COMPONENTS) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "undef exceeds the component slots");
   }
   for (unsigned i = 0; i < value.num_components * slots; ++i)
      value.components[i] = lco_constant(0);

   if (!lco_set_ssa(ctx, &undef->def, value)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid undef SSA definition");
   }

   return LCO_SUCCESS;
}


static enum lco_status
lco_select_mov(struct lco_isel_context *ctx, nir_alu_instr *alu, char *error,
               size_t error_size)
{
   struct lco_isel_value result;
   if (!lco_get_alu_src(ctx, &alu->src[0], alu->def.num_components, &result) ||
       result.bit_size != alu->def.bit_size) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid NIR mov source");
   }

   if (!lco_set_ssa(ctx, &alu->def, result)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid mov SSA definition");
   }

   return LCO_SUCCESS;
}


static enum lco_status
lco_select_vec(struct lco_isel_context *ctx, nir_alu_instr *alu, char *error,
               size_t error_size)
{
   const unsigned components = alu->def.num_components;
   if (!components || components > LCO_ISEL_MAX_COMPONENTS ||
       nir_op_infos[alu->op].num_inputs != components) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid NIR vector construction");
   }
   const unsigned slots = alu->def.bit_size == 64 ? 2 : 1;
   if (components * slots > LCO_ISEL_MAX_COMPONENTS) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "vector construction exceeds the component slots");
   }

   struct lco_isel_value result = {
      .num_components = components,
      .bit_size = alu->def.bit_size,
   };
   for (unsigned i = 0; i < components; ++i) {
      struct lco_isel_value source;
      if (!lco_get_alu_src(ctx, &alu->src[i], 1, &source)) {
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "NIR vector source is not mapped");
      }
      if (source.bit_size != result.bit_size) {
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "NIR vector source bit size does not match");
      }
      for (unsigned s = 0; s < slots; ++s)
         result.components[i * slots + s] = source.components[s];
   }

   if (!lco_set_ssa(ctx, &alu->def, result)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid vector SSA definition");
   }
   return LCO_SUCCESS;
}


static enum lco_status
lco_emit_fragment_coverage(struct lco_isel_context *ctx,
                           struct lco_index alpha, char *error,
                           size_t error_size)
{
   if (lco_debug_enabled(LCO_DEBUG_COVERAGE))
      fprintf(stderr, "lco: coverage guard written=%d opts=%d msaa=%d mode=%d "
                      "mask=%x atc=%d\n",
              (int)ctx->fragment_coverage_written, ctx->options != NULL,
              ctx->options ? (int)ctx->options->target.multisample : -1,
              (int)debug_get_num_option("LOONG_FS_COVERAGE_MODE", 1),
              ctx->options ? (unsigned)ctx->options->target.sample_mask : 0,
              ctx->options ? (int)ctx->options->target.alpha_to_coverage : -1);
   if (ctx->fragment_coverage_written || !ctx->options ||
       !ctx->options->target.multisample ||
       debug_get_num_option("LOONG_FS_COVERAGE_MODE", 1) == 0)
      return LCO_SUCCESS;

   /* The ordinary full-mask path uses the rasterizer's implicit coverage.
    * Writing the same 0xf mask through SIO1 selects a different LG200 path
    * that drops part of a 4x color surface. */
   if (!ctx->options->target.alpha_to_coverage &&
       (ctx->options->target.sample_mask & 0xf) == 0xf)
      return LCO_SUCCESS;

   struct lco_index coverage = lco_constant(ctx->options->target.sample_mask & 0xf);
   if (ctx->options->target.alpha_to_coverage) {
      struct lco_index alpha_vgpr;
      enum lco_status status =
         lco_materialize_vgpr(ctx, alpha, &alpha_vgpr, error, error_size);
      if (status != LCO_SUCCESS)
         return status;

      const struct lco_index clamped_low =
         lco_temp(ctx->program, LCO_REG_VGPR);
      const struct lco_index clamped = lco_temp(ctx->program, LCO_REG_VGPR);
      const struct lco_index scaled = lco_temp(ctx->program, LCO_REG_VGPR);
      const struct lco_index rounded = lco_temp(ctx->program, LCO_REG_VGPR);
      const struct lco_index count = lco_temp(ctx->program, LCO_REG_VGPR);
      const struct lco_index shifted = lco_temp(ctx->program, LCO_REG_VGPR);
      const struct lco_index prefix = lco_temp(ctx->program, LCO_REG_VGPR);
      coverage = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_max_imm_f32(&ctx->builder, clamped_low, alpha_vgpr,
                                   lco_constant(0x00000000)) ||
          !lco_build_v_min_imm_f32(&ctx->builder, clamped, clamped_low,
                                   lco_constant(0x3f800000)) ||
          !lco_build_v_mul_imm_f32(&ctx->builder, scaled, clamped,
                                   lco_constant(0x40800000)) ||
          !lco_build_v_rndne_f32(&ctx->builder, rounded, scaled) ||
          !lco_build_v_fcvt_u32_f32(&ctx->builder, count, rounded) ||
          !lco_build_v_sllrev_imm_b32(&ctx->builder, shifted, count,
                                      lco_constant(1)) ||
          !lco_build_v_sub_imm_u32(&ctx->builder, prefix, shifted,
                                   lco_constant(1)) ||
          !lco_build_v_and_imm_b32(
             &ctx->builder, coverage, prefix,
             lco_constant(ctx->options->target.sample_mask & 0xf)) ||
          !lco_build_check(&ctx->builder)) {
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to build alpha-to-coverage mask");
      }
   }

   struct lco_index coverage_vgpr;
   enum lco_status status = lco_materialize_vgpr(
      ctx, coverage, &coverage_vgpr, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   if (!lco_build_siowrrot_imm(
          &ctx->builder, coverage_vgpr, lco_constant(1), lco_constant(1),
          lco_constant(0), lco_constant(0)) ||
       !lco_build_check(&ctx->builder)) {
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to route LG200 multisample coverage");
   }
   ctx->fragment_coverage_written = true;
   ctx->program->exports_coverage = true;
   ctx->program->export_channels++;
   return LCO_SUCCESS;
}


static enum lco_status
lco_pack_fragment_output(struct lco_isel_context *ctx,
                         enum lco_fragment_export_format format,
                         const struct lco_index source[4],
                         struct lco_index packed[4], unsigned *channel_count,
                         char *error, size_t error_size)
{
   switch (format) {
   case LCO_FRAGMENT_EXPORT_UNSPECIFIED:
   case LCO_FRAGMENT_EXPORT_FLOAT16:
      *channel_count = 2;
      for (unsigned i = 0; i < *channel_count; ++i) {
         packed[i] = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_pack_f16rtz_f32(
                &ctx->builder, packed[i], source[i * 2],
                source[i * 2 + 1]))
            goto fail;
      }
      break;
   case LCO_FRAGMENT_EXPORT_UINT8:
   case LCO_FRAGMENT_EXPORT_SINT8: {
      struct lco_index zero;
      enum lco_status status = lco_materialize_vgpr(
         ctx, lco_constant(0), &zero, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      struct lco_index chain[4];
      for (unsigned i = 0; i < ARRAY_SIZE(chain); ++i)
         chain[i] = lco_temp(ctx->program, LCO_REG_VGPR);
      const bool is_signed = format == LCO_FRAGMENT_EXPORT_SINT8;
#define LCO_BUILD_PACK8(dst, src0, src1, src2)                                \
   (is_signed ? lco_build_v_pack_i8_i32(&ctx->builder, dst, src0, src1, src2) \
              : lco_build_v_pack_u8_u32(&ctx->builder, dst, src0, src1, src2))
      if (!LCO_BUILD_PACK8(chain[0], source[0], lco_constant(0), zero) ||
          !LCO_BUILD_PACK8(chain[1], source[1], lco_constant(1), chain[0]) ||
          !LCO_BUILD_PACK8(chain[2], source[2], lco_constant(2), chain[1]) ||
          !LCO_BUILD_PACK8(chain[3], source[3], lco_constant(3), chain[2]))
         goto fail;
#undef LCO_BUILD_PACK8
      packed[0] = chain[3];
      *channel_count = 1;
      break;
   }
   case LCO_FRAGMENT_EXPORT_SNORM8: {
      /* LG200 has no native SNORM colour attachment.  The closed producer
       * quantizes the float output to round(x * 127) and stores the signed
       * bytes through the SINT8 pack (captured FS epilog for an
       * RGBA8_SNORM FBO: v_mul_imm_f32 0x42fe0000 / v_add_imm_f32 0.5 /
       * v_floor_f32 / v_fcvt_i32_f32 / v_pack_i8_i32 with siowrrot
       * channum(1)).  rndne matches the measured round-to-nearest. */
      struct lco_index zero;
      enum lco_status status = lco_materialize_vgpr(
         ctx, lco_constant(0), &zero, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      /* GL clamps a fixed-point colour attachment to the representable range
       * before conversion, so 2.0 stores as 1.0 and -2.0 as -1.0 (piglit
       * gl_rgba8_snorm-render-sanity, "default clamping rule").  Without the
       * clamp round(x * 127) wraps: 2.0 becomes 254, which the signed pack
       * reads back as -2.  v_med3_f32 is the clamp, one instruction. */
      struct lco_index minus_one, plus_one;
      if (lco_materialize_vgpr(ctx, lco_constant(0xbf800000u), &minus_one,
                               error, error_size) != LCO_SUCCESS ||
          lco_materialize_vgpr(ctx, lco_constant(0x3f800000u), &plus_one,
                               error, error_size) != LCO_SUCCESS)
         goto fail;

      struct lco_index quantized[4];
      for (unsigned i = 0; i < ARRAY_SIZE(quantized); ++i) {
         struct lco_index clamped = lco_temp(ctx->program, LCO_REG_VGPR);
         struct lco_index scaled = lco_temp(ctx->program, LCO_REG_VGPR);
         struct lco_index rounded = lco_temp(ctx->program, LCO_REG_VGPR);
         quantized[i] = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_med3_f32(&ctx->builder, clamped, source[i],
                                   minus_one, plus_one) ||
             !lco_build_v_mul_imm_f32(&ctx->builder, scaled, clamped,
                                      lco_constant(0x42fe0000u)) ||
             !lco_build_v_rndne_f32(&ctx->builder, rounded, scaled) ||
             !lco_build_v_fcvt_i32_f32(&ctx->builder, quantized[i],
                                       rounded) ||
             !lco_build_check(&ctx->builder))
            goto fail;
      }
      struct lco_index chain[4];
      for (unsigned i = 0; i < ARRAY_SIZE(chain); ++i)
         chain[i] = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_pack_i8_i32(&ctx->builder, chain[0], quantized[0],
                                   lco_constant(0), zero) ||
          !lco_build_v_pack_i8_i32(&ctx->builder, chain[1], quantized[1],
                                   lco_constant(1), chain[0]) ||
          !lco_build_v_pack_i8_i32(&ctx->builder, chain[2], quantized[2],
                                   lco_constant(2), chain[1]) ||
          !lco_build_v_pack_i8_i32(&ctx->builder, chain[3], quantized[3],
                                   lco_constant(3), chain[2]))
         goto fail;
      packed[0] = chain[3];
      *channel_count = 1;
      break;
   }
   case LCO_FRAGMENT_EXPORT_UINT16:
   case LCO_FRAGMENT_EXPORT_SINT16: {
      const bool is_signed = format == LCO_FRAGMENT_EXPORT_SINT16;
      *channel_count = 2;
      for (unsigned i = 0; i < *channel_count; ++i) {
         packed[i] = lco_temp(ctx->program, LCO_REG_VGPR);
         struct lco_instr *instruction =
            is_signed
               ? lco_build_v_pack_i16_i32(&ctx->builder, packed[i],
                                          source[i * 2], source[i * 2 + 1])
               : lco_build_v_pack_u16_u32(&ctx->builder, packed[i],
                                          source[i * 2], source[i * 2 + 1]);
         if (!instruction)
            goto fail;
      }
      break;
   }
   case LCO_FRAGMENT_EXPORT_SNORM16: {
      /* Native float -> snorm16 pack, stored through the SINT16 carrier
       * (closed capture for an RGBA16_SNORM FBO: two
       * v_pack_snorm16_f32 and siowrrot channum(2)). */
      *channel_count = 2;
      for (unsigned i = 0; i < *channel_count; ++i) {
         packed[i] = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_pack_snorm16_f32(
                &ctx->builder, packed[i], source[i * 2],
                source[i * 2 + 1]))
            goto fail;
      }
      break;
   }
   case LCO_FRAGMENT_EXPORT_UNORM16: {
      /* The UNORM16 render path stores the quantized 16-bit words through
       * the UINT16 color-buffer pipeline; the sampler later interprets
       * the same words as normalized (0xffff = 1.0). */
      *channel_count = 2;
      for (unsigned i = 0; i < *channel_count; ++i) {
         struct lco_index quantized[2];
         for (unsigned j = 0; j < 2; ++j) {
            struct lco_index scaled =
               lco_temp(ctx->program, LCO_REG_VGPR);
            struct lco_index rounded =
               lco_temp(ctx->program, LCO_REG_VGPR);
            quantized[j] = lco_temp(ctx->program, LCO_REG_VGPR);
            if (!lco_build_v_mul_imm_f32(&ctx->builder, scaled,
                                         source[i * 2 + j],
                                         lco_constant(0x477fff00u)) ||
                !lco_build_v_rndne_f32(&ctx->builder, rounded, scaled) ||
                !lco_build_v_fcvt_u32_f32(&ctx->builder, quantized[j],
                                         rounded) ||
                !lco_build_check(&ctx->builder))
               goto fail;
         }
         packed[i] = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_pack_u16_u32(&ctx->builder, packed[i],
                                       quantized[0], quantized[1]))
            goto fail;
      }
      break;
   }
   case LCO_FRAGMENT_EXPORT_RGB10A2: {
      /* This is the exact closed RGB10A2 export sequence: color format 44
       * and MRT format 0xa consume two UNORM16-packed channel pairs. */
      *channel_count = 2;
      for (unsigned i = 0; i < *channel_count; ++i) {
         packed[i] = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_pack_unorm16_f32(
                &ctx->builder, packed[i], source[i * 2], source[i * 2 + 1]))
            goto fail;
      }
      break;
   }
   case LCO_FRAGMENT_EXPORT_RGB10A2_UINT: {
      /* The RGB10_A2UI attachment stores the A2B10G10R10 word through the
       * R32_UINT color path.  Each channel SATURATES to its field range
       * before the shift, exactly like the reference packer
       * (util_format_a2b10g10r10_uint_pack_unsigned uses MIN2(src, 1023))
       * and like the GL conversion rules: an integer color buffer clamps
       * the shader's value into [0, 2^bits-1], it does not wrap.
       *
       * The earlier mask-only form (& 0x3ff) wrapped instead of clamping,
       * so deqp KHR-GL32/33.packed_pixels.*rgb10_a2ui_format_*_integer
       * compared 1023 against 160/448/585/672: the gradient's large
       * components came back as their own low ten bits (probe:
       * v=1025 -> 1, v=30000 -> 304, v=100000 -> 672; a negative signed
       * source wrapped to 1019/1023 instead of 0).
       *
       * The format is the unsigned one (the driver advertises only
       * PIPE_FORMAT_R10G10B10A2_UINT), and Mesa's own dispatcher
       * (util_format_pack_rgba) selects the *unsigned* packer from the
       * destination format, not the shader's declared type - so an
       * unsigned V_MIN_IMM_U32 is exactly the reference behaviour.
       * The shift is a plain V_SLL_B32 with the constant shift in src1.
       * V_SLLREV_IMM_B32 is the *reversed* form - it computes
       * "immediate << src0" (see the alpha-to-coverage 1 << count and the
       * nir ishl lowering) - so it cannot express "register << constant";
       * using it here computed "shift << field" and stored 0x000000f8 for
       * the fragment color (5,4,3,2) instead of 0x80301005 (probe175:
       * glClearBufferuiv produced the correct word while every draw path
       * wrote the permuted one). */
      *channel_count = 1;
      /* Per-channel field maximum: 10 bits of colour, 2 bits of alpha. */
      static const uint32_t field_max[4] = {1023, 1023, 1023, 3};
      static const uint32_t shifts[4] = {0, 10, 20, 30};
      struct lco_index clamped[4];
      for (unsigned i = 0; i < 4; ++i) {
         clamped[i] = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_min_imm_u32(&ctx->builder, clamped[i], source[i],
                                      lco_constant(field_max[i])) ||
             !lco_build_check(&ctx->builder))
            goto fail;
      }
      packed[0] = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_sll_b32(&ctx->builder, packed[0], clamped[0],
                               lco_constant(shifts[0])))
         goto fail;
      for (unsigned i = 1; i < 4; ++i) {
         struct lco_index shifted = lco_temp(ctx->program, LCO_REG_VGPR);
         struct lco_index next = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_sll_b32(&ctx->builder, shifted, clamped[i],
                                  lco_constant(shifts[i])) ||
             !lco_build_v_or_b32(&ctx->builder, next, packed[0], shifted) ||
             !lco_build_check(&ctx->builder))
            goto fail;
         packed[0] = next;
      }
      break;
   }
   case LCO_FRAGMENT_EXPORT_UINT32:
   case LCO_FRAGMENT_EXPORT_SINT32:
   case LCO_FRAGMENT_EXPORT_FLOAT32:
      *channel_count = 4;
      memcpy(packed, source, sizeof(struct lco_index) * *channel_count);
      break;
   default:
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "invalid LG200 fragment export format");
   }
   return LCO_SUCCESS;

fail:
   return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                         "failed to pack LG200 fragment output");
}


/*
 * R3-18 (analysis/kcd_review3.md §6.5): translate NIR memory semantics of a
 * scoped atomic into the shader-level ordering primitive.
 *
 * The vendor's own offline LLVM - compiled CL2.0 acquire/release kernel,
 * disassembled through analysis/lacm/VENDOR_OFFLINE_LLVM.md - emits, right
 * after the atomic:
 *
 *    acquire  (atomic_load_explicit)      ->  check vm(2)
 *    release  (atomic_store_explicit)     ->  check vs(4)
 *    full fence                            ->  check k|vm|vs|sm(15)
 *
 * This driver's reviewed check emission is the full-domain 0xf form
 * (lco_build_check, the same one the workgroup barrier path uses), which is
 * a superset of every per-domain encoding above, so acquire, release,
 * acquire-release and sequentially-consistent all map onto it -
 * conservative, never weaker than the vendor's own sequence, and the exact
 * shape the vendor itself emits around a cross-scope barrier.  Without
 * this, the compiler silently dropped the semantics: a spinning acquire
 * guard never observed the release (measured as the memory-model CTS
 * deadlock chain: spin -> dispatch timeout -> teardown frees the buffers
 * the still-spinning waves read -> garbage-address fault -> the shared CP
 * front end latches busy forever and only platform power clears it).
 */
static bool
lco_emit_memory_order_check(struct lco_isel_context *ctx,
                            const nir_intrinsic_instr *intrinsic)
{
   /* Not every intrinsic this selector is called on carries the field.  The
    * generated accessor asserts its index exists and would read
    * const_index[-1] without the guard, so an assert build aborts and a
    * release build reads out of bounds and may emit a spurious fence.  An
    * intrinsic with no memory_semantics has no acquire/release to honour. */
   if (!nir_intrinsic_has_memory_semantics(intrinsic))
      return true;

   const nir_memory_semantics semantics =
      nir_intrinsic_memory_semantics(intrinsic);

   if (!(semantics & (NIR_MEMORY_ACQUIRE | NIR_MEMORY_RELEASE)))
      return true;

   return lco_build_check(&ctx->builder);
}

/*
 * R3-18 v2: a Coherent-decorated access carries no memory_semantics - the
 * SPIR-V Coherent decoration reaches NIR only as an ACCESS_COHERENT bit on
 * plain loads/stores.  The memory-model CTS message-passing guards read the
 * flag with exactly such a load and spin on it, so without a fence after the
 * read the spin can sit on a stale cached copy forever (measured deadlock
 * chain, analysis/kcd_review3.md §6).  Emit the same full-domain check the
 * vendor's own runtime emits for ordering: conservative (superset of the
 * per-domain vm/vs encodings), never weaker.
 */
static bool
lco_emit_coherent_check(struct lco_isel_context *ctx,
                        const nir_intrinsic_instr *intrinsic)
{
   /* Same guard as the memory-order check above: a caller may reach this with
    * an intrinsic that has no access field. */
   if (!nir_intrinsic_has_access(intrinsic))
      return true;

   enum gl_access_qualifier access = nir_intrinsic_access(intrinsic);

   if (!(access & ACCESS_COHERENT))
      return true;

   return lco_build_check(&ctx->builder);
}

static bool
lco_fragment_output_type_matches(enum lco_fragment_export_format format,
                                 nir_alu_type src_type)
{
   const nir_alu_type base = nir_alu_type_get_base_type(src_type);
   switch (format) {
   case LCO_FRAGMENT_EXPORT_UNSPECIFIED:
      return true;
   case LCO_FRAGMENT_EXPORT_FLOAT16:
   case LCO_FRAGMENT_EXPORT_FLOAT32:
   case LCO_FRAGMENT_EXPORT_UNORM16:
   case LCO_FRAGMENT_EXPORT_RGB10A2:
   case LCO_FRAGMENT_EXPORT_SNORM8:
   case LCO_FRAGMENT_EXPORT_SNORM16:
      return base == nir_type_float;
   case LCO_FRAGMENT_EXPORT_UINT8:
   case LCO_FRAGMENT_EXPORT_UINT16:
   case LCO_FRAGMENT_EXPORT_UINT32:
   case LCO_FRAGMENT_EXPORT_SINT8:
   case LCO_FRAGMENT_EXPORT_SINT16:
   case LCO_FRAGMENT_EXPORT_SINT32:
   case LCO_FRAGMENT_EXPORT_RGB10A2_UINT:
      /* The export carries raw 32-bit values; the color buffer format
       * fixes the signedness, so either integer base type is routable
       * (the piglit render-integer test shares one ivec4 shader across
       * signed and unsigned attachment formats). */
      return base == nir_type_uint || base == nir_type_int;
   default:
      return false;
   }
}


static unsigned
lco_fragment_export_channels(struct lco_isel_context *ctx, unsigned target,
                             enum lco_fragment_export_format format)
{
   switch (format) {
   case LCO_FRAGMENT_EXPORT_UNSPECIFIED:
   case LCO_FRAGMENT_EXPORT_FLOAT16:
      return 2;
   case LCO_FRAGMENT_EXPORT_FLOAT32:
      /* The option carries the target's component count: an R32F target
       * occupies one 0x80 channel, RG32F two and RGBA32F four.  Returning a
       * flat four put every multi-target R32F export four channels apart
       * while the hardware reads them one apart, so the second target
       * received the first one's data (probe tmp/mrt4x, round 1424). */
      return ctx->options && ctx->options->target.fragment_export_channels[target]
                ? ctx->options->target.fragment_export_channels[target]
                : 4;
   default:
      return ctx->options && ctx->options->target.fragment_export_channels[target]
                ? ctx->options->target.fragment_export_channels[target]
                : 1;
   }
}


/* SIO export slots are addressed by cumulative channel count: each packed
 * 8-bit target occupies one channel, each f16 pair two, and each f32 target
 * four.  The immediate field counts 0x80 units, so a mixed MRT that puts a
 * packed integer target before an RGBA8 f16 target starts the latter at
 * 0x80 (the closed mixed-int-float capture), not at the homogeneous f16
 * 0x100 stride. */
static unsigned
lco_fragment_export_slot_base(struct lco_isel_context *ctx, unsigned target)
{
   /* A written fragment depth owns SIO1 channel slot 0; color targets
    * start at 0x80 when it is present ([HW] closed gl_FragDepth PS).
    * Consult the NIR output mask too: a color store can precede the depth
    * store in source order, but the slot reservation is a shader property.
    *
    * The coverage export owns channel 0 the same way and pushes the color
    * base to 0x80: the closed producer's GL_SAMPLE_MASK fragment shader
    * emits `siowrrot_imm channum(1) imm 0x0000` for the mask and then its
    * two color channels at `imm 0x0080` with `sioexport channum(3)`
    * (probe210 capture 2026-09-17, /tmp/exp211/submit-000019-bo-003.bin),
    * while the same shader without the mask exports both colors at
    * `imm 0x0000` and `sioexport channum(2)`
    * (/tmp/exp211/submit-000017-bo-003.bin). */
   unsigned channels =
      ((ctx->fragment_depth_written ||
        (ctx->nir->info.outputs_written &
         BITFIELD64_BIT(FRAG_RESULT_DEPTH))) ? 1 : 0) +
      (ctx->fragment_coverage_written ? 1 : 0);
   for (unsigned t = 0; t < target; ++t) {
      const enum lco_fragment_export_format format =
         ctx->options ? ctx->options->target.fragment_export_formats[t]
                      : LCO_FRAGMENT_EXPORT_UNSPECIFIED;
      channels += lco_fragment_export_channels(ctx, t, format);
   }
   return channels << 7;
}


/* Geometry output stores accumulate into the per-location gs_outputs array;
 * the vertex and fragment stages have their own layouts below. */
static enum lco_status
lco_store_output_geometry(struct lco_isel_context *ctx,
                          nir_intrinsic_instr *intrinsic,
                          const nir_io_semantics semantics,
                          const struct lco_isel_value value,
                          unsigned component, unsigned write_mask,
                          bool clip_distance, char *error, size_t error_size)
{
   if (semantics.location == VARYING_SLOT_LAYER) {
      /* gl_Layer is a scalar built-in carried on the GS SIO1 ring, not
       * an ordinary varying.  One scalar write per shader is required;
       * the emit path places it on the probed layer channel. */
      if (lco_gs_layer_disabled())
         return LCO_SUCCESS;
      if (value.num_components != 4 || component != 0)
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "geometry layer must be one scalar at component zero");
      ctx->gs_layer_scalar = value.components[0];
      /* Constant-layer analysis (frontend fast path): when every
       * store_output to gl_Layer carries the same compile-time constant,
       * the whole draw lands in one layer, so the driver can route it
       * with the per-draw layer machine instead of replaying the draw
       * once per layer.  One non-constant store disables the fast path;
       * a store site inside a loop reaches this code once with whatever
       * value the selector sees, so a loop-carried layer (a VGPR temp)
       * correctly lands as non-constant. */
      const bool layer_store_constant =
         value.components[0].kind == LCO_INDEX_CONSTANT;
      if (!ctx->program->layer_store_seen) {
         ctx->program->layer_store_seen = true;
         ctx->program->layer_all_constant = true;
         ctx->program->layer_constant =
            layer_store_constant ? value.components[0].value : 0;
      } else if (!layer_store_constant ||
                 value.components[0].value !=
                    ctx->program->layer_constant) {
         ctx->program->layer_all_constant = false;
      }
      enum lco_status status =
         lco_materialize_vgpr(ctx, value.components[0],
                              &ctx->gs_outputs[VARYING_SLOT_LAYER][0],
                              error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      ctx->gs_output_valid[VARYING_SLOT_LAYER][0] = true;
      ctx->program->writes_layer = true;
      ctx->output_written = true;
      return LCO_SUCCESS;
   }
   if (semantics.location == VARYING_SLOT_VIEWPORT) {
      /* gl_ViewportIndex is a per-emitted-vertex built-in whose transport
       * carrier is still UNRESOLVED (the shared misc slot at channel 4
       * collides with the clip/edge contract), exactly as for the vertex
       * stage.  The vertex path above already captures the write so the
       * shader compiles; the geometry stage did not, so every pipeline
       * whose GS writes gl_ViewportIndex was rejected at
       * vkCreateGraphicsPipelines with "geometry output semantic is not
       * implemented" (measured on
       * dEQP-VK.fragment_operations.scissor.multi_viewport.*, all 16 rows
       * failed at pipeline creation rather than at image comparison).
       * Capture it and let the rasterizer keep the draw's viewport slot,
       * which is the same behaviour the vertex stage documents. */
      ctx->program->writes_viewport_index = true;
      ctx->output_written = true;
      return LCO_SUCCESS;
   }
   if (semantics.location == VARYING_SLOT_PSIZ) {
      /* gl_PointSize is not a varying: the SIO1 varying ring has no PSIZ
       * descriptor, so the scalar rides the position record's
       * miscellaneous vector (lco_gs_emit_point_size_slot) and the host
       * declares Output Point Size in the geometry stage config.  Keep it
       * out of gs_outputs[]'s varying slots and record the write so the
       * stage config can follow.  A pipeline whose rasterizer ignores the
       * size (non-point topology) still compiles; the value is simply
       * never consumed. */
      enum lco_status status = lco_materialize_vgpr(
         ctx, value.components[0], &ctx->gs_outputs[VARYING_SLOT_PSIZ][0],
         error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      ctx->gs_output_valid[VARYING_SLOT_PSIZ][0] = true;
      ctx->program->writes_point_size = true;
      ctx->output_written = true;
      return LCO_SUCCESS;
   }
   if (semantics.location == VARYING_SLOT_PRIMITIVE_ID) {
      /* gl_PrimitiveID is written by the geometry stage and consumed two
       * ways: as a transform-feedback builtin (the GS-direct store path
       * reads gs_outputs[]) and, when the fragment stage reads
       * gl_PrimitiveID, as a FLAT varying window.  Keeping the value in
       * gs_outputs[] and falling through to the ordinary varying export
       * below serves both consumers: the closed contract reads the
       * fragment side out of attribute window 0 with v_interp_mov_b32
       * (2026-09-09 19:20 evidence block).  Without a linked fragment
       * reader the varying layout has no window for the slot (see the
       * GS varying-mask scan) and the store stays transform-feedback
       * only, which keeps the emitted record shape unchanged. */
      if (component != 0)
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "geometry primitive-id must be one scalar at component zero");
      ctx->program->writes_primitive_id = true;
      if (!(ctx->program->varying_outputs.slots &
            VARYING_BIT_PRIMITIVE_ID)) {
         enum lco_status status = lco_materialize_vgpr(
            ctx, value.components[0],
            &ctx->gs_outputs[VARYING_SLOT_PRIMITIVE_ID][0], error,
            error_size);
         if (status != LCO_SUCCESS)
            return status;
         ctx->gs_output_valid[VARYING_SLOT_PRIMITIVE_ID][0] = true;
         ctx->output_written = true;
         return LCO_SUCCESS;
      }
   }
   if (semantics.location >= VARYING_SLOT_CLIP_DIST0 &&
       semantics.location <= VARYING_SLOT_CULL_DIST1) {
      if (lco_debug_enabled(LCO_DEBUG_DCH))
         fprintf(stderr,
                 "DCH gs-clip loc=%d comp=%u ncomp=%u wmask=0x%x "
                 "clip_size=%u cull_size=%u vslots=0x%llx\n",
                 (int)semantics.location, component, value.num_components,
                 write_mask, (unsigned)ctx->nir->info.clip_distance_array_size,
                 (unsigned)ctx->nir->info.cull_distance_array_size,
                 (unsigned long long)ctx->program->varying_outputs.slots);
      /* The rasterizer's clip and cull planes read the distance payload
       * position-adjacent, exactly as the vertex stage exports it.  The
       * merged Vulkan layout packs the cull distances directly after the
       * user clip distances, so a cull store has to alias into the
       * CLIP_DIST slot that carries its payload element.  Leaving the
       * culls in gs_outputs[CULL_DIST*] kept them out of the emitted
       * record (those slots are not part of the linked varying layout),
       * and the cull planes then tested uninitialised channels and culled
       * every triangle: the whole VS+GS user clip/cull corpus rendered
       * black while the VS-only rows passed. */
      const unsigned clip_count = ctx->nir->info.clip_distance_array_size;
      const bool clip_slot =
         semantics.location <= VARYING_SLOT_CLIP_DIST1;
      const unsigned group =
         clip_slot ? semantics.location - VARYING_SLOT_CLIP_DIST0
                   : semantics.location - VARYING_SLOT_CULL_DIST0;
      /* Each NIR store_output carries ONE array element (range=3,
       * wrmask=x, component=k); after the expansion above its value sits
       * at index `component + j` of `value`.  The rasterizer still reads
       * the whole four-channel block as four planes, so the channels no
       * store declares must be initialized once to a non-clipping value,
       * and a later store must not clobber a distance an earlier store
       * already wrote.  The previous form wrote all four channels from
       * every store, so the last one overwrote the whole block and only
       * one distance reached the planes (measured on
       * dEQP-VK.clipping.user_defined.clip_distance.vert_geom.3: only 16
       * of the expected 48 pixels clipped). */
      for (unsigned i = 0; i < 4; ++i) {
         const unsigned element =
            clip_slot ? group * 4 + i : clip_count + group * 4 + i;
         const gl_varying_slot dst =
            (gl_varying_slot)(VARYING_SLOT_CLIP_DIST0 + element / 4);
         const unsigned dst_component = element % 4;
         const bool declared =
            i >= component && (write_mask & BITFIELD_BIT(i - component));
         if (!declared && ctx->gs_output_valid[dst][dst_component])
            continue;
         struct lco_index forced =
            declared ? value.components[i] : lco_constant(0);
         /* Controlled probes, retained for the distance-path A/B: REPL
          * replicates the first declared distance into the undeclared
          * channels; FILL_NEG fills them with -1e6 so a channel that
          * really feeds a plane clips the whole primitive away. */
         if (!declared && getenv("LOONG_GS_DIST_REPL"))
            forced = value.components[0];
         if (!declared && getenv("LOONG_GS_DIST_FILL_NEG"))
            forced = lco_constant(0xC9742400u); /* -1e6f */
         if (getenv("LOONG_GS_FORCE_DIST"))
            forced = lco_constant(0x3f800000u);
         /* Forcing every declared distance NEGATIVE, read together with
          * LOONG_GS_CLIP_DESC, tells which record channel the
          * rasterizer's planes come from. */
         if (getenv("LOONG_GS_FORCE_DIST_NEG"))
            forced = lco_constant(0xC9742400u); /* -1e6f */
         enum lco_status status = lco_materialize_vgpr(
            ctx, forced, &ctx->gs_outputs[dst][dst_component],
            error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         ctx->gs_output_valid[dst][dst_component] = true;
      }
      ctx->output_written = true;
      return LCO_SUCCESS;
   }
   if (!lco_varying_is_mapped(semantics.location) &&
       semantics.location != VARYING_SLOT_POS)
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "geometry output semantic is not implemented");
   if (getenv("LOONG_GS_TRACE_STORES") &&
       semantics.location == VARYING_SLOT_POS)
      fwrite("gsstore pos\n", 1, 12, stderr);
   const unsigned output_mask = 0xf;
   for (unsigned i = 0; i < 4; ++i) {
      if (!(output_mask & BITFIELD_BIT(i)))
         continue;
      enum lco_status status =
         lco_materialize_vgpr(ctx, value.components[i],
                              &ctx->gs_outputs[semantics.location][i],
                              error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      ctx->gs_output_valid[semantics.location][i] = true;
   }
   ctx->program->writes_position |=
      semantics.location == VARYING_SLOT_POS;
   ctx->output_written = true;
   return LCO_SUCCESS;
}

/* Vertex output stores: position, varyings, clip/cull distances and the XFB
 * side stores.  Falls through to the same output_written epilogue the
 * fragment arm uses; early success paths return before it, as before. */
static enum lco_status
lco_store_output_vertex(struct lco_isel_context *ctx,
                        nir_intrinsic_instr *intrinsic,
                        const nir_io_semantics semantics,
                        const struct lco_isel_value value,
                        unsigned component, unsigned write_mask,
                        bool clip_distance, char *error, size_t error_size)
{
   const unsigned base = nir_intrinsic_base(intrinsic);
   const bool geometry_pipeline =
      ctx->options && ctx->options->target.geometry_pipeline;
   if (semantics.location == VARYING_SLOT_POS) {
      if (ctx->position_written || base != 0 ||
          value.num_components != 4) {
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "vertex position must be one full vec4 at base zero");
      }
      enum lco_status status = LCO_SUCCESS;
      if (geometry_pipeline) {
         unsigned steps = ctx->options ? ctx->options->target.position_scale_steps
                                       : 0;
         for (unsigned i = 0; i < 4; ++i) {
            struct lco_index component = value.components[i];
            for (unsigned s = 0; s < steps; ++s) {
               struct lco_index src_reg;
               status = lco_prepare_vop_source(ctx, component, &src_reg,
                                               error, error_size);
               if (status != LCO_SUCCESS)
                  return status;
               struct lco_index t =
                  lco_temp(ctx->program, LCO_REG_VGPR);
               if (!lco_build_v_mul_f32(&ctx->builder, t, src_reg,
                                        lco_constant(UINT32_C(0x3f000000))))
                  return lco_isel_error(error, error_size,
                                        LCO_ERROR_OUT_OF_MEMORY,
                                        "failed to scale the geometry "
                                        "position");
               component = t;
            }
            status = lco_emit_vertex_scalar_output(
               ctx, component, ctx->vertex_geometry_channels, 0, i, error,
               error_size);
            if (status != LCO_SUCCESS)
               return status;
         }
      } else if (ctx->vertex_writes_layer) {
         /* Layer rides position channel Z: export x, y and w here and
          * let the gl_Layer store fill channel Z (both store orders
          * converge because only one writer touches Z). */
         for (unsigned i = 0; i < 4; ++i) {
            if (i == 2)
               continue;
            status = lco_emit_vertex_scalar_output(
               ctx, value.components[i], ctx->vertex_position_channels,
               0x0000, i, error, error_size);
            if (status != LCO_SUCCESS)
               return status;
         }
      } else {
         status = lco_emit_vertex_output(
            ctx, value, ctx->vertex_position_channels, 0x0000, 0,
            ctx->options ? ctx->options->target.position_scale_steps : 0, error,
            error_size);
      }
      if (status != LCO_SUCCESS)
         return status;
      ctx->position_written = true;
      ctx->program->writes_position = true;
      /* Keep NDC z/w for the synthetic near-plane clip value. */
      if (ctx->near_plane_clip && !geometry_pipeline) {
         ctx->position_z = value.components[2];
         ctx->position_w = value.components[3];
      }
      if (ctx->edge_flag_pending) {
         status = lco_emit_vertex_scalar_output(
            ctx, ctx->edge_flag_value, ctx->vertex_position_channels,
            0x0000, 4, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         ctx->edge_flag_pending = false;
      }
      if (ctx->point_size_pending) {
         status = lco_emit_vertex_scalar_output(
            ctx, ctx->point_size_value, ctx->vertex_position_channels,
            0x0000, 4, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         ctx->point_size_pending = false;
      }

   } else if (semantics.location == VARYING_SLOT_PSIZ &&
              !lco_vs_psiz_is_xfb_capture(ctx->nir)) {
      if (ctx->point_size_written ||
          (value.num_components != 1 && value.num_components != 4)) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "vertex point size must be written once as a scalar");
      }
      struct lco_index point_size_source;
      enum lco_status status = lco_materialize_vgpr(
         ctx, value.components[0], &point_size_source, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      ctx->point_size_written = true;
      ctx->program->writes_point_size = true;
      if (ctx->position_written) {
         status = lco_emit_vertex_scalar_output(
            ctx, point_size_source, ctx->vertex_position_channels,
            0x0000, 4, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      } else {
         ctx->point_size_pending = true;
         ctx->point_size_value = point_size_source;
      }
   } else if (semantics.location == VARYING_SLOT_EDGE) {
      if (ctx->edge_flag_written ||
          (value.num_components != 1 && value.num_components != 4)) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "vertex edge flag must provide a scalar x component");
      }
      struct lco_index edge_source;
      enum lco_status status = lco_materialize_vgpr(
         ctx, value.components[0], &edge_source, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      const struct lco_index edge_value =
         lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_min_u32(&ctx->builder, edge_value, edge_source,
                               lco_constant(1)) ||
          !lco_build_check(&ctx->builder)) {
         return lco_isel_error(error, error_size,
                               LCO_ERROR_OUT_OF_MEMORY,
                               "failed to normalize vertex edge flag");
      }
      ctx->edge_flag_written = true;
      ctx->program->writes_edge_flag = true;
      if (ctx->position_written) {
         status = lco_emit_vertex_scalar_output(
            ctx, edge_value, ctx->vertex_position_channels, 0x0000, 4,
            error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      } else {
         ctx->edge_flag_pending = true;
         ctx->edge_flag_value = edge_value;
      }
   } else if (clip_distance &&
              !(lco_is_clip_distance(semantics.location) &&
                !ctx->nir->info.clip_distance_array_size &&
                ctx->nir->info.cull_distance_array_size &&
                !lco_cull_distances_merged(ctx->nir))) {
      /* The CLIP_DIST slots carry the merged clip+cull array when the
       * shader has no dedicated CULL_DIST slot, so the group bound is the
       * merged size and not the clip size alone (round 14). */
      const unsigned count = lco_clip_cull_payload_count(ctx->nir);
      const unsigned group =
         semantics.location - VARYING_SLOT_CLIP_DIST0;
      if (!count || count > LCO_CLIP_DISTANCES ||
          group * 4 >= count) {
         return lco_isel_error(error, error_size,
                               LCO_ERROR_UNSUPPORTED,
                               "vertex clip-distance output exceeds the LG200 position payload");
      }
      /* The effective clip count includes the synthetic near-plane
       * value: its extra group can move the user groups from the
       * channel-4 region to channel 8 (round-185). */
      /* A/B probe (round 85): the near-plane channel moves the *user* distance
       * groups from channel 4 to channel 8 (round 185), but neither the
       * geometry stage's input layout nor the rasteriser's implicit plane
       * base follows the shift, and the plane is not even enabled in the GS
       * pipelines that fail (CLIPMASK clip_mask=0x0f, near=0).  With
       * LOONGVK_NO_NEAR_PAYLOAD_SHIFT the user distances stay at the
       * channel-4 base the consumer and the rasteriser assume. */
      /* The synthetic near-plane channel used to shift the *user* distance
       * groups from channel 4 to channel 8, but neither the geometry stage's
       * input layout (producer_distance_payload) nor the rasteriser's
       * implied plane base follows that shift, and the plane is not even
       * enabled in the GS pipelines that fail.  Measurements on
       * clip_distance.vert_geom.4: with the shift the render is 16-32 black
       * with a guard of 4; without it the render is a stable 16 black with
       * guard 0.  The shift is therefore off by default and can be restored
       * with LOONGVK_NEAR_PAYLOAD_SHIFT=1 for the A/B. */
      /* The synthetic near-plane channel shifts the *user* distance groups from
       * channel 4 to channel 8 (round 185).  Removing that shift was measured
       * in round 86 and rejected: it fixes the guard in a *geometry* pipeline
       * but costs five cases in the vert-only family -
       * complementarity.4, clip_distance.vert.4 and
       * clip_distance_dynamic_index.vert.4 (each with and without the
       * fragmentshader variant) flipped Pass -> Fail, because those pipelines
       * do rely on the shifted base.  LOONGVK_NO_NEAR_PAYLOAD_SHIFT=1 selects
       * the unshifted form for further A/B work. */
      const unsigned effective_count =
         count + ((ctx->near_plane_clip &&
                   !lco_env_flag("LOONGVK_NO_NEAR_PAYLOAD_SHIFT")) ? 1u : 0u);
      /* Probe (LOONGVK_VS_DIST_BASE, default 0 = the reviewed expression):
       * for a geometry pipeline the rasteriser may look for the planes at a
       * different base than the vertex-only contract, which is the only
       * difference left between the two compilations of this shader
       * (their IR and recorded channels match).  The knob shifts this
       * stage's payload base so the reproducer can be swept. */
      const unsigned first_channel =
         lco_clip_distance_position_base(effective_count,
                                         ctx->shader_writes_edge_flag) +
         group * 4 +
         (unsigned)debug_get_num_option("LOONGVK_VS_DIST_BASE", 0);
      if (lco_debug_enabled(LCO_DEBUG_DCH)) {
         struct lco_varying_layout *dl = &ctx->program->varying_outputs;
         fprintf(stderr,
                 "DCH vs loc=%d first=%u posch=%u lbase=%u in_layout=%d "
                 "vch=%u voff=0x%x geom=%d slots=0x%llx\n",
                 (int)semantics.location, first_channel,
                 ctx->vertex_position_channels, dl->bases[semantics.location],
                 (dl->slots & BITFIELD64_BIT(semantics.location)) != 0,
                 ctx->vertex_varying_channels, ctx->vertex_varying_offset,
                 ctx->options ? (int)ctx->options->target.geometry_pipeline : -1,
                 (unsigned long long)dl->slots);
      }

      /* In a geometry pipeline the payload rides inside the geometry
       * input record, so its write must carry that record's window:
       * written with the plain DS window (8) while every other geometry
       * write used 12, the consumer's twelve-channel read landed on the
       * wrong channels and the geometry stage drew a partial frame
       * (tmp/vkclip: 176 of 256 pixels, a fixed missing band). */
      const unsigned payload_window =
          (ctx->options && ctx->options->target.geometry_pipeline)
             ? ctx->vertex_geometry_channels
             : ctx->vertex_position_channels;
       enum lco_status status = lco_emit_vertex_output(
          ctx, value, payload_window, 0x0000,
          first_channel, 0, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      struct lco_varying_layout *layout =
         &ctx->program->varying_outputs;
      /* Second copy of the same value into the dense varying plane so a
       * fragment stage can read gl_ClipDistance as an ordinary varying. */
      const bool dist_copy_geometry =
         ctx->options && ctx->options->target.geometry_pipeline;
      /* In a geometry pipeline the fragment stage reads the geometry
       * stage's SIO1 record, not this plane, so the copy is dead weight
       * there - and it is a second write into the same SIO0 stream the
       * geometry stage consumes, which perturbs that stream's window:
       * with it the VS+GS user_defined clipping family renders the
       * geometry input read one record off (nondeterministic, the first
       * run usually closest to the expected frame); without it
       * clip_distance.vert_geom.1 renders the exact expected 16 black
       * pixels.  The Gallium vertex stage, which renders the same shape
       * through a geometry stage, does not write it either.  A vertex-
       * only pipeline keeps the copy: LOONGVK_VS_DIST_VARYING_COPY
       * restores it for the A/B. */
      if ((layout->slots & BITFIELD64_BIT(semantics.location)) &&
          !(dist_copy_geometry &&
            !lco_env_flag("LOONGVK_VS_DIST_VARYING_COPY"))) {
         status = lco_emit_vertex_output(
            ctx, value, ctx->vertex_varying_channels,
            ctx->vertex_varying_offset,
            layout->bases[semantics.location] * 4,
            0, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      }
   } else if (lco_is_cull_distance(semantics.location) ||
              (lco_is_clip_distance(semantics.location) &&
               !ctx->nir->info.clip_distance_array_size &&
               ctx->nir->info.cull_distance_array_size)) {
      if (lco_debug_enabled(LCO_DEBUG_CULL_DIAG)) {
         fprintf(stderr,
                 "cull-branch loc=%d clip_size=%u cull_size=%u edge=%d\n",
                 (int)semantics.location,
                 (unsigned)ctx->nir->info.clip_distance_array_size,
                 (unsigned)ctx->nir->info.cull_distance_array_size,
                 (int)ctx->shader_writes_edge_flag);
      }
      /* Cull distances ride the same position-adjacent payload after the
       * clip group and one more group per four distances.  Some SPIR-V
       * producers deliver the cull output on a clip slot when only cull
       * distances are declared; normalize both to the cull group. */
      const bool clip_aliased = lco_is_clip_distance(semantics.location);
      const unsigned clip_count = ctx->nir->info.clip_distance_array_size;
      const unsigned count = ctx->nir->info.cull_distance_array_size;
      const unsigned group = clip_aliased
         ? semantics.location - VARYING_SLOT_CLIP_DIST0
         : semantics.location - VARYING_SLOT_CULL_DIST0;
      if (!count || count > LCO_CLIP_DISTANCES ||
          group * 4 >= count) {
         return lco_isel_error(error, error_size,
                               LCO_ERROR_UNSUPPORTED,
                               "vertex cull-distance output exceeds the LG200 payload");
      }
      const unsigned clip_groups =
         DIV_ROUND_UP(clip_count, 4);
      const unsigned first_channel =
         lco_clip_distance_position_base(
            MAX2(clip_count, (clip_groups * 4)),
            ctx->shader_writes_edge_flag) +
         clip_groups * 4 + group * 4;

      /* In a geometry pipeline the payload rides inside the geometry
       * input record, so its write must carry that record's window:
       * written with the plain DS window (8) while every other geometry
       * write used 12, the consumer's twelve-channel read landed on the
       * wrong channels and the geometry stage drew a partial frame
       * (tmp/vkclip: 176 of 256 pixels, a fixed missing band). */
      const unsigned payload_window =
          (ctx->options && ctx->options->target.geometry_pipeline)
             ? ctx->vertex_geometry_channels
             : ctx->vertex_position_channels;
       enum lco_status status = lco_emit_vertex_output(
          ctx, value, payload_window, 0x0000,
          first_channel, 0, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
   } else if (ctx->program->stage == MESA_SHADER_VERTEX &&
              (semantics.location == VARYING_SLOT_VIEWPORT ||
               semantics.location == VARYING_SLOT_LAYER)) {
      /* VS special output: the per-vertex layer/viewport carrier is
       * UNRESOLVED (shared misc slot at channel 4 collides with the
       * clip/edge contract; renders drop).  Capture the write so the
       * shader compiles; the rasterizer keeps the default slot. */
      ctx->program->writes_viewport_index |=
         semantics.location == VARYING_SLOT_VIEWPORT;
      ctx->program->writes_layer |=
         semantics.location == VARYING_SLOT_LAYER;
      ctx->output_written = true;
      if (semantics.location == VARYING_SLOT_LAYER &&
          value.num_components >= 1 &&
          value.components[0].kind != LCO_INDEX_UNDEF) {
         /* Reviewed VS layer transport ([HW] lg200-vs-layer-capture):
          * the layer value rides the position export's Z channel with
          * DS-config Output Layer=1. */
         enum lco_status layer_status = lco_emit_vertex_scalar_output(
            ctx, value.components[0], ctx->vertex_position_channels,
            0x0000, 2, error, error_size);
         if (layer_status != LCO_SUCCESS)
            return layer_status;
      }
      return LCO_SUCCESS;
   } else {
      struct lco_varying_layout *layout =
          &ctx->program->varying_outputs;
      /* lco_varying_is_mapped owns the semantic range check.  The
       * intrinsic base is the raw driver location for compat-profile
       * shaders (glsl-1.10 packing tests carry VAR31 at base 63), so a
       * MAX_VARYING gate here would reject mapped generic varyings. */
      if (!lco_varying_is_mapped(semantics.location)) {
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "vertex output semantic is not implemented");
      }
      enum lco_status status;
      if (geometry_pipeline) {
         status = LCO_SUCCESS;
         const unsigned first_channel =
            lco_geometry_varying_channel(&ctx->geometry_varyings,
                                          ctx->vertex_position_channels,
                                          semantics.location) +
            lco_varying_channel(layout, semantics.location);
         if (lco_debug_enabled(LCO_DEBUG_DCH))
            fprintf(stderr,
                    "DCH vs-var loc=%d first=%u posch=%u base=%u "
                    "vchan=%u geomch=%u\n",
                    (int)semantics.location, first_channel,
                    ctx->vertex_position_channels,
                    layout->bases[semantics.location],
                    lco_varying_channel(layout, semantics.location),
                    ctx->vertex_geometry_channels);
         for (unsigned i = 0; i < 4; ++i) {
            status = lco_emit_vertex_scalar_output(
               ctx, value.components[i], ctx->vertex_geometry_channels,
               0, first_channel + i, error, error_size);
            if (status != LCO_SUCCESS)
               return status;
         }
      } else {
         status = lco_emit_vertex_output(
            ctx, value, ctx->vertex_varying_channels,
            ctx->vertex_varying_offset,
            layout->bases[semantics.location] * 4 +
               lco_varying_channel(layout, semantics.location),
            0, error, error_size);
      }
      if (status != LCO_SUCCESS)
         return status;
   }
   enum lco_status xfb_status = lco_emit_xfb_stores(
      ctx, semantics.location, component, write_mask, &value, error,
      error_size);
   if (xfb_status != LCO_SUCCESS)
      return xfb_status;
   /* The SIO0 export window width must cover every write: the position
    * export consumes vertex_position_channels (8 with the synthetic
    * near-plane clip group, not 4) so the sioexport count must include
    * the extra group or the trailing varying coefficients land outside
    * the flushed window (mosaic/quads-dropped on real LG200).
    * ovr22 verification: position(8) + varying(4) -> sioexport(12). */
   ctx->program->export_channels +=
      (ctx->program->stage == MESA_SHADER_VERTEX && !geometry_pipeline &&
       semantics.location == VARYING_SLOT_POS)
         ? ctx->vertex_position_channels
         : 4;
   ctx->output_written = true;
   return LCO_SUCCESS;
}

/* Fragment output stores: the per-target SIO packing, the sample mask and
 * the depth/coverage exports.  Falls through to the shared output_written
 * epilogue; the sample-mask and packed-target paths return early. */
static enum lco_status
lco_store_output_fragment(struct lco_isel_context *ctx,
                          nir_intrinsic_instr *intrinsic,
                          const nir_io_semantics semantics,
                          const struct lco_isel_value value,
                          unsigned component, unsigned write_mask,
                          char *error, size_t error_size)
{
   if (ctx->options && ctx->options->target.null_fragment_export &&
       (semantics.location == FRAG_RESULT_COLOR ||
        (semantics.location >= FRAG_RESULT_DATA0 &&
         semantics.location <
            FRAG_RESULT_DATA0 + LCO_FRAGMENT_OUTPUTS)))
      return LCO_SUCCESS;
   if (semantics.location == FRAG_RESULT_SAMPLE_MASK) {
      /* gl_SampleMask[0]: the per-sample coverage mask rides the
       * same SIO1 coverage channel as alpha-to-coverage (round-172,
       * dEQP samplemask_early_fragment_tests_depth_samples_4). */
      if (ctx->fragment_coverage_written || component != 0 ||
          !(write_mask & 1)) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "fragment sample mask must be one 32-bit value written once");
      }
      enum lco_status status =
         lco_restore_wqm(ctx, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      struct lco_index mask_vgpr;
      status = lco_materialize_vgpr(ctx, value.components[0],
                                    &mask_vgpr, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      /* A mask the shader writes is a runtime value, so it arrives in
       * Vulkan API bit order, while SIO1 takes hardware slot bits - the
       * same table the driver pre-translates the pipeline mask with
       * (loongvk_shader.c -> loongvk_ms_sample_mask_to_slots) and the
       * texel fetch uses.  Without this permutation the write lands in a
       * different sample: tmp/msaa-mask measured gl_SampleMask bit n
       * landing in sample {1,3,0,2}[n], the inverse of the slot table
       * (round 1449).  Onex keeps the raw mask (a 1x mask is 1). */
      if (ctx->options && ctx->options->target.multisample) {
         static const unsigned slot_of_sample[4] = {2, 0, 3, 1};
         struct lco_index permuted;
         for (unsigned i = 0; i < 4; i++) {
            const struct lco_index bits = lco_temp(ctx->program, LCO_REG_VGPR);
            const struct lco_index bit = lco_temp(ctx->program, LCO_REG_VGPR);
            const struct lco_index at = lco_temp(ctx->program, LCO_REG_VGPR);
            if (!lco_build_v_srl_b32(&ctx->builder, bits, mask_vgpr,
                                     lco_constant(i)) ||
                !lco_build_v_and_b32(&ctx->builder, bit, bits,
                                     lco_constant(1)) ||
                !lco_build_v_sll_b32(&ctx->builder, at, bit,
                                     lco_constant(slot_of_sample[i]))) {
               return lco_isel_error(
                  error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                  "failed to permute the fragment sample mask");
            }
            if (i == 0) {
               permuted = at;
            } else {
               const struct lco_index next =
                  lco_temp(ctx->program, LCO_REG_VGPR);
               if (!lco_build_v_or_b32(&ctx->builder, next, permuted, at)) {
                  return lco_isel_error(
                     error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                     "failed to permute the fragment sample mask");
               }
               permuted = next;
            }
         }
         if (!lco_build_check(&ctx->builder)) {
            return lco_isel_error(
               error, error_size, LCO_ERROR_OUT_OF_MEMORY,
               "failed to permute the fragment sample mask");
         }
         mask_vgpr = permuted;
      }
      if (!lco_build_siowrrot_imm(
             &ctx->builder, mask_vgpr, lco_constant(1),
             lco_constant(1), lco_constant(0), lco_constant(0)) ||
          !lco_build_check(&ctx->builder)) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_OUT_OF_MEMORY,
            "failed to route the LG200 fragment sample mask");
      }
      ctx->fragment_coverage_written = true;
      ctx->program->exports_coverage = true;
      ctx->program->export_channels++;
      ctx->output_written = true;
      return LCO_SUCCESS;
   }
   if (value.num_components != 4) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "fragment output must be one vec4");
   }

   unsigned target_mask;
   if (semantics.location == FRAG_RESULT_COLOR) {
      if (semantics.dual_source_blend_index) {
         /* GLES dual-source lowering emits both gl_FragColor and
          * gl_SecondaryFragColorEXT as FRAG_RESULT_COLOR; the secondary
          * rides the reviewed target-1 slot instead of broadcasting. */
         const unsigned target = semantics.dual_source_blend_index;
         if (target >= LCO_FRAGMENT_OUTPUTS) {
            return lco_isel_error(
               error, error_size, LCO_ERROR_UNSUPPORTED,
               "secondary fragment color exceeds the reviewed LG200 slots");
         }
         target_mask = BITFIELD_BIT(target);
      } else {
         const unsigned count =
            ctx->options && ctx->options->target.fragment_output_count
               ? ctx->options->target.fragment_output_count
               : 1;
         if (count > LCO_FRAGMENT_OUTPUTS) {
            return lco_isel_error(error, error_size,
                                  LCO_ERROR_UNSUPPORTED,
                                  "gl_FragColor broadcast exceeds four LG200 targets");
         }
         target_mask = BITFIELD_MASK(count);
      }
   } else if (semantics.location >= FRAG_RESULT_DATA0 &&
              semantics.location <
                 FRAG_RESULT_DATA0 + LCO_FRAGMENT_OUTPUTS) {
      const unsigned target =
         semantics.location - FRAG_RESULT_DATA0 +
         semantics.dual_source_blend_index;
      if (target >= LCO_FRAGMENT_OUTPUTS) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "fragment output target exceeds the reviewed LG200 slots");
      }
      target_mask = BITFIELD_BIT(target);
   } else {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "fragment output target is not implemented");
   }
   if (ctx->fragment_output_mask & target_mask) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "fragment output target is written more than once");
   }

   enum lco_status status =
      lco_restore_wqm(ctx, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   status = lco_emit_fragment_coverage(ctx, value.components[3], error,
                                       error_size);
   if (status != LCO_SUCCESS)
      return status;
   struct lco_index source[4];
   if (lco_debug_enabled(LCO_DEBUG_COORDS) && ctx->debug_coords_valid) {
      /* Diagnostic: emit a parallel interpolation of slot 0-3 (first
       * varying window) so both windows appear in one color write. */
      struct lco_index diag[4];
      for (unsigned i = 0; i < 4; ++i) {
         const struct lco_index coeff =
            lco_temp(ctx->program, LCO_REG_VGPR);
         diag[i] = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_load_sm_interp(&ctx->builder, coeff,
                                       lco_fixed(LCO_REG_SGPR, 9),
                                       lco_constant(i)) ||
             !lco_build_check(&ctx->builder) ||
             !lco_build_v_interp_1_f32(&ctx->builder, diag[i],
                                       lco_fixed(LCO_REG_VGPR, 2),
                                       coeff) ||
             !lco_build_v_interp_2_f32(&ctx->builder, diag[i],
                                       lco_fixed(LCO_REG_VGPR, 3),
                                       coeff))
            return lco_isel_error(error, error_size,
                                  LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to build diagnostic window");
      }
      source[0] = diag[0];
      source[1] = diag[1];
      source[2] = ctx->debug_coords[0];
      source[3] = ctx->debug_coords[1];
   } else {
      for (unsigned i = 0; i < 4; ++i) {
         if (i == 3 && ctx->options && ctx->options->target.alpha_to_one) {
            const nir_alu_type base_type = nir_alu_type_get_base_type(
               nir_intrinsic_src_type(intrinsic));
            source[i] = lco_constant(base_type == nir_type_float
                                        ? 0x3f800000 : 1);
            continue;
         }
         const enum lco_status status = lco_materialize_vgpr(
            ctx, value.components[i], &source[i], error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      }
   }
   u_foreach_bit(target, target_mask) {
      const enum lco_fragment_export_format format =
         ctx->options
            ? ctx->options->target.fragment_export_formats[target]
            : LCO_FRAGMENT_EXPORT_UNSPECIFIED;
      /* The colour export starts at SIO1 channel 0 exactly like the
       * closed 4x producer, *unless* this shader also exports a coverage
       * mask: then the mask owns channel 0 and the colours move to 0x80
       * (lco_fragment_export_slot_base).  Closed evidence for both
       * variants of one and the same shader, GL_SAMPLE_MASK off vs on
       * (probe210 capture, /tmp/exp211/submit-000017-bo-003.bin vs
       * submit-000019-bo-003.bin):
       *   off: siowrrot_imm channum(2) 0x0000 chan(0/1), sioexport 2
       *   on:  siowrrot_imm channum(1) 0x0000 chan(0)      (the mask)
       *        siowrrot_imm channum(2) 0x0080 chan(0/1), sioexport 3
       * An unconditional 0x80 was wrong for the maskless case: it made
       * the hardware store 4x samples with a rotated channel order and a
       * swizzled tile layout (the surface no longer matched the closed
       * driver's canonical layout, the texture unit read the wrong
       * pixels, and the sampler descriptor had to be rotated to
       * compensate). */
      const unsigned slot_base =
         lco_fragment_export_slot_base(ctx, target);
      /* A shader whose colour output is untyped (gl_FragColor/gl_FragData)
       * has no declared type to check: the frontend keeps the value as it
       * was computed and the attachment decides how the raw register is
       * stored, which is what the closed producer does.  Rejecting the
       * mismatch instead fails a whole draw whose result is well defined -
       * piglit's integer multisample tests draw a float-typed untyped
       * output that carries unsigned texel bits into an integer
       * attachment. */
      /* A GL_NONE draw buffer has no attachment format to match: the driver
       * programs its SIO1 slot from the masked fallback record purely to
       * keep the export layout uniform, so the type contract is skipped. */
      const bool null_attachment =
         ctx->options &&
         (ctx->options->target.fragment_export_untyped & (1u << target)) != 0;
      if (!null_attachment &&
          !lco_fragment_output_type_matches(
             format, nir_intrinsic_src_type(intrinsic)) &&
          !ctx->nir->info.fs.untyped_color_outputs) {
         return lco_isel_errorf(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "fragment output type does not match the LG200 attachment format"
            " (target %u, export format %d, src base type %d)",
            target, (int)format,
            (int)nir_alu_type_get_base_type(
               nir_intrinsic_src_type(intrinsic)));
      }
      if (format == LCO_FRAGMENT_EXPORT_UNSPECIFIED ||
          format == LCO_FRAGMENT_EXPORT_FLOAT16) {
         const unsigned channel_count = 2;
         for (unsigned i = 0; i < channel_count; ++i) {
            const struct lco_index packed =
               lco_temp(ctx->program, LCO_REG_VGPR);
            if (!lco_build_v_pack_f16rtz_f32(
                   &ctx->builder, packed, source[i * 2],
                   source[i * 2 + 1]) ||
                !lco_build_siowrrot_imm(
                   &ctx->builder, packed, lco_constant(1),
                   lco_constant(channel_count),
                   lco_constant(slot_base), lco_constant(i)) ||
                !lco_build_check(&ctx->builder)) {
               return lco_isel_error(
                  error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                  "failed to route a packed LG200 fragment target");
            }
         }
         /* The coverage channel is a separate SIO1 channel from the
          * attachment's own channels, so the two must add up rather than
          * let the attachment's wider MAX2 swallow it (piglit-less unit
          * fixture: 4x RGBA8 already writes two channels, and
          * lco_emit_fragment_coverage() adds the coverage one).  It is
          * counted through slot_base, which reserves the coverage
          * channel, so it must not be added a second time here. */
         ctx->program->export_channels = MAX2(
            ctx->program->export_channels,
            slot_base / 0x80 + channel_count);
         continue;
      }
      struct lco_index packed[4];
      /* The helper always writes the count; initialize so a future early
       * return cannot hand a stale value to the reviewed-channel check. */
      unsigned channel_count = 0;
      status = lco_pack_fragment_output(ctx, format, source, packed,
                                        &channel_count, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      const unsigned reviewed_channels =
         ctx->options ? ctx->options->target.fragment_export_channels[target] : 0;
      if (reviewed_channels && reviewed_channels > channel_count) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "attachment requires more LG200 export channels than its format provides");
      }
      if (reviewed_channels)
         channel_count = reviewed_channels;
      const unsigned target_channels = channel_count;
      for (unsigned i = 0; i < channel_count; ++i) {
         if (!lco_build_siowrrot_imm(
                &ctx->builder, packed[i], lco_constant(1),
                lco_constant(channel_count),
                lco_constant(slot_base), lco_constant(i)) ||
             !lco_build_check(&ctx->builder)) {
            return lco_isel_error(
               error, error_size, LCO_ERROR_OUT_OF_MEMORY,
               "failed to route a packed LG200 fragment target");
         }
      }
      ctx->program->export_channels = MAX2(
         ctx->program->export_channels,
         slot_base / 0x80 + target_channels);
   }
   ctx->fragment_output_mask |= target_mask;
   ctx->program->fragment_output_slots =
      MAX2(ctx->program->fragment_output_slots,
           util_last_bit(target_mask));
   ctx->output_written = true;
   return LCO_SUCCESS;
}

static enum lco_status
lco_select_store_output(struct lco_isel_context *ctx,
                        nir_intrinsic_instr *intrinsic, char *error,
                        size_t error_size)
{
   struct lco_isel_value value;
   const nir_io_semantics semantics = nir_intrinsic_io_semantics(intrinsic);
   const bool clip_distance = lco_is_clip_distance(semantics.location);
   const unsigned component = nir_intrinsic_component(intrinsic);
   const unsigned write_mask = nir_intrinsic_write_mask(intrinsic);
   const bool have_value =
      lco_get_ssa(ctx, intrinsic->src[0].ssa, &value);
   const bool output_store =
      have_value && component < 4 && write_mask &&
      !(write_mask & ~BITFIELD_MASK(value.num_components)) &&
      (write_mask << component) <= 0xf;
   const bool full_store =
      have_value && value.num_components == 4 && component == 0 &&
      write_mask == 0xf;
   const bool store_ok =
      have_value && value.num_components && value.num_components <= 4 &&
      value.bit_size == 32 && lco_is_zero_offset(intrinsic->src[1]) &&
      output_store;
   if (!store_ok) {
      fprintf(stderr, "loong: store rejected loc=%u stage=%u comps=%u bit=%u\n",
              semantics.location, (unsigned)ctx->program->stage,
              lco_get_ssa(ctx, intrinsic->src[0].ssa, &value)
                 ? value.num_components : 0,
              lco_get_ssa(ctx, intrinsic->src[0].ssa, &value)
                 ? value.bit_size : 0);
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "output must fit one 32-bit vec4 at zero IO offset");
   }
   if (ctx->program->stage == MESA_SHADER_VERTEX &&
       semantics.location == VARYING_SLOT_PSIZ) {
      /* gl_PointSize is not a varying: the SIO1 varying ring has no PSIZ
       * descriptor, so the scalar rides the position record's miscellaneous
       * vector at position channel 4 -- the same channel the edge flag uses,
       * which the DS-config Output Point Size bit distinguishes (the closed
       * source producer declares exactly that bit together with a cleared
       * Fixed Point Size Enable).  The store below records the write so the
       * host shader-info can follow; an XFB capture of the same slot is
       * still served by the ordinary store path. */
   }
   if (ctx->program->stage == MESA_SHADER_FRAGMENT &&
       semantics.location == FRAG_RESULT_DEPTH) {
      if (lco_flag_value(LCO_FLAG_DEBUG_DEPTH)) {
         fprintf(stderr,
                 "loong: depth store written=%u comps=%u comp=%u mask=%x src_type=%u\n",
                 ctx->fragment_depth_written, value.num_components,
                 component, write_mask,
                 (unsigned)nir_intrinsic_src_type(intrinsic));
      }
      if (ctx->fragment_depth_written || value.num_components != 1 ||
          component != 0 || write_mask != 0x1 ||
          nir_intrinsic_src_type(intrinsic) != nir_type_float32) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "fragment depth must be one 32-bit float scalar written once");
      }
      enum lco_status status =
         lco_restore_wqm(ctx, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      status = lco_materialize_vgpr(ctx, value.components[0],
                                    &ctx->fragment_depth_value, error,
                                    error_size);
      if (status != LCO_SUCCESS)
         return status;
      /* Closed gl_FragDepth transport: the value is emitted as one SIO1
       * channel at slot base 0.  Colorless fragment exports read the
       * value from VGPR0; shaders that also write color materialize it
       * in VGPR4 and move the color channels to slot 0x80. */
      const bool colorless_depth =
         ctx->options && ctx->options->target.null_fragment_export;
      const struct lco_index depth_vgpr =
         lco_fixed(LCO_REG_VGPR, colorless_depth ? 0 : 4);
      /* GL clamps the value written to gl_FragDepth to [0,1] before the
       * depth test and write (ES 3.0 3.9.2), and an explicit gl_FragDepth
       * bypasses the vertex-stage depth clip.  The unorm Z24 carriers clamp
       * during their fixed-point conversion, but the float carrier
       * (Z32_FLOAT, and Z16 which rides it) stores the raw value, so CTS
       * fbo.depth.depth_{write,test}_clamp.depth_component32f/16 and
       * depth32f_stencil8 wrote depths outside [0,1] and read back the wrong
       * pixels while the Z24 variants passed.  Clamp explicitly. */
      const struct lco_index depth_clamped =
         lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_max_f32(&ctx->builder, depth_clamped,
                               ctx->fragment_depth_value, lco_constant(0)) ||
          !lco_build_v_min_f32(&ctx->builder, depth_vgpr, depth_clamped,
                               lco_constant(0x3f800000u)) ||
          !lco_build_siowrrot_imm(
             &ctx->builder, depth_vgpr, lco_constant(1), lco_constant(1),
             lco_constant(0), lco_constant(0)) ||
          !lco_build_check(&ctx->builder)) {
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to route the LG200 fragment depth export");
      }
      ctx->fragment_depth_written = true;
      ctx->program->writes_depth = true;
      ctx->output_written = true;
      return LCO_SUCCESS;
   }
   if (!full_store) {
      struct lco_isel_value expanded = {
         .num_components = 4,
         .bit_size = 32,
         .contiguity = LCO_ISEL_CONTIGUITY_SCATTERED,
      };
      for (unsigned i = 0; i < ARRAY_SIZE(expanded.components); ++i) {
         expanded.components[i] =
            lco_constant(semantics.location == VARYING_SLOT_POS && i == 3
                            ? 0x3f800000u
                            : 0);
      }
      for (unsigned i = 0; i < value.num_components; ++i) {
         if (write_mask & BITFIELD_BIT(i))
            expanded.components[component + i] = value.components[i];
      }
      value = expanded;
   }
   if (ctx->program->stage == MESA_SHADER_GEOMETRY)
      return lco_store_output_geometry(ctx, intrinsic, semantics, value,
                                       component, write_mask, clip_distance,
                                       error, error_size);
   if (ctx->program->stage == MESA_SHADER_VERTEX) {
      return lco_store_output_vertex(ctx, intrinsic, semantics, value,
                                     component, write_mask, clip_distance,
                                     error, error_size);
   } else if (ctx->program->stage == MESA_SHADER_FRAGMENT) {
      return lco_store_output_fragment(ctx, intrinsic, semantics, value,
                                       component, write_mask, error,
                                       error_size);
   } else {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "shader output stage is not implemented");
   }
}


static enum lco_status
lco_select_terminate(struct lco_isel_context *ctx,
                     nir_intrinsic_instr *intrinsic, char *error,
                     size_t error_size)
{
   if (ctx->program->stage != MESA_SHADER_FRAGMENT) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "terminate is only supported in fragment shaders");
   }

   struct lco_index kill_mask;
   if (intrinsic->intrinsic == nir_intrinsic_terminate_if) {
      struct lco_isel_value condition;
      if (!lco_get_ssa(ctx, intrinsic->src[0].ssa, &condition) ||
          condition.num_components != 1 || condition.bit_size != 1) {
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "terminate_if requires a scalar boolean condition");
      }

      enum lco_status status = lco_bool_to_lane_mask(
         ctx, condition.components[0], &kill_mask, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
   }

   /* Restore the pre-WQM mask first so helper lanes cannot export color.
    * The LG200 closed producer clears killed lanes with a scalar mask update,
    * preserving coverage lanes that were already inactive. */
   enum lco_status status = lco_restore_wqm(ctx, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   const struct lco_index exec = lco_fixed(LCO_REG_LANE_MASK, 0x7c);
   /* Record the kill in the tracked exact mask as well.  The setup keeps that
    * mask in the fixed ABI SGPR for terminating shaders, so this in-place
    * update is legal SSA; without it the if/loop plans and lco_restore_wqm
    * rebuild p0 from the pre-terminate mask and the export writes colour for
    * terminated fragments (piglit fs-discard-exit-2). */
   const struct lco_index tracked = ctx->program->saved_exec;
   const bool built =
      intrinsic->intrinsic == nir_intrinsic_terminate_if
         ? (lco_build_s_andn2_b32(&ctx->builder, exec, exec, kill_mask) !=
               NULL &&
            lco_build_s_andn2_b32(&ctx->builder, tracked, tracked,
                                  kill_mask) != NULL)
         : (lco_build_s_mov_imm_b32(&ctx->builder, exec, lco_constant(0)) !=
               NULL &&
            lco_build_s_mov_imm_b32(&ctx->builder, tracked,
                                    lco_constant(0)) != NULL);
   if (!built) {
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to update p0 for fragment terminate");
   }

   ctx->has_terminate = true;
   ctx->program->uses_discard = true;
   return LCO_SUCCESS;
}


static enum lco_status
lco_select_demote(struct lco_isel_context *ctx,
                  nir_intrinsic_instr *intrinsic, char *error,
                  size_t error_size)
{
   if (ctx->program->stage != MESA_SHADER_FRAGMENT ||
       !ctx->program->uses_wqm) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "demote requires the fragment exact/WQM mask model");
   }

   struct lco_index demote_mask = ctx->program->logical_exec;
   if (intrinsic->intrinsic == nir_intrinsic_demote_if) {
      struct lco_isel_value condition;
      if (!lco_get_ssa(ctx, intrinsic->src[0].ssa, &condition) ||
          condition.num_components != 1 || condition.bit_size != 1) {
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "demote_if requires a scalar boolean condition");
      }
      enum lco_status status = lco_bool_to_lane_mask(
         ctx, condition.components[0], &demote_mask, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      const struct lco_index active_condition =
         lco_temp(ctx->program, LCO_REG_LANE_MASK);
      if (!lco_build_s_and_b32(&ctx->builder, active_condition,
                               ctx->program->logical_exec, demote_mask)) {
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to scope demote_if to active lanes");
      }
      demote_mask = active_condition;
   }

   /* Keep p0 in WQM so demoted lanes continue helper computation.  The saved
    * exact mask is mutable wave state: each executed demote only removes its
    * currently active lanes, and the final export restores this reduced mask. */
   if (!lco_build_s_andn2_b32(&ctx->builder, ctx->program->saved_exec,
                              ctx->program->saved_exec, demote_mask)) {
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to update the fragment exact mask");
   }
   ctx->program->wqm_restored = false;
   ctx->has_demote = true;
   ctx->program->uses_discard = true;
   return LCO_SUCCESS;
}


static enum lco_status
lco_select_is_helper_invocation(struct lco_isel_context *ctx,
                                nir_intrinsic_instr *intrinsic, char *error,
                                size_t error_size)
{
   if (ctx->program->stage != MESA_SHADER_FRAGMENT ||
       !ctx->program->uses_wqm || intrinsic->def.num_components != 1 ||
       intrinsic->def.bit_size != 1) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "helper invocation requires a scalar fragment boolean");
   }

   const struct lco_index active =
      lco_temp(ctx->program, LCO_REG_LANE_MASK);
   const struct lco_index helper =
      lco_temp(ctx->program, LCO_REG_LANE_MASK);
   if (!lco_build_s_and_b32(&ctx->builder, active, ctx->program->logical_exec,
                            ctx->program->saved_exec) ||
       !lco_build_s_andn2_b32(
          &ctx->builder, helper,
          lco_fixed(LCO_REG_LANE_MASK, 0x7c), active)) {
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to materialize the fragment helper mask");
   }
   const struct lco_isel_value value = {
      .num_components = 1,
      .bit_size = 1,
      .components = {helper},
   };
   if (!lco_set_ssa(ctx, &intrinsic->def, value))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid helper-invocation SSA definition");
   return LCO_SUCCESS;
}


/* Workgroup-scope compute barrier: the vendor lowering fronts the first
 * workgroup barrier with one extra barrier word and closes the kernel with
 * a full-domain check (see the block comment in the body). */
static enum lco_status
lco_select_workgroup_barrier(struct lco_isel_context *ctx, mesa_scope scope,
                              char *error, size_t error_size)
{
   /*
    * R3-19: the vendor's own compute lowering fronts the FIRST
    * workgroup barrier of a kernel with one EXTRA barrier word,
    * preceded by a full-domain check, and closes the kernel with a
    * full-domain check - measured with the closed-source LLVM backend
    * on @llvm.lggpu.barrier() (n+1 barrier words for n calls,
    * verified for n = 0..3):
    *
    *    check k|vm|vs|sm(15)
    *    barrier                  <- the fronting word
    *    ... n barrier words ...
    *    check k|vm|vs|sm(15)     <- before the return
    *
    * LCO used to emit exactly one bare barrier word per OpControlBarrier.
    * The discriminated evidence for adopting the vendor shape: the
    * memory-model case family splits cleanly on this instruction -
    * the SCOPE_SUBGROUP variants (whose OpControlBarrier carries a
    * Subgroup execution scope, so they lower to the memory-only
    * check path and never execute the lane barrier) completed 4/4 on
    * hardware, while the SCOPE_WORKGROUP variants (identical
    * geometry, fills and descriptors; the only delta is the lane
    * barrier) fault with a garbage address under a KCD VMID or wedge
    * the CP silently.  Whether the fronting word is REQUIRED is the
    * ABI note's open question; matching the vendor's measured bytes
    * exactly is the conservative answer.
    */
   if (!ctx->workgroup_barrier_fronted) {
      if (!lco_build_check(&ctx->builder) ||
          !lco_build_barrier(&ctx->builder))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to front the workgroup barrier");
      ctx->workgroup_barrier_fronted = true;
   }
   if (!lco_build_barrier(&ctx->builder))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to emit a workgroup barrier");

   /*
    * K43: the lane barrier's own contract, documented above, is that it
    * orders WORKGROUP-visible accesses.  A control barrier also carries a
    * MEMORY scope, and when that scope reaches beyond the workgroup the
    * ordering it promises does too - and nothing in the lane barrier
    * provides it.  That obligation belongs to `check`, the full
    * execution-domain wait (mask 0xf = k|vm|vs|sm) this file already uses
    * for memory-only barriers and for subgroup barriers, so no new ISA
    * semantics are introduced here.
    *
    * The condition is deliberately narrow: NIR keeps the barrier's
    * memory_scope (nir_intrinsics.py), so a plain workgroup `barrier()`,
    * whose memory scope is Workgroup, still lowers to exactly the lane
    * barrier it lowered to before.  Only a barrier that claims a wider
    * memory scope gains the wait.
    *
    * Motivation, from the campaign: the family
    * memory_model.message_passing.core11...control_and_memory_barrier.
    * atomicwrite.* returned wrong values on hardware (five cases, "Test
    * failed on queue family 1"), and a control+memory barrier whose memory
    * scope crosses the workgroup is exactly what that family exercises.
    */
   /* The wait is emitted for EVERY compute control barrier, not only when
    * the memory scope crosses the workgroup.
    *
    * R3-19 records the vendor's own shape as `check k|vm|vs|sm` in front
    * of a workgroup barrier - the full-domain wait regardless of scope -
    * so the narrower K43 condition above was the deviation.  Measured
    * (round 1387): with the wait only for wider scopes,
    *   ...control_and_memory_barrier.atomicwrite.workgroup.
    *      payload_local.buffer.guard_nonlocal.buffer.comp
    * failed deterministically; emitting it for the plain workgroup scope
    * too turns that case green and moves core11 from 122 Pass / 5 Fail to
    * 123 Pass / 4 Fail with no new failures (32 NotSupported unchanged).
    * The four remaining image-payload failures are unaffected. */
   if (!lco_build_check(&ctx->builder))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to emit a cross-scope barrier memory wait");
   return LCO_SUCCESS;
}

static enum lco_status
lco_select_barrier(struct lco_isel_context *ctx,
                   nir_intrinsic_instr *intrinsic, char *error,
                   size_t error_size)
{
   const mesa_scope scope = nir_intrinsic_execution_scope(intrinsic);

   /* Two different instructions share this intrinsic.
    *
    * A workgroup-scope barrier (GLSL barrier(), SPIR-V OpControlBarrier with a
    * Workgroup execution scope) synchronizes the participating lanes of the
    * workgroup and orders workgroup-visible accesses across it.  That is
    * LG200's fixed barrier instruction, not a memory wait, so it is legal in
    * compute and must not be modeled as check.
    *
    * Everything else reaching here is a memory-only barrier, which LG200
    * closes with check ("applies the encoded execution-domain check to
    * pending K, VM, VS, and shared-memory work"). */
   if (scope == SCOPE_WORKGROUP && ctx->program->stage == MESA_SHADER_COMPUTE) {
      return lco_select_workgroup_barrier(ctx, scope, error, error_size);
   }

   /* A memory-only barrier is a full execution-domain wait, and that is exactly
    * what the one reviewed check form encodes: its fields are X0_1=1, M_VM1=1,
    * X1_2=3, i.e. domain mask 0xf = k|vm|vs|sm.  The vendor emits the same 0xf
    * around a workgroup barrier.  So check is a superset of every memory mode
    * and no mode needs excluding on encoding grounds; the earlier
    * fragment/SSBO+global restriction reflected review coverage, not what the
    * instruction can express.
    *
    * A non-NONE execution scope still means a subgroup-scope barrier, which is
    * a different collective and stays refused. */
   /* A SUBGROUP-scoped EXECUTION barrier (`subgroupBarrier`) has no hardware
    * form: u-l-i-g documents `barrier` as fixed-scope (it "synchronizes the
    * participating lanes of the workgroup") and the encoding has no scope
    * operand, so there is nothing to encode a subgroup scope into.
    *
    * It is still lowerable, for a reason specific to SIMT: a subgroup is one
    * wave, and the lanes of a wave execute the same instruction in lockstep.
    * Execution synchronisation within a subgroup is therefore already
    * guaranteed by the machine, and the only remaining obligation the barrier
    * carries is ordering memory - which is exactly what `check` does (domain
    * mask 0xf = k|vm|vs|sm), and what the subgroup MEMORY barriers below
    * already rely on (their cases pass).
    *
    * The caveat is deliberate: Vulkan requires subgroup operations to be in
    * uniform control flow within the subgroup, so the lockstep argument holds
    * for conforming shaders.  A shader that reached this barrier with part of
    * its subgroup masked off would not be synchronised by `check`, but such a
    * shader is already outside the contract.  Measured: this is what unblocks
    * dEQP-VK.subgroups.basic.compute.subgroupbarrier, which failed to COMPILE
    * before (see TODO.md). */
   if (scope == SCOPE_SUBGROUP && ctx->program->stage == MESA_SHADER_COMPUTE) {
      if (!lco_build_check(&ctx->builder))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to emit a subgroup barrier memory wait");
      return LCO_SUCCESS;
   }

   if (scope != SCOPE_NONE) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "only workgroup, subgroup and memory-only barriers are closed on LG200");
   }
   if (!lco_build_check(&ctx->builder))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to emit a memory wait");
   return LCO_SUCCESS;
}


static enum lco_status
lco_select_read_first_invocation(struct lco_isel_context *ctx,
                                 nir_intrinsic_instr *intrinsic, char *error,
                                 size_t error_size)
{
   struct lco_isel_value source;
   const unsigned components = intrinsic->def.num_components;
   const unsigned bit_size = intrinsic->def.bit_size;
   const unsigned slots = bit_size == 64 ? 2 : 1;
   if (!components || components * slots > LCO_ISEL_MAX_COMPONENTS ||
       (bit_size != 1 && bit_size != 8 && bit_size != 16 &&
        bit_size != 32 && bit_size != 64) ||
       !lco_get_ssa(ctx, intrinsic->src[0].ssa, &source) ||
       source.num_components != components || source.bit_size != bit_size) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "read_first_invocation requires a mapped boolean or 8/16/32/64-bit value within four dword slots");
   }

   struct lco_isel_value result = {
      .num_components = components,
      .bit_size = bit_size,
   };
   for (unsigned i = 0; i < components * slots; ++i) {
      const struct lco_index src = source.components[i];
      if (src.kind == LCO_INDEX_CONSTANT || lco_is_sgpr_value(src)) {
         result.components[i] = src;
         continue;
      }
      if (!lco_is_vgpr_value(src)) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "read_first_invocation source must be a VGPR, SGPR, or constant");
      }
      result.components[i] = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_v_firstv2s_b32(&ctx->builder, result.components[i], src)) {
         const enum lco_status status =
            ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
               ? LCO_ERROR_OUT_OF_MEMORY
               : LCO_ERROR_INVALID_IR;
         return lco_isel_error(error, error_size, status,
                               "failed to build read_first_invocation");
      }
   }

   if (!lco_set_ssa(ctx, &intrinsic->def, result)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid read_first_invocation SSA definition");
   }
   return LCO_SUCCESS;
}


/* @first_invocation is the subgroup invocation id of the FIRST ACTIVE lane -
 * a uniform value, and a different intrinsic from read_first_invocation, which
 * reads the first active lane's value of a supplied operand.  The same
 * hardware primitive serves both: u-l-i-g documents v_firstv2s_b32 as
 * "Copies the 32-bit value of the first active lane to a scalar register", so
 * applying it to the per-lane invocation id yields exactly this.
 *
 * It is reached through the reference elect lowering
 * (nir_lower_subgroups.c:1331): @elect becomes
 * ieq(@load_subgroup_invocation, @first_invocation).
 *
 * CAVEAT, same as the id: u-l-i-g''s carrier cannot stage lane position, so the
 * instruction page fixes the semantics but not the per-lane behaviour - that
 * still has to be confirmed on hardware before anything is advertised. */
static enum lco_status
lco_select_first_invocation(struct lco_isel_context *ctx,
                            nir_intrinsic_instr *intrinsic, char *error,
                            size_t error_size)
{
   if ((ctx->program->stage != MESA_SHADER_FRAGMENT &&
        ctx->program->stage != MESA_SHADER_COMPUTE) ||
       intrinsic->def.num_components != 1 || intrinsic->def.bit_size != 32) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "first_invocation is only closed for a 32-bit fragment or compute "
         "result");
   }

   /* The lane id is per-lane, so it must live in a VGPR before the first-lane
    * read can collapse it to a uniform scalar. */
   const struct lco_index lane = lco_temp(ctx->program, LCO_REG_VGPR);
   const struct lco_index first = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_v_threadid_u32(&ctx->builder, lane) ||
       !lco_build_v_firstv2s_b32(&ctx->builder, first, lane) ||
       !lco_build_check(&ctx->builder)) {
      return lco_isel_error(
         error, error_size,
         ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
            ? LCO_ERROR_OUT_OF_MEMORY : LCO_ERROR_INVALID_IR,
         "failed to build first_invocation");
   }

   const struct lco_isel_value value = {
      .num_components = 1,
      .bit_size = 32,
      .components = {first},
   };
   if (!lco_set_ssa(ctx, &intrinsic->def, value))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid first_invocation SSA definition");
   return LCO_SUCCESS;
}

static enum lco_status
lco_select_load_subgroup_invocation(struct lco_isel_context *ctx,
                                    nir_intrinsic_instr *intrinsic,
                                    char *error, size_t error_size)
{
   /* v_threadid_u32 writes "each lane's unsigned thread identifier, its
    * position within the wave" (u-l-i-g), which is exactly the subgroup
    * invocation id, and it needs no stage-specific state.  Compute was added
    * once the wave size was measured: LCO_ABI_WAVE_SIZE is 32, and a lane-mask
    * register is 32 bits, so a subgroup is one lane-mask register wide.
    *
    * CAVEAT: u-l-i-g's carrier cannot stage lane position - its
    * v_threadid_u32 oracle is literally "dst[0] = 0u" - so the instruction page
    * fixes the semantics but not the per-lane behaviour this driver depends on.
    * Per AGENTS.md 7 that has to be confirmed on hardware through the CTS
    * subgroup tests before the capability is advertised. */
   if ((ctx->program->stage != MESA_SHADER_FRAGMENT &&
        ctx->program->stage != MESA_SHADER_COMPUTE) ||
       intrinsic->def.num_components != 1 || intrinsic->def.bit_size != 32) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "subgroup invocation id is only closed for a 32-bit fragment or "
         "compute result");
   }

   const struct lco_isel_value result = {
      .num_components = 1,
      .bit_size = 32,
      .components = {lco_temp(ctx->program, LCO_REG_VGPR)},
   };
   if (!lco_build_v_threadid_u32(&ctx->builder, result.components[0]) ||
       !lco_build_check(&ctx->builder)) {
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to build subgroup invocation id");
   }
   if (!lco_set_ssa(ctx, &intrinsic->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid subgroup invocation SSA definition");
   return LCO_SUCCESS;
}


static enum lco_status
lco_select_shuffle_lane(struct lco_isel_context *ctx,
                        nir_intrinsic_instr *intrinsic,
                        struct lco_isel_value invocation, char *error,
                        size_t error_size)
{
   struct lco_isel_value source;
   const unsigned components = intrinsic->def.num_components;
   const unsigned bit_size = intrinsic->def.bit_size;
   const unsigned slots = bit_size == 64 ? 2 : 1;
   if (!components || components * slots > LCO_ISEL_MAX_COMPONENTS ||
       (bit_size != 8 && bit_size != 16 && bit_size != 32 && bit_size != 64) ||
       !lco_get_ssa(ctx, intrinsic->src[0].ssa, &source) ||
       source.num_components != components || source.bit_size != bit_size ||
       invocation.num_components != 1 || invocation.bit_size != 32) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "shuffle requires an 8/16/32/64-bit value and one 32-bit lane index");
   }

   bool needs_permute = false;
   for (unsigned i = 0; i < components * slots; ++i)
      needs_permute |= lco_is_vgpr_value(source.components[i]);

   /* lane << 2 does not depend on the shuffle site, but it was recomputed for
    * every one of them: null_a lowers to 960 permutations and that alone is
    * ~960 of its 8338 instructions against the 8191 limit, so op_constant_null
    * could not be built.  Reuse the value while the lane SSA is the same. */
   struct lco_index byte_address = {0};
   if (needs_permute) {
      const struct lco_index lane_index = invocation.components[0];
      if (ctx->shuffle_addr_valid &&
          ctx->shuffle_addr_lane == lane_index.value) {
         byte_address = ctx->shuffle_byte_addr;
      } else {
         struct lco_index lane;
         enum lco_status status = lco_materialize_vgpr(
            ctx, lane_index, &lane, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         byte_address = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_sll_b32(&ctx->builder, byte_address, lane,
                                  lco_constant(2))) {
            return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to build permutation byte address");
         }
         ctx->shuffle_byte_addr = byte_address;
         ctx->shuffle_addr_lane = lane_index.value;
         ctx->shuffle_addr_valid = true;
      }
   }

   struct lco_isel_value result = {
      .num_components = components,
      .bit_size = bit_size,
   };
   for (unsigned i = 0; i < components * slots; ++i) {
      const struct lco_index src = source.components[i];
      if (src.kind == LCO_INDEX_CONSTANT || lco_is_sgpr_value(src)) {
         result.components[i] = src;
         continue;
      }
      if (!lco_is_vgpr_value(src)) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "shuffle source must be a VGPR, SGPR, or constant");
      }
      result.components[i] = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_bperm_sm_b32(&ctx->builder, result.components[i], src,
                                    byte_address) ||
          !lco_build_check(&ctx->builder)) {
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to build subgroup permutation gather");
      }
   }

   if (!lco_set_ssa(ctx, &intrinsic->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid shuffle SSA definition");
   return LCO_SUCCESS;
}

static enum lco_status
lco_select_read_invocation(struct lco_isel_context *ctx,
                           nir_intrinsic_instr *intrinsic, char *error,
                           size_t error_size)
{
   struct lco_isel_value invocation;
   if ((ctx->program->stage != MESA_SHADER_FRAGMENT &&
        ctx->program->stage != MESA_SHADER_COMPUTE) ||
       !lco_get_ssa(ctx, intrinsic->src[1].ssa, &invocation) ||
       invocation.num_components != 1 || invocation.bit_size != 32) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "read_invocation requires a fragment or compute value and one 32-bit lane index");
   }
   return lco_select_shuffle_lane(ctx, intrinsic, invocation, error,
                                  error_size);
}

static enum lco_status
lco_select_shuffle_xor(struct lco_isel_context *ctx,
                       nir_intrinsic_instr *intrinsic, char *error,
                       size_t error_size)
{
   struct lco_isel_value delta;
   if ((ctx->program->stage != MESA_SHADER_FRAGMENT &&
        ctx->program->stage != MESA_SHADER_COMPUTE) ||
       !lco_get_ssa(ctx, intrinsic->src[1].ssa, &delta) ||
       delta.num_components != 1 || delta.bit_size != 32) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "shuffle_xor requires a fragment or compute value and one 32-bit mask");
   }
   struct lco_index lane_id = lco_temp(ctx->program, LCO_REG_VGPR);
   struct lco_index lane = lco_temp(ctx->program, LCO_REG_VGPR);
   struct lco_index delta_vgpr = lco_temp(ctx->program, LCO_REG_VGPR);
   enum lco_status status = lco_materialize_vgpr(
      ctx, delta.components[0], &delta_vgpr, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   if (!lco_build_v_threadid_u32(&ctx->builder, lane_id) ||
       !lco_build_v_xor_b32(&ctx->builder, lane, lane_id, delta_vgpr)) {
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to build shuffle_xor lane");
   }
   const struct lco_isel_value invocation = {
      .num_components = 1,
      .bit_size = 32,
      .components = {lane},
   };
   return lco_select_shuffle_lane(ctx, intrinsic, invocation, error,
                                  error_size);
}

/*
 * @ballot builds a 32-bit lane mask whose bit i is lane i's predicate.  The
 * hardware writes that mask directly: a v_cmp whose destination is an SGPR
 * stores the 32-bit lane mask.  The vendor backend encodes it exactly that
 * way - "v_cmp.ne.i32 p0, s6, zero, v0" with RD8 = 6 = s6 and p0 the block
 * exec mask - which is the reference for this selector.
 *
 * This replaced a shuffle-xor butterfly, which was measured to disagree
 * across lanes on a non-power-of-two partial wave (local_size_x = 9 gave
 * {0x101, 0x1ff} instead of a uniform 0x1ff; 31 gave five different values),
 * because inactive lanes keep stale registers and the OR does not converge.
 * The native compare only sets bits for active lanes, so it is exact for
 * every wave shape. */
static enum lco_status
lco_select_ballot(struct lco_isel_context *ctx,
                  nir_intrinsic_instr *intrinsic, char *error,
                  size_t error_size)
{
   if (ctx->program->stage != MESA_SHADER_COMPUTE &&
       ctx->program->stage != MESA_SHADER_FRAGMENT) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "ballot is only closed for the compute and fragment stages");
   }
   if (intrinsic->def.bit_size != 32 ||
       intrinsic->def.num_components == 0 ||
       intrinsic->def.num_components > 4) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "ballot requires a 32-bit result of one to four components");
   }
   struct lco_isel_value predicate;
   if (!lco_get_ssa(ctx, intrinsic->src[0].ssa, &predicate) ||
       predicate.bit_size != 1 || predicate.num_components == 0 ||
       (predicate.num_components != 1 &&
        predicate.num_components != intrinsic->def.num_components)) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "ballot requires a one-bit predicate");
   }

   struct lco_isel_value result = {
      .num_components = intrinsic->def.num_components,
      .bit_size = 32,
   };
   if (predicate.num_components == 1) {
      /* One predicate, one native compare; a wider result (the 128-bit
       * uvec4 ballot) carries the wave's 32 lanes in word 0 and zeros
       * beyond it. */
      struct lco_index predicate_vgpr;
      enum lco_status status = lco_bool_operand_to_vgpr(
         ctx, predicate.components[0], &predicate_vgpr, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      const struct lco_index mask = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_v_cmp_lg_i32(&ctx->builder, mask, predicate_vgpr,
                                  lco_constant(0)) ||
          !lco_build_check(&ctx->builder)) {
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to build the native ballot");
      }
      result.components[0] = mask;
      for (unsigned i = 1; i < result.num_components; ++i)
         result.components[i] = lco_constant(0);
   } else {
      /* A vector boolean reduce (@subgroupOr over a bvecN) arrives as an
       * N-component predicate and an N-component mask. */
      for (unsigned i = 0; i < result.num_components; ++i) {
         struct lco_index predicate_vgpr;
         enum lco_status status = lco_bool_operand_to_vgpr(
            ctx, predicate.components[i], &predicate_vgpr, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         const struct lco_index mask = lco_temp(ctx->program, LCO_REG_SGPR);
         if (!lco_build_v_cmp_lg_i32(&ctx->builder, mask, predicate_vgpr,
                                     lco_constant(0)) ||
             !lco_build_check(&ctx->builder)) {
            return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to build the native ballot");
         }
         result.components[i] = mask;
      }
   }
   if (!lco_set_ssa(ctx, &intrinsic->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid ballot SSA definition");
   return LCO_SUCCESS;
}



static enum lco_status
lco_select_intrinsic(struct lco_isel_context *ctx,
                     nir_intrinsic_instr *intrinsic, char *error,
                     size_t error_size)
{
   switch (intrinsic->intrinsic) {
   case nir_intrinsic_load_vertex_id:
      return lco_select_load_vertex_id(ctx, intrinsic, error, error_size);
   case nir_intrinsic_load_instance_id:
      return lco_select_load_instance_id(ctx, intrinsic, error, error_size);
   case nir_intrinsic_load_base_instance:
      return lco_select_load_base_instance(ctx, intrinsic, error, error_size);
   case nir_intrinsic_load_base_vertex:
   case nir_intrinsic_load_first_vertex:
      return lco_select_load_base_vertex(ctx, intrinsic, error, error_size);
   case nir_intrinsic_load_draw_id:
      return lco_select_load_draw_id(ctx, intrinsic, error, error_size);
   case nir_intrinsic_load_view_index:
      return lco_select_load_view_index(ctx, intrinsic, error, error_size);
   case nir_intrinsic_load_layer_id:
      return lco_select_load_layer_id(ctx, intrinsic, error, error_size);
   case nir_intrinsic_load_workgroup_id:
      return lco_select_load_workgroup_id(ctx, intrinsic, error, error_size);
   case nir_intrinsic_load_local_invocation_id:
      return lco_select_load_local_invocation_id(ctx, intrinsic, error,
                                                 error_size);
   case nir_intrinsic_load_num_workgroups:
      return lco_select_load_num_workgroups(ctx, intrinsic, error, error_size);
   case nir_intrinsic_load_workgroup_size:
      return lco_select_load_workgroup_size(ctx, intrinsic, error, error_size);
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_per_vertex_input:
      return lco_select_load_input(ctx, intrinsic, error, error_size);
   case nir_intrinsic_load_front_face:
      /* gl_FrontFacing reaches NIR as the load_front_face system value, not
       * as a load_input of VARYING_SLOT_FACE.  Both spellings share the one
       * reviewed carrier (fs_config0.in_enable bit 0x1000, read out of the
       * fragment-input window), so route them to the same selector. */
      return lco_select_fragment_front_face(ctx, intrinsic, error,
                                            error_size);
   case nir_intrinsic_load_ubo:
      return lco_select_load_ubo(ctx, intrinsic, error, error_size);
   case nir_intrinsic_load_ubo_vec4:
      return lco_select_load_ubo_vec4(ctx, intrinsic, error, error_size);
   case nir_intrinsic_load_push_constant:
      return lco_select_load_push_constant(ctx, intrinsic, error, error_size);
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
      {
         const enum lco_status status =
            lco_select_ssbo_atomic_exact(ctx, intrinsic, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         if (!lco_emit_memory_order_check(ctx, intrinsic))
            return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to emit the memory-order check");
         return LCO_SUCCESS;
      }
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
      {
         const enum lco_status status =
            lco_select_shared_atomic(ctx, intrinsic, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         if (!lco_emit_memory_order_check(ctx, intrinsic))
            return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to emit the memory-order check");
         return LCO_SUCCESS;
      }
   case nir_intrinsic_load_shared:
      return lco_select_load_shared(ctx, intrinsic, error, error_size);
   case nir_intrinsic_store_shared:
      return lco_select_store_shared(ctx, intrinsic, error, error_size);
   case nir_intrinsic_load_ssbo:
      {
         const enum lco_status status =
            lco_select_load_ssbo(ctx, intrinsic, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         if (!lco_emit_coherent_check(ctx, intrinsic))
            return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to emit the coherent access check");
         return LCO_SUCCESS;
      }
   case nir_intrinsic_store_ssbo:
      {
         const enum lco_status status =
            lco_select_store_ssbo_exact(ctx, intrinsic, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         if (!lco_emit_coherent_check(ctx, intrinsic))
            return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to emit the coherent access check");
         return LCO_SUCCESS;
      }
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_global_atomic_swap:
      {
         const enum lco_status status =
            lco_select_global_atomic(ctx, intrinsic, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         if (!lco_emit_memory_order_check(ctx, intrinsic))
            return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to emit the memory-order check");
         return LCO_SUCCESS;
      }
   case nir_intrinsic_load_global:
      {
         const enum lco_status status =
            lco_select_load_global(ctx, intrinsic, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         if (!lco_emit_coherent_check(ctx, intrinsic))
            return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to emit the coherent access check");
         return LCO_SUCCESS;
      }
   case nir_intrinsic_store_global:
      {
         const enum lco_status status =
            lco_select_store_global(ctx, intrinsic, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         if (!lco_emit_coherent_check(ctx, intrinsic))
            return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to emit the coherent access check");
         return LCO_SUCCESS;
      }
   case nir_intrinsic_get_ubo_size:
      return lco_select_get_buffer_size(ctx, intrinsic, false, error,
                                        error_size);
   case nir_intrinsic_get_ssbo_size:
      return lco_select_get_buffer_size(ctx, intrinsic, true, error,
                                        error_size);
   case nir_intrinsic_barrier:
      return lco_select_barrier(ctx, intrinsic, error, error_size);
   case nir_intrinsic_first_invocation:
      return lco_select_first_invocation(ctx, intrinsic, error, error_size);
   case nir_intrinsic_read_first_invocation:
      return lco_select_read_first_invocation(ctx, intrinsic, error,
                                              error_size);
   case nir_intrinsic_load_subgroup_invocation:
      return lco_select_load_subgroup_invocation(ctx, intrinsic, error,
                                                 error_size);
   /* The wave size is a device constant (LCO_ABI_WAVE_SIZE), and the mask
    * variables are pure per-lane bit arithmetic on the invocation id, so both
    * are closed for compute as well as fragment. */
   case nir_intrinsic_load_subgroup_size:
      return lco_select_load_subgroup_size(ctx, intrinsic, error, error_size);
   case nir_intrinsic_load_subgroup_eq_mask:
   case nir_intrinsic_load_subgroup_ge_mask:
   case nir_intrinsic_load_subgroup_gt_mask:
   case nir_intrinsic_load_subgroup_le_mask:
   case nir_intrinsic_load_subgroup_lt_mask:
      return lco_select_load_subgroup_mask(ctx, intrinsic, error, error_size);
   case nir_intrinsic_read_invocation:
   case nir_intrinsic_shuffle:
      return lco_select_read_invocation(ctx, intrinsic, error, error_size);
   case nir_intrinsic_shuffle_xor:
      return lco_select_shuffle_xor(ctx, intrinsic, error, error_size);
   case nir_intrinsic_ballot:
   case nir_intrinsic_ballot_relaxed:
      return lco_select_ballot(ctx, intrinsic, error, error_size);
   case nir_intrinsic_load_color0_amd:
      return lco_select_load_color0(ctx, intrinsic, error, error_size);
   case nir_intrinsic_load_frag_coord:
      return lco_select_load_frag_coord(ctx, intrinsic, error, error_size);
   case nir_intrinsic_load_sample_id:
      return lco_select_load_sample_id(ctx, intrinsic, error, error_size);
   case nir_intrinsic_load_sample_mask_in:
      return lco_select_load_sample_mask(ctx, intrinsic, error, error_size);
   case nir_intrinsic_load_barycentric_pixel:
   case nir_intrinsic_load_barycentric_centroid:
      return lco_select_barycentric_pixel(ctx, intrinsic, error, error_size);
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddy_coarse:
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddy_fine:
      return lco_select_derivative(ctx, intrinsic, error, error_size);
   case nir_intrinsic_load_interpolated_input:
      return lco_select_interpolated_input(ctx, intrinsic, error, error_size);
   case nir_intrinsic_store_output:
      return lco_select_store_output(ctx, intrinsic, error, error_size);
   case nir_intrinsic_emit_vertex:
   case nir_intrinsic_emit_vertex_with_counter:
      return lco_select_gs_emit_vertex(ctx, intrinsic, error, error_size);
   case nir_intrinsic_end_primitive:
   case nir_intrinsic_end_primitive_with_counter:
      return lco_select_gs_end_primitive(ctx, error, error_size);
   case nir_intrinsic_load_primitive_id: {
      if (intrinsic->def.num_components != 1 ||
          intrinsic->def.bit_size != 32)
         break;
      if (ctx->program->stage == MESA_SHADER_FRAGMENT) {
         /* gl_PrimitiveID in the fragment stage: the geometry stage
          * exports the value into the flat varying plane, the fragment
          * stage reads that window with a plain interp_mov. */
         struct lco_index fragment_id;
         enum lco_status fragment_status = lco_select_fragment_primitive_id(
            ctx, &fragment_id, error, error_size);
         if (fragment_status != LCO_SUCCESS)
            return fragment_status;
         const struct lco_isel_value primitive_id = {
            .num_components = 1,
            .bit_size = 32,
            .components = {fragment_id},
         };
         ctx->program->uses_primitive_id = true;
         if (!lco_set_ssa(ctx, &intrinsic->def, primitive_id))
            return lco_isel_error(error, error_size,
                                  LCO_ERROR_INVALID_IR,
                                  "invalid primitive-id definition");
         return LCO_SUCCESS;
      }
      if (ctx->program->stage != MESA_SHADER_GEOMETRY)
         break;
      struct lco_index primitive_id_value;
      enum lco_status primitive_status = lco_get_gs_primitive_id(
         ctx, &primitive_id_value, true, error, error_size);
      if (primitive_status != LCO_SUCCESS)
         return primitive_status;
      const struct lco_isel_value primitive_id = {
         .num_components = 1,
         .bit_size = 32,
         .components = {primitive_id_value},
      };
      ctx->program->uses_primitive_id = true;
      if (!lco_set_ssa(ctx, &intrinsic->def, primitive_id))
         return lco_isel_error(error, error_size,
                               LCO_ERROR_INVALID_IR,
                               "invalid primitive-id definition");
      return LCO_SUCCESS;
   }
   case nir_intrinsic_load_invocation_id: {
      if (ctx->program->stage != MESA_SHADER_GEOMETRY ||
          intrinsic->def.num_components != 1 ||
          intrinsic->def.bit_size != 32)
         break;
      /* Without the diagnostic capture the shader runs as one hardware
       * invocation (software unrolling rewrites invocations > 1), so the
       * id is zero. */
      struct lco_index invocation_value =
         ctx->gs_invocation_id_valid ? ctx->gs_invocation_id
                                     : lco_constant(0);
      const struct lco_isel_value invocation_id = {
         .num_components = 1,
         .bit_size = 32,
         .components = {invocation_value},
      };
      if (!lco_set_ssa(ctx, &intrinsic->def, invocation_id))
         return lco_isel_error(error, error_size,
                               LCO_ERROR_INVALID_IR,
                               "invalid invocation-id definition");
      return LCO_SUCCESS;
   }
   case nir_intrinsic_terminate:
   case nir_intrinsic_terminate_if:
      return lco_select_terminate(ctx, intrinsic, error, error_size);
   case nir_intrinsic_demote:
   case nir_intrinsic_demote_if:
      return lco_select_demote(ctx, intrinsic, error, error_size);
   case nir_intrinsic_is_helper_invocation:
   case nir_intrinsic_load_helper_invocation:
      return lco_select_is_helper_invocation(ctx, intrinsic, error,
                                             error_size);
   default:
      if (error && error_size) {
         snprintf(error, error_size, "NIR intrinsic %s is not implemented",
                  nir_intrinsic_infos[intrinsic->intrinsic].name);
      }
      return LCO_ERROR_UNSUPPORTED;
   }
   return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                         "NIR intrinsic is not supported in this stage");
}


static enum lco_status
lco_select_instruction(struct lco_isel_context *ctx, nir_instr *instr,
                       char *error, size_t error_size)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
      return lco_select_load_const(ctx, nir_instr_as_load_const(instr), error,
                                   error_size);
   case nir_instr_type_undef:
      return lco_select_undef(ctx, nir_instr_as_undef(instr), error,
                              error_size);
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_mov ||
          ((alu->op == nir_op_b2i1 || alu->op == nir_op_b2b1) &&
           alu->src[0].src.ssa->bit_size == alu->def.bit_size))
         return lco_select_mov(ctx, alu, error, error_size);
      if (alu->op == nir_op_vec2 || alu->op == nir_op_vec3 ||
          alu->op == nir_op_vec4)
         return lco_select_vec(ctx, alu, error, error_size);
      switch (alu->op) {
      case nir_op_i2i8:
      case nir_op_i2i16:
      case nir_op_i2i32:
      case nir_op_i2i64:
      case nir_op_u2u8:
      case nir_op_u2u16:
      case nir_op_u2u32:
      case nir_op_u2u64:
         return lco_select_integer_conversion(ctx, alu, error, error_size);
      case nir_op_pack_64_2x32:
      case nir_op_unpack_64_2x32_split_x:
      case nir_op_unpack_64_2x32_split_y:
         return lco_select_64_pack_unpack(ctx, alu, error, error_size);
      case nir_op_frcp:
      case nir_op_frsq:
      case nir_op_fsqrt:
      case nir_op_flog2:
      case nir_op_fexp2:
      case nir_op_fceil:
      case nir_op_ffloor:
      case nir_op_ffract:
      case nir_op_fround_even:
      case nir_op_ftrunc:
      case nir_op_fsin_normalized_2_pi:
      case nir_op_fcos_normalized_2_pi:
      case nir_op_fneg:
      case nir_op_fabs:
      case nir_op_iabs:
      case nir_op_bit_count:
      case nir_op_bitfield_reverse:
      case nir_op_ineg:
      case nir_op_inot:
      case nir_op_i2f32:
      case nir_op_u2f32:
      case nir_op_f2i32:
      case nir_op_f2u32:
      case nir_op_f2f16:
      case nir_op_f2f16_rtne:
      case nir_op_f2f16_rtz:
      case nir_op_f2f16_rd:
      case nir_op_f2f16_ru:
      case nir_op_f2f32:
      case nir_op_f2f64:
      case nir_op_i2f64:
      case nir_op_u2f64:
      case nir_op_frexp_sig:
      case nir_op_frexp_exp:
      case nir_op_fisnormal:
      case nir_op_fisfinite:
      case nir_op_find_lsb:
      case nir_op_uclz:
         return lco_select_unary_alu(ctx, alu, error, error_size);
      case nir_op_ffma:
      case nir_op_ffma_weak:
      case nir_op_imad:
      case nir_op_umad24:
      case nir_op_ibfe:
      case nir_op_ubfe:
      case nir_op_bfi:
      case nir_op_bitfield_select:
      case nir_op_sdot_4x8_iadd:
      case nir_op_udot_4x8_uadd:
      case nir_op_sudot_4x8_iadd:
         return lco_select_ternary_alu(ctx, alu, error, error_size);
      case nir_op_b2f32:
      case nir_op_b2i32:
      case nir_op_b2b32:
         return lco_select_bool_to_32(ctx, alu, error, error_size);
      case nir_op_b2f16:
         return lco_select_bool_to_16(ctx, alu, error, error_size);
      case nir_op_b2f64:
         /* b2f64(x) == f2f64(b2f32(x)) with 0/1.0f as the f32 intermediates,
          * which is exactly what the SPIR-V/GLSL path needs for a bool used as
          * a double.  Lowering it here rather than depending on a NIR pass
          * keeps the 0/1.0f selection on the reviewed b2f32 path and the
          * widening on the reviewed v_fcvt_f64_f32 - no new encoding. */
         return lco_select_bool_to_f64(ctx, alu, error, error_size);
      case nir_op_b2i1:
      case nir_op_b2b1:
         return lco_select_bool_to_1(ctx, alu, error, error_size);
      case nir_op_fadd:
      case nir_op_fsub:
      case nir_op_fmul:
      case nir_op_fmin:
      case nir_op_fmax: {
         bool clamp_matched = false;
         enum lco_status clamp_status =
            lco_try_select_clamp(ctx, alu, &clamp_matched, error, error_size);
         if (clamp_status != LCO_SUCCESS)
            return clamp_status;
         if (clamp_matched)
            return LCO_SUCCESS;
         return lco_select_binary_alu(ctx, alu, error, error_size);
      }
      /* The raw min/max forms are the hardware instruction; they cannot be a
       * clamp (that is a min_num/max_num fusion) and take no correction. */
      case nir_op_fmin_raw_pco:
      case nir_op_fmax_raw_pco:
         return lco_select_binary_alu(ctx, alu, error, error_size);
      case nir_op_fcopysign_pco:
      case nir_op_iadd:
      case nir_op_isub:
      case nir_op_imul:
      case nir_op_imul24:
      case nir_op_imul24_relaxed:
      case nir_op_umul24:
      case nir_op_umul24_relaxed:
      case nir_op_imul_high:
      case nir_op_umul_high:
      case nir_op_imin:
      case nir_op_umin:
      case nir_op_imax:
      case nir_op_umax:
      case nir_op_iand:
      case nir_op_ior:
      case nir_op_ixor:
      case nir_op_bfm:
      case nir_op_ishl:
      case nir_op_ishr:
      case nir_op_ushr:
      case nir_op_urol:
      case nir_op_uror:
      case nir_op_ldexp:
      case nir_op_pack_half_2x16_rtz_split:
      case nir_op_pack_64_2x32_split:
         return lco_select_binary_alu(ctx, alu, error, error_size);
      case nir_op_pack_sint_2x16:
      case nir_op_pack_uint_2x16:
      case nir_op_pack_32_2x16:
         return lco_select_pack_2x16(ctx, alu, error, error_size);
      case nir_op_unpack_half_2x16:
         return lco_select_unpack_half_2x16(ctx, alu, error, error_size);
      case nir_op_unpack_unorm_4x8:
         return lco_select_unpack_unorm_4x8(ctx, alu, error, error_size);
      case nir_op_pack_uvec2_to_uint:
      case nir_op_pack_uvec4_to_uint:
         return lco_select_pack_uvec_to_uint(ctx, alu, error, error_size);
      case nir_op_ieq:
      case nir_op_ine:
      case nir_op_ilt:
      case nir_op_ige:
      case nir_op_ult:
      case nir_op_uge:
      case nir_op_feq:
      case nir_op_flt:
      case nir_op_fge:
      case nir_op_fneu:
      case nir_op_fneo:
      case nir_op_fequ:
      case nir_op_fgeu:
      case nir_op_fltu:
      case nir_op_ford:
      case nir_op_funord:
         return lco_select_compare(ctx, alu, error, error_size);
      case nir_op_bcsel:
         return lco_select_bcsel(ctx, alu, error, error_size);
      default:
         break;
      }
      if (error && error_size) {
         snprintf(error, error_size, "NIR ALU %s is not implemented",
                  nir_op_infos[alu->op].name);
      }
      return LCO_ERROR_UNSUPPORTED;
   }
   case nir_instr_type_intrinsic: {
      return lco_select_intrinsic(ctx, nir_instr_as_intrinsic(instr), error,
                                  error_size);
   }
   case nir_instr_type_tex:
      return lco_select_texture(ctx, nir_instr_as_tex(instr), error,
                                error_size);
   default:
      if (error && error_size) {
         snprintf(error, error_size,
                  "NIR instruction type %u is not implemented", instr->type);
      }
      return LCO_ERROR_UNSUPPORTED;
   }
}


enum lco_status
lco_emit_shader_export(struct lco_isel_context *ctx, char *error,
                       size_t error_size)
{
   const bool null_fragment_export =
      ctx->program->stage == MESA_SHADER_FRAGMENT && ctx->options &&
      ctx->options->target.null_fragment_export;
   if (!ctx->output_written && !null_fragment_export)
      return LCO_SUCCESS;
   if (null_fragment_export) {
      enum lco_status status = lco_restore_wqm(ctx, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      ctx->program->export_channels = 1;
      ctx->program->fragment_output_slots = 0;
   }
   if (ctx->program->stage == MESA_SHADER_VERTEX) {
      if (ctx->options && ctx->options->target.geometry_pipeline) {
         /* The GS fusion consumes the DS ring directly: size the SIO0
          * window like the closed producer and omit the VS export. */
         ctx->program->export_channels = ctx->vertex_geometry_channels;
         /* A/B probe (round 59): the same vertex stage in a vertex-only
          * pipeline ends with sioexport SIO0, channum(12) and passes every
          * user_defined clip count 1..8; in a VS+GS pipeline it ends with exit
          * and no export and every case but clip_distance.vert_geom.2 fails,
          * with the geometry stage's input read measurably one entry (6
          * vertices) behind.  Emit the export here too under
          * LOONGVK_VS_EXPORT_GS and see whether the commitment is the fix. */
         if (!lco_env_flag("LOONGVK_VS_EXPORT_GS"))
            return LCO_SUCCESS;
      }
      /* Generated fragment inputs can reserve holes in the coefficient
       * region.  Size the export from its physical span, not from the number
       * of NIR store_output instructions. */
      ctx->program->export_channels =
         ctx->vertex_position_channels + ctx->vertex_varying_channels;
   }
   const bool geometry_export = ctx->program->stage == MESA_SHADER_GEOMETRY;
   if (geometry_export) {
      enum lco_status status =
          lco_select_gs_emit_header(ctx, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
   }
   if (ctx->program->stage == MESA_SHADER_FRAGMENT &&
       ctx->fragment_depth_written) {
      ctx->program->export_channels =
         MAX2(ctx->program->export_channels, 1);
   }
   /* Loop-carried geometry shaders publish their executed vertex count to
    * the driver's stats counter with one buffer store of the runtime emit
    * ordinal at exit (the geometry stage's buffer stores are what its
    * transform-feedback records already use; the reviewed buffer atomics
    * are pixel-stage operations).  The descriptor is loaded here, next to
    * the store: an entry-block load shared its register group with the
    * xfb payload descriptor load and was overwritten before this point
    * (analysis/asm of tmp/lg-n15-gsloop/stats-asm.txt).  The driver reads
    * the counter back after the fence and reports it as
    * PRIMITIVES_GENERATED/WRITTEN, so no declared-budget division is
    * needed.  Disabled unless the driver stages the descriptor offset. */
   if (ctx->program->stage == MESA_SHADER_GEOMETRY &&
       ctx->gs_dynamic_route && ctx->options &&
       ctx->options->abi.gs_stats_descriptor_offset) {
      struct lco_index stats_desc[4];
      const struct lco_index count = lco_temp(ctx->program, LCO_REG_VGPR);
      const struct lco_index addr = lco_temp(ctx->program, LCO_REG_VGPR);
      for (unsigned i = 0; i < 4; ++i)
         stats_desc[i] = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_v_mov_b32(&ctx->builder, count, ctx->gs_emit_index) ||
          !lco_build_check(&ctx->builder) ||
          !lco_build_v_mov_imm_b32(&ctx->builder, addr, lco_constant(0)) ||
          !lco_build_load_s_flat_w4(
             &ctx->builder, stats_desc[0], stats_desc[1], stats_desc[2],
             stats_desc[3],
             lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO),
             lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO + 1),
             lco_constant(ctx->options->abi.gs_stats_descriptor_offset)) ||
          !lco_build_check(&ctx->builder) ||
          !lco_build_store_v_buff_b32(&ctx->builder, count, addr,
                                      stats_desc[0], lco_constant(0)) ||
          !lco_build_check(&ctx->builder))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to publish the geometry stats counter");
   }
   if (!lco_build_sioexport(
          &ctx->builder,
          lco_constant(ctx->program->stage == MESA_SHADER_FRAGMENT ||
                       geometry_export),
          lco_constant(ctx->program->export_channels)) ||
       !lco_build_check(&ctx->builder)) {
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to append shader export");
   }
   return LCO_SUCCESS;
}


/* The early-exit arm records the lanes that matched in a lane mask instead of
 * leaving the loop, so the exit block is entered once with every lane and its
 * phis must be materialised per lane: a matched lane takes the value defined
 * on the break arm, the rest the value defined on the loop's own terminator
 * break.  The whole-register predecessor copies have already run and describe
 * only the last arrival, so this replaces them at the exit block itself. */
static enum lco_status
lco_materialize_early_exit_phis(struct lco_isel_context *ctx,
                                nir_block *block,
                                struct lco_divergent_if_entry *entry,
                                char *error, size_t error_size)
{
   nir_foreach_instr(instr, block) {
      if (instr->type != nir_instr_type_phi)
         continue;
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      const struct lco_phi_entry *plan_entry = NULL;
      for (unsigned i = 0; i < ctx->phi_plan.count; ++i) {
         if (ctx->phi_plan.entries[i].phi == phi) {
            plan_entry = &ctx->phi_plan.entries[i];
            break;
         }
      }
      if (!plan_entry)
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "early-exit phi has no plan entry");
      if (plan_entry->temp.reg_class != LCO_REG_VGPR)
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "early-exit phi requires a per-lane temporary");

      const nir_src *break_src = NULL;
      const nir_src *term_src = NULL;
      /* The break arm is the then arm in the canonical early-exit shape and
       * the else arm in the mirror shape. */
      nir_block *break_pred =
         entry->mirror ? entry->else_entry : entry->then_entry;
      /* The pairing below keeps only the *last* non-break source, so it is
       * only correct while the phi has exactly two predecessors.  The plan's
       * conflict check (lco_isel_cfg.c:287-293) tests by_merge and by_exit
       * independently, so a non-early-exit divergent if merging where an
       * early-exit if exits is not rejected and would land here with three.
       * Report the count under LCO_TRACE_DIVIF so a real shader can be
       * checked without rebuilding. */
      if (lco_debug_enabled(LCO_DEBUG_DIVIF)) {
         unsigned preds = 0, break_preds = 0;
         nir_foreach_phi_src(src, phi) {
            preds++;
            if (src->pred == break_pred)
               break_preds++;
         }
         fprintf(stderr,
                 "loong: early-exit phi %%%u preds=%u break_preds=%u%s\n",
                 phi->def.index, preds, break_preds,
                 preds > 2 ? "  <-- more than two predecessors: the pairwise "
                             "break/terminator pairing is not sufficient"
                           : "");
      }
      nir_foreach_phi_src(src, phi) {
         if (src->pred == break_pred)
            break_src = &src->src;
         else
            term_src = &src->src;
      }
      if (!break_src || !term_src)
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "early-exit phi requires both predecessors");
      struct lco_isel_value taken, other;
      if (!lco_get_ssa(ctx, break_src->ssa, &taken) ||
          !lco_get_ssa(ctx, term_src->ssa, &other) ||
          taken.num_components != 1 || other.num_components != 1)
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "early-exit phi requires scalar sources");
      /* Select into fresh scratch and copy through p_copy: the phi temporary
       * already has the predecessor's parallel copy as its definition, and
       * only the copy pseudos may define a temporary more than once. */
      const struct lco_index selected =
         lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_select_b32(&ctx->builder, selected,
                                  taken.components[0], other.components[0],
                                  entry->found_mask) ||
          !lco_build_p_copy(&ctx->builder, plan_entry->temp, selected)) {
         return lco_isel_error(error, error_size,
                               LCO_ERROR_OUT_OF_MEMORY,
                               "failed to materialize an early-exit phi");
      }
   }
   return LCO_SUCCESS;
}


static bool
lco_impl_uses_intrinsic(nir_function_impl *impl, nir_intrinsic_op op)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == op)
            return true;
      }
   }
   return false;
}


/* True when the CF tree rooted at `list` contains a geometry emitter at all;
 * the helper is only ever called on a loop body, where finding one means the
 * emission itself is loop-carried. */
static bool
lco_gs_loop_has_emit(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            switch (nir_instr_as_intrinsic(instr)->intrinsic) {
            case nir_intrinsic_emit_vertex:
            case nir_intrinsic_emit_vertex_with_counter:
            case nir_intrinsic_end_primitive:
            case nir_intrinsic_end_primitive_with_counter:
               return true;
            default:
               break;
            }
         }
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (lco_gs_loop_has_emit(&nif->then_list) ||
             lco_gs_loop_has_emit(&nif->else_list))
            return true;
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         /* The counting walk counts emits reached only from the continue
          * construct, so this rejection scan has to see them too; missing them
          * let a divergent emitter loop hidden in a continue construct reach
          * the counter check and take the machine down. */
         if (lco_gs_loop_has_emit(&loop->body) ||
             lco_gs_loop_has_emit(&loop->continue_list))
            return true;
      }
   }
   return false;
}


/* True when any of the loop's terminators is a per-lane condition. */
static bool
lco_gs_loop_has_divergent_terminator(nir_loop *loop)
{
   list_for_each_entry(nir_loop_terminator, terminator,
                       &loop->info->loop_terminator_list,
                       loop_terminator_link) {
      if (terminator->nif->condition.ssa->divergent)
         return true;
   }
   return false;
}


/* True when `list` holds a loop that carries geometry emitters and whose trip
 * count is per-lane - the shape that wedges the ring (see the caller).  The
 * walk recurses so a nested emitter loop is still caught, and the terminator
 * test reads the loop analysis rather than the canonical plan shape so a loop
 * the plan declines to canonicalize cannot slip through. */
static bool
lco_gs_emit_loop_is_divergent(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (lco_gs_emit_loop_is_divergent(&nif->then_list) ||
             lco_gs_emit_loop_is_divergent(&nif->else_list))
            return true;
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (lco_gs_emit_loop_is_divergent(&loop->body) ||
             lco_gs_emit_loop_is_divergent(&loop->continue_list))
            return true;
         if (lco_gs_loop_has_divergent_terminator(loop) &&
             (lco_gs_loop_has_emit(&loop->body) ||
              lco_gs_loop_has_emit(&loop->continue_list)))
            return true;
      }
   }
   return false;
}



/* The geometry prologue for the first block: seed the emit index, the
 * vertex and invocation ids, the separator payload and the input-read plan. */
static enum lco_status
lco_select_program_gs_prologue(struct lco_isel_context *ctx,
                               nir_shader *nir,
                               struct lco_program *program,
                               nir_block *cur_block, char *error,
                               size_t error_size)
{
   enum lco_status status = LCO_SUCCESS;
      ctx->gs_emit_index = lco_temp(program, LCO_REG_VGPR);
      ctx->gs_emit_index_valid = true;
      ctx->gs_vertex_id = lco_temp(program, LCO_REG_VGPR);
   /* Hardware invocations (>1) get gl_InvocationID from v1, the register
    * the GS Input Invocation ID bit fills (measured with tmp/gs-xprobe/
    * invsz: v1 holds 0..N-1). */
   ctx->gs_invocation_id_valid =
         !lco_flag_value(LCO_FLAG_GS_SW_INVOC_UNROLL) &&
         nir->info.gs.invocations > 1;
      if (ctx->gs_invocation_id_valid)
         ctx->gs_invocation_id = lco_temp(program, LCO_REG_VGPR);
      struct lco_index stream_header =
         lco_temp(program, LCO_REG_VGPR);
      struct lco_index gs_predicate =
         lco_temp(program, LCO_REG_LANE_MASK);
      struct lco_index gs_lane = lco_temp(program, LCO_REG_VGPR);
      if (!lco_build_v_mov_b32(&ctx->builder, ctx->gs_emit_index,
                                 lco_constant(0)) ||
          !lco_build_v_mov_b32(&ctx->builder, ctx->gs_vertex_id,
                               lco_fixed(LCO_REG_VGPR, 0)) ||
          (ctx->gs_invocation_id_valid &&
           !lco_build_v_mov_b32(
              &ctx->builder, ctx->gs_invocation_id,
              lco_fixed(LCO_REG_VGPR, LCO_ABI_INSTANCE_ID_VGPR))) ||
          !lco_build_v_mov_b32(&ctx->builder, stream_header,
                               lco_constant(0)) ||
          !lco_build_siowrrot_imm(&ctx->builder, stream_header,
                                  lco_constant(1), lco_constant(1),
                                  lco_constant(0), lco_constant(0)) ||
          !lco_build_check(&ctx->builder) ||
       /* Closed GS prologue: guard the SIO ring against
        * out-of-range lanes and materialize the low vertex id. */
       !lco_build_v_cmp_gt_i32(&ctx->builder, gs_predicate,
                                  lco_constant(0),
                                  ctx->gs_vertex_id) ||
          !lco_build_s_andn2_b32(
             &ctx->builder, lco_fixed(LCO_REG_LANE_MASK, 0x7c),
             lco_fixed(LCO_REG_LANE_MASK, 0x7c), gs_predicate) ||
          !lco_build_v_and_b32(&ctx->builder, gs_lane,
                               ctx->gs_vertex_id, lco_constant(31))) {
         status = lco_isel_error(error, error_size,
                                 LCO_ERROR_OUT_OF_MEMORY,
                                 "failed to initialize the geometry stream");
         return status;
      }
   /* The prologue just narrowed the execution mask, so the tracked
    * logical mask has to follow it.  It was captured from the incoming
    * mask before this point, and every divergent-if merge restores the
    * active mask from the tracked value; leaving the wide value there
    * revives the lanes this guard retired after the first merge inside a
    * loop.  Those lanes carry no valid primitive, so they re-enter the
    * loop body and emit vertices from stale state - garbage geometry and
    * the over-emission measured on the per-lane-count CTS cases
    * (dEQP-VK.geometry.basic.output_{100_and_10,128_and_0}; probes
    * tmp/gs-xprobe/rb/{p1,p2} at 2 vertices versus the correct result at
    * 32 vertices, where the guard is a no-op and no lane is retired). */
   {
         struct lco_index gs_logical =
            lco_temp(program, LCO_REG_SGPR);
         if (!lco_build_s_andn2_b32(&ctx->builder, gs_logical,
                                    ctx->program->logical_exec, gs_predicate)) {
            status = lco_isel_error(
               error, error_size, LCO_ERROR_OUT_OF_MEMORY,
               "failed to track the geometry entry lane mask");
            return status;
         }
         ctx->program->logical_exec = gs_logical;
      }
   /* Closed loop producers seed the separator payload VGPR exactly
    * once, before the emit loop (d=33 capture offset 448: v1 = 0),
    * then mask it in place after every v_emit3.  Seed it here so the
    * dynamic recipe - which re-executes per loop turn - never
    * restarts the payload from zero mid-stream. */
   if (ctx->gs_dynamic_route &&
          !lco_build_v_mov_imm_b32(
             &ctx->builder,
             lco_fixed(LCO_REG_VGPR, LCO_GS_DYN_SEP_VGPR),
             lco_constant(0))) {
         status = lco_isel_error(error, error_size,
                                 LCO_ERROR_OUT_OF_MEMORY,
                                 "failed to seed the dynamic separator payload");
         return status;
      }
   /* LOONG_GS_READ_ASCEND: issue the geometry input ring reads here,
    * in the shader prologue, before this block body is selected.  A
    * read emitted at the first NIR load instead would sit under
    * whatever divergence that load happens to be in, narrowing the
    * lane mask the ring read issues under. */
   status = lco_select_gs_prepare_input_reads(ctx, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
   /* The static templates index their window slots by the emit ordinal a
    * site has when it executes, which is the site index only for
    * straight-line emission (see lco_select_gs.c). */
   lco_select_gs_prepare_emit_ordinals(ctx);
   return LCO_SUCCESS;
}

/* Fragment input configuration: the coefficient-stream enable bits the
 * interpolator generates, one per barycentric carrier (the measured words
 * are on the block below in the history). */
static void
lco_setup_fragment_input(struct lco_program *program)
{
   if (program->uses_sample_mask) {
      bool smooth = false;
      for (unsigned slot = 0; slot < VARYING_SLOT_MAX; ++slot) {
         if ((program->varying_inputs.slots & (UINT64_C(1) << slot)) &&
             program->varying_inputs.modes[slot] == INTERP_MODE_SMOOTH) {
            smooth = true;
            break;
         }
      }
      program->ps_input_addr = program->uses_frag_coord
                                  ? 0x4f02
                                  : (smooth ? 0x4002 : 0x4020);
      program->ps_input_ena = program->ps_input_addr;
   } else {
      program->ps_input_addr = program->uses_frag_coord ? 0xff77 : 0xf077;
      bool flat = false;
      for (unsigned slot = 0; slot < VARYING_SLOT_MAX; ++slot) {
         if ((program->varying_inputs.slots & (UINT64_C(1) << slot)) &&
             program->varying_inputs.modes[slot] == INTERP_MODE_FLAT)
            flat = true;
      }
      program->ps_input_ena = 0;
      if (program->uses_plain_persp || flat)
         program->ps_input_ena |= 0x0002;
      if (program->uses_centroid_persp)
         program->ps_input_ena |= 0x0004;
      if (program->uses_plain_linear ||
          (!program->varying_inputs.slots && !program->uses_frag_coord))
         program->ps_input_ena |= 0x0020;
      if (program->uses_centroid_linear)
         program->ps_input_ena |= 0x0040;
      if (program->uses_frag_coord)
         program->ps_input_ena |= 0x0f02;
      /* gl_FrontFacing (closed-producer capture 2026-09-12): the face
       * stream rides fs_config0.in_enable bit 0x1000 and lands in the
       * packed fragment-input window after any position streams. */
      if (program->uses_front_face)
         program->ps_input_ena |= 0x1000;
   }
}

/* Synthetic near-plane clip: export NDC z into the last clip payload
 * channel so the driver can raise one extra clip-plane bit. */
static enum lco_status
lco_emit_near_plane_clip(struct lco_isel_context *ctx, char *error,
                         size_t error_size)
{
   enum lco_status status = LCO_SUCCESS;
   struct lco_index inv_w = lco_temp(ctx->program, LCO_REG_VGPR);
   struct lco_index ndc_z = lco_temp(ctx->program, LCO_REG_VGPR);
   /* The position's w/z can be compile-time constants, e.g. a shader
    * that already emits window-space geometry with a literal w.  A VOP
    * instruction only encodes zero as an inline constant, so anything
    * else has to be materialised: otherwise v_rcp_f32 is emitted with an
    * unencodable constant operand and packing fails the whole shader. */
   struct lco_index w_src = ctx->position_w;
   struct lco_index z_src = ctx->position_z;
   status = lco_prepare_vop_source(ctx, w_src, &w_src, error,
                                   error_size);
   if (status == LCO_SUCCESS)
      status = lco_prepare_vop_source(ctx, z_src, &z_src, error,
                                      error_size);
   if (status != LCO_SUCCESS)
      return status;
   if (!lco_build_v_rcp_f32(&ctx->builder, inv_w, w_src) ||
       !lco_build_check(&ctx->builder) ||
       !lco_build_v_mul_f32(&ctx->builder, ndc_z, z_src, inv_w) ||
       !lco_build_check(&ctx->builder)) {
      status = LCO_ERROR_OUT_OF_MEMORY;
      if (error && error_size)
         snprintf(error, error_size,
                  "failed to build the near-plane clip value");
      return status;
   }
   status = lco_emit_vertex_scalar_output(
      ctx, ndc_z, ctx->vertex_position_channels, 0x0000,
      ctx->near_plane_channel, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   return LCO_SUCCESS;
}

/* The two-successor terminator of a block: the divergent-loop branch and the
 * two-way if branch.  Returns the block-skip form of the original continue
 * through *skip (P1-CLN-02). */
/* The divergent-loop branch: mask the pending set and hand the finished lanes
 * to the break block. */
static enum lco_status
lco_select_program_divergent_loop_branch(
   struct lco_isel_context *ctx, nir_block *cur_block,
   struct lco_divergent_loop_entry *divergent, char *error, size_t error_size)
{
   enum lco_status status = LCO_SUCCESS;
   struct lco_isel_value cond;
   if (!lco_get_ssa(ctx, divergent->nif->condition.ssa, &cond) ||
       cond.num_components != 1) {
      status = lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "divergent loop branch requires a scalar boolean condition");
      return status;
   }
   struct lco_index predicate;
   status = lco_bool_to_lane_mask(ctx, cond.components[0],
                                  &predicate, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   const struct lco_index exec =
      lco_fixed(LCO_REG_LANE_MASK, 0x7c);
   const struct lco_index active =
      lco_temp(ctx->program, LCO_REG_LANE_MASK);
   /* Collect the lanes whose loop condition already finished and
    * fall through to the break block, which removes them from the
    * pending mask and leaves the loop once nothing is left.  The
    * plan guarantees branch->index + 1 == break_block->index.  A
    * conditional branch to the body here would spin forever when
    * the pending mask is empty (a divergent if arm that runs with
    * an empty lane mask hands the loop a zero mask, and "no lane
    * done yet" is trivially true): the hardware then times the
    * ring out. */
   if (!lco_build_s_and_b32(&ctx->builder, active,
                            divergent->pending_mask,
                            predicate) ||
       !lco_build_s_mov_b32(&ctx->builder, exec, active)) {
      status = lco_isel_error(
         error, error_size, lco_builder_failure(ctx),
         "failed to emit a divergent loop branch");
      return status;
   }
   ctx->program->logical_exec = active;
   return LCO_SUCCESS;
}



/* Whether a value is (transitively) a texture fetch result produced inside
 * `body`.  This NIR revision keeps no parent pointer on nir_def, so the walk
 * goes through nir_def_instr() and the nir_foreach_src() callback.  Values
 * defined outside the loop stop the walk: a fetch the hoisting pass moved to
 * the preheader is no longer the shape this refusal is about. */
static bool lco_def_depends_on_tex(nir_def *def, struct exec_list *body,
                                   unsigned depth);

static bool lco_cf_contains_block(struct exec_list *list, nir_block *block);

struct lco_tex_dep_state {
   struct exec_list *body;
   unsigned depth;
   bool found;
};

static bool
lco_tex_dep_cb(nir_src *src, void *data)
{
   struct lco_tex_dep_state *state = data;
   if (state->found || !src->ssa)
      return !state->found;
   if (lco_def_depends_on_tex(src->ssa, state->body, state->depth + 1)) {
      state->found = true;
      return false;
   }
   return true;
}

static bool
lco_def_depends_on_tex(nir_def *def, struct exec_list *body, unsigned depth)
{
   if (!def || depth > 64)
      return false;
   nir_instr *instr = nir_def_instr(def);
   if (!instr || !instr->block || !lco_cf_contains_block(body, instr->block))
      return false;
   if (instr->type == nir_instr_type_tex)
      return true;
   struct lco_tex_dep_state state = {
      .body = body, .depth = depth, .found = false};
   nir_foreach_src(instr, lco_tex_dep_cb, &state);
   return state.found;
}


/* Whether any runtime-count loop holds a terminate whose condition depends on
 * a texture fetch.  That shape wedges the gfx ring on LG200 even though the
 * shader terminates: measured with the minimal probe
 * tmp/gl-regress-20261014/r68-discard-probe stages c1/d3 - a real 2D texture
 * sampled inside "for (i = 0; i < ui_two; i++) { if (i > 0) if
 * (texture(...).x < 0.7) discard; }" hangs the ring (ring gfx timeout, no VM
 * fault, desktop frozen after the reset), while the same loop with a
 * varying-based discard (d5), the sample outside the loop (d6), or the sample
 * without a discard (d1) all complete.  Refuse the shape instead of
 * submitting a job that never retires. */
static bool
lco_loop_has_tex_terminate(struct exec_list *list)
{
   foreach_list_typed (nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (lco_loop_has_tex_terminate(&nif->then_list) ||
             lco_loop_has_tex_terminate(&nif->else_list))
            return true;
         continue;
      }
      if (node->type != nir_cf_node_loop)
         continue;
      nir_loop *loop = nir_cf_node_as_loop(node);
      if (lco_loop_has_tex_terminate(&loop->body) ||
          lco_loop_has_tex_terminate(&loop->continue_list))
         return true;
      nir_foreach_block_in_cf_node (block, &loop->cf_node) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_terminate_if)
               continue;
            if (lco_def_depends_on_tex(intr->src[0].ssa, &loop->body, 0))
               return true;
         }
      }
   }
   return false;
}

/* A fragment terminate inside a loop lets the lane mask reach zero while the
 * loop is still running; the loop terminator then has to leave the loop
 * instead of reading its condition, because a condition evaluated under an
 * empty mask is stale (the compare writes nothing). */
static bool
lco_cf_has_terminate(struct exec_list *list)
{
   foreach_list_typed (nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (lco_cf_has_terminate(&nif->then_list) ||
             lco_cf_has_terminate(&nif->else_list))
            return true;
         continue;
      }
      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (lco_cf_has_terminate(&loop->body) ||
             lco_cf_has_terminate(&loop->continue_list))
            return true;
         continue;
      }
      if (node->type != nir_cf_node_block)
         continue;
      nir_block *block = nir_cf_node_as_block(node);
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         switch (nir_instr_as_intrinsic(instr)->intrinsic) {
         case nir_intrinsic_terminate:
         case nir_intrinsic_terminate_if:
            return true;
         default:
            break;
         }
      }
   }
   return false;
}


/* Whether a block is a loop terminator arm: a single block ending in a
 * break jump. */
static bool
lco_block_ends_in_break(nir_block *block)
{
   if (!nir_block_ends_in_jump(block))
      return false;
   nir_jump_instr *jump = nir_instr_as_jump(nir_block_last_instr(block));
   return jump->type == nir_jump_break;
}


/* Whether a CF subtree holds `block`. */
static bool
lco_cf_contains_block(struct exec_list *list, nir_block *block)
{
   foreach_list_typed (nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (lco_cf_contains_block(&nif->then_list, block) ||
             lco_cf_contains_block(&nif->else_list, block))
            return true;
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (lco_cf_contains_block(&loop->body, block) ||
             lco_cf_contains_block(&loop->continue_list, block))
            return true;
      } else if (node->type == nir_cf_node_block) {
         if (nir_cf_node_as_block(node) == block)
            return true;
      }
   }
   return false;
}


/* The loop that contains p block, or NULL.  Used only to name the shape in a
 * diagnostic: a loop whose body is the condition's then arm ("if (cond) {
 * body } else break") reports no terminators to the loop analysis, so the
 * divergent-loop plan never owns it and its header branch arrives here. */
static nir_loop *
lco_enclosing_loop(struct exec_list *list, nir_block *block)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         nir_loop *hit = lco_enclosing_loop(&nif->then_list, block);
         if (!hit)
            hit = lco_enclosing_loop(&nif->else_list, block);
         if (hit)
            return hit;
         continue;
      }
      if (node->type != nir_cf_node_loop)
         continue;
      nir_loop *loop = nir_cf_node_as_loop(node);
      if (lco_cf_contains_block(&loop->body, block) ||
          lco_cf_contains_block(&loop->continue_list, block))
         return loop;
      nir_loop *hit = lco_enclosing_loop(&loop->body, block);
      if (!hit)
         hit = lco_enclosing_loop(&loop->continue_list, block);
      if (hit)
         return hit;
   }
   return NULL;
}


/* The successor a mask-emptying loop terminator leaves the loop through when
 * its two-way branch is `branch`, or NULL when `branch` is not such a
 * terminator.  The leave side is the successor that is not part of the loop
 * body: the loop analysis does not model every loop (a texture fetch in the
 * body empties its terminator list), so the CF tree itself is the witness. */
static nir_block *
lco_loop_masked_exit(struct exec_list *list, nir_block *branch)
{
   foreach_list_typed (nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         nir_block *hit = lco_loop_masked_exit(&nif->then_list, branch);
         if (!hit)
            hit = lco_loop_masked_exit(&nif->else_list, branch);
         if (hit)
            return hit;
         continue;
      }
      if (node->type != nir_cf_node_loop)
         continue;
      nir_loop *loop = nir_cf_node_as_loop(node);
      nir_block *hit = lco_loop_masked_exit(&loop->body, branch);
      if (!hit)
         hit = lco_loop_masked_exit(&loop->continue_list, branch);
      if (hit)
         return hit;
      if (!lco_cf_contains_block(&loop->body, branch) ||
          !lco_cf_has_terminate(&loop->body))
         continue;
      for (unsigned i = 0; i < 2; ++i) {
         nir_block *succ = branch->successors[i];
         if (succ && lco_block_ends_in_break(succ))
            return succ;
      }
   }
   return NULL;
}


static enum lco_status
lco_select_program_branch(struct lco_isel_context *ctx, nir_block *cur_block,
                          nir_function_impl *impl, struct lco_program *program,
                          struct lco_index exec, char *error, size_t error_size,
                          bool *skip)
{
   enum lco_status status = LCO_SUCCESS;
   *skip = false;
   struct lco_divergent_loop_entry *divergent =
      lco_divloop_role(&ctx->divergent_loop_plan, cur_block->index, LCO_DIVLOOP_ROLE_BRANCH);
   if (divergent) {
      *skip = true;
      return lco_select_program_divergent_loop_branch(
         ctx, cur_block, divergent, error, error_size);
   }
   /* Two-way branches require the uniform SCC condition of an if node.
    * The condition is zero/non-zero, not SCC-level: czb branches when it
    * is zero and cb when it is non-zero (guide/generated/instructions.tsv
    * rows 101/105, hardware_status=S5), so the arm that is NOT the
    * fall-through is reached by the corresponding instruction. */
   /* The two-way block is the header of an if node; find the if whose
    * then/else entry blocks are exactly this block's successors. */
   struct lco_divergent_if_entry *div_if =
      lco_divif_role(&ctx->divergent_if_plan, cur_block->index, LCO_DIVIF_ROLE_HEADER);
   nir_if *ifn =
      div_if ? div_if->nif
             : lco_find_if_recursive(&impl->body,
                                     cur_block->successors[0],
                                     cur_block->successors[1]);
   if (!ifn) {
      status = lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                              "two-way branches require an if condition");
      return status;
   }
   struct lco_isel_value cond;
   if (!lco_get_ssa(ctx, ifn->condition.ssa, &cond) ||
       cond.num_components != 1 ||
       (cond.components[0].kind != LCO_INDEX_TEMP &&
        cond.components[0].kind != LCO_INDEX_FIXED)) {
      status = lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                              "two-way branches require a scalar condition");
      return status;
   }
   struct lco_index predicate = cond.components[0];

   if (div_if) {
      status = lco_bool_to_lane_mask(ctx, predicate, &predicate,
                                     error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      /* Diagnostic (LOONG_IF_MASK_DELAY=n): separate a vector-written
       * lane mask from the scalar reads below. */
      const char *if_delay = lco_flag_value(LCO_FLAG_IF_MASK_DELAY);
      if (if_delay) {
         for (long i = strtol(if_delay, NULL, 0); i > 0; --i) {
            if (!lco_build_nop(&ctx->builder)) {
               status = lco_isel_error(error, error_size,
                                       lco_builder_failure(ctx),
                                       "failed to delay the divergent if mask");
               return status;
            }
         }
      }
      const struct lco_index wqm_sgpr =
         program->uses_wqm
            ? lco_temp(ctx->program, LCO_REG_SGPR)
            : (struct lco_index){0};
      /* A scalar read of the active-mask register is not a reliable
       * way to recover a mask that this block just installed (the
       * special-register read is state dependent), so the parent mask
       * comes from the tracked logical mask and the branch condition
       * from the then-mask register itself.  Whole-quad mode rebuilds
       * its wider mask from the saved exact mask instead. */
      /* An early-exit arm installs the parent mask instead of the then
       * mask: no lane may leave the loop, so the else entry and the
       * latch keep running with every lane and the matching lanes are
       * recorded in the lane flag instead. */
      const struct lco_index installed = div_if->early_exit
                                            ? div_if->parent_mask
                                            : div_if->then_mask;
      const bool restore_ok =
         div_if->early_exit ||
         (program->uses_wqm
             ? lco_build_s_wqm_b32(&ctx->builder, div_if->restore_mask,
                                   ctx->program->saved_exec) != NULL
             : lco_build_s_mov_b32(&ctx->builder, div_if->restore_mask,
                                   ctx->program->logical_exec) != NULL);
      const bool masks_ok =
         restore_ok &&
         lco_build_s_and_b32(
            &ctx->builder, div_if->parent_mask, ctx->program->logical_exec,
            program->uses_wqm ? ctx->program->saved_exec : ctx->program->logical_exec) !=
            NULL &&
         lco_build_s_and_b32(&ctx->builder, div_if->then_mask,
                             div_if->parent_mask, predicate) != NULL &&
          /* The early-exit arm never installs or branches on the else
           * mask, so computing it would only burn one of the four
           * lane-mask registers. */
          ((div_if->early_exit && !div_if->mirror) ||
          lco_build_s_andn2_b32(&ctx->builder, div_if->else_mask,
                                div_if->parent_mask, predicate) !=
             NULL) &&
         (program->uses_wqm
             ? (lco_build_s_mov_b32(&ctx->builder, wqm_sgpr,
                                    installed) != NULL &&
                lco_build_s_wqm_b32(&ctx->builder, exec, wqm_sgpr) !=
                   NULL)
             : lco_build_s_mov_b32(&ctx->builder, exec, installed) !=
                  NULL);
      /* The flag records the lanes that took the break: the then arm
       * in the canonical shape, the else arm in the mirror shape. */
      const struct lco_index break_mask =
         div_if->mirror ? div_if->else_mask : div_if->then_mask;
      const bool flag_ok =
         !div_if->early_exit ||
         (lco_build_s_or_b32(&ctx->builder, div_if->flag_tmp,
                             div_if->found_mask,
                             break_mask) != NULL &&
          lco_build_p_copy(&ctx->builder, div_if->found_mask,
                           div_if->flag_tmp) != NULL);
      const bool branch_ok =
         div_if->early_exit ||
         (ctx->builder.block->index + 1 == div_if->then_entry->index
             ? lco_build_czb(&ctx->builder, div_if->then_mask,
                             lco_constant(div_if->else_entry->index)) !=
                  NULL
             : (lco_build_cb(&ctx->builder, div_if->then_mask,
                             lco_constant(div_if->then_entry->index)) !=
                   NULL &&
                lco_build_b(&ctx->builder,
                            lco_constant(div_if->else_entry->index)) !=
                   NULL));
      if (!masks_ok || !flag_ok || !branch_ok) {
         /* Name the failing sub-expression: the builder refuses a
          * shape whose operand class or modifier it cannot encode, and
          * "failed to emit the divergent if execution masks" alone does
          * not say which of the five emits was rejected. */
         status = lco_isel_errorf(
            error, error_size, lco_builder_failure(ctx),
            "failed to emit the divergent if execution masks "
            "(masks_ok=%d flag_ok=%d branch_ok=%d restore_ok=%d "
            "builder_error=%d uses_wqm=%d early_exit=%d "
            "parent_mask={%d,%u} then_mask={%d,%u} else_mask={%d,%u} "
            "restore={%d,%u} flag_tmp={%d,%u})",
            masks_ok, flag_ok, branch_ok, restore_ok,
            (int)ctx->builder.error, program->uses_wqm,
            div_if->early_exit,
            (int)div_if->parent_mask.reg_class, div_if->parent_mask.value,
            (int)div_if->then_mask.reg_class, div_if->then_mask.value,
            (int)div_if->else_mask.reg_class, div_if->else_mask.value,
            (int)div_if->restore_mask.reg_class, div_if->restore_mask.value,
            (int)div_if->flag_tmp.reg_class, div_if->flag_tmp.value);
         return status;
      }
      /* The branch installed WQM(then/parent) in p0 and built the merge's
       * WQM(saved_exec) restore mask.  Whatever exact restore the previous
       * region performed is now stale: p0 no longer equals the exact mask.
       * Leaving wqm_restored set here skipped the final restore after a
       * terminate inside the arm, so the export re-enabled killed lanes
       * (review R2-CORR-6; reproduced on the offline compiler). */
      if (program->uses_wqm)
         program->wqm_restored = false;
      if (div_if->early_exit)
         ctx->program->logical_exec = div_if->parent_mask;
      *skip = true;
      return LCO_SUCCESS;
   }
   /* A runtime-count loop whose body can terminate every lane must not decide
    * its back edge from the ordinary condition read: the lane mask can be
    * empty by then, and a condition evaluated under an empty mask is stale
    * (the compare writes no lane and v_firstv2s_b32 finds no active lane), so
    * the branch can take the loop body forever and wedge the ring.  Measured:
    * dEQP-GLES3 shaders.discard.dynamic_loop_{dynamic,texture,uniform} hang
    * the gfx ring (ring gfx timeout, CPIPE quarantine, reset, frozen
    * desktop).  Branch on the mask of lanes that must keep running instead:
    * it is derived from the live mask, so an empty mask falls through to the
    * loop exit, while a wave-uniform condition still runs the body for every
    * active lane. */
   if (cur_block->successors[0] && cur_block->successors[1]) {
      nir_block *leave = lco_loop_masked_exit(&impl->body, cur_block);
      if (leave && leave->index == ctx->builder.block->index + 1) {
         nir_block *keep = cur_block->successors[0] == leave
                              ? cur_block->successors[1]
                              : cur_block->successors[0];
         const bool then_is_leave = nir_if_first_then_block(ifn) == leave;
         struct lco_index condition_mask;
         status = lco_bool_to_lane_mask(ctx, predicate, &condition_mask, error,
                                        error_size);
         if (status != LCO_SUCCESS)
            return status;
         const struct lco_index live = lco_fixed(LCO_REG_LANE_MASK, 0x7c);
         struct lco_index run_mask = lco_temp(ctx->program, LCO_REG_LANE_MASK);
         const bool built =
            then_is_leave
               ? lco_build_s_andn2_b32(&ctx->builder, run_mask, live,
                                       condition_mask)
               : lco_build_s_and_b32(&ctx->builder, run_mask, live,
                                     condition_mask);
         if (!built) {
            status = lco_isel_error(error, error_size,
                                    lco_builder_failure(ctx),
                                    "failed to emit the loop's live lane mask");
            return status;
         }
         if (!lco_build_cb(&ctx->builder, run_mask, lco_constant(keep->index))) {
            status = lco_isel_error(error, error_size,
                                    lco_builder_failure(ctx),
                                    "failed to emit the masked loop branch");
            return status;
         }
         /* The layout's fall-through is the loop exit: nothing has to keep
          * running, so the loop ends here. */
         return LCO_SUCCESS;
      }
   }
   if (predicate.reg_class != LCO_REG_SCC &&
       predicate.reg_class != LCO_REG_SGPR) {
      /* A uniform NIR if-condition can still be materialized into a
       * VGPR (e.g. an iand of two uniform compares: each compare
       * writes the SCC but the boolean combine materializes VGPR
       * data, or a deref-based uniform loop counter feeds a vector
       * compare chain).  The NIR divergence pass has already proven
       * every lane holds the same value, so broadcasting the first
       * lane into an SGPR preserves the uniform branch semantics and
       * gives the branch its required scalar condition.  This is the
       * only valid place to recover: the condition value is uniform
       * by analysis, so lane 0 carries the wave-wide value. */
      const bool uniform_condition =
         !ifn->condition.ssa->divergent ||
         (ctx->program->stage == MESA_SHADER_GEOMETRY &&
          ctx->gs_dynamic_route && ctx->gs_emit_sites == 0 &&
          ctx->program->geometry_output_vertices <=
             LCO_GS_MAX_EMITS);
      if (!ifn->condition.ssa->divergent &&
          predicate.reg_class == LCO_REG_LANE_MASK) {
         /* A non-divergent NIR condition that the compare chain
          * materialized as a lane mask needs no broadcast: every lane
          * holds the same boolean, so the mask register is zero
          * exactly when the condition is false -- whether the compare
          * wrote every lane or only the active ones.  cb/czb test the
          * condition register for zero, and the divergent if path
          * feeds them masks the same way, so the mask register is a
          * valid branch condition source on its own.  An intervening
          * mask-clobbering instruction is covered by the lane-mask
          * spill pass, which rewrites this source when it reloads. */
      } else if (uniform_condition && lco_is_vgpr_value(predicate)) {
         const struct lco_index scalar_cond =
            lco_temp(ctx->program, LCO_REG_SGPR);
         if (!lco_build_v_firstv2s_b32(
                &ctx->builder, scalar_cond, predicate)) {
            status = lco_isel_error(
               error, error_size, lco_builder_failure(ctx),
               "failed to broadcast a uniform branch condition");
            return status;
         }
         predicate = scalar_cond;
      } else {
         /* Diagnostic (LCO_TRACE_DIVIF): name the shape that kept
          * the branch off the planned lane-mask path. */
         if (lco_debug_enabled(LCO_DEBUG_DIVIF))
            fprintf(stderr,
                    "lco: divif reject b%u then=b%d else=b%d"
                    " div_if=%d ifn=%d divergent=%d pred_kind=%d"
                    " pred_class=%d vgpr_value=%d bit_size=%u\n",
                    (unsigned)cur_block->index,
                    cur_block->successors[0]
                       ? (int)cur_block->successors[0]->index : -1,
                    cur_block->successors[1]
                       ? (int)cur_block->successors[1]->index : -1,
                    div_if != NULL, ifn != NULL,
                    (int)ifn->condition.ssa->divergent,
                    (int)predicate.kind, (int)predicate.reg_class,
                    (int)lco_is_vgpr_value(predicate),
                    ifn->condition.ssa->bit_size);
         /* Name the known shape instead of the generic rejection: a loop
          * whose body sits inside its condition arm ("if (cond) { body } else
          * break") is invisible to the loop analysis (it reports no
          * terminators), so a per-lane break in it reaches selection with no
          * plan. */
         nir_loop *loop = lco_enclosing_loop(&impl->body, cur_block);
         const bool wrapped_loop =
            loop && nir_loop_first_block(loop) &&
            nir_cf_node_next(&nir_loop_first_block(loop)->cf_node) ==
               &ifn->cf_node &&
            loop->divergent_break;
         if (wrapped_loop)
            return lco_isel_error(
               error, error_size, LCO_ERROR_UNSUPPORTED,
               "a per-lane break in a loop whose body is its condition's "
               "then arm is not selectable yet: the loop analysis reports "
               "no terminator for that shape, so the divergent-loop plan "
               "cannot own it");
         status = lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "two-way branches require a uniform SCC condition");
         return status;
      }
   }
   /* The conditional branch reads the condition register directly:
    * cb jumps when it is non-zero, czb when it is zero
    * (guide/generated/instructions.tsv rows 101/105,
    * hardware_status=S5; [HW] closed producer captures).  The compare
    * chain materializes the boolean into an SGPR, which is the
    * branch's condition source.  The emission below depends on this
    * polarity: with the then-arm as the fall-through it issues czb
    * against the else entry, so a false (zero) condition takes the
    * branch into the else-arm. */

   nir_block *then_block = nir_if_first_then_block(ifn);
   nir_block *else_block = nir_if_first_else_block(ifn);
   const uint32_t then_index = cur_block->successors[0] == then_block
                                  ? cur_block->successors[0]->index
                                  : cur_block->successors[1]->index;
   const uint32_t else_index = cur_block->successors[0] == else_block
                                  ? cur_block->successors[0]->index
                                  : cur_block->successors[1]->index;
   const uint32_t next = ctx->builder.block->index + 1;
   /* Hardware probe: cb jumps when the condition register is
    * non-zero, czb when it is zero (the reverse of the mnemonic
    * names; tmp/branch_probe loopcnt). */
   if (then_index == next) {
      if (!lco_build_czb(&ctx->builder, predicate, lco_constant(else_index))) {
         status = lco_isel_error(error, error_size,
                                 lco_builder_failure(ctx),
                                 "failed to emit a conditional branch");
         return status;
      }
   } else if (else_index == next) {
      if (!lco_build_cb(&ctx->builder, predicate, lco_constant(then_index))) {
         status = lco_isel_error(error, error_size,
                                 lco_builder_failure(ctx),
                                 "failed to emit a conditional branch");
         return status;
      }
   } else {
      if (!lco_build_cb(&ctx->builder, predicate, lco_constant(then_index)) ||
          !lco_build_b(&ctx->builder, lco_constant(else_index))) {
         status = lco_isel_error(error, error_size,
                                 lco_builder_failure(ctx),
                                 "failed to emit a two-way branch");
         return status;
      }
   }
   return LCO_SUCCESS;
}



/* Select every block: per-block entry/divergent mask setup, instruction
 * selection, phi copies and the terminator (P1-CLN-02). */
/* Per-block divergent mask setup: the loop and if plans' entry masks, and
 * the early-exit phi materialization (P1-CLN-02). */
static enum lco_status
lco_select_program_block_masks(struct lco_isel_context *ctx, nir_block *cur_block,
                               struct lco_program *program,
                               struct lco_index exec, char *error,
                               size_t error_size)
{
   enum lco_status status = LCO_SUCCESS;
      struct lco_divergent_loop_entry *loop_exit =
         lco_divloop_role(&ctx->divergent_loop_plan, cur_block->index, LCO_DIVLOOP_ROLE_EXIT);
      struct lco_divergent_loop_entry *loop_continue =
         lco_divloop_role(&ctx->divergent_loop_plan, cur_block->index, LCO_DIVLOOP_ROLE_CONTINUE);
      if (loop_exit) {
         if (!lco_build_s_mov_b32(&ctx->builder, exec,
                                  loop_exit->restore_mask)) {
            status = lco_isel_error(error, error_size,
                                    LCO_ERROR_OUT_OF_MEMORY,
                                    "failed to restore a divergent loop mask");
            return status;
         }
         ctx->program->logical_exec = loop_exit->restore_mask;
      }
      if (loop_continue) {
         if (!lco_build_s_mov_b32(&ctx->builder, exec,
                                  loop_continue->pending_mask)) {
            status = lco_isel_error(error, error_size,
                                    LCO_ERROR_OUT_OF_MEMORY,
                                    "failed to restore a divergent loop mask");
            return status;
         }
         ctx->program->logical_exec = loop_continue->pending_mask;
      }

      struct lco_divergent_if_entry *div_if_then =
         lco_divif_role(&ctx->divergent_if_plan, cur_block->index, LCO_DIVIF_ROLE_THEN_ENTRY);
      struct lco_divergent_if_entry *div_if_else =
         lco_divif_role(&ctx->divergent_if_plan, cur_block->index, LCO_DIVIF_ROLE_ELSE_ENTRY);
      struct lco_divergent_if_entry *div_if_merge =
         lco_divif_role(&ctx->divergent_if_plan, cur_block->index, LCO_DIVIF_ROLE_MERGE);
      if (div_if_then)
         ctx->program->logical_exec =
            div_if_then->early_exit ? div_if_then->parent_mask
                                    : div_if_then->then_mask;
      if (div_if_else) {
      /* The early-exit arm never narrowed the mask: its header kept the
       * whole parent mask live so the loop could run to its own
       * terminator with every lane, so the else entry installs nothing. */
      if (div_if_else->early_exit) {
            ctx->program->logical_exec = div_if_else->parent_mask;
         } else {
            ctx->program->logical_exec = div_if_else->else_mask;
            const struct lco_index else_sgpr =
               lco_temp(ctx->program, LCO_REG_SGPR);
            const bool built =
               program->uses_wqm
                  ? (lco_build_s_mov_b32(&ctx->builder, else_sgpr,
                                         div_if_else->else_mask) &&
                     lco_build_s_wqm_b32(&ctx->builder, exec,
                                         else_sgpr) != NULL)
                  : lco_build_s_mov_b32(&ctx->builder, exec,
                                        div_if_else->else_mask) != NULL;
            if (!built) {
               status = lco_isel_error(
                  error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                  "failed to enter the divergent-if else mask");
               return status;
            }
            /* The else entry installed WQM(else_mask) in p0. */
            if (program->uses_wqm)
               program->wqm_restored = false;
         }
      }
      if (div_if_merge && div_if_merge->per_lane_break) {
      /* P4: the block after a per-lane break is reached only through the
       * else entry, which installed the narrowed loop value, so restoring
       * the parent here would put the broken lanes back into the mask.  The
       * value the else entry installed is already the one the rest of the
       * iteration must run under. */
      ctx->program->logical_exec = div_if_merge->else_mask;
      }
      if (div_if_merge && !div_if_merge->per_lane_break) {
         if (!lco_build_s_mov_b32(&ctx->builder, exec,
                                  div_if_merge->restore_mask) ||
             (program->uses_wqm &&
              !lco_build_s_and_b32(&ctx->builder,
                                   div_if_merge->merge_mask,
                                   div_if_merge->parent_mask,
                                   ctx->program->saved_exec))) {
            status = lco_isel_error(
               error, error_size, LCO_ERROR_OUT_OF_MEMORY,
               "failed to restore the divergent-if parent mask");
            return status;
         }
      /* The merge moved p0 back to restore_mask, which is WQM(saved_exec)
       * for a helper-lane shader: the exact mask still has to be restored
       * before any export.  A terminate in an arm had already set the flag,
       * so this is the state transition that used to be forgotten. */
      if (program->uses_wqm)
            program->wqm_restored = false;
         ctx->program->logical_exec = program->uses_wqm ? div_if_merge->merge_mask
                                               : div_if_merge->parent_mask;
      }

      struct lco_divergent_if_entry *div_if_preheader =
         lco_divif_role(&ctx->divergent_if_plan, cur_block->index, LCO_DIVIF_ROLE_PREHEADER);
      if (div_if_preheader &&
          !lco_build_s_mov_imm_b32(&ctx->builder, div_if_preheader->found_mask,
                                   lco_constant(0))) {
         status = lco_isel_error(error, error_size,
                                 lco_builder_failure(ctx),
                                 "failed to seed the early-exit lane flag");
         return status;
      }

      struct lco_divergent_if_entry *div_if_exit =
         lco_divif_role(&ctx->divergent_if_plan, cur_block->index, LCO_DIVIF_ROLE_EXIT);
      if (div_if_exit) {
         status = lco_materialize_early_exit_phis(ctx, cur_block,
                                                  div_if_exit, error,
                                                  error_size);
         if (status != LCO_SUCCESS)
            return status;
      }
   return LCO_SUCCESS;
}


/* VS-direct xfb: capture the hardware-initialized entry registers before the
 * first NIR instruction clobbers them (P1-CLN-02). */
static enum lco_status
lco_select_program_block_xfb_capture(struct lco_isel_context *ctx,
                                     nir_block *cur_block, nir_shader *nir,
                                     struct lco_program *program, char *error,
                                     size_t error_size)
{
   enum lco_status status = LCO_SUCCESS;
   /* VS-direct xfb: capture the hardware-initialized entry registers
    * before the first NIR instruction clobbers them (the attribute
    * descriptor load writes s0-s3).  v0 = the per-lane vertex id;
    * s1 feeds the diag dump. */
   if (cur_block->index == 0 &&
          nir->info.stage == MESA_SHADER_VERTEX && nir->xfb_info &&
          ctx->options && ctx->options->abi.xfb_payload_offset) {
         if (lco_debug_enabled(LCO_DEBUG_XFB_DIAG3)) {
         /* Entry-state dump BEFORE any register clobber: fixed-read
          * stores of v1-v14 into the xfb target at +0x200 + v0*64
          * (row computed into fixed v15, which is therefore not
          * dumped).  Reveals the hardware's per-lane preloads for the
          * indexed-draw invocation-id hunt.  The xfb descriptor is
          * hydrated into s0-s3 first (the store target); the
          * attribute descriptor load later re-uses them. */
         if (!lco_build_load_s_flat_w4(
                   &ctx->builder, lco_fixed(LCO_REG_SGPR, 0),
                   lco_fixed(LCO_REG_SGPR, 1), lco_fixed(LCO_REG_SGPR, 2),
                   lco_fixed(LCO_REG_SGPR, 3),
                   lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO),
                   lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO + 1),
                   lco_constant(LCO_ABI_XFB_PAYLOAD_DESCRIPTOR_OFFSET)) ||
                !lco_build_check(&ctx->builder) ||
                !lco_build_v_mul_u32(&ctx->builder,
                                     lco_fixed(LCO_REG_VGPR, 15),
                                     lco_fixed(LCO_REG_VGPR,
                                               LCO_ABI_VERTEX_ID_VGPR),
                                     lco_constant(64)) ||
                !lco_build_check(&ctx->builder)) {
               status = lco_isel_error(error, error_size,
                                       LCO_ERROR_OUT_OF_MEMORY,
                                       "failed to build the xfb diag3 row");
               return status;
            }
            for (unsigned v = 1; v < 15; ++v) {
               if (!lco_build_store_v_buff_b32(
                      &ctx->builder, lco_fixed(LCO_REG_VGPR, v),
                      lco_fixed(LCO_REG_VGPR, 15),
                      lco_fixed(LCO_REG_SGPR, 0),
                      lco_constant(0x200 + 4 * (v - 1))) ||
                   !lco_build_check(&ctx->builder)) {
                  status = lco_isel_error(error, error_size,
                                          LCO_ERROR_OUT_OF_MEMORY,
                                          "failed to build the xfb diag3");
                  return status;
               }
            }
         }
         ctx->xfb_vertex_id = lco_temp(program, LCO_REG_VGPR);
         if (!lco_build_v_mov_b32(&ctx->builder, ctx->xfb_vertex_id,
                                  lco_fixed(LCO_REG_VGPR,
                                            LCO_ABI_VERTEX_ID_VGPR)) ||
             !lco_build_check(&ctx->builder)) {
            status = lco_isel_error(error, error_size,
                                    LCO_ERROR_OUT_OF_MEMORY,
                                    "failed to capture the xfb vertex id");
            return status;
         }
         ctx->xfb_vertex_id_valid = true;
         ctx->xfb_s1_diag = lco_temp(program, LCO_REG_VGPR);
         if (!lco_build_v_mov_b32(&ctx->builder, ctx->xfb_s1_diag,
                                  lco_fixed(LCO_REG_SGPR, 1)) ||
             !lco_build_check(&ctx->builder)) {
            status = lco_isel_error(error, error_size,
                                    LCO_ERROR_OUT_OF_MEMORY,
                                    "failed to capture the xfb s1 diag");
            return status;
         }
      }
   return LCO_SUCCESS;
}



static enum lco_status
lco_select_program_blocks(struct lco_isel_context *ctx, nir_shader *nir,
                          nir_function_impl *impl, struct lco_program *program,
                          char *error, size_t error_size)
{
   enum lco_status status = LCO_SUCCESS;
   nir_foreach_block(cur_block, impl) {
      if (cur_block->index >= program->block_count) {
         status = lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                                 "NIR block index is outside the LCO CFG");
         return status;
      }
      struct lco_block *block = program->blocks[cur_block->index];
      ctx->builder = lco_builder_init(program, block);
      /* The descriptor cache is per block (a lookup only matches the block
       * that inserted the entry), so its fill count has to be reset when the
       * block changes.  It was never reset, and the array holds only
       * LCO_ISEL_DESCRIPTOR_CACHE_SIZE entries: once a program had loaded
       * sixteen distinct descriptor offsets anywhere, the count stayed at
       * the limit and lco_descriptor_cache_insert() silently stopped
       * recording for every later block.  Each subsequent uniform access
       * then re-loaded its four-register descriptor from scratch, which is
       * exactly the register pressure that exhausted the 102-entry SGPR
       * file (deqp uniform_api.random.3 / .79 at load_s_buff_w4). */
      ctx->descriptor_cache_count = 0;
      ctx->image_cache_count = 0;
      /* The compute implicit-argument words are materialized by the first
       * builtin use that needs them, in whatever block that is, so the
       * "already loaded" guard has to be per block: a definition in an
       * earlier block does not dominate a use in a later one, and the
       * validator's linear temp_state cannot see the difference.  Re-loading
       * costs four scalar flat loads in a block that reads a compute builtin.
       */
      ctx->cs_implicit_loaded = false;
      bool block_terminated = false;

      const struct lco_index exec =
         lco_fixed(LCO_REG_LANE_MASK, 0x7c);
      status = lco_select_program_block_masks(ctx, cur_block, program, exec,
                                              error, error_size);
      if (status != LCO_SUCCESS)
         return status;

      if (nir->info.stage == MESA_SHADER_GEOMETRY &&
          cur_block->index == 0) {
         status = lco_select_program_gs_prologue(ctx, nir, program,
                                                 cur_block, error,
                                                 error_size);
         if (status != LCO_SUCCESS)
            return status;
      }

      status = lco_select_program_block_xfb_capture(ctx, cur_block, nir,
                                                    program, error,
                                                    error_size);
      if (status != LCO_SUCCESS)
         return status;

      nir_foreach_instr(instr, cur_block) {
         if (instr->type == nir_instr_type_phi) {
            nir_phi_instr *phi = nir_instr_as_phi(instr);
            /* Every phi the shader contains must have been planned; the
             * lookup used to leave entry_index at 0 when it did not, so an
             * unplanned phi silently selected the first entry of the plan -
             * reading plan->entries[0] of a zero-entry plan is a NULL
             * dereference (observed as SIGSEGV in layerprobe, "invalid
             * write access to 0x8" in libvulkan_loongvk.so) and otherwise
             * mis-compiles the phi.  Report the missing plan instead. */
            int entry_index = -1;
            for (unsigned i = 0; i < ctx->phi_plan.count; ++i) {
               if (ctx->phi_plan.entries[i].phi == phi) {
                  entry_index = (int)i;
                  break;
               }
            }
            if (entry_index < 0) {
               status = lco_isel_error(
                  error, error_size, LCO_ERROR_INVALID_IR,
                  "NIR phi is missing from the phi plan");
               return status;
            }
            status = lco_select_phi(ctx, phi,
                                    &ctx->phi_plan.entries[entry_index],
                                    error, error_size);
            if (status != LCO_SUCCESS)
               return status;
            continue;
         }
         if (instr->type == nir_instr_type_jump) {
            bool terminated = false;
            status = lco_select_jump(ctx, cur_block,
                                     nir_instr_as_jump(instr), &terminated,
                                     error, error_size);
            if (status != LCO_SUCCESS)
               return status;
            if (terminated) {
               block_terminated = true;
               break;
            }
            continue;
         }
         status = lco_select_instruction(ctx, instr, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      }

      if (block_terminated)
         continue;

      struct lco_divergent_loop_entry *loop_preheader =
         lco_divloop_role(&ctx->divergent_loop_plan, cur_block->index, LCO_DIVLOOP_ROLE_PREHEADER);
      if (loop_preheader &&
          (!lco_build_s_mov_b32(&ctx->builder,
                                loop_preheader->restore_mask,
                                ctx->program->logical_exec) ||
           !lco_build_p_copy(&ctx->builder,
                             loop_preheader->pending_mask,
                             ctx->program->logical_exec))) {
         status = lco_isel_error(error, error_size,
                                 lco_builder_failure(ctx),
                                 "failed to save a divergent loop mask");
         return status;
      }

      status = lco_emit_phi_copies(ctx, cur_block, &ctx->phi_plan, error,
                                   error_size);
      if (status != LCO_SUCCESS)
         return status;

      struct lco_divergent_if_entry *div_if_then_exit =
         lco_divif_role(&ctx->divergent_if_plan, cur_block->index, LCO_DIVIF_ROLE_THEN_EXIT);
      /* A mirror early-exit's then arm is the empty continue: it must fall
       * through into the else (break) block, whose jump is suppressed, and
       * then into the block after the if.  Emitting a branch here would skip
       * the else block; layout already puts the continue target right after
       * the empty else, and the break block is empty of work. */
      if (div_if_then_exit && div_if_then_exit->mirror)
         continue;
      if (div_if_then_exit) {
         /* The then exit either branches to the merge or falls through into
          * the else entry (the shape the planner now accepts). */
         if (!cur_block->successors[0] ||
             (cur_block->successors[0] != div_if_then_exit->merge &&
              cur_block->successors[0] != div_if_then_exit->else_entry)) {
            status = lco_isel_error(
               error, error_size, LCO_ERROR_UNSUPPORTED,
               "divergent if then arm has a non-canonical exit");
            return status;
         }
         /* Its prologue installs the saved else mask, so execute both lane
          * subsets even when NIR placed another block between the arms.
          * An arm with an empty mask must be skipped entirely: its scalar
          * instructions execute unconditionally and would overwrite the
          * values the other arm already produced for the active lanes. */
         if (ctx->builder.block->index + 1 ==
             div_if_then_exit->else_entry->index) {
            if (!lco_build_czb(&ctx->builder, div_if_then_exit->else_mask,
                               lco_constant(div_if_then_exit->merge->index))) {
               status = lco_isel_error(
                  error, error_size, lco_builder_failure(ctx),
                  "failed to skip an empty divergent if else arm");
               return status;
            }
            continue;
         }
         /* The else arm is not the next block in layout order, so the
          * fall-through path needs an explicit branch to the merge.  cb is
          * itself a terminator, so the unconditional branch cannot share
          * its block: it lives in a trampoline block.  (The historical form
          * emitted both into one block; lco_builder_insert refuses any
          * instruction after a terminator, so the second branch was never
          * inserted and every shader whose then arm ends in a per-lane
          * conditional emit failed with "failed to branch from divergent if
          * then to else" - including the "if (i < n) { EmitVertex(); }"
          * shape that a per-lane emit loop lowers to.)
          *
          * Polarity: cb branches when its condition is non-zero ([HW]
          * tmp/branch_probe: czb branches when it is zero), so cb on the
          * else mask enters the else arm exactly when that arm has work. */
         struct lco_block *div_if_skip =
            lco_program_create_block(ctx->program);
         if (!div_if_skip ||
             !lco_build_cb(&ctx->builder, div_if_then_exit->else_mask,
                           lco_constant(div_if_then_exit->else_entry->index))) {
            status = lco_isel_error(
               error, error_size, lco_builder_failure(ctx),
               "failed to branch from divergent if then to else");
            return status;
         }
         ctx->builder = lco_builder_init(ctx->program, div_if_skip);
         if (!lco_build_b(&ctx->builder,
                          lco_constant(div_if_then_exit->merge->index))) {
            status = lco_isel_error(
               error, error_size, lco_builder_failure(ctx),
               "failed to branch from a divergent if arm to the merge");
            return status;
         }
         continue;
      }

      const unsigned num_succ = !!cur_block->successors[0] +
                                 !!cur_block->successors[1];
      if (lco_debug_enabled(LCO_DEBUG_CFG))
         fprintf(stderr, "loong: cfg block %u succ=%u/%u\n",
                 cur_block->index,
                 cur_block->successors[0] ? cur_block->successors[0]->index
                                          : ~0u,
                 cur_block->successors[1] ? cur_block->successors[1]->index
                                          : ~0u);
      if (num_succ == 1) {
         /* A single successor falls through when it is the next block in
          * layout order; otherwise emit an unconditional branch. */
         const uint32_t succ = cur_block->successors[0]->index;
         if (succ != ctx->builder.block->index + 1) {
            if (!lco_build_b(&ctx->builder, lco_constant(succ))) {
               status = lco_isel_error(error, error_size,
                                       lco_builder_failure(ctx),
                                       "failed to emit an unconditional branch");
               return status;
            }
         }
      } else if (num_succ == 2) {
         bool branch_skip = false;
         status = lco_select_program_branch(ctx, cur_block, impl, program,
                                            exec, error, error_size,
                                            &branch_skip);
         if (status != LCO_SUCCESS)
            return status;
         if (branch_skip)
            continue;
      } else if (num_succ > 2) {
         status = lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                                 "branches with more than two successors are not implemented");
         return status;
      }
   }
   return LCO_SUCCESS;
}



/* Values the selection setup computes before the isel context exists.  The
 * setup is split into begin/shape/context, and these are what crosses the
 * boundaries (P1-CLN-02). */
struct lco_select_shape {
   nir_function_impl *impl;
   struct lco_varying_masks stage_masks;
   struct lco_varying_masks gs_input_masks;
   struct lco_varying_masks gs_output_masks;
   struct lco_varying_layout geometry_varyings;
   bool writes_edge_flag;
   bool writes_position_misc;
   bool near_plane_clip;
   unsigned clip_distance_count;
   unsigned vertex_position_channels;
};


static enum lco_status
lco_select_program_begin(nir_shader *nir, const struct lco_compile_options *options,
                        struct lco_program *program, struct lco_select_shape *shape,
                        char *error, size_t error_size)
{
   if (!nir || !program)
      return LCO_ERROR_INVALID_ARGUMENT;

   /* Vertex, geometry, fragment and compute are the stages this selector
    * implements.  The enum range check that used to stand here also admitted
    * MESA_SHADER_TESS_CTRL and MESA_SHADER_TESS_EVAL (their enum values sit
    * between VERTEX and COMPUTE), which then failed later with a message that
    * did not name the stage.  Reject everything else up front, by name. */
   switch (nir->info.stage) {
   case MESA_SHADER_VERTEX:
   case MESA_SHADER_GEOMETRY:
   case MESA_SHADER_FRAGMENT:
   case MESA_SHADER_COMPUTE:
      break;
   default:
      if (error && error_size) {
         snprintf(error, error_size,
                  "shader stage %s is not implemented",
                  _mesa_shader_stage_to_string(nir->info.stage));
      }
      return LCO_ERROR_UNSUPPORTED;
   }

   /* Compute shaders may now use workgroup shared memory: the LDS load/store
    * opcodes and their selectors exist (lco_select_shared_access), and the
    * workgroup barrier is modeled.  Scratch/private memory is no longer refused
    * either: its per-lane private segment base is supplied by the driver, which
    * allocates a scratch BO sized from this shader`s nir->scratch_size and
    * describes it through EN_SGPR_PRIVATE_BUFFER, EN_SGPR_FLAT_PRIVATE_INIT and
    * EN_SGPR_PRIVATE_SIZE (loongvk_compute.c).  The flat load/store and atomic
    * carriers were already selected here, so nothing else was missing.  The
    * comment that stood here claimed the base was something nothing supplied
    * yet; that stopped being true when the driver started filling those three
    * fields, and a stale justification is worse than none. */
   if (nir->info.shared_size && nir->info.stage != MESA_SHADER_COMPUTE) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "shared memory is only modeled for the compute workgroup");
   }


   if (lco_clip_cull_payload_count(nir) > LCO_CLIP_DISTANCES) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "vertex clip-distance count exceeds LG200's eight-plane payload");
   }

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "NIR shader has no entrypoint");
   }

   if (lco_debug_enabled(LCO_DEBUG_NIR)) {
      fprintf(stderr, "loong: program varyings for stage %u\n",
              (unsigned)nir->info.stage);
   }

   nir_index_blocks(impl);
   nir_index_ssa_defs(impl);

   lco_program_init(program, nir->info.stage);
   /* The launch has to reserve the LDS this shader needs; carry the size out so
    * the driver can place it in the kernel descriptor and the resource word.
    * This must come after lco_program_init, which clears the struct. */
   program->shared_size = nir->info.shared_size;
   program->scratch_size = nir->scratch_size;
   /* The IR spill sizes its per-invocation LDS slot table from the launch
    * geometry; other stages keep zero, which the spill reads as "no LDS". */
   for (unsigned d = 0; d < 3; ++d)
      program->local_size[d] = (uint16_t)nir->info.workgroup_size[d];
   program->mask_window_shrink =
      options ? options->mask_window_shrink : 0;
   program->uses_xfb =
      nir->xfb_info && nir->xfb_info->output_count;
   if (nir->xfb_info) {
      for (unsigned b = 0; b < NIR_MAX_XFB_BUFFERS; ++b)
         program->xfb_stride[b] = nir->xfb_info->buffers[b].stride;
   }
   program->face_rules_keyed = options && options->target.face_rules_keyed;
   program->face_always_front = options && options->target.face_always_front;
   program->uses_sample_mask =
      nir->info.stage == MESA_SHADER_FRAGMENT &&
      lco_impl_uses_intrinsic(impl, nir_intrinsic_load_sample_mask_in);
   program->uses_frag_coord =
      nir->info.stage == MESA_SHADER_FRAGMENT &&
      lco_impl_uses_intrinsic(impl, nir_intrinsic_load_frag_coord);
   struct lco_varying_masks stage_varying_masks = {0};
   struct lco_varying_masks gs_input_masks = {0};
   struct lco_varying_masks gs_output_masks = {0};
   if (nir->info.stage == MESA_SHADER_VERTEX)
      lco_vs_varying_mask(impl, &stage_varying_masks);
   else if (nir->info.stage == MESA_SHADER_FRAGMENT)
      lco_fs_varying_mask(impl, &stage_varying_masks);
   else if (nir->info.stage == MESA_SHADER_GEOMETRY) {
      lco_gs_varying_mask(nir, nir_var_shader_in, &gs_input_masks);
      lco_gs_varying_mask(nir, nir_var_shader_out, &gs_output_masks);
      /* gl_PrimitiveID: the GS store is a transform-feedback builtin unless
       * the linked pipeline has a fragment reader.  The driver never lets
       * the geometry stage request the window itself (its store exists for
       * transform feedback in any case), so the bit reaches the linked
       * masks only from a consuming fragment stage; exporting the value as
       * a varying also changes the GS record shape, so keep the store out
       * of the varying plane when no consumer exists. */
      if (!(options &&
            (options->frontend.varying_masks.flat & VARYING_BIT_PRIMITIVE_ID))) {
         gs_output_masks.flat &= ~VARYING_BIT_PRIMITIVE_ID;
         gs_output_masks.smooth &= ~VARYING_BIT_PRIMITIVE_ID;
         gs_output_masks.noperspective &= ~VARYING_BIT_PRIMITIVE_ID;
      }
      stage_varying_masks.smooth = gs_input_masks.smooth |
                                   gs_output_masks.smooth;
      stage_varying_masks.flat = gs_input_masks.flat |
                                 gs_output_masks.flat;
      stage_varying_masks.noperspective =
         gs_input_masks.noperspective | gs_output_masks.noperspective;
   }
   if (program->uses_sample_mask && stage_varying_masks.smooth &&
       stage_varying_masks.noperspective) {
      lco_program_finish(program);
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
          "line smoothing with mixed smooth and noperspective inputs requires "
          "an unreviewed entry layout");
   }
   /* Measured (tmp/pmp/probe_cov_entry.c, 2026-09-16): the coverage-export
    * window layout does carry gl_FragCoord together with a varying.  With the
    * sample mask raised the barycentrics sit in v0/v1 and gl_FragCoord in
    * v2..v5, while varyings arrive through the interpolator coefficient
    * window (load_sm_interp + v_interp_*), so the two do not overlap.  The
    * probe reads fract(gl_FragCoord.x / 64) and gl_Color.g back exactly
    * (6/10/14/... and 128) with the line-smooth coverage in force, so the
    * former fail-closed gate here was conservative.  The mixed
    * smooth/noperspective case above stays fail-closed. */
   shape->impl = impl;
   shape->stage_masks = stage_varying_masks;
   shape->gs_input_masks = gs_input_masks;
   shape->gs_output_masks = gs_output_masks;
   return LCO_SUCCESS;
}



static void
lco_select_program_shape(nir_shader *nir, const struct lco_compile_options *options,
                        struct lco_program *program, struct lco_select_shape *shape)
{
   nir_function_impl *impl = shape->impl;
   struct lco_varying_masks stage_varying_masks = shape->stage_masks;
   struct lco_varying_masks gs_input_masks = shape->gs_input_masks;
   struct lco_varying_masks gs_output_masks = shape->gs_output_masks;
   struct lco_varying_masks varying_masks = stage_varying_masks;
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      const uint64_t clip_distances =
         VARYING_BIT_CLIP_DIST0 | VARYING_BIT_CLIP_DIST1;
      varying_masks.smooth &= ~clip_distances;
      varying_masks.flat &= ~clip_distances;
      varying_masks.noperspective &= ~clip_distances;
   }
   const bool flat_color =
      options && options->target.flatshade_color;
   if (options &&
       (options->frontend.use_linked_varying_masks ||
        options->frontend.varying_masks.smooth || options->frontend.varying_masks.flat ||
        options->frontend.varying_masks.noperspective))
      varying_masks = options->frontend.varying_masks;
   const uint64_t producer_slots =
      options ? options->frontend.producer_varying_slots : 0;
   /* The geometry stage's output layout keeps the established channel
    * assignment.  LOONG_GS_CLIP_TAIL=1 reordered it (a dense-base tail) and
    * measured strictly worse - 64 failing geometry cases and no pass - so the
    * A/B is gone and the layout below is the only one.
    */
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      lco_allocate_varying_layout(&program->varying_outputs, &varying_masks,
                                  flat_color, producer_slots, false);
      shape->geometry_varyings = program->varying_outputs;
      lco_filter_varying_layout(&program->varying_outputs,
                                &stage_varying_masks);
   } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      lco_allocate_varying_layout(&program->varying_inputs, &varying_masks,
                                  flat_color, producer_slots, false);
      lco_filter_varying_layout(&program->varying_inputs,
                                &stage_varying_masks);
   } else if (nir->info.stage == MESA_SHADER_GEOMETRY) {
      lco_allocate_varying_layout(&program->varying_inputs, &varying_masks,
                                  flat_color, producer_slots, false);
      shape->geometry_varyings = program->varying_inputs;
      lco_filter_varying_layout(&program->varying_inputs, &gs_input_masks);
      lco_allocate_varying_layout(&program->varying_outputs, &varying_masks,
                                  flat_color,
                                  gs_output_masks.smooth | gs_output_masks.flat |
                                     gs_output_masks.noperspective,
                                  false);
      lco_filter_varying_layout(&program->varying_outputs, &gs_output_masks);
   }
   const bool writes_edge_flag =
      nir->info.stage == MESA_SHADER_VERTEX &&
      lco_vs_writes_edge_flag(impl);
   /* gl_PointSize rides the same miscellaneous vector as the edge flag. */
   const bool writes_position_misc =
      nir->info.stage == MESA_SHADER_VERTEX &&
      lco_vs_writes_position_misc(impl);
   const unsigned clip_distance_count =
      nir->info.stage == MESA_SHADER_VERTEX
         ? nir->info.clip_distance_array_size
         : 0;
   const unsigned cull_distance_count =
      nir->info.stage == MESA_SHADER_VERTEX
         ? nir->info.cull_distance_array_size
         : 0;
   /* Vulkan merges gl_CullDistance into the CLIP_DIST payload when the
    * shader has no dedicated CULL_DIST slot, so the payload size is the
    * merged clip+cull count (round 14). */
   const bool cull_merged = lco_cull_distances_merged(nir);
   const unsigned clip_payload_count =
      clip_distance_count + (cull_merged ? cull_distance_count : 0u);
   /* The synthetic near-plane value extends the clip count by one when the
    * pipeline clips at the viewport near plane (round-185).  A merged
    * clip+cull payload has no free channel for it (the merged array already
    * fills the eight reviewed channels), so the emulation is dropped for
    * those shaders: LOONGGPU_DELTA / UNRESOLVED, the near plane is then not
    * clipped (Vulkan requires it), which is invisible to the sampled cases
    * whose vertices sit exactly at ndc z = 0. */
   /* A vertex stage fused into a geometry pipeline never materializes the
    * synthetic near-plane value (the z/w capture at the position store is
    * skipped for geometry pipelines), so charging the extra position channel
    * only widens the block and pushes the producer varyings onto its own
    * clip payload (N=4: both at channels 8-11).  Leave the channel out when
    * the vertex stage feeds a geometry stage. */
   const bool near_plane_clip =
      nir->info.stage == MESA_SHADER_VERTEX && options &&
      !options->target.geometry_pipeline && options->target.near_plane_clip && !cull_merged &&
      clip_payload_count < LCO_CLIP_DISTANCES;
   const unsigned vertex_position_channels =
      lco_vertex_position_channels(clip_payload_count + (near_plane_clip ? 1u : 0u),
                                   writes_position_misc);
   shape->writes_edge_flag = writes_edge_flag;
   shape->writes_position_misc = writes_position_misc;
   shape->near_plane_clip = near_plane_clip;
   shape->clip_distance_count = clip_distance_count;
   shape->vertex_position_channels = vertex_position_channels;
}



static enum lco_status
lco_select_program_context(nir_shader *nir, const struct lco_compile_options *options,
                           struct lco_program *program,
                           const struct lco_select_shape *shape,
                           struct lco_isel_context *ctx, char *error,
                           size_t error_size)
{
   nir_function_impl *impl = shape->impl;
   const bool writes_edge_flag = shape->writes_edge_flag;
   const bool writes_position_misc = shape->writes_position_misc;
   const bool near_plane_clip = shape->near_plane_clip;
   const unsigned clip_distance_count = shape->clip_distance_count;
   const unsigned vertex_position_channels = shape->vertex_position_channels;
   /* Input dimensions describe the preceding vertex stage, independently
    * of the geometry stage's own clip/cull outputs. A valid zero payload is
    * distinct from missing standalone-compiler metadata.
    */
   unsigned gs_producer_payload = 0;
   if (nir->info.stage == MESA_SHADER_GEOMETRY) {
      gs_producer_payload =
         options ? options->abi.producer_distance_payload : 0;
      if (gs_producer_payload == 0 &&
          !(options && options->abi.producer_distance_valid)) {
         if (nir->info.cull_distance_array_size > 0 &&
             !(nir->info.outputs_written &
               (BITFIELD64_BIT(VARYING_SLOT_CULL_DIST0) |
                BITFIELD64_BIT(VARYING_SLOT_CULL_DIST1))))
            gs_producer_payload = nir->info.cull_distance_array_size;
         gs_producer_payload += nir->info.clip_distance_array_size;
      }
      if (near_plane_clip)
         gs_producer_payload += 1;
   }
   const uint64_t gs_input_distance_bits =
      BITFIELD64_BIT(VARYING_SLOT_CLIP_DIST0) |
      BITFIELD64_BIT(VARYING_SLOT_CLIP_DIST1) |
      BITFIELD64_BIT(VARYING_SLOT_CULL_DIST0) |
      BITFIELD64_BIT(VARYING_SLOT_CULL_DIST1);
   unsigned gs_input_slots =
      util_bitcount64(program->varying_inputs.slots &
                      ~gs_input_distance_bits);
   const unsigned gs_varying_count = gs_input_slots;
    const unsigned gs_position_channels =
       lco_vertex_position_channels(gs_producer_payload, false);
   /* Size the ring from the complete producer layout. A consumer may read
    * only a subset without changing the producer's record stride.
    */
   const unsigned producer_varying_count =
       options && options->frontend.producer_varying_slots
          ? (unsigned)util_bitcount64(
               options->frontend.producer_varying_slots &
               ~(BITFIELD64_BIT(VARYING_SLOT_CLIP_DIST0) |
                 BITFIELD64_BIT(VARYING_SLOT_CLIP_DIST1) |
                 BITFIELD64_BIT(VARYING_SLOT_CULL_DIST0) |
                 BITFIELD64_BIT(VARYING_SLOT_CULL_DIST1)))
          : gs_varying_count;
    const unsigned window_varyings =
       MAX2(gs_varying_count, producer_varying_count);
    const unsigned geometry_channel_count =
       nir->info.stage == MESA_SHADER_GEOMETRY
          ? debug_get_num_option(
               "LOONG_GS_INPUT_CHANNELS",
               lco_geometry_ring_channels(gs_position_channels,
                                          window_varyings))
          : 0;
   if (nir->info.stage == MESA_SHADER_GEOMETRY &&
       lco_debug_enabled(LCO_DEBUG_GSWIN))
      fprintf(stderr,
              "GSWIN stage=%u window=%u slots=%u payload=%u posch=%u vch=%u "
              "exp=%u\n",
              (unsigned)nir->info.stage, geometry_channel_count,
              (unsigned)util_bitcount64(program->varying_inputs.slots),
              gs_producer_payload,
              lco_vertex_position_channels(gs_producer_payload, false),
              lco_vertex_varying_channels(&program->varying_inputs),
              program->export_channels);
   unsigned gs_emit_sites = 0;
   bool gs_xfb_assembled = false;
   /* The static-emit record/primitive accounting, banked by the counting
    * walk below and consumed after the geometry block. */
   /* Filled by lco_select_program_gs_setup below.  It has to stay in this
    * scope because the assembled per-site transform-feedback tables are read
    * at the end of the function, and the setup call takes the counting state
    * by value. */
   struct lco_gs_setup_out gs_setup = {0};
   unsigned gs_sio1_size = 97;
   unsigned gs_export_channels = 0;
   unsigned gs_varying_descriptor_base = 64;
   unsigned gs_position_descriptor_base = 32;
   if (nir->info.stage == MESA_SHADER_GEOMETRY) {
      enum lco_status gs_status =
         lco_select_program_gs_setup(
            nir,
            options,
            program, &gs_setup, error,
            error_size);
      if (gs_status != LCO_SUCCESS)
         return gs_status;
      gs_emit_sites = gs_setup.gs_emit_sites;
      gs_export_channels = gs_setup.gs_export_channels;
      gs_position_descriptor_base = gs_setup.gs_position_descriptor_base;
      gs_sio1_size = gs_setup.gs_sio1_size;
      gs_varying_descriptor_base = gs_setup.gs_varying_descriptor_base;
      gs_xfb_assembled = gs_setup.gs_xfb_assembled;
   }
   /* The vertex/geometry boundary is sized by two independent formulas (see
    * the vertex_geometry_channels comment below).  Print this stage's inputs
    * under the same knob the geometry side uses, so a disagreement can be
    * measured instead of inferred. */
   if (lco_debug_enabled(LCO_DEBUG_GSWIN))
      fprintf(stderr,
              "STAGEWIN stage=%u geopipe=%d vary=%u payload_opt=%u clip=%u "
              "cull=%u posch=%u\n",
              (unsigned)nir->info.stage,
              options ? (int)options->target.geometry_pipeline : -1,
              (unsigned)util_bitcount64(program->varying_outputs.slots),
              options ? options->abi.producer_distance_payload : 0,
              (unsigned)nir->info.clip_distance_array_size,
              (unsigned)nir->info.cull_distance_array_size,
              lco_vertex_position_channels(
                 (unsigned)nir->info.clip_distance_array_size +
                    (unsigned)nir->info.cull_distance_array_size,
                 false));
   *ctx = (struct lco_isel_context){
      .debug_coords_wanted = -1,
      .xfb_diag_wanted = -1,
      .nir = nir,
      .impl = impl,
      .options = options,
      .program = program,
      .shader_writes_edge_flag = writes_position_misc,
      .vertex_position_channels = vertex_position_channels,
      .near_plane_clip = near_plane_clip,
      .vertex_writes_layer =
         nir->info.stage == MESA_SHADER_VERTEX &&
         (nir->info.outputs_written & BITFIELD64_BIT(VARYING_SLOT_LAYER)) != 0,
      .near_plane_channel =
         near_plane_clip
            ? lco_clip_distance_position_base(
                 clip_distance_count + 1, writes_edge_flag) +
                 clip_distance_count
            : 0u,

      .vertex_varying_channels =
         nir->info.stage == MESA_SHADER_VERTEX
            ? lco_vertex_varying_channels(&program->varying_outputs)
            : 0,
      .vertex_varying_offset =
         (vertex_position_channels / 4) * 0x0200,
      /* Both sides use the producer's position block and generic count. */
       .vertex_geometry_channels =
         nir->info.stage == MESA_SHADER_VERTEX &&
               options && options->target.geometry_pipeline
            ? (debug_get_num_option("LOONG_GS_RING_WINDOW", 0)
                  ? (unsigned)debug_get_num_option("LOONG_GS_RING_WINDOW", 0)
                  : lco_geometry_ring_channels(
                       vertex_position_channels,
                       (unsigned)util_bitcount64(
                          program->varying_outputs.slots &
                          ~(BITFIELD64_BIT(VARYING_SLOT_CLIP_DIST0) |
                            BITFIELD64_BIT(VARYING_SLOT_CLIP_DIST1) |
                            BITFIELD64_BIT(VARYING_SLOT_CULL_DIST0) |
                            BITFIELD64_BIT(VARYING_SLOT_CULL_DIST1)))))
            : 0,
      .gs_input_channels = geometry_channel_count,
      .geometry_varyings = shape->geometry_varyings,
      .gs_emit_sites = gs_emit_sites,
      .gs_xfb_assemble = gs_xfb_assembled,
      .gs_xfb_record_span = program->geometry_xfb_record_span,
      .gs_dynamic_route = program->geometry_dynamic_emit,
      .gs_last_emit = NULL,
      .gs_read_count = 0,
      .gs_sio1_size = gs_sio1_size,
      .gs_export_channels = gs_export_channels,
      .gs_varying_descriptor_base = gs_varying_descriptor_base,
      .gs_position_descriptor_base = gs_position_descriptor_base,
      .gs_position_quads = gs_setup.gs_position_quads ? gs_setup.gs_position_quads : 1,
       .gs_distance_groups = gs_setup.gs_distance_groups,
       .gs_record_special = gs_setup.gs_record_special,
   };
   /* The initializer above used to carry a stray expression right after the
    * vertex_geometry_channels field (missing designator, introduced by
    * 40e82c25989).  A designator-less entry initialises the *next* member,
    * so it set fragment_output_mask to the geometry SIO0 window, 12 (0xc).
    * A fragment shader that writes four colour targets plus gl_SampleMask
    * then failed to compile with "fragment output target is written more
    * than once", because bit 2 was already recorded when DATA2 was
    * selected.  The expression was dead -- vertex_geometry_channels is only
    * read on the vertex path and already had the value it wanted -- and is
    * removed; the mask comes from the implicit zero initialisation again.
    * With the 4x-MRT gate open this alone moves 19 rows from Fail to
    * Pass. */

   /* Each emit site's assembled record offsets, banked by the counting
    * walk above.  The selection pass cannot recompute them without a
    * second walk, and the static emitter needs them while it builds the
    * stores. */
   if (gs_xfb_assembled && nir->info.stage == MESA_SHADER_GEOMETRY) {
      for (unsigned s = 0; s < LCO_GS_MAX_EMITS; ++s) {
         ctx->gs_xfb_site_record_count[s] =
            gs_setup.gs_xfb_site_record_count[s];
         for (unsigned k = 0;
              k < gs_setup.gs_xfb_site_record_count[s]; ++k)
            ctx->gs_xfb_site_records[s][k] =
               gs_setup.gs_xfb_site_records[s][k];
      }
   }
   return LCO_SUCCESS;
}



/* Every refusal has to leave a diagnostic: the driver prints it, and the
 * structured failure reason now exists for the same purpose.  The body has
 * many OOM returns that only set the status, so the wrapper fills the gap
 * once instead of at each return. */
/* The value table is filled while selecting (lco_set_ssa).  Compare it against
 * the selector's own record once the last definition is in: a row that
 * disagrees means a path built a wide value without going through lco_set_ssa,
 * and every later pass that trusts the table would then be reading a different
 * IR than the selector produced.  The check is cheap (one row per SSA
 * definition) and runs on every compile, not behind a flag. */
static enum lco_status
lco_verify_value_table(const struct lco_isel_context *ctx, char *error,
                       size_t error_size)
{
   for (size_t i = 0; i < ctx->impl->ssa_alloc; ++i) {
      if (!ctx->ssa_mapped[i])
         continue;
      const struct lco_isel_value *value = &ctx->ssa_values[i];
      if (!value->value_id)
         continue; /* a constant, not a value in a register file */
      const struct lco_value *row =
         lco_program_value(ctx->program, value->value_id);
      if (!row)
         return lco_isel_errorf(error, error_size, LCO_ERROR_INVALID_IR,
                                "SSA value %zu names value row %u, which the "
                               "program does not have", i, value->value_id);
      /* A stated contiguity has to reach the row unchanged; an unstated one is
       * the row's own business (it derives it from the defining instruction's
       * contract), so only a statement that got lost is an error. */
      const bool stated =
         value->contiguity == LCO_ISEL_CONTIGUITY_LINEAR;
      if (row->components != value->num_components ||
          row->bits != value->bit_size ||
          (value->contiguity != LCO_ISEL_CONTIGUITY_UNSET &&
           row->linear != stated))
         return lco_isel_errorf(
            error, error_size, LCO_ERROR_INVALID_IR,
            "SSA value %zu recorded %u components of %u bits (contiguity %d) "
            "but its row says %u of %u (contiguous %d)", i,
            (unsigned)value->num_components, (unsigned)value->bit_size,
            (int)value->contiguity, (unsigned)row->components,
            (unsigned)row->bits, (int)row->linear);
   }
   return LCO_SUCCESS;
}

/* A loop the compiler has no plan for, once a per-lane break is in it.
 *
 * The divergent loop plan is described entirely by the loop's terminator: which
 * lanes keep iterating, which leave, and where the exit's phis are copied.  A
 * loop that nir_loop_analyze cannot describe at all (no limiting terminator)
 * therefore has no plan, and the selector's remaining route for a break is a
 * wave-wide branch - which is only right when the break is taken by every lane
 * of the wave.  The GL switch-with-fall-through lowering produces exactly that:
 * the whole switch becomes one loop and "case 3 does not break" becomes a
 * per-lane break in the middle of an arm (review N29: Vulkan's front end built
 * a shape the compiler refused, this one was accepted and drew the wrong
 * pixels).  Refuse it on both front ends until the shape is implemented (M4)
 * rather than emit code that breaks the wave. */
/* The shape the GL front end gives a switch with a fall-through case: one loop
 * around the whole switch whose body starts with an if whose then arm is empty
 * (the case that did not match), whose break sits in the middle of the else
 * arm, and which therefore has no limiting terminator - the loop's only exit is
 * the break chain.  That is the shape review N29 measured drawing the wrong
 * pixels while Vulkan's front end refused its own variant; name it exactly
 * instead of rejecting every loop a plan does not own, because the wave-wide
 * exit route is still correct (and used) for the shapes that were reviewed. */
static bool
lco_loop_is_switch_body(nir_loop *loop)
{
   if (loop->info->limiting_terminator)
      return false;
   nir_block *header = nir_loop_first_block(loop);
   if (!header)
      return false;
   nir_cf_node *first = nir_cf_node_next(&header->cf_node);
   if (!first || first->type != nir_cf_node_if)
      return false;
   nir_if *nif = nir_cf_node_as_if(first);
   nir_block *then_arm = nir_if_first_then_block(nif);
   nir_block *then_exit = nir_if_last_then_block(nif);
   return then_arm == then_exit && exec_list_is_empty(&then_exit->instr_list) &&
          nir_if_first_else_block(nif) != nir_if_last_else_block(nif);
}

static bool
lco_find_unplanned_loop_break(struct exec_list *list,
                              const struct lco_divergent_loop_plan *plan,
                              nir_loop **rejected)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (lco_find_unplanned_loop_break(&nif->then_list, plan, rejected) ||
             lco_find_unplanned_loop_break(&nif->else_list, plan, rejected))
            return true;
         continue;
      }
      if (node->type != nir_cf_node_loop)
         continue;
      nir_loop *loop = nir_cf_node_as_loop(node);
      if (lco_find_unplanned_loop_break(&loop->body, plan, rejected) ||
          lco_find_unplanned_loop_break(&loop->continue_list, plan, rejected))
         return true;
      if (loop->divergent_break && !lco_divloop_for_loop(plan, loop) &&
          lco_loop_is_switch_body(loop)) {
         *rejected = loop;
         return true;
      }
   }
   return false;
}

/* Every refusal has to leave a diagnostic: the driver prints it, and the
 * structured failure reason now exists for the same purpose.  The body has
 * many OOM returns that only set the status, so the wrapper fills the gap
 * once instead of at each return. */
static enum lco_status
lco_select_program_impl(nir_shader *nir,
                        const struct lco_compile_options *options,
                        struct lco_program *program, char *error,
                        size_t error_size)
{
   /* Driver-injected compute ABI is all-or-nothing: the dispatch-base global
    * offset is read from the implicit block, so staging the former without the
    * latter would make the selector believe it has a base it can never load.
    * The block is an 8-byte-aligned HSA structure; an unaligned offset is a
    * driver bug, not something to round here. */
   if (nir && nir->info.stage == MESA_SHADER_COMPUTE && options &&
       options->abi.xfb_payload_offset != 0) {
      if (error && error_size)
         snprintf(error, error_size,
                  "xfb payload offset is invalid on a compute shader");
      return LCO_ERROR_UNSUPPORTED;
   }
   if (nir && nir->info.stage == MESA_SHADER_COMPUTE && options) {
      if (options->abi.cs_global_offset_staged &&
          !options->abi.cs_implicit_arg_staged) {
         if (error && error_size)
            snprintf(error, error_size,
                     "compute global offset requires the staged implicit "
                     "argument block");
         return LCO_ERROR_UNSUPPORTED;
      }
      if (options->abi.cs_implicit_arg_staged &&
          (options->abi.cs_implicit_arg_offset & 7)) {
         if (error && error_size)
            snprintf(error, error_size,
                     "compute implicit argument offset 0x%x is not 8-byte "
                     "aligned",
                     options->abi.cs_implicit_arg_offset);
         return LCO_ERROR_UNSUPPORTED;
      }
   }
   struct lco_select_shape shape = {0};
   enum lco_status setup_status =
      lco_select_program_begin(nir, options, program, &shape, error,
                               error_size);
   if (setup_status != LCO_SUCCESS)
      return setup_status;
   lco_select_program_shape(nir, options, program, &shape);
   struct lco_isel_context ctx;
   setup_status = lco_select_program_context(nir, options, program, &shape,
                                             &ctx, error, error_size);
   if (setup_status != LCO_SUCCESS)
      return setup_status;
   nir_function_impl *impl = shape.impl;

   if (!lco_phi_plan_build(&ctx.phi_plan, impl, error, error_size)) {
      if (error && error_size)
         snprintf(error, error_size, "out of memory building the phi plan");
      /* lco_phi_plan_build can fail after it has allocated part of the plan,
       * so it needs the same cleanup every sibling failure path performs. */
      lco_phi_plan_finish(&ctx.phi_plan);
      lco_program_finish(program);
      return LCO_ERROR_OUT_OF_MEMORY;
   }

   /* The loop plan is built first: the if planner asks it whether a per-lane
    * break's loop carries a mask value the break can narrow (P4). */
   if (!lco_divergent_loop_plan_build(&ctx.divergent_loop_plan, nir, impl,
                                      program)) {
      if (error && error_size)
         snprintf(error, error_size,
                  "out of memory building the divergent loop plan");
      lco_phi_plan_finish(&ctx.phi_plan);
      lco_program_finish(program);
      return LCO_ERROR_OUT_OF_MEMORY;
   }

   /* A switch body's per-lane break has no plan and no reviewed route: reject
    * it here instead of letting the jump fall through to a wave-wide branch
    * that leaves the loop for every lane (review N29). */
   nir_loop *unplanned_loop = NULL;
   if (lco_find_unplanned_loop_break(&impl->body, &ctx.divergent_loop_plan,
                                     &unplanned_loop)) {
      if (error && error_size)
         snprintf(error, error_size,
                  "a per-lane break in a switch-shaped loop is not selectable "
                  "yet: the loop has no limiting terminator and no divergent "
                  "loop plan owns it, so its break would leave the loop for "
                  "the whole wave (review N29; the Vulkan front end builds the "
                  "mirror shape, which this compiler already refuses)");
      lco_phi_plan_finish(&ctx.phi_plan);
      lco_divergent_loop_plan_finish(&ctx.divergent_loop_plan);
      lco_program_finish(program);
      return LCO_ERROR_UNSUPPORTED;
   }

   const enum lco_status if_plan_status = lco_divergent_if_plan_build(
      &ctx.divergent_if_plan, nir, impl, program, &ctx.divergent_loop_plan);
   if (if_plan_status != LCO_SUCCESS) {
      /* A block claimed by two divergent ifs is an unsupported shape, not an
       * allocation failure: the driver maps the two statuses to different
       * Vulkan results. */
      if (error && error_size)
         snprintf(error, error_size,
                  if_plan_status == LCO_ERROR_OUT_OF_MEMORY
                     ? "out of memory building the divergent if plan"
                     : "unsupported divergent if shape (%s)",
                  ctx.divergent_if_plan.conflict[0]
                     ? ctx.divergent_if_plan.conflict
                     : "plan index conflict");
      lco_phi_plan_finish(&ctx.phi_plan);
      lco_divergent_if_plan_finish(&ctx.divergent_if_plan);
      lco_divergent_loop_plan_finish(&ctx.divergent_loop_plan);
      lco_program_finish(program);
      return if_plan_status;
   }

   /* P3-3: record which shape tables this program populated, and which blocks
    * carry more than one role, before any of them is used. */
   lco_divergent_shape_census(&ctx.divergent_if_plan, &ctx.divergent_loop_plan);

   /* A per-lane bounded loop ("for (i = 0; i < n; i++)" with n differing
    * between the primitives in the wave) that carries EmitVertex must not
    * be compiled: the divergent-loop plan narrows the execution mask inside
    * the loop, and on this ring that combination wedges the gfx job - the
    * submit never completes, the kernel logs "ring gfx timeout" and resets
    * the GPU, which on a desktop resume kills the compositor's GL state.
    *
    * Minimal reproducers (tmp/gs-xprobe, ONE point primitive is enough):
    *   rt/rt2   bound read from a GS input varying           -> wedge
    *   rx/x5    single emit per iteration                    -> wedge
    *   rx/x1    bound from gl_PrimitiveIDIn                  -> wedge
    *   rc/c1..c3 bound from gl_PrimitiveIDIn, varying derived -> wedge
    *   rl/L2    loop-invariant varying computed by 4 muls    -> wedge
    *   rp/p1..p3 one multiply / swizzle / position reuse     -> wedge
    *   rts/n1..3  bound 1, 2, 3 (iteration count is not it)  -> wedge
    *   mvs/mv8..128 declared 8..128 (window size is not it)  -> wedge
    *   rz/z1, rw/w1, re/e1..e3, rd/d1, rm/m1                 -> wedge
    * The same shaders with a wave-uniform bound (ru/L2u, ru/C2u, rt7,
    * rtc/a) render correctly, and so do the per-lane loops whose emitted
    * varying is a plain copy of the input read (rm/m2, o10100c, rl/L3,
    * rz/z3, rw/w2, rd/e4), so neither the plan nor the counter-keyed
    * recipe is broken on its own - the defect lives in their combination.
    *
    * lco_uniformize_emit_loops() now rewrites this shape before instruction
    * selection - the loop keeps its body but takes a wave-uniform trip count
    * and the original per-lane condition moves onto an inner guard - and with
    * that lowering the shapes above compile, render and no longer touch the
    * ring: dEQP-VK.geometry.basic.output_10_and_100 (the case that reset the
    * GPU on 2026-09-11 13:22) passes, and a full dEQP-VK.geometry.* run is
    * 93 Pass / 89 Fail / 17 NotSupported with zero ring timeouts
    * (tmp/gs-xprobe/r55/full).
    *
    * This check therefore stays only as a backstop for the shapes the
    * lowering declines - an emitter nested inside a conditional, a loop with
    * a continue construct, a body it cannot identify.  Those still would take
    * the machine down, so they are refused instead of submitted.
    * LOONG_GS_ALLOW_DIVERGENT_EMIT_LOOP=1 bypasses both the lowering and this
    * check for A/B work on a machine that can tolerate the reset.
    *
    * Cost of the refusal when the lowering does not apply, measured on
    * dEQP-VK.geometry.basic.* with one binary (tmp/gs-xprobe/r52/
    * narrow-{off,on}): 6 Pass/8 Fail with the escape hatch vs 4 Pass/10 Fail
    * with the refusal.  The two cases that move (output_10_and_100,
    * output_100_and_10) are the flaky runtime-count pair - one of them is
    * what wedged the machine on 2026-09-11 13:22 - so they trade an
    * occasional pass for a deterministic, hang-free failure.
    */
   struct lco_gs_emit_count gs_emit_in_loop = {0};
   lco_gs_cf_count_emits(&impl->body, false, &gs_emit_in_loop);
   if (gs_emit_in_loop.dynamic &&
       !lco_flag_value(LCO_FLAG_GS_ALLOW_DIVERGENT_EMIT_LOOP)) {
      /* Scan the loops that actually carry emitters: a per-lane trip count
       * is what the plan keys on, so test the loop terminators directly
       * instead of relying on the canonical plan shape (a loop the plan
       * declines to canonicalize would otherwise slip through). */
      if (lco_gs_emit_loop_is_divergent(&impl->body)) {
         if (error && error_size)
            snprintf(error, error_size,
                     "geometry emission inside a per-lane bounded loop is "
                     "not supported on LG200 (the divergent-loop execution "
                     "mask wedges the gfx ring); make the emit count "
                     "wave-uniform or move the emitters out of the loop");
         lco_phi_plan_finish(&ctx.phi_plan);
         lco_divergent_if_plan_finish(&ctx.divergent_if_plan);
         lco_divergent_loop_plan_finish(&ctx.divergent_loop_plan);
         lco_program_finish(program);
         return LCO_ERROR_UNSUPPORTED;
      }
   }

   /* A texture fetch feeding a discard inside a runtime-count loop wedges the
    * gfx ring on this part (see lco_loop_has_tex_terminate): the job never
    * retires, the kernel times the ring out, quarantines the pipe and resets,
    * and on a desktop that is a frozen compositor.  Refuse the draw instead of
    * submitting it; LOONG_ALLOW_TEX_DISCARD_LOOP=1 restores submission for A/B
    * work on a machine that can tolerate the reset. */
   if (lco_loop_has_tex_terminate(&impl->body) &&
       !lco_flag_value(LCO_FLAG_ALLOW_TEX_DISCARD_LOOP)) {
      if (error && error_size)
         snprintf(error, error_size,
                  "a texture fetch that feeds a discard inside a runtime-count "
                  "loop wedges the LG200 gfx ring; the shader is refused");
      lco_phi_plan_finish(&ctx.phi_plan);
      lco_divergent_if_plan_finish(&ctx.divergent_if_plan);
      lco_divergent_loop_plan_finish(&ctx.divergent_loop_plan);
      lco_program_finish(program);
      return LCO_ERROR_UNSUPPORTED;
   }

   ctx.ssa_values = calloc(impl->ssa_alloc, sizeof(*ctx.ssa_values));
   ctx.ssa_mapped = calloc(impl->ssa_alloc, sizeof(*ctx.ssa_mapped));
   if (impl->ssa_alloc && (!ctx.ssa_values || !ctx.ssa_mapped)) {
      lco_phi_plan_finish(&ctx.phi_plan);
      lco_divergent_if_plan_finish(&ctx.divergent_if_plan);
      lco_divergent_loop_plan_finish(&ctx.divergent_loop_plan);
      free(ctx.ssa_values);
      free(ctx.ssa_mapped);
      lco_program_finish(program);
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "out of memory");
   }

   enum lco_status status = LCO_SUCCESS;
   status = lco_phi_preallocate_temps(&ctx, &ctx.phi_plan, error,
                                      error_size);
   if (status != LCO_SUCCESS) {
      lco_phi_plan_finish(&ctx.phi_plan);
      lco_divergent_if_plan_finish(&ctx.divergent_if_plan);
      lco_divergent_loop_plan_finish(&ctx.divergent_loop_plan);
      free(ctx.ssa_values);
      free(ctx.ssa_mapped);
      lco_program_finish(program);
      return status;
   }

   /* A terminate must narrow the tracked exact mask, not just p0: the
    * divergent if/loop plans and the final lco_restore_wqm rebuild p0 from
    * this mask, so leaving it stale re-enables terminated lanes at the
    * export.  Terminating shaders therefore keep the mask in the fixed ABI
    * SGPR, which the terminate can update in place (a TEMP would be a second
    * SSA definition). */
   const bool uses_terminate = lco_shader_uses_terminate(impl);
   if (lco_shader_needs_wqm(nir, impl)) {
      program->uses_wqm = true;
      ctx.has_demote = lco_shader_uses_demote(impl);
      ctx.program->saved_exec =
         (ctx.has_demote || uses_terminate)
            ? lco_fixed(LCO_REG_SGPR,
                        LCO_ABI_FRAGMENT_EXACT_MASK_SGPR)
            : lco_temp(program, LCO_REG_SGPR);
      ctx.program->logical_exec = ctx.program->saved_exec;
   } else if (uses_terminate) {
      ctx.program->saved_exec =
         lco_fixed(LCO_REG_SGPR, LCO_ABI_FRAGMENT_EXACT_MASK_SGPR);
      ctx.program->logical_exec = ctx.program->saved_exec;
   } else {
      /* Track the active mask in an ordinary scalar register instead of
       * reading the active-mask special register back: a scalar read of
       * that register is state dependent, so a value this shader installed
       * cannot be recovered from it.  The incoming mask is read once in
       * block 0, before this shader writes the register. */
      ctx.program->logical_exec = lco_temp(program, LCO_REG_SGPR);
   }
   /* The entry capture keeps its own record: selecting a block rewrites
    * logical_exec to mirror the mask installed there, so by the time the
    * entry setup is emitted the field names some mask temporary. */
   program->entry_exec = program->logical_exec;
   /* The entry mask itself is emitted once the CFG is final (see the
    * lco_emit_entry_setup call after lco_select_program_blocks), not from
    * inside the block loop: emitting it into block 0 while that block was
    * still being filled let scalar descriptor loads that were banked into an
    * entry-block loop preheader land in front of the pair, and the packer
    * rejected the shader because the WQM setup was not at the top of the
    * entry block.  The flag records the debt until it is paid; a frontend
    * that does not run the selector can leave it set for the pipeline. */
   program->entry_mask_pending = true;

   /* LCO branch operands encode NIR successor block indices directly.  The
    * GS emitter may allocate auxiliary window and dispatch blocks while a
    * NIR block is being selected, so allocate the complete NIR CFG first.
    * Auxiliary blocks then append after this stable index domain instead of
    * shifting a loop back-edge onto an emitter continuation block. */
   const bool geometry_cfg = program->stage == MESA_SHADER_GEOMETRY;
   /* nir_foreach_block excludes end_block.  GS continuations must also
    * leave its index free for the common stream export epilogue. */
   for (unsigned i = 0; i < impl->num_blocks + geometry_cfg; ++i) {
      if (!lco_program_create_block(program)) {
         status = LCO_ERROR_OUT_OF_MEMORY;
         goto done;
      }
   }

   status = lco_select_program_blocks(&ctx, nir, impl, program, error,
                                           error_size);
   if (status != LCO_SUCCESS)
      goto done;

   lco_phi_plan_order_sources(&ctx.phi_plan);

   /* The ABI entry mask is emitted here, not from inside the block loop: it
    * belongs first in block 0, and emitting it while the block was still being
    * filled let scalar descriptor loads that were banked into an entry-block
    * loop preheader land in front of it (deqp
    * shaders.discard.dynamic_loop_texture then failed preparation with "the
    * WQM mask setup is not at the top of the entry block").  The exec-mask
    * module owns the emitter; the pipeline pays the same debt for a program
    * that arrives without it (lco_compile_program). */
   if (!lco_emit_entry_setup(program, error, error_size)) {
      status = program->failure == LCO_FAILURE_OUT_OF_MEMORY
                  ? LCO_ERROR_OUT_OF_MEMORY
                  : LCO_ERROR_INVALID_IR;
      goto done;
   }

   if (ctx.edge_flag_pending) {
      status = lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                              "vertex edge flag requires a position export");
      goto done;
   }

   if (geometry_cfg)
      ctx.builder = lco_builder_init(program,
                                     program->blocks[impl->end_block->index]);

   status = lco_restore_wqm(&ctx, error, error_size);
   if (status != LCO_SUCCESS)
      goto done;

   /* The fragment input configuration selects the coefficient streams the
    * interpolator generates, one enable bit per barycentric carrier
    * (closed captures,
    * docs/mesa/probe-results/lg200-fragment-input-msaa-centroid/):
    * 0x2 perspective (v2/v3), 0x4 perspective centroid (v4/v5), 0x20 linear
    * (v8/v9), 0x40 linear centroid (v10/v11).  Measured words: all-smooth
    * 0x2, mixed smooth/flat/noperspective 0x22, flat-only and
    * noperspective-only 0x20, interp-centroid-msaa 0x4,
    * interp-centroid-noperspective 0x40.  On our hardware flat-only and
    * smooth-only draws both work with bit 0x2 (the flat constant path is
    * delivered through the same input window), so flat keeps 0x2; a
    * fragment shader without varying reads keeps the non-perspective
    * default.  The interpolator only computes the centroid pairs when
    * their bit is set, which is what rounds 166/195 missed by swapping the
    * VGPR pair alone. */
   if (program->stage == MESA_SHADER_FRAGMENT)
      lco_setup_fragment_input(program);

   /* Synthetic near-plane clip (round-185): export NDC z (position.z /
    * position.w) into the last clip payload channel so the driver can
    * raise one extra clip-plane bit; the LG200 rasterizer has no native
    * near-plane clip (a z=-0.5 quad is drawn, the far side clips). */
   if (ctx.program->stage == MESA_SHADER_VERTEX && ctx.near_plane_clip &&
       ctx.position_written &&
       ctx.position_z.kind != LCO_INDEX_UNDEF &&
       ctx.position_w.kind != LCO_INDEX_UNDEF) {
      status = lco_emit_near_plane_clip(&ctx, error, error_size);
      if (status != LCO_SUCCESS)
         goto done;
   }

   status = lco_emit_shader_export(&ctx, error, error_size);
   if (status != LCO_SUCCESS)
      goto done;

   /*
    * R3-19: a compute shader that executed a workgroup barrier closes
    * with a full-domain check before its exit, completing the vendor's
    * measured n+1 barrier contract (see lco_select_barrier).  Shaders
    * without a workgroup barrier keep their previous exit sequence.
    */
   if (ctx.workgroup_barrier_fronted &&
       ctx.program->stage == MESA_SHADER_COMPUTE &&
       !lco_build_check(&ctx.builder)) {
      status = LCO_ERROR_OUT_OF_MEMORY;
      if (error && error_size)
         snprintf(error, error_size,
                  "failed to close the workgroup-barrier sequence");
      goto done;
   }

   if (!lco_build_exit(&ctx.builder)) {
      status = ctx.builder.error == LCO_BUILDER_OUT_OF_MEMORY
                  ? LCO_ERROR_OUT_OF_MEMORY
                  : LCO_ERROR_INVALID_IR;
      lco_isel_error(error, error_size, status,
                     status == LCO_ERROR_OUT_OF_MEMORY
                        ? "out of memory"
                        : "failed to append shader termination");
   }

   if (status == LCO_SUCCESS)
      status = lco_verify_value_table(&ctx, error, error_size);

done:
   lco_phi_plan_finish(&ctx.phi_plan);
   lco_divergent_if_plan_finish(&ctx.divergent_if_plan);
   lco_divergent_loop_plan_finish(&ctx.divergent_loop_plan);
   free(ctx.ssa_values);
   free(ctx.ssa_mapped);
   /* The geometry window plan is allocated inside geometry selection (see
    * lco_select_gs.c), i.e. after the two early exits above, so this is the
    * only place that can release it - every GS compile used to leak it. */
   free(ctx.gs_window_plan);
   free(ctx.gs_site_ordinal);
   /* The ascending-read prologue caches (see lco_select_gs.c) are
    * allocated lazily for the geometry stage only, so release them here
    * alongside the window plan. */
   free(ctx.gs_input_temps);
   free(ctx.gs_input_load_channel);
   free(ctx.gs_input_load_components);
   free(ctx.gs_input_load_issues);
   free(ctx.gs_input_load_vertex_id);
   free(ctx.gs_input_load_location);
   free(ctx.gs_input_order);
   /* Many selector paths turn a failed build into "opcode not implemented".
    * The builder knows the real cause, so an allocation failure must be
    * reported as out of memory: the driver retries that and treats
    * unsupported as permanent. */
   if (status != LCO_SUCCESS && status != LCO_ERROR_OUT_OF_MEMORY &&
       ctx.builder.error == LCO_BUILDER_OUT_OF_MEMORY) {
      char detail[128] = {0};
      if (error && error_size)
         snprintf(detail, sizeof(detail), "%s", error);
      status = LCO_ERROR_OUT_OF_MEMORY;
      if (error && error_size)
         snprintf(error, error_size, "out of memory while selecting: %s",
                  detail[0] ? detail : "an instruction build failed");
   }
   return status;
}


enum lco_status
lco_select_program(nir_shader *nir, const struct lco_compile_options *options,
                   struct lco_program *program, char *error,
                   size_t error_size)
{
   /* One place turns the frontend's layer-replay declaration into the ABI's
    * layer-filter offset: the geometry keep guard, the gl_Layer lowering and
    * the layer cull all read that offset, and both frontends now say what
    * they do instead of writing the number themselves. */
   struct lco_compile_options derived_options;
   if (options) {
      derived_options = *options;
      derived_options.abi.layer_filter_offset =
         (derived_options.frontend.gs_layer_replay &&
          nir->info.stage == MESA_SHADER_GEOMETRY)
            ? LCO_ABI_LAYER_FILTER_OFFSET
            : 0;
      options = &derived_options;
   }
   const enum lco_status status =
      lco_select_program_impl(nir, options, program, error, error_size);
   /* Selection has many out-of-memory returns that only carry the status;
    * fill the missing message once so a refusal is never silent. */
   if (status != LCO_SUCCESS && error && error_size && !error[0])
      snprintf(error, error_size, "%s during instruction selection",
               lco_failure_reason_name(
                  lco_failure_reason_for_status(status)));
   return status;
}
