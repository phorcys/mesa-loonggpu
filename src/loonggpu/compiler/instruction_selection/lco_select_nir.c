/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include <stdlib.h>

#include "lco_alloc_override.h"

#include "lco_compile.h"
#include "lco_debug.h"
#include "lco_exec_lower.h"
#include "lco_flags.h"
#include "lco_gs_plan.h"
#include "lco_instruction_selection.h"
#include "lco_passes.h"
#include "lco_nir_internal.h"
#include "lco_resource_ssa.h"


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
lco_write_fragment_coverage(struct lco_isel_context *ctx,
                            struct lco_index mask, char *error,
                            size_t error_size)
{
   /* LG200 reads depth before coverage when both are present in SIO1. */
   const unsigned channel =
      !!(ctx->nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DEPTH));
   struct lco_index vgpr;
   enum lco_status status =
      lco_materialize_vgpr(ctx, mask, &vgpr, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   if (!lco_build_siowrrot_imm(&ctx->builder, vgpr, lco_constant(1),
                             lco_constant(1), lco_constant(channel * 0x80),
                             lco_constant(0)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to route LG200 multisample coverage");

   ctx->fragment_coverage_written = true;
   ctx->fragment_exported_mask = vgpr;
   ctx->program->exports_coverage = true;
   ctx->program->export_channels =
      MAX2(ctx->program->export_channels, channel + 1);
   ctx->output_written = true;
   return LCO_SUCCESS;
}

static enum lco_status
lco_emit_fragment_coverage(struct lco_isel_context *ctx,
                           struct lco_index alpha, char *error,
                           size_t error_size)
{
   const bool shader_mask =
      ctx->nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK);
   if (lco_debug_enabled(LCO_DEBUG_COVERAGE))
      fprintf(stderr, "lco: coverage guard written=%d opts=%d msaa=%d mode=%d "
                      "mask=%x atc=%d\n",
              (int)ctx->fragment_coverage_written, ctx->options != NULL,
              ctx->options ? (int)ctx->options->pipeline.multisample : -1,
              (int)lco_flag_number(LCO_FLAG_FS_COVERAGE_MODE),
              ctx->options ? (unsigned)ctx->options->pipeline.sample_mask : 0,
              ctx->options ? (int)ctx->options->pipeline.alpha_to_coverage : -1);
   if (ctx->fragment_coverage_written || !ctx->options ||
       (!ctx->options->pipeline.multisample &&
        !ctx->options->pipeline.single_sample_mask_empty &&
        !ctx->options->pipeline.alpha_to_coverage) ||
       (shader_mask && !ctx->options->pipeline.alpha_to_coverage) ||
       lco_flag_number(LCO_FLAG_FS_COVERAGE_MODE) == 0)
      return LCO_SUCCESS;

   /* The ordinary full-mask path uses the rasterizer's implicit coverage.
    * Writing the same 0xf mask through SIO1 selects a different LG200 path
    * that drops part of a 4x color surface. */
   const bool multisample = ctx->options->pipeline.multisample;
   const unsigned full_mask = multisample ? 0xf : 1;
   const unsigned pipeline_mask = multisample
      ? ctx->options->pipeline.sample_mask & full_mask
      : !ctx->options->pipeline.single_sample_mask_empty;
   if (!ctx->options->pipeline.alpha_to_coverage && pipeline_mask == full_mask)
      return LCO_SUCCESS;

   struct lco_index coverage = lco_constant(pipeline_mask);
   if (ctx->options->pipeline.alpha_to_coverage) {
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
                                   lco_constant(multisample ? 0x40800000 : 0x3f800000)) ||
          !lco_build_v_rndne_f32(&ctx->builder, rounded, scaled) ||
          !lco_build_v_fcvt_u32_f32(&ctx->builder, count, rounded) ||
          !lco_build_v_sllrev_imm_b32(&ctx->builder, shifted, count,
                                      lco_constant(1)) ||
          !lco_build_v_sub_imm_u32(&ctx->builder, prefix, shifted,
                                   lco_constant(1)) ||
          !lco_build_v_and_imm_b32(
             &ctx->builder, coverage, prefix,
             lco_constant(pipeline_mask))) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to build alpha-to-coverage mask");
      }
   }

   if (shader_mask) {
      ctx->fragment_alpha_mask = coverage;
      return LCO_SUCCESS;
   }
   return lco_write_fragment_coverage(ctx, coverage, error, error_size);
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
                                       rounded))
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
      /* Each word carries two clamped, quantized source channels. */
      *channel_count = 2;
      for (unsigned i = 0; i < *channel_count; ++i) {
         struct lco_index quantized[2];
         for (unsigned j = 0; j < 2; ++j) {
            struct lco_index nonnegative =
               lco_temp(ctx->program, LCO_REG_VGPR);
            struct lco_index clamped =
               lco_temp(ctx->program, LCO_REG_VGPR);
            struct lco_index scaled =
               lco_temp(ctx->program, LCO_REG_VGPR);
            struct lco_index rounded =
               lco_temp(ctx->program, LCO_REG_VGPR);
            quantized[j] = lco_temp(ctx->program, LCO_REG_VGPR);
            if (!lco_build_v_max_f32(&ctx->builder, nonnegative,
                                     source[i * 2 + j], lco_constant(0)) ||
                !lco_build_v_min_f32(&ctx->builder, clamped, nonnegative,
                                     lco_constant(0x3f800000u)) ||
                !lco_build_v_mul_imm_f32(&ctx->builder, scaled, clamped,
                                         lco_constant(0x477fff00u)) ||
                !lco_build_v_rndne_f32(&ctx->builder, rounded, scaled) ||
                !lco_build_v_fcvt_u32_f32(&ctx->builder, quantized[j],
                                         rounded))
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
                                      lco_constant(field_max[i])))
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
             !lco_build_v_or_b32(&ctx->builder, next, packed[0], shifted))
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
   return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                         "failed to pack LG200 fragment output");
}


/* A fence is a source-language ordering point. It survives scheduling and
 * has a full domain even if no pending register result is visible here. */
static bool
lco_emit_memory_fence(struct lco_isel_context *ctx)
{
   /* Keep the source-level ordering point in the machine IR.  Physical CHECK
    * placement owns the actual drain and will insert the required wait before
    * this marker after CFG and scheduling are fixed. */
   struct lco_instr *fence = lco_build_nop(&ctx->builder);
   if (fence)
      fence->is_memory_fence = true;
   return fence != NULL;
}

static bool
lco_emit_atomic_fence(struct lco_isel_context *ctx, const nir_intrinsic_instr *intrinsic,
                      nir_memory_semantics ordering)
{
   return !nir_intrinsic_has_memory_semantics(intrinsic) ||
          !(nir_intrinsic_memory_semantics(intrinsic) & ordering) ||
          lco_emit_memory_fence(ctx);
}

/* A SPIR-V Coherent load or store carries ACCESS_COHERENT in NIR. It may
 * appear in a message-passing loop without a memory_semantics field. Drain
 * its access before the next iteration or consumer. */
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

   return lco_emit_memory_fence(ctx);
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
      return ctx->options && ctx->options->pipeline.fragment_export_channels[target]
                ? ctx->options->pipeline.fragment_export_channels[target]
                : 4;
   default:
      return ctx->options && ctx->options->pipeline.fragment_export_channels[target]
                ? ctx->options->pipeline.fragment_export_channels[target]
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
      (ctx->fragment_coverage_written ||
       (ctx->nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK)) ||
       (ctx->options && ctx->options->pipeline.alpha_to_coverage &&
        (ctx->nir->info.outputs_written &
         (BITFIELD64_BIT(FRAG_RESULT_COLOR) | BITFIELD64_BIT(FRAG_RESULT_DATA0)))));
   for (unsigned t = 0; t < target; ++t) {
      const enum lco_fragment_export_format format =
         ctx->options ? ctx->options->pipeline.fragment_export_formats[t]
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
         ctx->program->layer_all_constant = layer_store_constant;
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
         if (declared && semantics.no_varying && ctx->options &&
             ctx->options->pipeline.separate_clip_distances) {
            assert(element < ARRAY_SIZE(ctx->gs_clip_distances));
            enum lco_status status = lco_materialize_vgpr(ctx, value.components[i],
               &ctx->gs_clip_distances[element], error, error_size);
            if (status != LCO_SUCCESS)
               return status;
            ctx->gs_clip_distance_mask |= BITFIELD_BIT(element);
            continue;
         }
         if (!declared && ctx->gs_output_valid[dst][dst_component])
            continue;
         struct lco_index forced =
            declared ? value.components[i] : lco_constant(0);
         /* Controlled probes, retained for the distance-path A/B: REPL
          * replicates the first declared distance into the undeclared
          * channels; FILL_NEG fills them with -1e6 so a channel that
          * really feeds a plane clips the whole primitive away. */
         if (!declared && lco_flag_value(LCO_FLAG_GS_DIST_REPL))
            forced = value.components[0];
         if (!declared && lco_flag_value(LCO_FLAG_GS_DIST_FILL_NEG))
            forced = lco_constant(0xC9742400u); /* -1e6f */
         if (lco_flag_value(LCO_FLAG_GS_FORCE_DIST))
            forced = lco_constant(0x3f800000u);
         /* Forcing every declared distance NEGATIVE, read together with
          * LOONG_GS_CLIP_DESC, tells which record channel the
          * rasterizer's planes come from. */
         if (lco_flag_value(LCO_FLAG_GS_FORCE_DIST_NEG))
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
   if (lco_flag_value(LCO_FLAG_GS_TRACE_STORES) &&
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
      ctx->options && ctx->options->pipeline.geometry_pipeline;
   if (semantics.location == VARYING_SLOT_POS) {
      if (ctx->position_written || base != 0 ||
          value.num_components != 4) {
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "vertex position must be one full vec4 at base zero");
      }
      enum lco_status status = LCO_SUCCESS;
      if (geometry_pipeline) {
         unsigned steps = ctx->options ? ctx->options->pipeline.position_scale_steps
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
                                        lco_builder_failure(ctx),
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
            ctx->options ? ctx->options->pipeline.position_scale_steps : 0, error,
            error_size);
      }
      if (status != LCO_SUCCESS)
         return status;
      ctx->position_written = true;
      ctx->program->writes_position = true;
      /* Keep the homogeneous position for the depth clip distances. */
      if (ctx->depth_plane_mask) {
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
            ctx, ctx->point_size_value,
            geometry_pipeline ? ctx->vertex_geometry_channels
                              : ctx->vertex_position_channels,
            0x0000, 4, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         ctx->point_size_pending = false;
      }

   } else if (semantics.location == VARYING_SLOT_PSIZ) {
      if (ctx->point_size_written ||
          (value.num_components != 1 && value.num_components != 4)) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "vertex point size must be written once as a scalar");
      }
      struct lco_index point_size_source;
      enum lco_status status = geometry_pipeline
         ? lco_materialize_vgpr(ctx, value.components[0], &point_size_source,
                                error, error_size)
         : lco_raster_point_size(ctx, value.components[0], &point_size_source,
                                 error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      ctx->point_size_written = true;
      ctx->program->writes_point_size = true;
      if (ctx->position_written) {
         status = lco_emit_vertex_scalar_output(
            ctx, point_size_source,
            geometry_pipeline ? ctx->vertex_geometry_channels
                              : ctx->vertex_position_channels,
            0x0000, 4, error, error_size);
      } else {
         ctx->point_size_pending = true;
         ctx->point_size_value = point_size_source;
      }
      if (status != LCO_SUCCESS)
         return status;
      return lco_emit_xfb_stores(ctx, semantics.location, component, write_mask,
                                 &value, error, error_size);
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
                               lco_constant(1))) {
         return lco_isel_error(error, error_size,
                               lco_builder_failure(ctx),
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
      /* An appended plane can push the position payload into a second quad. */
      const unsigned effective_count = count + (lco_flag_enabled(LCO_FLAG_NO_NEAR_PAYLOAD_SHIFT)
         ? 0 : lco_appended_depth_planes(ctx->nir, ctx->options));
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
         (unsigned)lco_flag_number(LCO_FLAG_VS_DIST_BASE);
      if (lco_debug_enabled(LCO_DEBUG_DCH)) {
         struct lco_varying_layout *dl = &ctx->program->varying_outputs;
         fprintf(stderr,
                 "DCH vs loc=%d first=%u posch=%u lbase=%u in_layout=%d "
                 "vch=%u voff=0x%x geom=%d slots=0x%llx\n",
                 (int)semantics.location, first_channel,
                 ctx->vertex_position_channels, dl->bases[semantics.location],
                 (dl->slots & BITFIELD64_BIT(semantics.location)) != 0,
                 ctx->vertex_varying_channels, ctx->vertex_varying_offset,
                 ctx->options ? (int)ctx->options->pipeline.geometry_pipeline : -1,
                 (unsigned long long)dl->slots);
      }

      /* In a geometry pipeline the payload rides inside the geometry
       * input record, so its write must carry that record's window:
       * written with the plain DS window (8) while every other geometry
       * write used 12, the consumer's twelve-channel read landed on the
       * wrong channels and the geometry stage drew a partial frame
       * (tmp/vkclip: 176 of 256 pixels, a fixed missing band). */
      const unsigned payload_window =
          (ctx->options && ctx->options->pipeline.geometry_pipeline)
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
         ctx->options && ctx->options->pipeline.geometry_pipeline;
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
            !lco_flag_enabled(LCO_FLAG_VS_DIST_VARYING_COPY))) {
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
          (ctx->options && ctx->options->pipeline.geometry_pipeline)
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

static enum lco_status
lco_quantize_fragment_alpha(struct lco_isel_context *ctx,
                            enum lco_fragment_alpha_format format,
                            struct lco_index *alpha, char *error,
                            size_t error_size)
{
   if (format == LCO_FRAGMENT_ALPHA_OPAQUE) {
      *alpha = lco_constant(0x3f800000);
      return LCO_SUCCESS;
   }

   const struct lco_index min_zero = lco_temp(ctx->program, LCO_REG_VGPR);
   const struct lco_index clamped = lco_temp(ctx->program, LCO_REG_VGPR);
   struct lco_index scaled = clamped;
   const bool unorm4 = format == LCO_FRAGMENT_ALPHA_UNORM4;
   if (unorm4)
      scaled = lco_temp(ctx->program, LCO_REG_VGPR);
   struct lco_index rounded = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_max_imm_f32(&ctx->builder, min_zero, *alpha, lco_constant(0)) ||
       !lco_build_v_min_imm_f32(&ctx->builder, clamped, min_zero, lco_constant(0x3f800000)) ||
       (unorm4 && !lco_build_v_mul_imm_f32(&ctx->builder, scaled, clamped,
                                           lco_constant(fui(15.0f)))) ||
       !lco_build_v_rndne_f32(&ctx->builder, rounded, scaled))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to quantize fragment alpha");

   *alpha = rounded;
   if (unorm4) {
      /* Expand each four-bit code into both nibbles of the RGBA8 backing. */
      const struct lco_index expanded = lco_temp(ctx->program, LCO_REG_VGPR);
      *alpha = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_mul_imm_f32(&ctx->builder, expanded, rounded,
                                   lco_constant(fui(17.0f))) ||
          !lco_build_v_mul_imm_f32(&ctx->builder, *alpha, expanded,
                                   lco_constant(fui(1.0f / 255.0f))))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to expand four-bit alpha to RGBA8");
   }
   return LCO_SUCCESS;
}

/* Pack per-target SIO color outputs and emit the sample mask. */
static enum lco_status
lco_store_output_fragment(struct lco_isel_context *ctx,
                          nir_intrinsic_instr *intrinsic,
                          const nir_io_semantics semantics,
                          const struct lco_isel_value value,
                          unsigned component, unsigned write_mask,
                          char *error, size_t error_size)
{
   const bool null_export = ctx->options && ctx->options->pipeline.null_fragment_export;
   const bool alpha_coverage = ctx->options && ctx->options->pipeline.alpha_to_coverage;
   const bool color_output = semantics.location == FRAG_RESULT_COLOR ||
      (semantics.location >= FRAG_RESULT_DATA0 && semantics.location < FRAG_RESULT_DATA0 + LCO_FRAGMENT_OUTPUTS);
   if (null_export && color_output &&
       (!alpha_coverage || semantics.dual_source_blend_index ||
        (semantics.location != FRAG_RESULT_COLOR && semantics.location != FRAG_RESULT_DATA0)))
      return LCO_SUCCESS;
   if (semantics.location == FRAG_RESULT_SAMPLE_MASK) {
      /* gl_SampleMask[0]: the per-sample coverage mask rides the
       * same SIO1 coverage channel as alpha-to-coverage (round-172,
       * dEQP samplemask_early_fragment_tests_depth_samples_4). */
      if (ctx->fragment_coverage_written ||
          ctx->fragment_shader_mask.kind != LCO_INDEX_UNDEF || component != 0 ||
          !(write_mask & 1)) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "fragment sample mask must be one 32-bit value written once");
      }
      enum lco_status status =
         lco_restore_wqm(ctx, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      if (ctx->options && ctx->options->pipeline.single_sample_mask_empty)
         return lco_write_fragment_coverage(ctx, lco_constant(0), error, error_size);
      struct lco_index mask_vgpr;
      status = lco_materialize_vgpr(ctx, value.components[0],
                                    &mask_vgpr, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      /* SIO coverage and the pipeline mask use the texture unit's slot order. */
      if (ctx->options && ctx->options->pipeline.multisample) {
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
                                     lco_constant(lco_vulkan_sample_slot(i)))) {
               return lco_isel_error(
                  error, error_size, lco_builder_failure(ctx),
                  "failed to permute the fragment sample mask");
            }
            if (i == 0) {
               permuted = at;
            } else {
               const struct lco_index next =
                  lco_temp(ctx->program, LCO_REG_VGPR);
               if (!lco_build_v_or_b32(&ctx->builder, next, permuted, at)) {
                  return lco_isel_error(
                     error, error_size, lco_builder_failure(ctx),
                     "failed to permute the fragment sample mask");
               }
               permuted = next;
            }
         }
         const unsigned pipeline_mask = ctx->options->pipeline.sample_mask & 0xf;
         mask_vgpr = permuted;
         if (pipeline_mask != 0xf) {
            mask_vgpr = lco_temp(ctx->program, LCO_REG_VGPR);
            if (!lco_build_v_and_imm_b32(&ctx->builder, mask_vgpr, permuted,
                                         lco_constant(pipeline_mask)))
               return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                     "failed to intersect the fragment and pipeline sample masks");
         }
      }
      if (ctx->options && ctx->options->pipeline.alpha_to_coverage) {
         ctx->fragment_shader_mask = mask_vgpr;
         return LCO_SUCCESS;
      }
      return lco_write_fragment_coverage(ctx, mask_vgpr, error, error_size);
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
            ctx->options && ctx->options->pipeline.fragment_output_count
               ? ctx->options->pipeline.fragment_output_count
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
   const nir_alu_type base_type = nir_alu_type_get_base_type(
      nir_intrinsic_src_type(intrinsic));
   if (!alpha_coverage || ((target_mask & 1) && base_type == nir_type_float)) {
      status = lco_emit_fragment_coverage(ctx, value.components[3], error,
                                          error_size);
      if (status != LCO_SUCCESS)
         return status;
   }
   /* Without an attachment only the primary alpha contributes to the
    * tests. The SIO1 export has depth and coverage channels only. */
   if (null_export)
      return LCO_SUCCESS;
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
             !lco_build_v_interp_1_f32(&ctx->builder, diag[i],
                                       lco_fixed(LCO_REG_VGPR, 2),
                                       coeff) ||
             !lco_build_v_interp_2_f32(&ctx->builder, diag[i],
                                       lco_fixed(LCO_REG_VGPR, 3),
                                       coeff))
            return lco_isel_error(error, error_size,
                                  lco_builder_failure(ctx),
                                  "failed to build diagnostic window");
      }
      source[0] = diag[0];
      source[1] = diag[1];
      source[2] = ctx->debug_coords[0];
      source[3] = ctx->debug_coords[1];
   } else {
      for (unsigned i = 0; i < 4; ++i) {
         const enum lco_status status = lco_materialize_vgpr(
            ctx, value.components[i], &source[i], error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      }
   }
   u_foreach_bit(target, target_mask) {
      const enum lco_fragment_export_format format =
         ctx->options
            ? ctx->options->pipeline.fragment_export_formats[target]
            : LCO_FRAGMENT_EXPORT_UNSPECIFIED;
      const bool swap_green_blue =
         ctx->options && (ctx->options->pipeline.fragment_export_swap_green_blue &
                          BITFIELD_BIT(target));
      const bool alpha_to_one =
         ctx->options && (ctx->options->pipeline.alpha_to_one_mask & BITFIELD_BIT(target));
      struct lco_index alpha = source[3];
      if (alpha_to_one) {
         alpha = lco_constant(base_type == nir_type_float ? 0x3f800000 : 1);
      } else if (target == 0 && ctx->options &&
                 ctx->options->pipeline.fragment_alpha_format != LCO_FRAGMENT_ALPHA_UNCHANGED) {
         status = lco_quantize_fragment_alpha(ctx, ctx->options->pipeline.fragment_alpha_format,
                                              &alpha, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      }
      const struct lco_index target_source[4] = {
         source[0],
         source[swap_green_blue ? 2 : 1],
         source[swap_green_blue ? 1 : 2],
         alpha,
      };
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
         (ctx->options->pipeline.fragment_export_untyped & (1u << target)) != 0;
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
                   &ctx->builder, packed, target_source[i * 2],
                   target_source[i * 2 + 1]) ||
                !lco_build_siowrrot_imm(
                   &ctx->builder, packed, lco_constant(1),
                   lco_constant(channel_count),
                   lco_constant(slot_base), lco_constant(i))) {
               return lco_isel_error(
                  error, error_size, lco_builder_failure(ctx),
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
      status = lco_pack_fragment_output(ctx, format, target_source, packed,
                                        &channel_count, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      const unsigned reviewed_channels =
         ctx->options ? ctx->options->pipeline.fragment_export_channels[target] : 0;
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
                lco_constant(slot_base), lco_constant(i))) {
            return lco_isel_error(
               error, error_size, lco_builder_failure(ctx),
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
      fprintf(stderr, "lco: store rejected loc=%u stage=%u comps=%u bit=%u\n",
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
                 "lco: depth store written=%u comps=%u comp=%u mask=%x src_type=%u\n",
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
         ctx->options && ctx->options->pipeline.null_fragment_export;
      const struct lco_index depth_vgpr =
         lco_fixed(LCO_REG_VGPR, colorless_depth ? 0 : 4);
      /* GL requires a unit-range export even for a float attachment.
       * Vulkan programs the applicable range at draw time. */
      bool routed;
      if (ctx->options && ctx->options->frontend.export_raw_fragment_depth) {
         routed = lco_build_v_mov_b32(&ctx->builder, depth_vgpr,
                                      ctx->fragment_depth_value);
      } else {
         const struct lco_index depth_clamped = lco_temp(ctx->program, LCO_REG_VGPR);
         routed = lco_build_v_max_f32(&ctx->builder, depth_clamped,
                                      ctx->fragment_depth_value, lco_constant(0)) &&
                  lco_build_v_min_f32(&ctx->builder, depth_vgpr, depth_clamped,
                                      lco_constant(0x3f800000u));
      }
      if (!routed || !lco_build_siowrrot_imm(
             &ctx->builder, depth_vgpr, lco_constant(1), lco_constant(1),
             lco_constant(0), lco_constant(0))) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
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

   struct lco_index kill_mask = {0};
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

   if (!lco_lower_terminate(&ctx->builder, &ctx->divergent_loop_plan, intrinsic->instr.block,
                            ctx->region_mask, kill_mask))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to retire terminated fragment lanes");
   ctx->has_terminate = true;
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

   struct lco_index demote_mask = {0};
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
   }
   if (!lco_lower_demote(&ctx->builder, ctx->region_mask, demote_mask))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to demote active fragment lanes");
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

   struct lco_index helper;
   if (!lco_lower_helper_mask(&ctx->builder, ctx->region_mask, &helper)) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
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
      if (!lco_emit_memory_fence(ctx) ||
          !lco_build_barrier(&ctx->builder))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to front the workgroup barrier");
      ctx->workgroup_barrier_fronted = true;
   }
   if (!lco_build_barrier(&ctx->builder))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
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
   if (!lco_emit_memory_fence(ctx))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to emit a cross-scope barrier memory wait");
   return LCO_SUCCESS;
}

static enum lco_status
lco_select_barrier(struct lco_isel_context *ctx,
                   nir_intrinsic_instr *intrinsic, char *error,
                   size_t error_size)
{
   const mesa_scope scope = nir_intrinsic_execution_scope(intrinsic);

   if (scope == SCOPE_WORKGROUP && ctx->program->stage == MESA_SHADER_COMPUTE)
      return lco_select_workgroup_barrier(ctx, scope, error, error_size);

   const bool subgroup_barrier = scope == SCOPE_SUBGROUP &&
      (ctx->program->stage == MESA_SHADER_COMPUTE ||
       ctx->program->stage == MESA_SHADER_FRAGMENT);
   if (scope != SCOPE_NONE && !subgroup_barrier) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "only workgroup, subgroup and memory-only barriers are closed on LG200");
   }

   /* Subgroup-uniform control flow gives the execution ordering within one
    * wave. Use check for memory ordering in the K, VM, VS and shared domains,
    * as for a memory-only barrier. */
   if (!lco_emit_memory_fence(ctx))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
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
   struct lco_index saved_exec = {0};
   for (unsigned i = 0; i < components * slots; ++i) {
      struct lco_index src = source.components[i];
      if (src.kind == LCO_INDEX_CONSTANT || lco_is_sgpr_value(src)) {
         result.components[i] = src;
         continue;
      }
      if (bit_size == 1) {
         enum lco_status status =
            lco_bool_operand_to_vgpr(ctx, src, &src, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      }
      if (!lco_is_vgpr_value(src)) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "read_first_invocation source must be a VGPR, SGPR, or constant");
      }
      if (ctx->program->uses_wqm && saved_exec.kind == LCO_INDEX_UNDEF) {
         /* A quad can include lanes that already left this loop. Select from
          * its pending invocations so an address-grouped operation advances. */
         if (!lco_lower_begin_exact(&ctx->builder, ctx->region_mask, &saved_exec))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to mask read_first_invocation");
      }
      result.components[i] = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_v_firstv2s_b32(&ctx->builder, result.components[i], src)) {
         const enum lco_status status =
            lco_builder_failure(ctx);
         return lco_isel_error(error, error_size, status,
                               "failed to build read_first_invocation");
      }
   }
   if (saved_exec.kind != LCO_INDEX_UNDEF &&
       !lco_lower_restore_members(&ctx->builder, saved_exec))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to restore fragment execution after read_first_invocation");

   if (!lco_set_ssa(ctx, &intrinsic->def, result)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid read_first_invocation SSA definition");
   }
   return LCO_SUCCESS;
}


/* @first_invocation is the subgroup invocation id of the FIRST ACTIVE lane -
 * a uniform value, and a different intrinsic from read_first_invocation, which
 * reads the first active lane's value of a supplied operand.  The same
 * vector primitive serves the graphics path: u-l-i-g documents v_firstv2s_b32 as
 * "Copies the 32-bit value of the first active lane to a scalar register", so
 * applying it to the per-lane invocation id yields exactly this.
 *
 * It is reached through the reference elect lowering
 * (nir_lower_subgroups.c:1331): @elect becomes
 * ieq(@load_subgroup_invocation, @first_invocation).
 *
 * The LG200 execution ABI fixes one 32-lane subgroup. */
static enum lco_status
lco_select_invocation_endpoint(struct lco_isel_context *ctx,
                            nir_intrinsic_instr *intrinsic, char *error,
                            size_t error_size)
{
   const bool last = intrinsic->intrinsic == nir_intrinsic_last_invocation;
   if ((ctx->program->stage != MESA_SHADER_FRAGMENT &&
        ctx->program->stage != MESA_SHADER_COMPUTE) ||
       (last && ctx->program->stage != MESA_SHADER_COMPUTE) ||
       intrinsic->def.num_components != 1 || intrinsic->def.bit_size != 32) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "unsupported first/last invocation stage or result width");
   }

   const struct lco_index result = lco_temp(ctx->program, LCO_REG_SGPR);
   bool built;
   if (ctx->program->stage == MESA_SHADER_COMPUTE) {
      /* Track the reaching execution mask through branches and loops. */
      const struct lco_index mask = ctx->program->selection_exec;
      if (last) {
         const struct lco_index count = lco_temp(ctx->program, LCO_REG_SGPR);
         built = lco_build_s_clz_b32(&ctx->builder, count, mask) &&
                 lco_build_s_subrev_imm_u32(&ctx->builder, result, count,
                                            lco_constant(LCO_ABI_WAVE_SIZE - 1));
      } else {
         built = lco_build_s_ctz_b32(&ctx->builder, result, mask) != NULL;
      }
   } else {
      const struct lco_index lane = lco_temp(ctx->program, LCO_REG_VGPR);
      built = lco_build_v_threadid_u32(&ctx->builder, lane) &&
              lco_build_v_firstv2s_b32(&ctx->builder, result, lane);
   }
   if (!built) {
      return lco_isel_error(
         error, error_size,
         lco_builder_failure(ctx),
         "failed to build first/last invocation");
   }

   const struct lco_isel_value value = {
      .num_components = 1,
      .bit_size = 32,
      .components = {result},
   };
   if (!lco_set_ssa(ctx, &intrinsic->def, value))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid first/last invocation SSA definition");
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
    * The LG200 execution ABI fixes one 32-lane subgroup. */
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
   if (!lco_build_v_threadid_u32(&ctx->builder, result.components[0])) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to build subgroup invocation id");
   }
   if (!lco_set_ssa(ctx, &intrinsic->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid subgroup invocation SSA definition");
   return LCO_SUCCESS;
}


/* Relative shuffles lowered by NIR use invocation_id XOR a constant. */
static nir_def *
lco_shuffle_xor_base(nir_def *index, uint32_t *delta)
{
   if (!nir_def_is_alu(index))
      return NULL;
   nir_alu_instr *alu = nir_def_as_alu(index);
   if (alu->op != nir_op_ixor || index->num_components != 1)
      return NULL;
   for (unsigned i = 0; i < 2; ++i) {
      nir_src base = alu->src[i].src;
      nir_src mask = alu->src[1 - i].src;
      nir_instr *producer = nir_def_instr(base.ssa);
      if (producer->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(producer)->intrinsic ==
             nir_intrinsic_load_subgroup_invocation &&
          nir_src_is_const(mask) && mask.ssa->num_components == 1) {
         *delta = nir_src_as_uint(mask);
         return base.ssa;
      }
   }
   return NULL;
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

   struct lco_index byte_address = {0};
   if (needs_permute) {
      const struct lco_index lane_index = invocation.components[0];
      nir_def *direct_lane = intrinsic->intrinsic == nir_intrinsic_shuffle_xor
                               ? NULL : intrinsic->src[1].ssa;
      if (direct_lane && ctx->shuffle_addr_lane == direct_lane &&
          ctx->shuffle_addr_block == ctx->builder.block) {
         byte_address = ctx->shuffle_byte_addr;
      } else {
         uint32_t delta;
         nir_def *base = direct_lane
            ? lco_shuffle_xor_base(direct_lane, &delta) : NULL;
         struct lco_isel_value base_value;
         if (base && lco_get_ssa(ctx, base, &base_value)) {
            /* Scaling the XOR by four is equivalent to XORing byte offsets.
             * Share the scaled lane id among gathers in the same block. */
            if (ctx->subgroup_byte_addr_block != ctx->builder.block) {
               ctx->subgroup_byte_addr = lco_temp(ctx->program, LCO_REG_VGPR);
               if (!lco_build_v_sll_b32(&ctx->builder, ctx->subgroup_byte_addr,
                                       base_value.components[0], lco_constant(2)))
                  goto address_error;
               ctx->subgroup_byte_addr_block = ctx->builder.block;
            }
            byte_address = lco_temp(ctx->program, LCO_REG_VGPR);
            if (!lco_build_v_xor_imm_b32(&ctx->builder, byte_address,
                                         ctx->subgroup_byte_addr, lco_constant(delta << 2)))
               goto address_error;
         } else {
            struct lco_index lane;
            enum lco_status status = lco_materialize_vgpr(
               ctx, lane_index, &lane, error, error_size);
            if (status != LCO_SUCCESS)
               return status;
            byte_address = lco_temp(ctx->program, LCO_REG_VGPR);
            if (!lco_build_v_sll_b32(&ctx->builder, byte_address, lane, lco_constant(2)))
               goto address_error;
         }
         ctx->shuffle_byte_addr = byte_address;
         ctx->shuffle_addr_lane = direct_lane;
         ctx->shuffle_addr_block = ctx->builder.block;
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
      if (!lco_build_subgroup_shuffle(&ctx->builder, result.components[i], src,
                                    byte_address)) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to build subgroup permutation gather");
      }
   }

   if (!lco_set_ssa(ctx, &intrinsic->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid shuffle SSA definition");
   return LCO_SUCCESS;

address_error:
   return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                         "failed to build permutation byte address");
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
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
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
       ctx->program->stage != MESA_SHADER_FRAGMENT &&
       ctx->program->stage != MESA_SHADER_GEOMETRY) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "ballot requires a compute, fragment or geometry stage");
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
                                  lco_constant(0))) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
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
                                     lco_constant(0))) {
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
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
lco_select_mma_8816(struct lco_isel_context *ctx, nir_intrinsic_instr *intr,
                    char *error, size_t error_size)
{
   const nir_cmat_signed flags = nir_intrinsic_cmat_signed_mask(intr);
   const bool sign = flags & NIR_CMAT_A_SIGNED;
   if (sign != !!(flags & NIR_CMAT_B_SIGNED))
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED, "mixed-sign 8816 MMA");

   struct lco_index src[4];
   for (unsigned i = 0; i < 3; i++) {
      struct lco_isel_value val;
      if (!lco_get_ssa(ctx, intr->src[i].ssa, &val) || val.bit_size != 32 ||
          val.num_components != (i == 2 ? 2 : 1))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR, "invalid 8816 operand");
      for (unsigned j = 0; j < val.num_components; j++) {
         enum lco_status status = lco_materialize_vgpr(ctx, val.components[j],
            &src[i == 2 ? j : 2 + i], error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      }
   }
   /* The accumulator components can be identical or have other tuple
    * constraints. Give this instruction its own consecutive input pair. */
   struct lco_index lo = lco_temp(ctx->program, LCO_REG_VGPR);
   struct lco_index hi = lco_temp(ctx->program, LCO_REG_VGPR);
   struct lco_isel_value result = { .num_components = 2, .bit_size = 32,
      .components = { lco_temp(ctx->program, LCO_REG_VGPR), lco_temp(ctx->program, LCO_REG_VGPR) } };
   if (!lco_build_p_parallelcopy2(&ctx->builder, lo, hi, src[0], src[1]))
      return lco_builder_failure(ctx);
   src[0] = lo;
   src[1] = hi;
   enum lco_opcode op = sign ? LCO_OPCODE_V_MMA_8816_I8_I8_I32 : LCO_OPCODE_V_MMA_8816_U8_U8_I32;
   if (!lco_builder_insert(&ctx->builder, op, 2, result.components, 4, src))
      return lco_builder_failure(ctx);
   if (!lco_set_ssa(ctx, &intr->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR, "invalid 8816 result");
   return LCO_SUCCESS;
}

static enum lco_status
lco_select_mma_323216(struct lco_isel_context *ctx, nir_intrinsic_instr *intr,
                     char *error, size_t error_size)
{
   static const enum lco_opcode opcodes[4] = {
      LCO_OPCODE_V_MMA_323216_U8_U8_I32, LCO_OPCODE_V_MMA_323216_U8_I8_I32,
      LCO_OPCODE_V_MMA_323216_I8_U8_I32, LCO_OPCODE_V_MMA_323216_I8_I8_I32,
   };
   if (!ctx->mma_323216_defs) {
      ctx->mma_323216_defs = calloc(ctx->impl->ssa_alloc, sizeof(*ctx->mma_323216_defs));
      if (!ctx->mma_323216_defs)
         return LCO_ERROR_OUT_OF_MEMORY;
   }

   struct lco_index inputs[40], src[40], dst[32];
   for (unsigned i = 0; i < 32; ++i)
      inputs[i] = lco_constant(0);
   for (unsigned i = 0; i < 2; ++i) {
      struct lco_isel_value value;
      if (!lco_get_ssa(ctx, intr->src[i].ssa, &value) ||
          value.bit_size != 32 || value.num_components != 4)
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid 323216 packed sources");
      for (unsigned j = 0; j < 4; ++j)
         inputs[32 + 4 * i + j] = value.components[j];
   }
   for (unsigned i = 0; i < ARRAY_SIZE(src); ++i)
      src[i] = lco_temp(ctx->program, LCO_REG_VGPR);
   for (unsigned i = 0; i < ARRAY_SIZE(dst); ++i)
      dst[i] = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_builder_insert(&ctx->builder, LCO_OPCODE_P_PARALLELCOPY40,
                           ARRAY_SIZE(src), src, ARRAY_SIZE(inputs), inputs))
      return lco_builder_failure(ctx);
   const nir_cmat_signed flags = nir_intrinsic_cmat_signed_mask(intr);
   const unsigned sign = (flags & NIR_CMAT_A_SIGNED ? 2 : 0) |
                         (flags & NIR_CMAT_B_SIGNED ? 1 : 0);
   struct lco_instr *mma = lco_builder_insert(&ctx->builder, opcodes[sign],
                                             ARRAY_SIZE(dst), dst, ARRAY_SIZE(src), src);
   if (!mma)
      return lco_builder_failure(ctx);
   ctx->mma_323216_defs[intr->def.index] = mma;
   return LCO_SUCCESS;
}

static enum lco_status
lco_select_mma_323216_result(struct lco_isel_context *ctx, nir_intrinsic_instr *intr,
                            char *error, size_t error_size)
{
   const nir_def *handle = intr->src[0].ssa;
   const unsigned word = nir_intrinsic_base(intr);
   const struct lco_instr *mma = ctx->mma_323216_defs && handle->index < ctx->impl->ssa_alloc ?
                                 ctx->mma_323216_defs[handle->index] : NULL;
   if (!mma || word >= mma->num_defs ||
       !lco_set_ssa(ctx, &intr->def, (struct lco_isel_value){
         .num_components = 1, .bit_size = 32, .components = {mma->defs[word]},
       }))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR, "invalid 323216 result");
   return LCO_SUCCESS;
}

static enum lco_status
lco_select_intrinsic(struct lco_isel_context *ctx,
                     nir_intrinsic_instr *intrinsic, char *error,
                     size_t error_size)
{
   switch (intrinsic->intrinsic) {
   case nir_intrinsic_mma_8816_loonggpu:
      return lco_select_mma_8816(ctx, intrinsic, error, error_size);
   case nir_intrinsic_mma_323216_loonggpu:
      return lco_select_mma_323216(ctx, intrinsic, error, error_size);
   case nir_intrinsic_mma_323216_result_loonggpu:
      return lco_select_mma_323216_result(ctx, intrinsic, error, error_size);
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
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_global_atomic_swap:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_buffer_atomic_loonggpu:
   case nir_intrinsic_buffer_atomic_swap_loonggpu:
      {
         if (!lco_emit_atomic_fence(ctx, intrinsic, NIR_MEMORY_RELEASE))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to emit the atomic release fence");
         const enum lco_status status =
            lco_select_atomic_exact(ctx, intrinsic, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         if (!lco_emit_atomic_fence(ctx, intrinsic, NIR_MEMORY_ACQUIRE))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to emit the memory-order check");
         return LCO_SUCCESS;
      }
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
      {
         if (!lco_emit_atomic_fence(ctx, intrinsic, NIR_MEMORY_RELEASE))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to emit the atomic release fence");
         const enum lco_status status =
            lco_select_shared_memory(ctx, intrinsic, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         if (!lco_emit_atomic_fence(ctx, intrinsic, NIR_MEMORY_ACQUIRE))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to emit the memory-order check");
         return LCO_SUCCESS;
      }
   case nir_intrinsic_load_shared:
   case nir_intrinsic_store_shared:
      return lco_select_shared_memory(ctx, intrinsic, error, error_size);
   case nir_intrinsic_load_ssbo:
      {
         const enum lco_status status =
            lco_select_load_ssbo(ctx, intrinsic, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         if (!lco_emit_coherent_check(ctx, intrinsic))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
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
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to emit the coherent access check");
         return LCO_SUCCESS;
      }
   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_offset:
      {
         const enum lco_status status =
            lco_select_load_global(ctx, intrinsic, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         if (!lco_emit_coherent_check(ctx, intrinsic))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to emit the coherent access check");
         return LCO_SUCCESS;
      }
   case nir_intrinsic_load_constant:
      return lco_select_graphics_load_constant(ctx, intrinsic, error, error_size);
   case nir_intrinsic_store_global:
   case nir_intrinsic_store_global_offset:
      {
         const enum lco_status status =
            lco_select_store_global(ctx, intrinsic, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         if (!lco_emit_coherent_check(ctx, intrinsic))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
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
   case nir_intrinsic_last_invocation:
      return lco_select_invocation_endpoint(ctx, intrinsic, error, error_size);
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
   case nir_intrinsic_quad_swizzle_amd:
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
      return lco_select_gs_emit_vertex(ctx, error, error_size);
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
      case nir_op_fsign:
      case nir_op_fneg:
      case nir_op_fabs:
      case nir_op_iabs:
      case nir_op_isign:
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
         return lco_select_bool_to_f64(ctx, alu, error, error_size);
      case nir_op_b2i1:
      case nir_op_b2b1:
         return lco_select_bool_to_1(ctx, alu, error, error_size);
      case nir_op_fadd:
      case nir_op_fsub:
      case nir_op_fmul:
      case nir_op_fmin:
      case nir_op_fmax:
      case nir_op_imin:
      case nir_op_imax:
      case nir_op_umin:
      case nir_op_umax: {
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
      case nir_op_uadd_carry:
      case nir_op_usub_borrow:
      case nir_op_uadd_sat:
      case nir_op_usub_sat:
      case nir_op_uabs_usub:
      case nir_op_uabs_isub:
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
      case nir_op_pack_unorm_2x16:
      case nir_op_pack_snorm_2x16: {
         struct lco_isel_value pair;
         if (!lco_get_alu_src(ctx, &alu->src[0], 2, &pair) || pair.bit_size != 32)
            return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                                  "normalized halfword pack requires two f32 lanes");
         struct lco_index src[2];
         for (unsigned i = 0; i < 2; ++i) {
            enum lco_status status = lco_prepare_vop_source(
               ctx, pair.components[i], &src[i], error, error_size);
            if (status != LCO_SUCCESS)
               return status;
         }
         const struct lco_index dst = lco_temp(ctx->program, LCO_REG_VGPR);
         struct lco_instr *pack = alu->op == nir_op_pack_snorm_2x16
            ? lco_build_v_pack_snorm16_f32(&ctx->builder, dst, src[0], src[1])
            : lco_build_v_pack_unorm16_f32(&ctx->builder, dst, src[0], src[1]);
         if (!pack)
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to pack normalized halfwords");
         const struct lco_isel_value packed = {
            .num_components = 1, .bit_size = 32, .components = {dst},
         };
         if (!lco_set_ssa(ctx, &alu->def, packed))
            return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                                  "invalid normalized pack definition");
         return LCO_SUCCESS;
      }
      case nir_op_pack_unorm_4x8:
         return lco_select_pack_unorm_4x8(ctx, alu, error, error_size);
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
         if (instr->type == nir_instr_type_deref) {
            nir_deref_instr *deref = nir_instr_as_deref(instr);

            snprintf(error, error_size,
                     "NIR deref of mode 0x%x variable %s is not implemented",
                     deref->modes,
                     deref->var ? deref->var->name : "(no variable)");
         } else {
            snprintf(error, error_size,
                     "NIR instruction type %u is not implemented", instr->type);
         }
      }
      return LCO_ERROR_UNSUPPORTED;
   }
}


static enum lco_status
lco_add_query_counter(struct lco_isel_context *ctx, struct lco_index count,
                      char *error, size_t error_size)
{
   struct lco_builder *b = &ctx->builder;
   struct lco_index desc[4];
   for (unsigned i = 0; i < ARRAY_SIZE(desc); i++)
      desc[i] = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index offset = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index zero = lco_temp(ctx->program, LCO_REG_VGPR);
   struct lco_index pair[2] = {lco_temp(ctx->program, LCO_REG_VGPR),
                               lco_temp(ctx->program, LCO_REG_VGPR)};
   struct lco_index old[2] = {lco_temp(ctx->program, LCO_REG_VGPR),
                              lco_temp(ctx->program, LCO_REG_VGPR)};
   if (!lco_load_root_record(b, desc, LCO_ABI_CONST_ROOT_LO, LCO_ABI_QUERY_DESCRIPTOR_OFFSET) ||
       !lco_build_s_mov_imm_b32(b, offset, lco_constant(0)) ||
       !lco_build_v_mov_imm_b32(b, zero, lco_constant(0)) ||
       !lco_build_p_parallelcopy2(b, pair[0], pair[1], count, zero) ||
       !lco_build_atomic_v_buff_add_i64(b, old[0], old[1], pair[0], pair[1],
                                       desc[0], desc[1], desc[2], desc[3], offset,
                                       lco_constant(0)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to accumulate shader query counter");
   ctx->program->uses_ssbo = true;
   return LCO_SUCCESS;
}

/* The incoming mask contains samples that survived rasterization and early
 * tests. At export, p0 excludes discarded lanes and SIO1 can further
 * restrict their coverage. Explicit early tests count at shader entry. */
static enum lco_status
lco_count_fragment_samples(struct lco_isel_context *ctx, char *error, size_t error_size)
{
   struct lco_builder *b = &ctx->builder;
   struct lco_index mask = lco_fixed(LCO_REG_VGPR, lco_coverage_mask_vgpr(ctx->program));
   if (ctx->fragment_coverage_written) {
      struct lco_index accepted = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_and_b32(b, accepted, mask, ctx->fragment_exported_mask))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to intersect occlusion sample masks");
      mask = accepted;
   }

   struct lco_index count = lco_temp(ctx->program, LCO_REG_VGPR);
   /* At one sample LG200 replicates coverage across its four sample bits. */
   if (!(ctx->options->pipeline.multisample ? lco_build_v_bcnt1_u32(b, count, mask) :
         lco_build_v_and_b32(b, count, mask, lco_constant(1))))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to count fragment samples");
   return lco_add_query_counter(ctx, count, error, error_size);
}

enum lco_status
lco_emit_shader_export(struct lco_isel_context *ctx, char *error,
                       size_t error_size)
{
   if (!ctx->fragment_coverage_written &&
       ctx->fragment_shader_mask.kind != LCO_INDEX_UNDEF) {
      enum lco_status status = lco_restore_wqm(ctx, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      struct lco_index coverage = ctx->fragment_shader_mask;
      if (ctx->fragment_alpha_mask.kind != LCO_INDEX_UNDEF) {
         coverage = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_and_b32(&ctx->builder, coverage,
                                  ctx->fragment_shader_mask,
                                  ctx->fragment_alpha_mask))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to intersect alpha coverage and the fragment sample mask");
      }
      status = lco_write_fragment_coverage(ctx, coverage, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
   }
   if (ctx->program->stage == MESA_SHADER_FRAGMENT &&
       !ctx->fragment_coverage_written && ctx->options &&
       !ctx->options->pipeline.alpha_to_coverage &&
       (ctx->options->pipeline.single_sample_mask_empty ||
        (ctx->options->pipeline.multisample &&
         (ctx->options->pipeline.sample_mask & 0xf) != 0xf))) {
      enum lco_status status = lco_restore_wqm(ctx, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      status = lco_emit_fragment_coverage(ctx, lco_constant(0), error, error_size);
      if (status != LCO_SUCCESS)
         return status;
   }
   const bool null_fragment_export =
      ctx->program->stage == MESA_SHADER_FRAGMENT && ctx->options &&
      ctx->options->pipeline.null_fragment_export;
   if (ctx->options && ctx->options->pipeline.count_fragment_samples &&
       !ctx->nir->info.fs.early_fragment_tests) {
      enum lco_status status = lco_count_fragment_samples(ctx, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
   }
   if (!ctx->output_written && !null_fragment_export)
      return LCO_SUCCESS;
   if (null_fragment_export) {
      enum lco_status status = lco_restore_wqm(ctx, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      ctx->program->export_channels = MAX2(ctx->program->export_channels, 1);
      ctx->program->fragment_output_slots = 0;
   }
   if (ctx->program->stage == MESA_SHADER_VERTEX) {
      if (ctx->options && ctx->options->pipeline.geometry_pipeline) {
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
         if (!lco_flag_enabled(LCO_FLAG_VS_EXPORT_GS))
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
       ctx->options &&
       ctx->options->abi.gs_stats_descriptor_offset) {
      struct lco_index stats_desc[4];
      const struct lco_index count = lco_temp(ctx->program, LCO_REG_VGPR);
      const struct lco_index addr = lco_temp(ctx->program, LCO_REG_VGPR);
      for (unsigned i = 0; i < 4; ++i)
         stats_desc[i] = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_v_mov_b32(&ctx->builder, count, ctx->gs_emit_index) ||
          !lco_build_v_mov_imm_b32(&ctx->builder, addr, lco_constant(0)) ||
          !lco_load_root_record(&ctx->builder, stats_desc, LCO_ABI_CONST_ROOT_LO,
                                ctx->options->abi.gs_stats_descriptor_offset) ||
          !lco_build_store_v_buff_b32(&ctx->builder, count, addr,
                                      stats_desc[0], lco_constant(0)))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to publish the geometry stats counter");
   }
   if (!lco_build_sioexport(
          &ctx->builder,
          lco_constant(ctx->program->stage == MESA_SHADER_FRAGMENT ||
                       geometry_export),
          lco_constant(ctx->program->export_channels))) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to append shader export");
   }
   return LCO_SUCCESS;
}


/* The early-exit arm records the lanes that matched in a lane mask instead of
 * leaving the loop, so the exit block is entered once with every lane and its
 * phis must be materialised per lane: a matched lane takes the value defined
 * on the break arm, the rest the value shared by the other exit edges.
 * The whole-register predecessor copies have already run and describe
 * only the last arrival, so this replaces them at the exit block itself. */
static enum lco_status
lco_materialize_early_exit_phis(struct lco_isel_context *ctx,
                                const struct lco_divergent_if_entry *entry,
                                char *error, size_t error_size)
{
   for (unsigned e = 0; e < entry->exit_phi_count; ++e) {
      const struct lco_exit_phi *exit_phi = &entry->exit_phis[e];
      nir_phi_instr *phi = exit_phi->phi;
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

      enum lco_status status;
      struct lco_isel_value taken, other;
      if (!lco_get_ssa(ctx, exit_phi->taken->ssa, &taken) ||
          !lco_get_ssa(ctx, exit_phi->other->ssa, &other) ||
          taken.num_components != 1 || other.num_components != 1)
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "early-exit phi requires scalar sources");
      /* Both words observe the same logical edge. Finish reading every
       * source before overwriting either of the loop-carried destinations. */
      unsigned words = phi->def.bit_size == 64 ? 2 : 1;
      struct lco_index selected[2];
      for (unsigned w = 0; w < words; ++w) {
         struct lco_index left = taken.components[w], right = other.components[w];
         if (phi->def.bit_size == 1) {
            status = lco_bool_operand_to_vgpr(ctx, left, &left, error, error_size);
            if (status == LCO_SUCCESS)
               status = lco_bool_operand_to_vgpr(ctx, right, &right, error, error_size);
         } else {
            status = lco_prepare_vop_source(ctx, left, &left, error, error_size);
            if (status == LCO_SUCCESS)
               status = lco_prepare_vop_source(ctx, right, &right, error, error_size);
         }
         if (status != LCO_SUCCESS)
            return status;
         selected[w] = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_select_b32(&ctx->builder, selected[w], left, right,
                                     entry->found_mask))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to select an early-exit phi word");
      }
      for (unsigned w = 0; w < words; ++w) {
         struct lco_index dst = w ? plan_entry->temp_hi : plan_entry->temp;
         if (!lco_build_p_copy(&ctx->builder, dst, selected[w]))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to publish an early-exit phi word");
      }
   }
   return LCO_SUCCESS;
}


static void
lco_scan_fragment_inputs(struct lco_program *program, nir_function_impl *impl,
                         bool use_separate_position_inputs, bool reconstructed_w)
{
   unsigned position_mask = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         const nir_intrinsic_instr *intrinsic = nir_instr_as_intrinsic(instr);
         switch (intrinsic->intrinsic) {
         case nir_intrinsic_load_frag_coord:
            program->uses_frag_coord = true;
            position_mask |= nir_def_components_read(&intrinsic->def);
            break;
         case nir_intrinsic_load_sample_mask_in:
         case nir_intrinsic_load_sample_id:
            program->uses_sample_mask = true;
            use_separate_position_inputs = false;
            break;
         case nir_intrinsic_load_front_face:
            program->uses_front_face = true;
            use_separate_position_inputs = false;
            break;
         case nir_intrinsic_load_primitive_id:
         case nir_intrinsic_load_color0_amd:
            use_separate_position_inputs = false;
            break;
         case nir_intrinsic_load_barycentric_centroid:
            if (nir_intrinsic_interp_mode(intrinsic) == INTERP_MODE_NOPERSPECTIVE)
               program->uses_centroid_linear = true;
            else
               program->uses_centroid_persp = true;
            use_separate_position_inputs = false;
            break;
         case nir_intrinsic_load_barycentric_pixel:
            if (!reconstructed_w ||
                nir_intrinsic_interp_mode(intrinsic) == INTERP_MODE_NOPERSPECTIVE)
               use_separate_position_inputs = false;
            break;
         default:
            break;
         }
      }
   }

   if (use_separate_position_inputs &&
       (position_mask <= BITFIELD_MASK(2) ||
        position_mask == BITFIELD_BIT(2) || (reconstructed_w && position_mask <= BITFIELD_MASK(3))))
      program->frag_coord_input_mask = position_mask;
}


/* Fragment input configuration: the coefficient-stream enable bits the
 * interpolator generates, one per barycentric carrier (the measured words
 * are on the block below in the history). */
static void
lco_setup_fragment_input(struct lco_program *program)
{
   /* Position components are packed starting at v12. The measured LG200
    * configurations enable linear coefficients for XY and Z. They avoid
    * the intermittent coverage loss of the full position configuration
    * at four samples. */
   if (program->frag_coord_input_mask) {
      const unsigned mask = program->frag_coord_input_mask;
      /* XY occupy a pair even when the program reads just one of them.
       * Z follows XY when present, or starts at v12 on its own. */
      const unsigned xy = BITFIELD_MASK(2);
      const unsigned position = ((mask & xy) ? (mask | xy) : mask) << 8;
      program->ps_input_addr = 0xf077 | position;
      program->ps_input_ena = position | (program->uses_plain_persp ? 0x0002 : 0x0020);
      return;
   }

   if (program->uses_sample_mask) {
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

/* Form z, w+z or w-z before scaling so the sign and low bits survive at
 * the boundary. Both raster stages use homogeneous application distances. */
enum lco_status
lco_build_depth_distance(struct lco_isel_context *ctx, struct lco_index w,
                         struct lco_index z, bool far, struct lco_index *scaled,
                         char *error, size_t error_size)
{
   /* Both the register/inline ALU pair and the literal scale need a
    * register source when the application writes a constant position. */
   enum lco_status status = lco_materialize_vgpr(ctx, z, &z, error, error_size);
   if (status == LCO_SUCCESS && (far || ctx->options->pipeline.negative_one_to_one))
      status = lco_prepare_vop_source(ctx, w, &w, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   struct lco_index distance = z;
   if (far || ctx->options->pipeline.negative_one_to_one) {
      distance = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!(far ? lco_build_v_sub_f32(&ctx->builder, distance, w, z)
                : lco_build_v_add_f32(&ctx->builder, distance, w, z)))
         return lco_builder_failure(ctx);
   }
   *scaled = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_mul_imm_f32(&ctx->builder, *scaled, distance,
                                lco_constant(LCO_ABI_DEPTH_DISTANCE_SCALE_BITS)))
      return lco_builder_failure(ctx);
   return LCO_SUCCESS;
}

static enum lco_status
lco_emit_depth_plane_clip(struct lco_isel_context *ctx, char *error, size_t error_size)
{
   u_foreach_bit(channel, ctx->depth_plane_mask) {
      const bool far = channel != (unsigned)ffs(ctx->depth_plane_mask) - 1;
      struct lco_index scaled;
      enum lco_status status = lco_build_depth_distance(ctx, ctx->position_w, ctx->position_z,
                                                       far, &scaled, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      status = lco_emit_vertex_scalar_output(ctx, scaled, ctx->vertex_position_channels,
                                             0, ctx->distance_base + channel, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
   }
   return LCO_SUCCESS;
}

/* The divergent-loop branch: mask the pending set and hand the finished lanes
 * to the break block. */
static enum lco_status
lco_select_program_divergent_loop_branch(
   struct lco_isel_context *ctx, nir_block *cur_block,
   struct lco_divergent_loop_entry *divergent, char *error, size_t error_size)
{
   enum lco_status status = LCO_SUCCESS;
   if (lco_debug_enabled(LCO_DEBUG_DIVIF))
      fprintf(stderr, "divergent loop bb%u break=b%u continue=b%u\n",
              cur_block->index, divergent->break_block->index, divergent->continue_block->index);
   if (divergent->snapshot_at_header) {
      status = lco_select_continue_condition(ctx, divergent->nif, divergent->break_on_true,
                                             &divergent->continue_mask);
      if (status != LCO_SUCCESS || divergent->continue_mask.kind == LCO_INDEX_TEMP)
         return status;
   }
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
   if (!lco_lower_loop_condition(&ctx->builder, divergent, &ctx->region_mask, predicate,
                                 lco_selected_block(ctx, divergent->break_block)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to lower divergent loop condition");
   return LCO_SUCCESS;
}



static enum lco_status
lco_select_program_branch(struct lco_isel_context *ctx, nir_block *cur_block,
                          char *error, size_t error_size)
{
   enum lco_status status = LCO_SUCCESS;
   struct lco_branch_plan edge;
   if (!lco_plan_branch(&ctx->divergent_loop_plan, &ctx->divergent_if_plan, cur_block, &edge))
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED, "two-way branches require an if condition");
   if (edge.loop) {
      return lco_select_program_divergent_loop_branch(ctx, cur_block, edge.loop, error, error_size);
   }
   nir_if *ifn = edge.condition;
   struct lco_divergent_if_entry *div_if = edge.fork;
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
      if (!lco_lower_if_fork(&ctx->builder, div_if, &ctx->region_mask, predicate,
                             lco_selected_block(ctx, div_if->then_entry),
                             lco_selected_block(ctx, div_if->else_entry)))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to lower divergent if");
      if (lco_debug_enabled(LCO_DEBUG_DIVIF))
         fprintf(stderr, "divergent if bb%u nir-ssa=%u predicate=(%u,%u) "
                         "parent=(%u,%u) then=(%u,%u) else=(%u,%u) retire=%d\n",
                 cur_block->index, ifn->condition.ssa->index, predicate.reg_class, predicate.value,
                 div_if->parent_source.reg_class, div_if->parent_source.value,
                 div_if->then_mask.reg_class, div_if->then_mask.value,
                 div_if->else_mask.reg_class, div_if->else_mask.value,
                 div_if->break_loop ? (int)(div_if->mirror ? div_if->else_entry : div_if->then_exit)->index : -1);
      return LCO_SUCCESS;
   }
   if (edge.masked_exit) {
      struct lco_index condition;
      status = lco_bool_to_lane_mask(ctx, predicate, &condition, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      if (!lco_lower_masked_loop_branch(&ctx->builder, condition, edge.break_on_true,
                                        lco_selected_block(ctx, edge.taken), lco_selected_block(ctx, edge.otherwise)))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to emit the masked loop branch");
      return LCO_SUCCESS;
   }
   if (!lco_lower_uniform_branch(&ctx->builder, predicate, !ifn->condition.ssa->divergent,
                                 lco_selected_block(ctx, edge.taken), lco_selected_block(ctx, edge.otherwise))) {
      if (ctx->builder.error)
         return lco_isel_error(error, error_size, lco_builder_failure(ctx), "failed to emit a uniform branch");
      nir_cf_node *parent = cur_block->cf_node.parent;
      nir_loop *loop = parent->type == nir_cf_node_loop ? nir_cf_node_as_loop(parent) : NULL;
      if (loop && loop->divergent_break && nir_loop_first_block(loop) &&
          nir_cf_node_next(&nir_loop_first_block(loop)->cf_node) == &ifn->cf_node)
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "a per-lane break in a loop whose body is its condition's "
                               "then arm is not selectable yet: the loop analysis reports "
                               "no terminator for that shape, so the divergent-loop plan cannot own it");
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "two-way branches require a uniform SCC condition");
   }
   return LCO_SUCCESS;
}



static enum lco_status
lco_select_program_block_masks(struct lco_isel_context *ctx, unsigned block,
                               char *error, size_t error_size)
{
   if (!lco_lower_block_entry(&ctx->builder, &ctx->divergent_loop_plan,
                              &ctx->divergent_if_plan, block, &ctx->region_mask))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to establish block entry lanes");

   const struct lco_divergent_if_entry *exit =
      lco_divif_role(&ctx->divergent_if_plan, block, LCO_DIVIF_ROLE_EXIT);
   if (exit) {
      enum lco_status status = lco_materialize_early_exit_phis(ctx, exit, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
   }
   if (!lco_lower_loop_header(&ctx->builder, &ctx->divergent_loop_plan, block, &ctx->region_mask))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to install the divergent loop mask");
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
                !lco_build_v_mul_u32(&ctx->builder,
                                     lco_fixed(LCO_REG_VGPR, 15),
                                     lco_fixed(LCO_REG_VGPR,
                                               LCO_ABI_VERTEX_ID_VGPR),
                                     lco_constant(64))) {
               status = lco_isel_error(error, error_size,
                                       lco_builder_failure(ctx),
                                       "failed to build the xfb diag3 row");
               return status;
            }
            for (unsigned v = 1; v < 15; ++v) {
               if (!lco_build_store_v_buff_b32(
                      &ctx->builder, lco_fixed(LCO_REG_VGPR, v),
                      lco_fixed(LCO_REG_VGPR, 15),
                      lco_fixed(LCO_REG_SGPR, 0),
                      lco_constant(0x200 + 4 * (v - 1)))) {
                  status = lco_isel_error(error, error_size,
                                          lco_builder_failure(ctx),
                                          "failed to build the xfb diag3");
                  return status;
               }
            }
         }
         ctx->xfb_vertex_id = lco_temp(program, LCO_REG_VGPR);
         if (!lco_build_v_mov_b32(&ctx->builder, ctx->xfb_vertex_id,
                                  lco_fixed(LCO_REG_VGPR,
                                            LCO_ABI_VERTEX_ID_VGPR))) {
            status = lco_isel_error(error, error_size,
                                    lco_builder_failure(ctx),
                                    "failed to capture the xfb vertex id");
            return status;
         }
         ctx->xfb_vertex_id_valid = true;
         ctx->xfb_s1_diag = lco_temp(program, LCO_REG_VGPR);
         if (!lco_build_v_mov_b32(&ctx->builder, ctx->xfb_s1_diag,
                                  lco_fixed(LCO_REG_SGPR, 1))) {
            status = lco_isel_error(error, error_size,
                                    lco_builder_failure(ctx),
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
      struct lco_block *block = lco_selected_block(ctx, cur_block);
      ctx->builder = lco_builder_init(program, block);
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

      status = lco_select_program_block_masks(ctx, cur_block->index, error, error_size);
      if (status != LCO_SUCCESS)
         return status;

      if (cur_block->index == 0 && nir->info.stage == MESA_SHADER_VERTEX) {
         status = lco_preload_vertex_input_descriptors(ctx, impl, error,
                                                      error_size);
         if (status != LCO_SUCCESS)
            return status;
      }

      if (cur_block->index == 0 && nir->info.stage == MESA_SHADER_VERTEX &&
          ctx->options && ctx->options->pipeline.count_vertex_invocations) {
         struct lco_index one = lco_temp(program, LCO_REG_VGPR);
         if (!lco_build_v_mov_imm_b32(&ctx->builder, one, lco_constant(1)))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to initialize vertex invocation count");
         status = lco_add_query_counter(ctx, one, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      }

      /* Early tests count incoming samples before discard and mask exports. */
      if (cur_block->index == 0 && nir->info.stage == MESA_SHADER_FRAGMENT &&
          nir->info.fs.early_fragment_tests && ctx->options &&
          ctx->options->pipeline.count_fragment_samples) {
         status = lco_count_fragment_samples(ctx, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      }

      if (nir->info.stage == MESA_SHADER_GEOMETRY &&
          cur_block->index == 0) {
         status = lco_select_program_gs_prologue(ctx, error, error_size);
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
         if (ctx->options && ctx->options->stats && ctx->options->stats->collect_coverage &&
             ctx->options->stats->stream)
            lco_stats_selection(ctx->options->stats->stream, program->stage, instr, status);
         if (status != LCO_SUCCESS)
            return status;
      }

      if (block_terminated)
         continue;

      if (!lco_lower_loop_preheader(&ctx->builder, &ctx->divergent_loop_plan, cur_block->index,
                                    ctx->region_mask)) {
         status = lco_isel_error(error, error_size,
                                 lco_builder_failure(ctx),
                                 "failed to initialize divergent loop state");
         return status;
      }

      status = lco_emit_phi_copies(ctx, cur_block, &ctx->phi_plan, error,
                                   error_size);
      if (status != LCO_SUCCESS)
         return status;

      struct lco_divergent_if_entry *div_if_then_exit =
         lco_divif_role(&ctx->divergent_if_plan, cur_block->index, LCO_DIVIF_ROLE_THEN_EXIT);
      if (div_if_then_exit && div_if_then_exit->mirror)
         continue;
      if (div_if_then_exit) {
         if (cur_block->successors[0] != div_if_then_exit->merge &&
             cur_block->successors[0] != div_if_then_exit->else_entry)
            return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                                  "divergent if then arm has a non-canonical exit");
         nir_block *otherwise = div_if_then_exit->else_entry;
         if (!lco_lower_else_dispatch(&ctx->builder, div_if_then_exit, lco_selected_block(ctx, otherwise),
                                      lco_selected_block(ctx, div_if_then_exit->merge),
                                      ctx->phi_plan.by_block[otherwise->index].count != 0))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to dispatch the divergent else arm");
         continue;
      }

      const unsigned num_succ = !!cur_block->successors[0] +
                                 !!cur_block->successors[1];
      if (lco_debug_enabled(LCO_DEBUG_CFG))
         fprintf(stderr, "lco: cfg block %u succ=%u/%u\n",
                 cur_block->index,
                 cur_block->successors[0] ? cur_block->successors[0]->index
                                          : ~0u,
                 cur_block->successors[1] ? cur_block->successors[1]->index
                                          : ~0u);
      if (num_succ == 1) {
         /* A single successor falls through when it is the next block in
          * layout order; otherwise emit an unconditional branch. */
         nir_block *successor = cur_block->successors[0];
         /* A single exit can share its body block with the epilogue. */
         if (successor == impl->end_block && !ctx->selected_blocks[successor->index])
            continue;
         const uint32_t succ = lco_selected_block(ctx, successor)->index;
         if (succ != ctx->builder.block->index + 1) {
            if (!lco_build_b(&ctx->builder, lco_constant(succ))) {
               status = lco_isel_error(error, error_size,
                                       lco_builder_failure(ctx),
                                       "failed to emit an unconditional branch");
               return status;
            }
         }
      } else if (num_succ == 2) {
         status = lco_select_program_branch(ctx, cur_block, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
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
   unsigned gs_prefix_vertices;
   nir_function_impl *impl;
   struct lco_varying_masks stage_masks;
   struct lco_varying_masks gs_input_masks;
   struct lco_varying_masks gs_output_masks;
   struct lco_varying_layout geometry_varyings;
   bool writes_position_misc;
   unsigned depth_plane_mask;
   unsigned distance_base;
   unsigned vertex_position_channels;
};


/* A direct selector caller can retain a lane-dependent guard around an
 * inner break. Collapse its conditions before indexing the two exit edges,
 * as in normal NIR preprocessing. The NIR pass checks speculation safety. */
static void
lco_prepare_guarded_loop_break(nir_shader *nir, nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      if (!nir_block_ends_in_break(block))
         continue;
      nir_cf_node *test = block->cf_node.parent;
      if (test->type != nir_cf_node_if || test->parent->type != nir_cf_node_if)
         continue;
      nir_if *guard = nir_cf_node_as_if(test->parent);
      nir_cf_node *parent = guard->cf_node.parent;
      if (parent->type != nir_cf_node_loop)
         continue;
      nir_loop *loop = nir_cf_node_as_loop(parent);
      if (nir_block_get_following_if(nir_loop_first_block(loop)) != guard ||
          nir_block_num_preds(nir_loop_successor_block(loop)) != 2)
         continue;
      nir_metadata_require(impl, nir_metadata_divergence);
      if (guard->condition.ssa->divergent) {
         const nir_opt_peephole_select_options options = {.limit = 8};
         nir_opt_peephole_select(nir, &options);
         return;
      }
   }
}

static enum lco_status
lco_select_program_begin(nir_shader *nir, const struct lco_compile_options *options,
                        struct lco_program *program, struct lco_select_shape *shape,
                        char *error, size_t error_size)
{
   if (!nir || !program)
      return LCO_ERROR_INVALID_ARGUMENT;

   if (options && !lco_target_request_supported(options->target)) {
      if (error && error_size)
         snprintf(error, error_size, "unsupported LCO target, ISA schema or ABI version");
      return LCO_ERROR_UNSUPPORTED;
   }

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
      fprintf(stderr, "lco: program varyings for stage %u\n",
              (unsigned)nir->info.stage);
   }

   if (nir->info.stage == MESA_SHADER_COMPUTE)
      lco_prepare_guarded_loop_break(nir, impl);
   nir_index_blocks(impl);
   nir_index_ssa_defs(impl);

   lco_program_init(program, nir->info.stage);
   /* The launch has to reserve the LDS this shader needs; carry the size out so
    * the driver can place it in the kernel descriptor and the resource word.
    * This must come after lco_program_init, which clears the struct. */
   program->shared_size = nir->info.shared_size;
   if (options)
      program->lds_limit = lco_compute_lds_limit(options->abi.cs_lds_limit);
   program->scratch_size = nir->scratch_size;
   /* The IR spill sizes its per-invocation LDS slot table from the launch
    * geometry; other stages keep zero, which the spill reads as "no LDS". */
   for (unsigned d = 0; d < 3; ++d)
      program->local_size[d] = (uint16_t)nir->info.workgroup_size[d];
   program->spill_prologue.mask_window_shrink =
      options ? options->mask_window_shrink : 0;
   program->uses_xfb =
      nir->xfb_info && nir->xfb_info->output_count;
   if (nir->xfb_info) {
      for (unsigned b = 0; b < NIR_MAX_XFB_BUFFERS; ++b)
         program->xfb_stride[b] = nir->xfb_info->buffers[b].stride;
   }
   program->face_rules_keyed = options && options->pipeline.face_rules_keyed;
   program->face_always_front = options && options->pipeline.face_always_front;
   struct lco_varying_masks stage_varying_masks = {0};
   struct lco_varying_masks gs_input_masks = {0};
   struct lco_varying_masks gs_output_masks = {0};
   if (nir->info.stage == MESA_SHADER_VERTEX)
      lco_vs_varying_mask(impl, &stage_varying_masks);
   else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      lco_fs_varying_mask(impl, &stage_varying_masks);
      const bool reconstructed_w =
         options && options->pipeline.reconstructed_frag_coord_w;
      const bool no_varyings =
         !(stage_varying_masks.smooth | stage_varying_masks.flat |
           stage_varying_masks.noperspective);
      program->uses_sample_mask = options && options->pipeline.count_fragment_samples;
      lco_scan_fragment_inputs(program, impl,
         options && options->pipeline.multisample &&
         options->frontend.vulkan_descriptor_handles_are_indirect &&
         !program->uses_sample_mask && (reconstructed_w || no_varyings), reconstructed_w);
   } else if (nir->info.stage == MESA_SHADER_GEOMETRY) {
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
   if (program->uses_sample_mask) {
      /* The compact coverage layout packs each enabled coefficient pair
       * first, then position, face and coverage. Select the same layout
       * for the fixed input operands and the fragment stage record. */
      const bool perspective = stage_varying_masks.smooth || program->uses_frag_coord ||
                               program->uses_centroid_persp;
      const bool linear = stage_varying_masks.noperspective || !perspective ||
                          program->uses_centroid_linear;
      program->ps_input_addr = 0x4000 | (perspective ? 0x0002 : 0) |
         (linear ? 0x0020 : 0) | (program->uses_centroid_persp ? 0x0004 : 0) |
         (program->uses_centroid_linear ? 0x0040 : 0) |
         (program->uses_frag_coord ? 0x0f00 : 0) | (program->uses_front_face ? 0x1000 : 0);
   }
   shape->impl = impl;
   shape->stage_masks = stage_varying_masks;
   shape->gs_input_masks = gs_input_masks;
   shape->gs_output_masks = gs_output_masks;
   return LCO_SUCCESS;
}



/* Every store to a reusable physical channel must be finite and nonnegative.
 * The original value can still be consumed by XFB or fragment interpolation. */
unsigned
lco_reusable_depth_planes(nir_function_impl *impl, unsigned payload)
{
   if (payload <= 6 || payload > 8)
      return 0;
   unsigned inside = 0, other = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
         if (store->intrinsic != nir_intrinsic_store_output)
            continue;
         unsigned loc = nir_intrinsic_io_semantics(store).location;
         if (loc != VARYING_SLOT_CLIP_DIST0 && loc != VARYING_SLOT_CLIP_DIST1)
            continue;
         if (!nir_src_is_const(store->src[1]))
            return 0;
         unsigned slot = loc - VARYING_SLOT_CLIP_DIST0 + nir_src_as_uint(store->src[1]);
         if (slot >= 2)
            return 0;
         u_foreach_bit(c, nir_intrinsic_write_mask(store)) {
            unsigned bit = BITFIELD_BIT(4 * slot + nir_intrinsic_component(store) + c);
            nir_scalar value = nir_scalar_resolved(store->src[0].ssa, c);
            if (nir_scalar_is_const(value)) {
               float d = nir_scalar_as_float(value);
               if (d >= 0 && isfinite(d)) {
                  inside |= bit;
                  continue;
               }
            }
            other |= bit;
         }
      }
   }
   unsigned candidates = inside & ~other & BITFIELD_MASK(payload);
   unsigned reused = 0;
   for (unsigned i = 6; i < payload && candidates; ++i) {
      reused |= candidates & -candidates;
      candidates &= candidates - 1;
   }
   return reused;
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
      options && options->pipeline.flatshade_color;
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
      if (options && options->frontend.consumer_varying_slots_valid) {
         /* Capture outputs remain available to XFB without consuming the
          * rasterizer's varying records. Distances also feed clipping.
          */
         const uint64_t raster_slots =
            options->frontend.consumer_varying_slots |
            VARYING_BIT_CLIP_DIST0 | VARYING_BIT_CLIP_DIST1 |
            VARYING_BIT_CULL_DIST0 | VARYING_BIT_CULL_DIST1;
         struct lco_varying_masks raster_masks = {
            .smooth = raster_slots,
         };
         lco_filter_varying_layout(&program->varying_outputs, &raster_masks);
      }
   }
   /* gl_PointSize rides the same miscellaneous vector as the edge flag. */
   const bool writes_position_misc =
      nir->info.stage == MESA_SHADER_VERTEX &&
      lco_vs_writes_position_misc(impl);
   const unsigned payload = lco_clip_cull_payload_count(nir);
   const unsigned append = lco_appended_depth_planes(nir, options);
   if (lco_needs_depth_planes(nir, options))
      program->reused_depth_plane_mask = lco_reusable_depth_planes(impl, payload);
   shape->depth_plane_mask = nir->info.stage == MESA_SHADER_VERTEX
      ? lco_depth_plane_mask(payload, append, program->reused_depth_plane_mask) : 0;
   shape->distance_base = lco_clip_distance_position_base(payload + append, writes_position_misc);
   shape->writes_position_misc = writes_position_misc;
   shape->vertex_position_channels = lco_vertex_position_channels(
      nir->info.stage == MESA_SHADER_VERTEX ? payload + append : 0, writes_position_misc);
}



static enum lco_status
lco_select_program_context(nir_shader *nir, const struct lco_compile_options *options,
                           struct lco_program *program,
                           const struct lco_select_shape *shape,
                           struct lco_isel_context *ctx, char *error,
                           size_t error_size)
{
   nir_function_impl *impl = shape->impl;
   const bool writes_position_misc = shape->writes_position_misc;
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
       lco_vertex_position_channels(
          gs_producer_payload, options && options->abi.producer_writes_position_misc);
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
          ? lco_flag_number_or(LCO_FLAG_GS_INPUT_CHANNELS,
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
              gs_position_channels,
              lco_vertex_varying_channels(&program->varying_inputs),
              program->export_channels);
   unsigned gs_emit_sites = 0;
   bool gs_xfb_assembled = false;
   struct lco_gs_setup_out gs_setup = {0};
   unsigned gs_sio1_size = 97;
   unsigned gs_varying_descriptor_base = 64;
   unsigned gs_position_descriptor_base = 32;
   if (nir->info.stage == MESA_SHADER_GEOMETRY) {
      enum lco_status gs_status =
         lco_select_program_gs_setup(
            nir, shape->gs_prefix_vertices, options,
            program, &gs_setup, error,
            error_size);
      if (gs_status != LCO_SUCCESS)
         return gs_status;
      gs_emit_sites = gs_setup.gs_emit_sites;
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
              options ? (int)options->pipeline.geometry_pipeline : -1,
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
      .depth_plane_mask = shape->depth_plane_mask,
      .vertex_writes_layer =
         nir->info.stage == MESA_SHADER_VERTEX &&
         (nir->info.outputs_written & BITFIELD64_BIT(VARYING_SLOT_LAYER)) != 0,
      .distance_base = shape->distance_base,
      .vertex_varying_channels =
         nir->info.stage == MESA_SHADER_VERTEX
            ? lco_vertex_varying_channels(&program->varying_outputs)
            : 0,
      .vertex_varying_offset =
         (vertex_position_channels / 4) * 0x0200,
      /* Both sides use the producer's position block and generic count. */
       .vertex_geometry_channels =
         nir->info.stage == MESA_SHADER_VERTEX &&
               options && options->pipeline.geometry_pipeline
            ? (lco_flag_number(LCO_FLAG_GS_RING_WINDOW)
                  ? (unsigned)lco_flag_number(LCO_FLAG_GS_RING_WINDOW)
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
      .gs_read_count = 0,
      .gs_sio1_size = gs_sio1_size,
      .gs_varying_descriptor_base = gs_varying_descriptor_base,
      .gs_position_descriptor_base = gs_position_descriptor_base,
      .gs_position_quads = gs_setup.gs_position_quads ? gs_setup.gs_position_quads : 1,
      .gs_distance_groups = gs_setup.gs_distance_groups,
      .gs_varying_row = gs_setup.gs_varying_row,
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

static enum lco_status
lco_lower_selected_loop_edges(struct lco_isel_context *ctx, char *error, size_t error_size)
{
   for (unsigned i = 0; i < ctx->divergent_loop_plan.count; ++i) {
      const struct lco_divergent_loop_entry *entry = &ctx->divergent_loop_plan.entries[i];
      if (!entry->branch_to_break)
         continue;
      struct lco_builder builder = lco_builder_init(ctx->program, lco_selected_block(ctx, entry->break_block));
      if (!lco_lower_loop_dispatch(&builder, lco_selected_block(ctx, entry->continue_block),
                                   lco_selected_block(ctx, entry->exit_block), entry->pending_mask)) {
         return lco_isel_error(error, error_size, lco_builder_status(&builder),
                               "failed to lower divergent loop break and continue edges");
      }
   }
   return LCO_SUCCESS;
}

/* Every refusal has to leave a diagnostic: the driver prints it, and the
 * structured failure reason now exists for the same purpose.  The body has
 * many OOM returns that only set the status, so the wrapper fills the gap
 * once instead of at each return. */
static enum lco_status
lco_select_program_impl(nir_shader *nir, unsigned gs_prefix_vertices,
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
   struct lco_select_shape shape = { .gs_prefix_vertices = gs_prefix_vertices };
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
   lco_select_gs_schedule_inputs(&ctx);

   /* The loop plan is built first: the if planner asks it whether a per-lane
    * break's loop carries a mask value the break can narrow (P4). */
   program->uses_wqm = lco_shader_needs_wqm(nir, impl, true);
   enum lco_status plan_status = lco_exec_plan_build(&ctx.divergent_loop_plan, &ctx.divergent_if_plan,
                                                     nir, impl, program, error, error_size);
   if (plan_status != LCO_SUCCESS) {
      lco_program_finish(program);
      return plan_status;
   }
   if (!lco_phi_plan_build(&ctx.phi_plan, impl, error, error_size)) {
      if (error && error_size)
         snprintf(error, error_size, "out of memory building the phi plan");
      /* lco_phi_plan_build can fail after it has allocated part of the plan,
       * so it needs the same cleanup every sibling failure path performs. */
      lco_phi_plan_finish(&ctx.phi_plan);
      lco_divergent_if_plan_finish(&ctx.divergent_if_plan);
      lco_divergent_loop_plan_finish(&ctx.divergent_loop_plan);
      lco_program_finish(program);
      return LCO_ERROR_OUT_OF_MEMORY;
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
   program->uses_discard = lco_shader_uses_terminate(impl);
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

   ctx.region_mask = lco_lower_entry_members(program, program->uses_wqm && lco_shader_uses_demote(impl));

   const bool separate_epilogue = program->stage == MESA_SHADER_GEOMETRY ||
                                  nir_block_num_preds(impl->end_block) > 1;
   ctx.selected_blocks = calloc((size_t)impl->num_blocks + 1, sizeof(*ctx.selected_blocks));
   if (!ctx.selected_blocks) {
      status = LCO_ERROR_OUT_OF_MEMORY;
      goto done;
   }
   nir_foreach_block(block, impl) {
      ctx.selected_blocks[block->index] = lco_program_create_block(program);
      if (!ctx.selected_blocks[block->index]) {
         status = LCO_ERROR_OUT_OF_MEMORY;
         goto done;
      }
      ctx.selected_blocks[block->index]->selection_origin = block->index + 1;
   }
   if (separate_epilogue) {
      ctx.selected_blocks[impl->end_block->index] = lco_program_create_block(program);
      if (!ctx.selected_blocks[impl->end_block->index]) {
         status = LCO_ERROR_OUT_OF_MEMORY;
         goto done;
      }
   }

   status = lco_select_program_blocks(&ctx, nir, impl, program, error, error_size);
   if (status != LCO_SUCCESS)
      goto done;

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

   if (separate_epilogue)
      ctx.builder = lco_builder_init(program,
                                     lco_selected_block(&ctx, impl->end_block));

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

   if (ctx.depth_plane_mask &&
       ctx.position_written &&
       ctx.position_z.kind != LCO_INDEX_UNDEF &&
       ctx.position_w.kind != LCO_INDEX_UNDEF) {
      status = lco_emit_depth_plane_clip(&ctx, error, error_size);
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
       !lco_emit_memory_fence(&ctx)) {
      status = lco_builder_failure(&ctx);
      if (error && error_size)
         snprintf(error, error_size,
                  "failed to close the workgroup-barrier sequence");
      goto done;
   }

   if (!lco_build_exit(&ctx.builder)) {
      status = lco_builder_failure(&ctx);
      lco_isel_error(error, error_size, status,
                     status == LCO_ERROR_OUT_OF_MEMORY
                        ? "out of memory"
                        : status == LCO_ERROR_UNENCODABLE
                             ? "the shader exit is not encodable"
                             : "failed to append shader termination");
   }

   if (status == LCO_SUCCESS)
      status = lco_lower_selected_loop_edges(&ctx, error, error_size);

   if (status == LCO_SUCCESS)
      status = lco_phi_plan_bind_edges(&ctx, error, error_size);
   if (status == LCO_SUCCESS)
      status = lco_verify_value_table(&ctx, error, error_size);
   if (status == LCO_SUCCESS && !lco_seal_exec_ssa(program, error, error_size))
      status = program->failure == LCO_FAILURE_OUT_OF_MEMORY ? LCO_ERROR_OUT_OF_MEMORY
                                                             : LCO_ERROR_INVALID_IR;

   if (status == LCO_SUCCESS && !lco_record_operand_values(program))
      status = LCO_ERROR_OUT_OF_MEMORY;

done:
   free(ctx.selected_blocks);
   lco_phi_plan_finish(&ctx.phi_plan);
   lco_divergent_if_plan_finish(&ctx.divergent_if_plan);
   lco_divergent_loop_plan_finish(&ctx.divergent_loop_plan);
   free(ctx.ssa_values);
   free(ctx.ssa_mapped);
   free(ctx.mma_323216_defs);
   /* The geometry window plan is allocated inside geometry selection (see
    * lco_select_gs.c), i.e. after the two early exits above, so this is the
    * only place that can release it - every GS compile used to leak it. */
   free(ctx.gs_window_plan);
   /* The ascending-read prologue caches (see lco_select_gs.c) are
    * allocated lazily for the geometry stage only, so release them here
    * alongside the window plan. */
   free(ctx.gs_input_temps);
   free(ctx.gs_input_load_channel);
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
lco_select_prepared_program(nir_shader *nir,
                            const struct lco_compile_options *options,
                            unsigned gs_prefix_vertices,
                            struct lco_program *program, char *error,
                            size_t error_size)
{
   /* One place turns the frontend's layer-replay declaration into the ABI's
    * layer-filter offset: the geometry keep guard, the gl_Layer lowering and
    * the layer cull all read that offset, and both frontends now say what
    * they do instead of writing the number themselves. */
   struct lco_compile_options derived_options;
   if (nir && options) {
      derived_options = *options;
      derived_options.abi.layer_filter_offset =
         (derived_options.frontend.gs_layer_replay &&
          nir->info.stage == MESA_SHADER_GEOMETRY)
            ? LCO_ABI_LAYER_FILTER_OFFSET
            : 0;
      options = &derived_options;
   }
   const enum lco_status status =
      lco_select_program_impl(nir, gs_prefix_vertices, options, program,
                              error, error_size);

   /* Selection has many out-of-memory returns that only carry the status;
    * fill the missing message once so a refusal is never silent. */
   if (status != LCO_SUCCESS && error && error_size && !error[0])
      snprintf(error, error_size, "%s during instruction selection",
               lco_failure_reason_name(
                  lco_failure_reason_for_status(status)));
   return status;
}

enum lco_status
lco_select_program(nir_shader *nir, const struct lco_compile_options *options,
                   struct lco_program *program, char *error, size_t error_size)
{
   return lco_select_prepared_program(nir, options, 0, program, error, error_size);
}
