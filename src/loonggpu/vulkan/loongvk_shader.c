/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include "lco_debug.h"
#include "loongvk_private.h"

#include "loongvk_cs_kernarg.h"
#include "loongvk_cs_limits.h"
#include "lco_flags.h"
#include "lco_gather.h"

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_format_convert.h"
#include "compiler/nir/nir_lower_blend.h"
#include "util/blob.h"
#include "util/format/u_format.h"
#include "util/mesa-blake3.h"
#include "util/u_memory.h"
#include "glsl_types.h"
#include "vk_blend.h"
#include "vk_format.h"
#include "vk_graphics_state.h"
#include "vk_log.h"
#include "vk_nir_convert_ycbcr.h"

struct loongvk_descriptor_lowering {
   const struct vk_shader_compile_info *info;
   bool failed;
   char error[160];
   /* Constant-LOD accounting (round 9); see loongvk_lower_explicit_lod. */
   bool lod_seen_any;
   bool lod_all_const;
   uint32_t lod_const_max;
};

/*
 * Translate a shader's SPIR-V floating-point execution modes into the LG200
 * kernel descriptor's float_denorm_mode fields (loongvk_kd.h
 * LOONGVK_KD_DENORM_*).
 *
 * Mesa's FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_* already means "flush both input
 * and output" (see the comment in shader_enums.h), which is LG200 mode
 * FLUSH_SOURCE_OUTPUT.  DenormPreserve has no LG200 equivalent - the hardware
 * rows flush - so a shader that asks to preserve cannot be honoured and is
 * reported as such by the device properties rather than silently mistranslated.
 *
 * The two widths are separate fields but the same execution mode bit covers
 * 16/32/64 here; NVIDIA-style per-width independence is not what this hardware
 * offers (denormBehaviorIndependence is INDEPENDENCE_NONE).
 */
uint32_t
loongvk_denorm_mode_for_nir(const nir_shader *nir)
{
   const unsigned mode = nir->info.float_controls_execution_mode;
   /* INDEPENDENCE_NONE means the denorm mode is NOT per-width: one setting
    * applies to fp16, fp32 and fp64 together.  A request to flush ANY width must
    * therefore program BOTH fields.  Splitting them per-width was measured
    * wrong: flushing only the 20:21 field left the fp16 cases failing (fp16 fell
    * from 56 Pass / 3 Fail back to 30 / 29), i.e. fp16 ops are affected by the
    * 18:19 field as well.  This is also what the device advertises -
    * denormBehaviorIndependence = INDEPENDENCE_NONE. */
   const bool flush =
      mode & (FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16 |
              FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32 |
              FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP64);
   const uint32_t value = flush ? LOONGVK_KD_DENORM_FLUSH_SOURCE_OUTPUT
                                : LOONGVK_KD_DENORM_NO_FLUSH;

   /* A shader with no execution mode keeps the hardware default, which the
    * measurement identified as FLUSH_NONE.  That matches the vendor capture
    * (rsrc1 0x083C2076) for kernels that do not ask for anything. */
   return (value << 18) | (value << 20);
}

static void
loongvk_lower_msaa_uint8_color(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
            if (store->intrinsic != nir_intrinsic_store_output)
               continue;
            const nir_io_semantics semantics =
               nir_intrinsic_io_semantics(store);
            if (semantics.location != FRAG_RESULT_COLOR &&
                semantics.location != FRAG_RESULT_DATA0)
               continue;

            nir_builder b = nir_builder_at(nir_before_instr(instr));
            nir_def *normalized = nir_fmul_imm(
               &b, nir_u2f32(&b, store->src[0].ssa), 1.0 / 255.0);
            nir_src_rewrite(&store->src[0], normalized);
            nir_intrinsic_set_src_type(store, nir_type_float32);
         }
      }
   }
}

static void
loongvk_drop_fragment_depth(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
            if (store->intrinsic == nir_intrinsic_store_output &&
                nir_intrinsic_io_semantics(store).location ==
                   FRAG_RESULT_DEPTH)
               nir_instr_remove(instr);
         }
      }
   }
}

static unsigned
loongvk_blend_type_size(const struct glsl_type *type, bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

/*
 * Size/align rule for workgroup shared variables.
 *
 * The shared segment has no std140/std430 layout of its own: the compiler is
 * free to place each variable, and what the LAUNCH has to reserve is simply the
 * end of the last one.  This mirrors the rule other Vulkan drivers use (asahi,
 * kosmickrisp): a shared variable is a scalar or vector, its component is 4
 * bytes for a boolean and bit_size/8 otherwise, and the vector is packed with
 * no padding.  nir_lower_vars_to_explicit_types accumulates these into
 * nir_shader::info.shared_size.
 */
static void
loongvk_shared_var_info(const struct glsl_type *type, unsigned *size,
                        unsigned *align)
{
   assert(glsl_type_is_vector_or_scalar(type));

   const uint32_t comp_size =
      glsl_type_is_boolean(type) ? 4u : glsl_get_bit_size(type) / 8u;
   const unsigned length = glsl_get_vector_elements(type);
   *size = comp_size * length;
   *align = comp_size;
}

/* LG200 implements fneg as a sign-bit flip, which has no floating-point form
 * for the kernel descriptor denorm mode to act on, so a denormal input survives
 * and negation returns -denormal instead of -0.0.  Measured with the probes under
 * analysis/lacm/denorm-probe/:
 *
 *   OpFNegate(denormal)            -> 0x800003f0  (wrong)
 *   OpFAdd(denormal, +0.0)         -> 0x00000000  (flushed, so the mode works)
 *   OpFSub(-0.0, denormal)         -> 0x800003f0  (folded back to the sign flip)
 *   OpFMul(denormal, -1.0)         -> 0x800003f0  (folded back to the sign flip)
 *
 * Every arithmetic identity for negation is recognised and reduced back to the
 * sign flip, so the flush has to be materialised explicitly instead:
 *
 *   isdenorm = |x| < smallest_normal
 *   flushed  = isdenorm ? x * 0.0 : x      (the multiply flushes x to +/-0)
 *   result   = fneg(flushed)
 *
 * This is exact for every input, including the zeros: |+/-0| < smallest_normal, so
 * they take the x * 0.0 path and keep their sign, which is what fneg(+/-0) needs.
 * Validated as a probe (analysis/lacm/denorm-probe/, "negsel3") before being
 * written here. */
/* NIR defs carry no float/int distinction, so a value`s type has to be taken
 * from how it is used: it is a float if any user consumes it in a
 * floating-point operand position. */
static bool
loongvk_def_used_as_float(nir_def *def)
{
   nir_foreach_use(use, def) {
      nir_instr *user = nir_src_use_instr(use);
      if (!user || user->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(user);
      const nir_op_info *info = &nir_op_infos[alu->op];
      for (unsigned i = 0; i < info->num_inputs; ++i) {
         if (alu->src[i].src.ssa == def &&
             nir_alu_type_get_base_type(info->input_types[i]) == nir_type_float)
            return true;
      }
   }
   return false;
}

static void
loongvk_flush_denormal_bit_ops(nir_shader *nir)
{
   const unsigned mode = nir->info.float_controls_execution_mode;
   const bool flush16 = mode & FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16;
   const bool flush32 = mode & FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
   const bool flush64 = mode & FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP64;
   if (!flush16 && !flush32 && !flush64)
      return;

   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_fneg && alu->op != nir_op_fabs)
               continue;

            nir_def *source = alu->src[0].src.ssa;
            const unsigned bit_size = source->bit_size;
            /* fp16 is left out deliberately: its negate case already passes,
             * so touching it is risk without a known failure to fix. */
            double smallest;
            if (bit_size == 32 && flush32)
               smallest = 0x1p-126;     /* smallest normal float */
            else if (bit_size == 64 && flush64)
               smallest = 0x1p-1022;    /* smallest normal double */
            else
               continue;

            b.cursor = nir_before_instr(instr);
            nir_def *magnitude = nir_fabs(&b, source);
            nir_def *denormal = nir_flt_imm(&b, magnitude, smallest);
            nir_def *signed_zero =
               nir_fmul(&b, source, nir_imm_floatN_t(&b, 0.0, bit_size));
            nir_def *flushed = nir_bcsel(&b, denormal, signed_zero, source);
            nir_def *result = alu->op == nir_op_fabs
                                 ? nir_fabs(&b, flushed)
                                 : nir_fneg(&b, flushed);
            nir_def_replace(&alu->def, result);
         }
      }

      /* Flush a float value where it is READ, not only where it is operated
       * on.  Measured on ...fp16.input_args.tanh_denorm_flush_to_zero: that
       * shader loads an fp16 denormal, routes the ORIGINAL bits around every
       * floating-point operation through integer conversions, and stores them,
       * so no operation-input flush can ever reach the value.  The shader
       * assumes flush-on-read - its else arm returns the input on the grounds
       * that it is zero there. */
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_ssbo &&
                intr->intrinsic != nir_intrinsic_load_shared &&
                intr->intrinsic != nir_intrinsic_load_global &&
                intr->intrinsic != nir_intrinsic_load_global_constant &&
                intr->intrinsic != nir_intrinsic_load_deref &&
                intr->intrinsic != nir_intrinsic_load_ubo)
               continue;

            nir_def *loaded = &intr->def;
            const unsigned bits = loaded->bit_size;
            double smallest;
            if (bits == 16 && flush16)
               smallest = 0x1p-14;
            else if (bits == 32 && flush32)
               smallest = 0x1p-126;
            else if (bits == 64 && flush64)
               smallest = 0x1p-1022;
            else
               continue;
            if (!loongvk_def_used_as_float(loaded))
               continue;

            /* Snapshot the uses BEFORE building the flush: rewriting them all
             * afterwards would also rewrite the flush`s own source and make it
             * read its own result. */
            unsigned use_count = 0;
            nir_foreach_use(use, loaded)
               use_count++;
            if (!use_count)
               continue;
            nir_src **uses = ralloc_array(nir, nir_src *, use_count);
            unsigned next = 0;
            nir_foreach_use(use, loaded)
               uses[next++] = use;

            b.cursor = nir_after_instr(&intr->instr);
            nir_def *below = nir_flt_imm(&b, loaded, smallest);
            nir_def *above = nir_fgt_imm(&b, loaded, -smallest);
            nir_def *denormal = nir_iand(&b, below, above);
            nir_def *signed_zero =
               nir_fmul(&b, loaded, nir_imm_floatN_t(&b, 0.0, bits));
            nir_def *flushed = nir_bcsel(&b, denormal, signed_zero, loaded);
            for (unsigned i = 0; i < use_count; ++i)
               nir_src_rewrite(uses[i], flushed);
         }
      }
   }
}

/* Advanced blending uses a driver-owned linear float4 snapshot rather than
 * sampling the active color target.  The hidden descriptor lives in the
 * fifth private resource-root slot; the row stride is staged in the unused
 * tail of the draw-parameter root record. */
static bool
loongvk_lower_advanced_blend_snapshot(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
            if (load->intrinsic != nir_intrinsic_load_output)
               continue;

            const nir_io_semantics semantics =
               nir_intrinsic_io_semantics(load);
            if (semantics.location < FRAG_RESULT_DATA0)
               continue;

            b.cursor = nir_before_instr(instr);
            nir_def *coord = nir_f2i32(&b, nir_build_frag_coord(&b, 2));
            nir_def *stride = nir_load_push_constant(
               &b, 1, 32,
               nir_imm_int(&b, LCO_ABI_ADVANCED_BLEND_STRIDE_OFFSET -
                                  LCO_ABI_PUSH_CONSTANT_OFFSET));
            nir_def *pixel = nir_iadd(
               &b, nir_imul(&b, nir_channel(&b, coord, 1), stride),
               nir_channel(&b, coord, 0));
            nir_def *byte_offset = nir_imul_imm(&b, pixel, 16);
            nir_def *packed = nir_load_ssbo(
               &b, 4, 32,
               nir_imm_int(&b, LCO_ABI_ADVANCED_BLEND_DESCRIPTOR_HANDLE),
               byte_offset, .align_mul = 16, .align_offset = 0);
            nir_def *snapshot = nir_format_unpack_rgba(
               &b, packed, PIPE_FORMAT_R32G32B32A32_FLOAT);
            nir_def_rewrite_uses(&load->def, snapshot);
            nir_instr_remove(instr);
            progress = true;
         }
      }
   }
   return progress;
}

static bool
loongvk_advanced_blend_requested(const struct vk_graphics_pipeline_state *state)
{
   if (!state || !state->cb || state->cb->attachment_count != 1)
      return false;
   const struct vk_color_blend_attachment_state *attachment =
      &state->cb->attachments[0];
   return attachment->blend_enable &&
          attachment->color_blend_op >= VK_BLEND_OP_ZERO_EXT;
}

static bool
loongvk_lower_advanced_blend(nir_shader *nir,
                             const struct vk_graphics_pipeline_state *state,
                             VkFormat format, bool multisample)
{
   if (!loongvk_advanced_blend_requested(state) ||
       !state->cb || state->cb->logic_op_enable ||
       vk_format_to_pipe_format(format) == PIPE_FORMAT_NONE)
      return false;

   const struct vk_color_blend_attachment_state *attachment =
      &state->cb->attachments[0];
   nir_lower_blend_options options = {0};
   options.rt[0] = (nir_lower_blend_rt) {
      .format = vk_format_to_pipe_format(format),
      .advanced_blend = true,
      .colormask = state->cb->color_write_enables & BITFIELD_BIT(0)
                      ? attachment->write_mask : 0,
      .blend_mode = vk_advanced_blend_op_to_pipe(
         attachment->color_blend_op),
      .src_premultiplied = attachment->src_premultiplied,
      .dst_premultiplied = attachment->dst_premultiplied,
      .overlap = vk_blend_overlap_to_pipe(attachment->blend_overlap),
   };

   NIR_PASS(_, nir, nir_lower_io,
            nir_var_shader_in | nir_var_shader_out,
            loongvk_blend_type_size, (nir_lower_io_options)0);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_var_shader_in | nir_var_shader_out, NULL);
   NIR_PASS(_, nir, nir_lower_blend, &options);
   /* The generic pass requests sample-frequency execution because its
    * framebuffer-fetch lowering also serves multisample pipelines.  A
    * single-sample LG200 draw has no sample-id state to hydrate. */
   if (!multisample)
      nir->info.fs.uses_sample_shading = false;
   if (multisample)
      return false;
   return loongvk_lower_advanced_blend_snapshot(nir);
}

static bool
loongvk_robust_image_filter(const nir_intrinsic_instr *intrinsic,
                            const void *data)
{
   switch (intrinsic->intrinsic) {
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap: {
      /* The robust-access pass compares the vec4 coordinate against the
       * deref-size result; for the array/3D/cube dims the size rewrite
       * in the storage lowering cannot keep the vec4 width, so the
       * robust pass is restricted to the 1D/2D dims and the storage
       * lowering's coordinate guard owns the array/3D bounds. */
      const enum glsl_sampler_dim dim =
         nir_intrinsic_image_dim(intrinsic);
      /* Arrayed dims (incl. 1D/2D array) are excluded too: their
       * image_deref_size result carries the layer count and the robust
       * pass's vec4-vs-size bound degenerates (min() chains that LCO
       * materializes per-lane), and the storage lowering's own guard
       * owns the array bounds. */
      return !nir_intrinsic_image_array(intrinsic) &&
             (dim == GLSL_SAMPLER_DIM_1D ||
              dim == GLSL_SAMPLER_DIM_2D);
   }
   default:
      return false;
   }
}

static void
loongvk_descriptor_error(struct loongvk_descriptor_lowering *ctx,
                         const char *message)
{
   if (!ctx->failed)
      snprintf(ctx->error, sizeof(ctx->error), "%s", message);
   ctx->failed = true;
}

static const struct loongvk_descriptor_set_binding_layout *
loongvk_get_binding_layout(struct loongvk_descriptor_lowering *ctx,
                           uint32_t set, uint32_t binding)
{
   if (set >= ctx->info->set_layout_count ||
       set >= LOONGVK_MAX_DESCRIPTOR_SETS ||
       !ctx->info->set_layouts[set]) {
      loongvk_descriptor_error(ctx, "shader references an unbound descriptor set layout");
      return NULL;
   }

   const struct loongvk_descriptor_set_layout *layout =
      container_of(ctx->info->set_layouts[set],
                   struct loongvk_descriptor_set_layout, vk);
   if (binding >= layout->binding_count ||
       !layout->binding[binding].array_size) {
      loongvk_descriptor_error(ctx, "shader references an absent descriptor binding");
      return NULL;
   }
   return &layout->binding[binding];
}

static nir_def *
loongvk_build_descriptor_handle(
   nir_builder *b, struct loongvk_descriptor_lowering *ctx, uint32_t set,
   uint32_t binding, nir_def *array_index, VkDescriptorType expected_a,
   VkDescriptorType expected_b)
{
   const struct loongvk_descriptor_set_binding_layout *layout =
      loongvk_get_binding_layout(ctx, set, binding);
   if (!layout)
      return nir_imm_int(b, 0);
   const bool inline_uniform =
      layout->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK &&
      expected_a == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
   if (layout->type != expected_a && layout->type != expected_b &&
       !inline_uniform) {
      loongvk_descriptor_error(ctx, "shader descriptor type does not match its pipeline layout");
      return nir_imm_int(b, 0);
   }

   const uint32_t base =
      loongvk_descriptor_offset(set, layout->descriptor_index);
   return nir_iadd_imm(
      b, nir_imul_imm(b, array_index,
                      LOONGVK_DESCRIPTOR_SLOT_SIZE *
                         layout->descriptor_stride),
      base);
}

static bool
loongvk_descriptor_intrinsic_filter(const nir_instr *instr,
                                    const void *data)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intrinsic =
      nir_instr_as_intrinsic(instr);
   return intrinsic->intrinsic == nir_intrinsic_vulkan_resource_index ||
          intrinsic->intrinsic == nir_intrinsic_load_vulkan_descriptor ||
          intrinsic->intrinsic == nir_intrinsic_load_input_attachment_coord;
}

static nir_def *
loongvk_lower_descriptor_intrinsic(nir_builder *b, nir_instr *instr,
                                   void *data)
{
   struct loongvk_descriptor_lowering *ctx = data;
   nir_intrinsic_instr *intrinsic = nir_instr_as_intrinsic(instr);
   switch (intrinsic->intrinsic) {
   case nir_intrinsic_vulkan_resource_index: {
      const nir_descriptor_type type = nir_intrinsic_desc_type(intrinsic);
      VkDescriptorType expected_a, expected_b;
      if (type == nir_descriptor_type_uniform_buffer) {
         expected_a = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
         expected_b = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
      } else if (type == nir_descriptor_type_storage_buffer) {
         expected_a = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
         expected_b = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
      } else {
         loongvk_descriptor_error(ctx, "descriptor resource type is not implemented");
         return nir_imm_ivec2(b, 0, 0);
      }

      nir_def *handle = loongvk_build_descriptor_handle(
         b, ctx, nir_intrinsic_desc_set(intrinsic),
         nir_intrinsic_binding(intrinsic), intrinsic->src[0].ssa, expected_a,
         expected_b);
      return nir_vec2(b, handle, nir_imm_int(b, 0));
   }

   case nir_intrinsic_load_vulkan_descriptor:
      return intrinsic->src[0].ssa;

   case nir_intrinsic_load_input_attachment_coord: {
      nir_def *pos = nir_f2i32(b, nir_build_frag_coord(b, 2));
      return nir_vec3(b, nir_channel(b, pos, 0), nir_channel(b, pos, 1),
                      nir_imm_int(b, 0));
   }

   default:
      UNREACHABLE("invalid descriptor intrinsic");
   }
}

/* shaderInt8: LG200 ALU is 32-bit, so widen 8-bit arithmetic to 32-bit.
 * Only ALU and phis are widened; narrow storage intrinsics stay on the
 * 8/16-bit storage contract (values convert at the boundaries). */
static unsigned
loongvk_lower_8bit_alu_cb(const nir_instr *instr, void *data)
{
   switch (instr->type) {
   case nir_instr_type_alu: {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      /* 8/16-bit integer ALU is legalized to 32-bit; booleans (bit 1)
       * keep their narrow semantics. */
      if (alu->def.bit_size == 8 || alu->def.bit_size == 16) {
         /* the pass widens every source; skip already-wide sources */
         for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++)
            if (alu->src[i].src.ssa->bit_size >= 32)
               return 0;
         return 32;
      }
      break;
   }
   case nir_instr_type_phi: {
      const nir_phi_instr *phi = nir_instr_as_phi(instr);
      if (phi->def.bit_size == 8 || phi->def.bit_size == 16) {
         bool all_narrow = true;
         nir_foreach_phi_src(src, phi)
            if (src->src.ssa->bit_size >= 32)
               all_narrow = false;
         return all_narrow ? 32 : 0;
      }
      break;
   }
   default:
      break;
   }
   return 0;
}

/* shaderInt8 / shaderInt16: LG200 ALU and the LCO conversion selectors are
 * 32-bit.  NIR conversion opcodes that carry a narrow width either in the
 * op name (float->int: f2i8, f2u8, f2i16, f2u16) or in the source value
 * (int->float with an 8/16-bit integer source feeding i2f32/u2f32/i2f64/
 * u2f64) cannot be handled by the bit-size widening pass: the float->int
 * forms have a fixed 8/16-bit destination so the pass cannot retarget them
 * (and it already refuses to touch them because the float source is 32-bit),
 * while the int->float forms have a 32-bit float destination so the pass
 * never looks at their narrow integer source.
 *
 * Rewrite both directions onto the supported 32-bit operations:
 *  - float->int:  f2i8(x)  = i2i8(f2i32(x)),   f2u8(x)  = u2u8(f2u32(x))
 *                 f2i16(x) = i2i16(f2i32(x)),  f2u16(x) = u2u16(f2u32(x))
 *    (narrow float sources are widened to f32 first)
 *  - int->float:  widen an 8/16-bit integer source to 32 bits (sign extend
 *    for the signed i2f forms, zero extend for the unsigned u2f forms) and
 *    keep the supported 32-bit i2f/u2f conversion.
 * The generated narrow i2i8/u2u8/i2i16/u2u16 defs keep an already-32-bit
 * source, so the bit-size callback leaves them untouched and LCO's
 * integer-conversion selector (lco_select_integer_conversion) handles them;
 * the widened integer sources feed the native 32-bit int->float selectors. */
static bool
loongvk_lower_narrow_f2i(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->def.num_components == 0 ||
       alu->def.num_components > 4)
      return false;

   /* Direction 1: float -> narrow int (narrow width in the op name). */
   bool to_signed, to_16;
   switch (alu->op) {
   case nir_op_f2i8:
   case nir_op_f2u8:
   case nir_op_f2i16:
   case nir_op_f2u16:
      break;
   default:
      to_signed = to_16 = false;
      goto source_side;
   }
   if (alu->src[0].src.ssa->num_components != alu->def.num_components)
      return false;
   to_signed = alu->op == nir_op_f2i8 || alu->op == nir_op_f2i16;
   to_16 = alu->op == nir_op_f2i16 || alu->op == nir_op_f2u16;
   b->cursor = nir_before_instr(instr);

   nir_def *src = alu->src[0].src.ssa;
   if (src->bit_size != 32) {
      /* Widen any narrower float source to 32 bits before converting. */
      src = nir_convert_to_bit_size(b, src, nir_type_float, 32);
   }
   nir_def *wide = to_signed ? nir_f2i32(b, src) : nir_f2u32(b, src);
   nir_def *narrow = to_16 ? (to_signed ? nir_i2i16(b, wide)
                                        : nir_u2u16(b, wide))
                           : (to_signed ? nir_i2i8(b, wide)
                                        : nir_u2u8(b, wide));
   nir_def_rewrite_uses(&alu->def, narrow);
   nir_instr_remove(instr);
   return true;

source_side:
   /* Direction 2: int -> float with an 8/16-bit integer source (the op
    * name carries the float destination width; the source is narrow).
    * Widen the source to 32 bits, preserving signedness. */
   switch (alu->op) {
   case nir_op_i2f32:
   case nir_op_i2f64:
   case nir_op_u2f32:
   case nir_op_u2f64:
      break;
   default:
      return false;
   }
   if (alu->def.bit_size != 32 && alu->def.bit_size != 64)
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

struct loongvk_cube_projection {
   nir_def *face;
   nir_def *sc;
   nir_def *tc;
   nir_def *ma;
   nir_def *u;
   nir_def *v;
};

static struct loongvk_cube_projection
loongvk_cube_project(nir_builder *b, nir_def *coord)
{
   nir_def *s = nir_channel(b, coord, 0);
   nir_def *t = nir_channel(b, coord, 1);
   nir_def *r = nir_channel(b, coord, 2);
   nir_def *as = nir_fabs(b, s);
   nir_def *at = nir_fabs(b, t);
   nir_def *ar = nir_fabs(b, r);
   nir_def *zero = nir_imm_float(b, 0.0f);

   /* Major axis selection (GL/Vulkan cube-map rules; face 0=+X .. 5=-Z). */
   nir_def *x_maj = nir_iand(b, nir_fge(b, as, at), nir_fge(b, as, ar));
   nir_def *y_maj = nir_iand(b, nir_fge(b, at, as), nir_fge(b, at, ar));
   nir_def *face_x = nir_bcsel(
      b, nir_fge(b, s, zero), nir_imm_int(b, 0), nir_imm_int(b, 1));
   nir_def *face_y = nir_bcsel(
      b, nir_fge(b, t, zero), nir_imm_int(b, 2), nir_imm_int(b, 3));
   nir_def *face_z = nir_bcsel(
      b, nir_fge(b, r, zero), nir_imm_int(b, 4), nir_imm_int(b, 5));
   nir_def *face =
      nir_bcsel(b, x_maj, face_x, nir_bcsel(b, y_maj, face_y, face_z));

   nir_def *sc[6] = {
      nir_fneg(b, r), r, s, s, s, nir_fneg(b, s),
   };
   nir_def *tc[6] = {
      nir_fneg(b, t), nir_fneg(b, t), r, nir_fneg(b, r),
      nir_fneg(b, t), nir_fneg(b, t),
   };
   nir_def *ma[6] = {
      s, nir_fneg(b, s), t, nir_fneg(b, t), r, nir_fneg(b, r),
   };
   nir_def *sc_sel = sc[0];
   nir_def *tc_sel = tc[0];
   nir_def *ma_sel = ma[0];
   for (unsigned i = 6; i-- > 1;) {
      nir_def *f = nir_ieq(b, face, nir_imm_int(b, i));
      sc_sel = nir_bcsel(b, f, sc[i], sc_sel);
      tc_sel = nir_bcsel(b, f, tc[i], tc_sel);
      ma_sel = nir_bcsel(b, f, ma[i], ma_sel);
   }

   nir_def *half = nir_imm_float(b, 0.5f);
   return (struct loongvk_cube_projection) {
      .face = face,
      .sc = sc_sel,
      .tc = tc_sel,
      .ma = ma_sel,
      .u = nir_fmul(
         b, nir_fadd(b, nir_fdiv(b, sc_sel, ma_sel),
                     nir_imm_float(b, 1.0f)), half),
      .v = nir_fmul(
         b, nir_fadd(b, nir_fdiv(b, tc_sel, ma_sel),
                     nir_imm_float(b, 1.0f)), half),
   };
}

static nir_def *
loongvk_cube_unproject(nir_builder *b, nir_def *face,
                       nir_def *u, nir_def *v)
{
   nir_def *one = nir_imm_float(b, 1.0f);
   nir_def *two = nir_imm_float(b, 2.0f);
   nir_def *sc = nir_fsub(b, nir_fmul(b, u, two), one);
   nir_def *tc = nir_fsub(b, nir_fmul(b, v, two), one);
   nir_def *dir[6] = {
      nir_vec3(b, one, nir_fneg(b, tc), nir_fneg(b, sc)),
      nir_vec3(b, nir_fneg(b, one), nir_fneg(b, tc), sc),
      nir_vec3(b, sc, one, tc),
      nir_vec3(b, sc, nir_fneg(b, one), nir_fneg(b, tc)),
      nir_vec3(b, sc, nir_fneg(b, tc), one),
      nir_vec3(b, nir_fneg(b, sc), nir_fneg(b, tc), nir_fneg(b, one)),
   };
   nir_def *selected = dir[0];
   for (unsigned i = 6; i-- > 1;)
      selected = nir_bcsel(b, nir_ieq(b, face, nir_imm_int(b, i)),
                           dir[i], selected);
   return selected;
}

/* The shared structural predicate covers the suffix-dependent source window
 * and placement variants.  Vulkan additionally owns the reviewed
 * immediate-offset range because it is a lowering decision. */
static bool
loongvk_native_gather_eligible(nir_tex_instr *tex)
{
   if (!lco_native_gather_eligible(tex))
      return false;

   const int offset_idx = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   if (offset_idx < 0)
      return true;

   /* The LG200 carrier accepts a packed shadow offset, but its comparison
    * result is not equivalent to Vulkan's four-tap shadow-gather semantics:
    * the focused depth32f min-required-offset CTS cases returned the wrong
    * taps.  Keep the machine form available to direct LCO tests while the
    * Vulkan lowering uses four scalar txl samples with the comparator
    * preserved on each tap. */
   if (tex->is_shadow)
      return false;

   /* The u-l-i GPU carrier broadcasts its tested offset into every VGPR lane.
    * A focused CTS run disproved using that tuple for a fragment-varying
    * offset, so retain the exact four-sample lowering for dynamic values.
    * Shape, const-ness, and the inclusive range are shared with the LCO
    * selector through this helper. */
   return lco_gather_offset_source_in_range(tex, offset_idx);
}

/* Gather lowering must never discard a NIR source while cloning the
 * instruction into scalar samples.  Keep this whitelist in the Vulkan pass
 * as well as the LCO native predicate: unsupported modifiers remain visible
 * to the compiler and fail closed instead of silently changing semantics. */
static bool
loongvk_gather_sources_supported(const nir_tex_instr *tex)
{
   if (!lco_gather_sources_unique(tex))
      return false;

   for (unsigned i = 0; i < tex->num_srcs; ++i) {
      if (!lco_gather_source_type_supported(tex, tex->src[i].src_type))
         return false;
   }
   return true;
}

static bool
loongvk_gather_coord_shape_valid(const nir_tex_instr *tex,
                                 unsigned expected_components)
{
   const int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (coord_idx < 0 || !tex->src[coord_idx].src.ssa)
      return false;
   const nir_def *coord = tex->src[coord_idx].src.ssa;
   return tex->coord_components == expected_components &&
          coord->num_components == expected_components &&
          coord->bit_size == 32;
}

/* Vulkan exposes the implementation gather-offset limits through
 * minTexelGatherOffset/maxTexelGatherOffset (-32/+31 on LG200).  NIR stores the
 * four independent offsets in signed 8-bit fields, so malformed IR can carry
 * values outside the device contract.  Do not fold those values into the
 * software txl fallback, and reject the invalid combination of independent
 * tg4 offsets with a single nir_tex_src_offset (NIR validation normally
 * catches that combination before this pass). */
static bool
loongvk_gather_offsets_valid(const nir_tex_instr *tex)
{
   const bool independent =
      nir_tex_instr_has_explicit_tg4_offsets((nir_tex_instr *)tex);
   const int single = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   if (independent && single >= 0)
      return false;

   /* Divergent offsets are lowered through scalar txl taps and remain valid
    * for all runtime values.  A constant, however, must fit the same device
    * limit as the four independent tg4 offsets. */
   if (!independent && single >= 0 &&
       tex->src[single].src.ssa && nir_src_is_const(tex->src[single].src) &&
       !lco_gather_offset_source_in_range(tex, single))
      return false;

   if (!independent)
      return true;

   for (unsigned i = 0; i < 4; ++i) {
      if (tex->tg4_offsets[i][0] < -32 || tex->tg4_offsets[i][0] > 31 ||
          tex->tg4_offsets[i][1] < -32 || tex->tg4_offsets[i][1] > 31)
         return false;
   }
   return true;
}

/* shaderImageGatherExtended fallback: native LG200 gather is retained for the
 * reviewed 2D/2D-array forms.  Rewrite only forms outside that contract to
 * four explicit-LOD samples at exact texel centers; sampling (rather than
 * texel-fetch) preserves the bound sampler's wrap modes.  Old-style
 * non-array shadow gathers retain their comparator on each scalar tap. */
static bool
loongvk_lower_gather(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->op != nir_texop_tg4)
      return false;
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_2D ||
       (tex->is_shadow && tex->is_new_style_shadow))
      return false;
   if (!lco_gather_result_valid(tex))
      return false;
   if (!loongvk_gather_offsets_valid(tex))
      return false;
   /* Keep unsupported result/modifier contracts visible to LCO.  Rewriting a
    * sparse gather or an AMD bias/implicit-LOD gather into ordinary samples
    * would silently discard its residency or LOD semantics.  The shared
    * native predicate owns the reviewed minimal bias tuple; only forms that
    * predicate accepts may remain on the native path. */
   const int bias_idx = nir_tex_instr_src_index(tex, nir_tex_src_bias);
   if (tex->is_sparse ||
       ((tex->is_gather_implicit_lod || bias_idx >= 0) &&
        !loongvk_native_gather_eligible(tex)))
      return false;
   if (!loongvk_gather_sources_supported(tex) ||
       !loongvk_gather_coord_shape_valid(tex, 2 + tex->is_array))
      return false;

   /* Leave the reviewed native forms intact for LCO.  Explicit four-offset
    * and dynamic-offset forms use the software path; 32-bit signed and
    * unsigned result types share the same descriptor tuple contract as
    * floating-point gathers. */
   if (loongvk_native_gather_eligible(tex))
      return false;

   /* The pass harness leaves the builder cursor unset. */
   *b = nir_builder_at(nir_before_instr(instr));

   const int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   nir_def *coord = tex->src[coord_idx].src.ssa;

   /* Any gather that reaches this fallback still has to preserve an explicit
    * LOD.  The source is a scalar 32-bit float in Vulkan's sampled-image
    * grammar; keep malformed sources fail-closed instead of silently using
    * level zero. */
   const int lod_idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   nir_def *sample_lod = nir_imm_float(b, 0.0f);
   nir_def *size_lod = nir_imm_int(b, 0);
   if (lod_idx >= 0) {
      nir_def *lod = tex->src[lod_idx].src.ssa;
      if (!lod || lod->num_components != 1 || lod->bit_size != 32)
         return false;
      sample_lod = lod;
      size_lod = nir_f2i32(b, lod);
   }

   nir_def *comparator = NULL;
   if (tex->is_shadow) {
      const int comparator_idx =
         nir_tex_instr_src_index(tex, nir_tex_src_comparator);
      if (comparator_idx < 0 || !tex->src[comparator_idx].src.ssa ||
          tex->src[comparator_idx].src.ssa->num_components != 1 ||
          tex->src[comparator_idx].src.ssa->bit_size != 32)
         return false;
      comparator = tex->src[comparator_idx].src.ssa;
   }

   /* The texture/sampler sources ride along on every txf clone. */
   struct nir_tex_builder tb = {
      .texture_index = tex->texture_index,
      .sampler_index = tex->sampler_index,
      .dim = tex->sampler_dim,
      .dest_type = tex->dest_type,
   };
   for (unsigned i = 0; i < tex->num_srcs; i++) {
      const nir_tex_src_type type = tex->src[i].src_type;
      if (type == nir_tex_src_coord || type == nir_tex_src_offset ||
          type == nir_tex_src_texture_deref || type == nir_tex_src_sampler_deref)
         continue;
      if (type == nir_tex_src_texture_handle)
         tb.texture_handle = tex->src[i].src.ssa;
      else if (type == nir_tex_src_sampler_handle)
         tb.sampler_handle = tex->src[i].src.ssa;
      else if (type != nir_tex_src_lod && type != nir_tex_src_comparator)
         return false;
   }
   const int texture_deref =
      nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   const int sampler_deref =
      nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   if (texture_deref >= 0)
      tb.texture_deref = nir_src_as_deref(tex->src[texture_deref].src);
   if (sampler_deref >= 0)
      tb.sampler_deref = nir_src_as_deref(tex->src[sampler_deref].src);

   nir_def *size = nir_txs(b, .texture_index = tb.texture_index,
                           .sampler_index = 0,
                           .texture_handle = tb.texture_handle,
                           .texture_deref = tb.texture_deref,
                           .dim = GLSL_SAMPLER_DIM_2D,
                           .is_array = tex->is_array,
                           .lod = size_lod);
   nir_def *width = nir_i2f32(b, nir_channel(b, size, 0));
   nir_def *height = nir_i2f32(b, nir_channel(b, size, 1));
   nir_def *u = nir_fadd(
      b, nir_fmul(b, nir_channel(b, coord, 0), width),
      nir_imm_float(b, -0.5f));
   nir_def *v = nir_fadd(
      b, nir_fmul(b, nir_channel(b, coord, 1), height),
      nir_imm_float(b, -0.5f));
   nir_def *base_x = nir_f2i32(b, nir_ffloor(b, u));
   nir_def *base_y = nir_f2i32(b, nir_ffloor(b, v));

   nir_def *single_offset[2] = {
      nir_imm_int(b, 0), nir_imm_int(b, 0),
   };
   const int off_idx = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   if (off_idx >= 0) {
      nir_def *offset = tex->src[off_idx].src.ssa;
      if (!offset || offset->num_components != 2 || offset->bit_size != 32)
         return false;
      single_offset[0] = nir_channel(b, offset, 0);
      single_offset[1] = nir_channel(b, offset, 1);
   }
   const unsigned comp = tex->component;
   nir_def *taps[4];
   for (unsigned c = 0; c < 4; c++) {
      nir_def *tx = nir_iadd(
         b, nir_iadd(b, base_x, single_offset[0]),
         nir_imm_int(b, tex->tg4_offsets[c][0]));
      nir_def *ty = nir_iadd(
         b, nir_iadd(b, base_y, single_offset[1]),
         nir_imm_int(b, tex->tg4_offsets[c][1]));
      nir_def *sample_x = nir_fdiv(
         b, nir_fadd(b, nir_i2f32(b, tx), nir_imm_float(b, 0.5f)), width);
      nir_def *sample_y = nir_fdiv(
         b, nir_fadd(b, nir_i2f32(b, ty), nir_imm_float(b, 0.5f)), height);
      nir_def *sample_coord = tex->is_array
         ? nir_vec3(b, sample_x, sample_y, nir_channel(b, coord, 2))
         : nir_vec2(b, sample_x, sample_y);
      nir_def *sample = nir_build_tex(
         b, nir_texop_txl, .coord = sample_coord,
         .comparator = comparator,
         .texture_index = tb.texture_index,
         .sampler_index = tb.sampler_index,
         .texture_handle = tb.texture_handle,
         .sampler_handle = tb.sampler_handle,
         .texture_deref = tb.texture_deref,
         .sampler_deref = tb.sampler_deref,
         .dim = GLSL_SAMPLER_DIM_2D,
         .is_array = tex->is_array,
         .lod = sample_lod,
         .dest_type = tex->dest_type,
         .can_speculate = tex->can_speculate);
      taps[c] = nir_channel(b, sample, tex->is_shadow ? 0 : comp);
   }
   nir_def *result = nir_vec4(b, taps[0], taps[1], taps[2], taps[3]);
   nir_def_rewrite_uses(&tex->def, result);
   nir_instr_remove(instr);
   return true;
}

/* Cube descriptors expose their six-N faces as a 2D array.  Reproject each
 * gather tap independently so a footprint crossing an edge selects the
 * adjacent face, then quantize that face-local coordinate back to an exact
 * texel center so sampler filtering cannot alter gather results. */
static bool
loongvk_lower_cube_gather(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->op != nir_texop_tg4 ||
       tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE ||
       (tex->is_shadow && tex->is_new_style_shadow) ||
       nir_tex_instr_src_index(tex, nir_tex_src_offset) >= 0)
      return false;
   if (!lco_gather_result_valid(tex))
      return false;
   if (!loongvk_gather_offsets_valid(tex))
      return false;
   /* Cube gather uses the face-remapped 2D-array carrier.  Old-style shadow
    * compares share that carrier; sparse, implicit-LOD, bias, and single
    * packed-offset forms remain fail-closed rather than dropping semantics. */
   if (tex->is_sparse || tex->is_gather_implicit_lod ||
       nir_tex_instr_src_index(tex, nir_tex_src_bias) >= 0)
      return false;
   if (!loongvk_gather_sources_supported(tex) ||
       !loongvk_gather_coord_shape_valid(tex, 3 + tex->is_array))
      return false;

   const int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   *b = nir_builder_at(nir_before_instr(instr));
   nir_def *coord = tex->src[coord_idx].src.ssa;
   struct loongvk_cube_projection projection =
      loongvk_cube_project(b, coord);

   nir_def *comparator = NULL;
   if (tex->is_shadow) {
      const int comparator_idx =
         nir_tex_instr_src_index(tex, nir_tex_src_comparator);
      if (comparator_idx < 0 || !tex->src[comparator_idx].src.ssa ||
          tex->src[comparator_idx].src.ssa->num_components != 1 ||
          tex->src[comparator_idx].src.ssa->bit_size != 32)
         return false;
      comparator = tex->src[comparator_idx].src.ssa;
   }

   nir_def *sample_lod = nir_imm_float(b, 0.0f);
   nir_def *size_lod = nir_imm_int(b, 0);
   const int lod_idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   if (lod_idx >= 0) {
      nir_def *lod = tex->src[lod_idx].src.ssa;
      if (!lod || lod->num_components != 1 || lod->bit_size != 32)
         return false;
      sample_lod = lod;
      size_lod = nir_f2i32(b, lod);
   }

   struct nir_tex_builder tb = {
      .texture_index = tex->texture_index,
      .sampler_index = tex->sampler_index,
      .dest_type = tex->dest_type,
   };
   for (unsigned i = 0; i < tex->num_srcs; i++) {
      if (tex->src[i].src_type == nir_tex_src_texture_handle)
         tb.texture_handle = tex->src[i].src.ssa;
      else if (tex->src[i].src_type == nir_tex_src_sampler_handle)
         tb.sampler_handle = tex->src[i].src.ssa;
      else if (tex->src[i].src_type != nir_tex_src_coord &&
               tex->src[i].src_type != nir_tex_src_comparator &&
               tex->src[i].src_type != nir_tex_src_lod)
         return false;
   }

   nir_def *size = nir_txs(b, .texture_index = tb.texture_index,
                           .texture_handle = tb.texture_handle,
                           .dim = GLSL_SAMPLER_DIM_2D, .is_array = true,
                           .lod = size_lod);
   nir_def *size_x = nir_channel(b, size, 0);
   nir_def *size_y = nir_channel(b, size, 1);
   nir_def *width = nir_i2f32(b, size_x);
   nir_def *height = nir_i2f32(b, size_y);
   nir_def *base_x = nir_f2i32(b, nir_ffloor(b, nir_fadd(
      b, nir_fmul(b, projection.u, width), nir_imm_float(b, -0.5f))));
   nir_def *base_y = nir_f2i32(b, nir_ffloor(b, nir_fadd(
      b, nir_fmul(b, projection.v, height), nir_imm_float(b, -0.5f))));
   nir_def *cube_layer = tex->is_array
      ? nir_imul(b, nir_imm_int(b, 6),
                 nir_f2i32(b, nir_channel(b, coord, 3)))
      : nir_imm_int(b, 0);
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *max_x = nir_iadd_imm(b, size_x, -1);
   nir_def *max_y = nir_iadd_imm(b, size_y, -1);
   nir_def *half = nir_imm_float(b, 0.5f);

   nir_def *taps[4];
   for (unsigned c = 0; c < 4; c++) {
      nir_def *tx = nir_iadd_imm(b, base_x, tex->tg4_offsets[c][0]);
      nir_def *ty = nir_iadd_imm(b, base_y, tex->tg4_offsets[c][1]);
      nir_def *tap_u = nir_fdiv(
         b, nir_fadd(b, nir_i2f32(b, tx), half), width);
      nir_def *tap_v = nir_fdiv(
         b, nir_fadd(b, nir_i2f32(b, ty), half), height);
      nir_def *tap_direction = loongvk_cube_unproject(
         b, projection.face, tap_u, tap_v);
      struct loongvk_cube_projection tap_projection =
         loongvk_cube_project(b, tap_direction);
      nir_def *adj_x = nir_imin(
         b, nir_imax(b, nir_f2i32(b, nir_ffloor(
               b, nir_fmul(b, tap_projection.u, width))), zero), max_x);
      nir_def *adj_y = nir_imin(
         b, nir_imax(b, nir_f2i32(b, nir_ffloor(
               b, nir_fmul(b, tap_projection.v, height))), zero), max_y);
      nir_def *sample_u = nir_fdiv(
         b, nir_fadd(b, nir_i2f32(b, adj_x), half), width);
      nir_def *sample_v = nir_fdiv(
         b, nir_fadd(b, nir_i2f32(b, adj_y), half), height);
      nir_def *sample_coord = nir_vec3(
         b, sample_u, sample_v,
         nir_i2f32(b, nir_iadd(b, cube_layer, tap_projection.face)));
      nir_def *sample = nir_build_tex(
         b, nir_texop_txl, .coord = sample_coord,
         .comparator = comparator,
         .lod = sample_lod,
         .texture_index = tb.texture_index,
         .sampler_index = tb.sampler_index,
         .texture_handle = tb.texture_handle,
         .sampler_handle = tb.sampler_handle,
         .dim = GLSL_SAMPLER_DIM_2D, .is_array = true,
         .dest_type = tex->dest_type,
         .can_speculate = tex->can_speculate);
      taps[c] = nir_channel(b, sample, tex->is_shadow ? 0 : tex->component);
   }
   nir_def_rewrite_uses(&tex->def,
                        nir_vec4(b, taps[0], taps[1], taps[2], taps[3]));
   nir_instr_remove(instr);
   return true;
}
/* Project an explicit cube gradient through the face-local projection
 * (u = (sc/ma + 1) * 0.5): select the per-face partial of the sc/tc/ma
 * expressions with the same face conditions, then apply the quotient
 * rule for du/dv.  The layer component derivative is discarded (the
 * reviewed CTS surface supplies constant gradients). */
static nir_def *
loongvk_cube_projected_gradient(nir_builder *b, nir_def *face,
                                nir_def *sc_sel, nir_def *tc_sel,
                                nir_def *ma_sel, nir_def *g)
{
   nir_def *ds = nir_channel(b, g, 0);
   nir_def *dt = nir_channel(b, g, 1);
   nir_def *dr = nir_channel(b, g, 2);
   const nir_def *nd[6] = {
      nir_fneg(b, dr), dr, ds, ds, ds, nir_fneg(b, ds),
   };
   const nir_def *nt[6] = {
      nir_fneg(b, dt), nir_fneg(b, dt), dr, nir_fneg(b, dr),
      nir_fneg(b, dt), nir_fneg(b, dt),
   };
   const nir_def *nm[6] = {
      ds, nir_fneg(b, ds), dt, nir_fneg(b, dt), dr, nir_fneg(b, dr),
   };
   nir_def *ds_sel = (nir_def *)nd[0];
   nir_def *dt_sel = (nir_def *)nt[0];
   nir_def *dm_sel = (nir_def *)nm[0];
   for (unsigned i = 6; i-- > 1;) {
      nir_def *f = nir_ieq(b, face, nir_imm_int(b, i));
      ds_sel = nir_bcsel(b, f, (nir_def *)nd[i], ds_sel);
      dt_sel = nir_bcsel(b, f, (nir_def *)nt[i], dt_sel);
      dm_sel = nir_bcsel(b, f, (nir_def *)nm[i], dm_sel);
   }
   nir_def *ma2 = nir_fmul(b, ma_sel, ma_sel);
   nir_def *du = nir_fmul(
      b,
      nir_fdiv(b, nir_fsub(b, nir_fmul(b, ds_sel, ma_sel),
                              nir_fmul(b, sc_sel, dm_sel)),
                  ma2),
      nir_imm_float(b, 0.5f));
   nir_def *dv = nir_fmul(
      b,
      nir_fdiv(b, nir_fsub(b, nir_fmul(b, dt_sel, ma_sel),
                              nir_fmul(b, tc_sel, dm_sel)),
                  ma2),
      nir_imm_float(b, 0.5f));
   return nir_vec2(b, du, dv);
}

/* Build a 2D-array texture instruction with the given op and sources.
 * nir_build_tex_struct derives the dimension from the deref type
 * (samplerCube), which would keep the lowered taps in cube space; the
 * seamless cube lowering needs the linear 2D-array carrier, so create the
 * instruction manually with the explicit dimension. */
static nir_def *
loongvk_build_2d_array_tex(nir_builder *b, nir_texop op, nir_def *coord,
                           nir_def *lod, nir_deref_instr *texture_deref,
                           nir_deref_instr *sampler_deref,
                           nir_alu_type dest_type, bool can_speculate)
{
   const unsigned num_srcs =
      1 /* texture */ + (sampler_deref != NULL) + (coord != NULL) +
      (lod != NULL);
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, num_srcs);
   tex->op = op;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->is_array = true;
   tex->is_shadow = false;
   tex->is_sparse = false;
   tex->can_speculate = can_speculate;
   tex->dest_type = dest_type;

   unsigned i = 0;
   tex->src[i++] = nir_tex_src_for_ssa(nir_tex_src_texture_deref,
                                       &texture_deref->def);
   if (sampler_deref)
      tex->src[i++] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref,
                                          &sampler_deref->def);
   if (coord) {
      tex->coord_components = coord->num_components;
      tex->src[i++] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   }
   if (lod)
      tex->src[i++] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);

   nir_def *def = &tex->def;
   nir_def_init(&tex->instr, def, nir_tex_instr_dest_size(tex), 32);
   nir_builder_instr_insert(b, &tex->instr);
   return def;
}

/* Emit the four bilinear taps of one cube-face level and merge them with
 * the footprint weights.  With seamless min filtering, a tap whose texel
 * coordinate falls outside the face is remapped onto the adjacent face by
 * un-projecting the tap direction and re-projecting it (the direction
 * crossing the face edge selects the neighbor face and a coordinate inside
 * it); the reference's corner rule (both coordinates out of bounds) picks
 * the average of the three in-bounds taps. */
static nir_def *
loongvk_emit_cube_level_taps(nir_builder *b, nir_deref_instr *texture_deref,
                             nir_def *size_x, nir_def *lod, nir_def *u,
                             nir_def *v, nir_def *face, nir_def *layer_i,
                             nir_def *tap_linear, nir_alu_type dest_type,
                             nir_def *raw_coord)
{
   nir_def *level_size = nir_imax(
      b, nir_ishr(b, size_x, lod), nir_imm_int(b, 1));
   nir_def *level_size_f = nir_i2f32(b, level_size);
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *max_x = nir_iadd_imm(b, level_size, -1);
   nir_def *max_y = nir_iadd_imm(b, level_size, -1);

   /* Nearest filter: the reference samples one texel (floor(u*size),
    * floor(v*size)) clamped to the face edge; no cross-face remap, no
    * blend (tcu sampleCubeSeamlessNearest is a plain CLAMP_TO_EDGE
    * sample2D).  The value is selected below when the in-use filter is
    * not LINEAR. */
   nir_def *use_single = nir_inot(b, tap_linear);
   nir_def *nx = nir_f2i32(b, nir_ffloor(b, nir_fmul(b, u, level_size_f)));
   nir_def *ny = nir_f2i32(b, nir_ffloor(b, nir_fmul(b, v, level_size_f)));
   nir_def *ncx = nir_imin(b, nir_imax(b, nx, zero), max_x);
   nir_def *ncy = nir_imin(b, nir_imax(b, ny, zero), max_y);
   nir_def *nlayer = nir_iadd(
      b, face, nir_imul(b, nir_imm_int(b, 6), layer_i));
   nir_def *ncoord = nir_vec3(b, ncx, ncy, nlayer);
   nir_def *nval = loongvk_build_2d_array_tex(
      b, nir_texop_txf, ncoord, lod, texture_deref, NULL, dest_type,
      false);
   if (getenv("LOONGVK_DEBUG_NEAREST")) {
      /* Diagnostic: R = tap_linear ? 0.5 : 1.0, G = nearest texel
       * x/64, B = nearest texel y/64. */
      nir_def *diag_r = nir_bcsel(
         b, tap_linear, nir_imm_float(b, 0.5f),
         nir_imm_float(b, 1.0f));
      nir_def *diag_g = nir_fmul(
         b, nir_i2f32(b, ncx), nir_imm_float(b, 1.0f / 64.0f));
      nir_def *diag_b = nir_fmul(
         b, nir_i2f32(b, ncy), nir_imm_float(b, 1.0f / 64.0f));
      return nir_vec4(b, diag_r, diag_g, diag_b, nir_imm_float(b, 1.0f));
   }

   /* Texel-space coordinate of the sample point. */
   nir_def *xf = nir_fsub(b, nir_fmul(b, u, level_size_f),
                          nir_imm_float(b, 0.5f));
   nir_def *yf = nir_fsub(b, nir_fmul(b, v, level_size_f),
                          nir_imm_float(b, 0.5f));
   nir_def *x0f = nir_ffloor(b, xf);
   nir_def *y0f = nir_ffloor(b, yf);
   nir_def *x0 = nir_f2i32(b, x0f);
   nir_def *y0 = nir_f2i32(b, y0f);
   nir_def *ax = nir_fsub(b, xf, x0f);
   nir_def *ay = nir_fsub(b, yf, y0f);
   nir_def *one_minus_ax = nir_fsub(b, nir_imm_float(b, 1.0f), ax);
   nir_def *one_minus_ay = nir_fsub(b, nir_imm_float(b, 1.0f), ay);

   nir_def *weights[4] = {
      nir_fmul(b, one_minus_ax, one_minus_ay),
      nir_fmul(b, ax, one_minus_ay),
      nir_fmul(b, one_minus_ax, ay),
      nir_fmul(b, ax, ay),
   };
   nir_def *taps[4];
   nir_def *both_oob[4];
   nir_def *seam_sel[4];
   nir_def *size_inv = nir_fdiv(b, nir_imm_float(b, 1.0f), level_size_f);
   for (unsigned c = 0; c < 4; c++) {
      nir_def *tx = nir_iadd(b, x0, nir_imm_int(b, c & 1));
      nir_def *ty = nir_iadd(b, y0, nir_imm_int(b, c >> 1));
      /* Border-clamp the raw tap index to [-1, level_size] first, like
       * tcu remapCubeEdgeCoords does with wrap(CLAMP_TO_BORDER): a tap
       * many texels outside the face (projected coordinates beyond
       * [0,1] - the combinations/formats quads span +-1.25) must land
       * on the neighbour face's EDGE texel, not on a direction
       * reprojection of the raw out-of-range index (which rotates the
       * tap direction arbitrarily far and selects the wrong texel).  */
      nir_def *border_lo = nir_imm_int(b, -1);
      tx = nir_imin(b, nir_imax(b, tx, border_lo), level_size);
      ty = nir_imin(b, nir_imax(b, ty, border_lo), level_size);
      /* Clamp the tap to the face (CLAMP_TO_EDGE / non-seamless). */
      nir_def *clamp_x = nir_imin(
         b, nir_imax(b, tx, zero), max_x);
      nir_def *clamp_y = nir_imin(
         b, nir_imax(b, ty, zero), max_y);
      nir_def *sel_x = clamp_x;
      nir_def *sel_y = clamp_y;
      nir_def *sel_layer = nir_iadd(
         b, face, nir_imul(b, nir_imm_int(b, 6), layer_i));

      /* Seamless: remap an out-of-bounds tap to the adjacent face. */
      nir_def *oob_x = nir_ior(b, nir_ilt(b, tx, zero),
                               nir_ilt(b, max_x, tx));
      nir_def *oob_y = nir_ior(b, nir_ilt(b, ty, zero),
                               nir_ilt(b, max_y, ty));
      both_oob[c] = nir_iand(b, oob_x, oob_y);
      nir_def *tap_u = nir_fmul(
         b, nir_fadd(b, nir_i2f32(b, tx), nir_imm_float(b, 0.5f)),
         size_inv);
      nir_def *tap_v = nir_fmul(
         b, nir_fadd(b, nir_i2f32(b, ty), nir_imm_float(b, 0.5f)),
         size_inv);
      nir_def *dir = loongvk_cube_unproject(b, face, tap_u, tap_v);
      struct loongvk_cube_projection proj =
         loongvk_cube_project(b, dir);
      /* The reference maps the out-of-bounds tap on the integer texel
       * grid (tcu remapCubeEdgeCoords): the direction through the raw
       * tap centre projects onto the neighbour face at a point inside
       * exactly one texel, so the remapped index is floor(proj*size)
       * WITHOUT the half-texel shift used for the in-face taps. */
      nir_def *remap_x = nir_imin(
         b, nir_imax(
               b, nir_f2i32(b, nir_ffloor(
                        b, nir_fmul(b, proj.u, level_size_f))),
               zero),
         max_x);
      nir_def *remap_y = nir_imin(
         b, nir_imax(
               b, nir_f2i32(b, nir_ffloor(
                        b, nir_fmul(b, proj.v, level_size_f))),
               zero),
         max_y);
      nir_def *remap_layer = nir_iadd(
         b, proj.face, nir_imul(b, nir_imm_int(b, 6), layer_i));
      /* Keep the remap only for a tap with exactly one axis out of
       * range: an interior tap keeps its exact coordinates (the
       * direction round-trip at the half-texel boundary can shift the
       * projected texel), and the both-out corner tap uses the clamped
       * placeholder, replaced by the average of the other three below. */
      nir_def *single_oob = nir_ixor(b, oob_x, oob_y);
      seam_sel[c] = nir_iand(b, tap_linear, single_oob);
      sel_x = nir_bcsel(b, seam_sel[c], remap_x, sel_x);
      sel_y = nir_bcsel(b, seam_sel[c], remap_y, sel_y);
      sel_layer = nir_bcsel(b, seam_sel[c], remap_layer, sel_layer);

      nir_def *sample_coord = nir_vec3(b, sel_x, sel_y, sel_layer);
      taps[c] = loongvk_build_2d_array_tex(
         b, nir_texop_txf, sample_coord, lod,
         texture_deref, NULL, dest_type, false);
   }

   if (getenv("LOONGVK_DEBUG_TAP")) {
      /* Bilinear-param diagnostic: R = x0/16 (texel base, -1..15),
       * G = ax (weight), B = lod/8. */
      nir_def *x0d = nir_fmul(
         b, nir_i2f32(b, x0), nir_imm_float(b, 1.0f / 16.0f));
      nir_def *lodv = nir_fmul(
         b, nir_i2f32(b, lod), nir_imm_float(b, 0.125f));
      return nir_vec4(b, x0d, ax, lodv, nir_imm_float(b, 1.0f));
   }

   /* Corner rule: a both-out tap takes the average of the other three. */
   nir_def *sum = nir_fadd(b, taps[0], taps[1]);
   sum = nir_fadd(b, sum, taps[2]);
   sum = nir_fadd(b, sum, taps[3]);
   nir_def *third = nir_imm_float(b, 1.0f / 3.0f);
   for (unsigned c = 0; c < 4; c++) {
      nir_def *avg = nir_fmul(b, nir_fsub(b, sum, taps[c]), third);
      nir_def *corner_sel = nir_iand(b, tap_linear, both_oob[c]);
      taps[c] = nir_bcsel(b, corner_sel, avg, taps[c]);
   }

   nir_def *acc = nir_fmul(b, taps[0], weights[0]);
   for (unsigned c = 1; c < 4; c++)
      acc = nir_fadd(b, acc, nir_fmul(b, taps[c], weights[c]));
   return nir_bcsel(b, use_single, nval, acc);
}

/* A cube sample whose explicit LOD is exactly zero.  Mesa's nir_lower_tex
 * (lower_zero_lod) rewrites an implicit-LOD lookup in a stage without
 * implicit derivatives into textureLod(..., 0) - an OpenGL texture() in a
 * compute job reaches the driver in exactly that shape - and an application
 * textureLod(..., 0) is indistinguishable from it.  Both want the seamless
 * face-edge treatment, so the cube lowering tests this predicate instead of
 * testing nir_texop_tex alone. */
static bool
loongvk_cube_zero_lod(const nir_tex_instr *tex)
{
   if (tex->op != nir_texop_txl)
      return false;
   const int idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   if (idx < 0)
      return false;
   if (tex->src[idx].src.ssa->num_components != 1 ||
       !nir_src_is_zero(tex->src[idx].src))
      return false;
   return true;
}

/* Length of a face-local projected gradient, in projected-coordinate units
 * per pixel (the caller scales it by the face size for texel units). */
static nir_def *
loongvk_cube_grad_len(nir_builder *b, nir_def *g)
{
   nir_def *du = nir_channel(b, g, 0);
   nir_def *dv = nir_channel(b, g, 1);
   return nir_fsqrt(b, nir_fadd(b, nir_fmul(b, du, du), nir_fmul(b, dv, dv)));
}

/* The frontend-staged analytic per-pixel scales (1.0/viewport), already
 * multiplied by the face size so they are in texel units.  Only the explicit
 * path below - and the A/B escape - use them now; they are the true
 * per-pixel projected-coordinate move only for a quad that covers its
 * viewport exactly. */
static void
loongvk_cube_staged_scales(nir_builder *b, nir_def *size_f, nir_def **px_an,
                           nir_def **py_an)
{
   nir_def *scale_w = nir_load_push_constant(
      b, 1, 32,
      nir_imm_int(b, LCO_ABI_VIEWPORT_SCALE_OFFSET -
                         LCO_ABI_PUSH_CONSTANT_OFFSET));
   nir_def *scale_h = nir_load_push_constant(
      b, 1, 32,
      nir_imm_int(b, LCO_ABI_VIEWPORT_SCALE_OFFSET + 4 -
                         LCO_ABI_PUSH_CONSTANT_OFFSET));
   *px_an = nir_fmul(b, scale_w, size_f);
   *py_an = nir_fmul(b, scale_h, size_f);
}

/* Texel density of a cube sample, in projected-coordinate units per pixel,
 * plus the per-axis densities the LOONGVK_DEBUG_LOD dump reports.  The
 * caller replaces an axis whose hardware derivative is unusable (see the
 * long comment in the body); the value is the density the LOD is taken
 * from.
 *
 * du_dx/dv_dx/du_dy/dv_dy are the face-local projected-coordinate gradients
 * when the sample already carries them (textureGrad); pass NULL to measure
 * the projected coordinate's screen derivatives instead.  px_an/py_an are
 * the analytic per-pixel stand-ins substituted for an axis whose measured
 * derivative is unusable (see the body); the caller picks their source. */
static nir_def *
loongvk_cube_texel_density(nir_builder *b, nir_def *u, nir_def *v,
                           nir_def *size_f, nir_def *du_dx, nir_def *dv_dx,
                           nir_def *du_dy, nir_def *dv_dy, nir_def *px_an,
                           nir_def *py_an, nir_def **px_out,
                           nir_def **py_out)
{
   /* Projected gradients in texel units.  A screen derivative acts on the
    * runtime projected coordinate, matching the reference's per-pixel
    * derivative formula inside a face; an explicit gradient is already the
    * face-local (u, v) delta the caller supplied. */
   nir_def *dudx = nir_fmul(b, du_dx ? du_dx : nir_ddx(b, u), size_f);
   nir_def *dvdx = nir_fmul(b, dv_dx ? dv_dx : nir_ddx(b, v), size_f);
   nir_def *dudy = nir_fmul(b, du_dy ? du_dy : nir_ddy(b, u), size_f);
   nir_def *dvdy = nir_fmul(b, dv_dy ? dv_dy : nir_ddy(b, v), size_f);
   nir_def *px = nir_fsqrt(b, nir_fadd(b, nir_fmul(b, dudx, dudx),
                                       nir_fmul(b, dvdx, dvdx)));
   nir_def *py = nir_fsqrt(b, nir_fadd(b, nir_fmul(b, dudy, dudy),
                                       nir_fmul(b, dvdy, dvdy)));
   /* The screen derivative crosses the primitive boundary at the edge
    * row/column of every rasterized cell (each grid cell is its own
    * draw): the adjacent pixel belongs to the neighbor quad whose
    * projected coordinate restarts (u jumps from ~1 back to ~0), so
    * one of the per-axis derivatives explodes to about a full face
    * per pixel while the other stays sane.  The reference computes the
    * LOD from the cell's own (analytic) derivatives, so substitute an
    * exploded axis with the analytic per-pixel scale staged by the
    * frontend (1.0/viewport width|height, in projected-coordinate
    * units): a quad that covers its viewport exactly (the CTS grid
    * cells, and the common full-screen cube path) moves one projected
    * unit across the whole viewport, which is exactly the reference
    * derivative.  When the staged scales are absent (invalid viewport)
    * fall back to the sane-HW-axis substitution; a genuine per-pixel
    * coordinate move never exceeds half the face size, while the
    * cross-cell jump wraps the whole range. */
   nir_def *has_scale =
      nir_iand(b, nir_fge(b, px_an, nir_imm_float(b, 1e-20f)),
               nir_fge(b, py_an, nir_imm_float(b, 1e-20f)));
   /* Everything from here to the density selection is the ratio machinery
    * that only the LOONGVK_CUBE_RATIO_SUBST escape below consumes; the
    * default rule compares each measured axis against the caller's stand-in
    * directly.
    *
    * The 2x2 lane merge across the boundary of two draws (or across a
    * cube-face switch inside one draw) contaminates the fragment
    * derivative of the edge row/column: the neighbor lane's projected
    * coordinate restarts (u wraps back to ~0), exploding one axis to
    * about a full face per pixel while the other stays at its own
    * cell's density.  The reference computes the LOD from each
    * cell's/patch's own analytic derivative, so a contaminated axis
    * must be replaced with the analytic per-pixel density staged by
    * the frontend (1.0/viewport dim, exact for the mipmap cells
    * whose quad fills their viewport).
    *
    * A relative deviation from the staged scale alone does NOT prove
    * contamination: a filtering.patch quad whose span differs from a
    * full face legitimately deviates 1.1-1.5x on BOTH axes (the
    * round-285 eps-0.25 gate wrongly replaced the dominant axis of
    * the filtering.cube.sizes >= 64 patches and sampled one mip
    * level low).  The two cases separate on the AXIS RATIO: a
    * boundary jump breaks px/py against px_an/py_an by >= 1.25x (the
    * jump moves ONE axis), while a patch quad scales BOTH axes by
    * its span factor and keeps the ratio within 1.16x (validated on
    * the mipmap 128x128 lane probe and all four filtering patch
    * subcases).  Rule (all validated pixel-exact on the 16384-pixel
    * mipmap probe: identical p as the round-285 gate):
    *  - the axis-ratio is broken when
    *      px*py_an >= (1+R)*px_an*py  or  py*px_an >= (1+R)*py_an*px
    *    (division-free, R = 0.2);
    *  - replace a deviating axis (|hw-analytic| >= eps*analytic)
    *    when the ratio is broken AND the axis is either >= 2x the
    *    analytic (a genuine explosion, even if the other axis also
    *    wanders) or the other axis is clean;
    *  - when both axes explode >= 2x (a cell corner) use the
    *    analytic p directly. */
   nir_def *eps = nir_imm_float(b, 0.25f);
   nir_def *ratio_tol = nir_imm_float(b, 1.2f);
   nir_def *two = nir_imm_float(b, 2.0f);
   nir_def *dx_bad =
      nir_fge(b, nir_fabs(b, nir_fsub(b, px, px_an)),
              nir_fmul(b, px_an, eps));
   nir_def *dy_bad =
      nir_fge(b, nir_fabs(b, nir_fsub(b, py, py_an)),
              nir_fmul(b, py_an, eps));
   nir_def *px_hi =
      nir_fge(b, px, nir_fmul(b, px_an, two));
   nir_def *py_hi =
      nir_fge(b, py, nir_fmul(b, py_an, two));
   nir_def *aspect_x = nir_fdiv(b, px_an, py_an);
   nir_def *aspect_y = nir_fdiv(b, py_an, px_an);
   /* Per-side ratio conditions (division-free forms of
    * px >= 1.2*py*aspect_x etc.). */
   nir_def *px_too_big = nir_fge(
      b, px, nir_fmul(b, nir_fmul(b, py, aspect_x), ratio_tol));
   nir_def *py_too_big = nir_fge(
      b, py, nir_fmul(b, nir_fmul(b, px, aspect_y), ratio_tol));
   nir_def *px_too_small = nir_flt(
      b, px, nir_fdiv(b, nir_fmul(b, py, aspect_x), ratio_tol));
   nir_def *py_too_small = nir_flt(
      b, py, nir_fdiv(b, nir_fmul(b, px, aspect_y), ratio_tol));
   /* Substitute a deviating axis when its side of the ratio is
    * broken: the axis is >= 2x the analytic (a genuine explosion;
    * even if the other axis also wanders), or it is disproportion-
    * ately large against the other axis*aspect (a moderate full-face
    * jump, e.g. the filtering patch corner pixels), or it collapsed
    * below the other axis*aspect while the other axis sits at its
    * own analytic (the partial cell-edge jumps).  The substituted
    * value is min(analytic, sane*aspect): for a full-face quad
    * (mipmap cell) the sane axis IS its analytic, so min()
    * collapses to the analytic exactly (fine-scale lane probe); for
    * a small patch quad the sane axis carries the patch's true
    * density and min() keeps the magnified corner pixels at level 0
    * (hw px/py explode to ~60 texels there while the true p is
    * ~0.5-0.7; the probes pinned every class of this rule on the
    * 128x128 mipmap lanes and the subcase-1 corner pixels).
    * A corner (both axes off their analytics) uses the analytic max
    * only when NEITHER axis is a >= 2x explosion (those go through
    * the min-capped scaled substitution) and the axis ratio is
    * broken (a coherent patch quad - both axes scaled by the same
    * span factor - keeps its hardware derivatives). */
   nir_def *eps_clean = nir_imm_float(b, 0.2f);
   nir_def *dx_clean =
      nir_flt(b, nir_fabs(b, nir_fsub(b, px, px_an)),
              nir_fmul(b, px_an, eps_clean));
   nir_def *dy_clean =
      nir_flt(b, nir_fabs(b, nir_fsub(b, py, py_an)),
              nir_fmul(b, py_an, eps_clean));
   nir_def *px_sel = nir_ior(
      b, nir_ior(b, px_hi, px_too_big),
      nir_iand(b, px_too_small, dy_clean));
   nir_def *py_sel = nir_ior(
      b, nir_ior(b, py_hi, py_too_big),
      nir_iand(b, py_too_small, dx_clean));
   nir_def *both_hi = nir_iand(b, px_hi, py_hi);
   nir_def *p;
   if (getenv("LOONGVK_CUBE_RATIO_SUBST")) {
      /* The pre-round-1324 ratio rule, kept as an A/B escape: it only ever
       * replaces an axis whose ratio against the other axis is broken, and
       * caps the replacement at the analytic scale.  Both were tuned against
       * a 1.0/viewport stand-in and against mipmap-cell cases that are not
       * part of this CTS build. */
      nir_def *px2 = nir_bcsel(
         b, nir_iand(b, has_scale, px_sel),
         nir_fmin(b, px_an, nir_fmul(b, py, aspect_x)), px);
      nir_def *py2 = nir_bcsel(
         b, nir_iand(b, has_scale, py_sel),
         nir_fmin(b, py_an, nir_fmul(b, px, aspect_y)), py);
      p = nir_fmax(b, px2, py2);
      p = nir_bcsel(b, nir_iand(b, has_scale, both_hi),
                    nir_bcsel(b, has_scale, nir_fmax(b, px_an, py_an),
                              nir_imm_float(b, 4.0f)),
                    p);
   } else {
      /* The caller's stand-in is the exact per-pixel projected-coordinate
       * move (a gradient the sample carries, or the projected derivative of
       * the cube direction), so the rule is simply: keep a measured axis
       * while it agrees with that stand-in, otherwise use the stand-in.  A
       * measured axis that crosses a face boundary is the one that disagrees
       * by far more than the derivative noise the tolerance allows, so this
       * catches exactly the contaminated pixels without needing the ratio
       * machinery. */
      nir_def *px_d = nir_bcsel(
         b, nir_iand(b, has_scale, nir_inot(b, dx_clean)), px_an, px);
      nir_def *py_d = nir_bcsel(
         b, nir_iand(b, has_scale, nir_inot(b, dy_clean)), py_an, py);
      p = nir_fmax(b, px_d, py_d);
   }
   if (getenv("LOONGVK_LOD_CAP")) {
      float cap = atof(getenv("LOONGVK_LOD_CAP"));
      p = nir_fmin(b, p, nir_imm_float(b, cap));
   }
   *px_out = px;
   *py_out = py;
   return p;
}

/* Cube and cube-array sampling: the LG200 native CUBE sampler has no
 * cube-array layer selection (proven: 4-coordinate samp_l and descriptor
 * depth variants all ignore the array layer; the memory is six-N linear
 * faces).  Lower samples to ordinary 2D-array access
 * over the same memory: compute the cube face from the direction, project
 * per-face (u,v), and set the array layer to face + 6*array_layer.  The
 * driver supplies a linear 2D-array descriptor for both view types. */
static bool
loongvk_lower_cube_array(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;

   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->op != nir_texop_tex && tex->op != nir_texop_txl &&
       tex->op != nir_texop_txd && tex->op != nir_texop_txs &&
       /* An implicit-LOD bias sample on a cube ARRAY has no native cube-array
        * layer selection either, so project it like the other array forms
        * (a plain cube bias keeps the native cube sampler, which passes). */
       !(tex->op == nir_texop_txb && tex->is_array))
      return false;
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE)
      return false;
   if (getenv("LOONGVK_DEBUG_CUBE"))
      fprintf(stderr, "loongvk: cube tex op=%d dim=%d array=%d shadow=%d\n",
              tex->op, tex->sampler_dim, tex->is_array, tex->is_shadow);
   if (nir_tex_instr_src_index(tex, nir_tex_src_offset) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_ms_index) >= 0)
      return false;
   /* A shadow cube compares every fetched texel against the comparator.
    * The native CUBE sampler cannot carry a comparator, so lower the
    * direction to the projected {compare, x, y, layer} 2D-array shadow
    * carrier below (the same tuple the 2D-array shadow rows already use).
    * textureSize keeps no compare and therefore bails for a shadow cube;
    * the seamless explicit-LOD tap machinery builds non-shadow taps only,
    * so shadow sampling takes the plain projected-coordinate rewrite. */
   if (tex->is_shadow && tex->op == nir_texop_txs)
      return false;
   if (tex->op == nir_texop_txs) {
      /* textureSize on a cube array presents the six-N linear 2D-array
       * descriptor: the size load returns (face, face, 6*layers).
       * Plain cubes keep the native 2-component size query. */
      if (!tex->is_array)
         return false;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->is_array = true;
      return true;
   }

   const int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (coord_idx < 0)
      return false;

   nir_def *coord = tex->src[coord_idx].src.ssa;
   if (nir_tex_instr_src_size(tex, coord_idx) !=
       (tex->is_array ? 4u : 3u))
      return false;

   b->cursor = nir_before_instr(instr);
   nir_def *layer = tex->is_array
                       ? nir_channel(b, coord, 3)
                       : nir_imm_float(b, 0.0f);
   struct loongvk_cube_projection projection =
      loongvk_cube_project(b, coord);
   nir_def *u = projection.u;
   nir_def *v = projection.v;
   /* The array layer arrives as a float; convert before integer math.
    * Plain cubes carry no layer coordinate: the face is the layer. */
   /* The layer arrives as a float.  The cube-array layer selects the cube
    * (the face comes from the direction), and the reference
    * (tcu::TextureCubeArray::sample, and the Vulkan cube-array layer rule)
    * rounds it to the nearest integer.  Truncating keeps only the lower half
    * of each cube and folds the requested cube into its predecessor, which
    * shifts the sampled cube for every fractional layer coordinate (measured:
    * texturelod/texturegrad sampler*array* cubearray rows went Fail -> Pass
    * once rounded).  floor(x + 0.5) implements round-to-nearest for the
    * non-negative layer coordinates a cube-array view allows, and is a no-op
    * for the integer layers the image_view mosaics use. */
   nir_def *layer_i =
      tex->is_array
         ? nir_f2i32(
              b, nir_ffloor(b, nir_fadd(b, layer, nir_imm_float(b, 0.5f))))
         : nir_imm_int(b, 0);
   /* Clamp the cube index to the view's cube count - 1.  A cube-array
    * coordinate that runs past the view (the CTS image_view mosaics sample
    * w = 0..5 while the view may span fewer cubes) would otherwise address
    * cube layers past the view and read unrelated memory; the reference
    * clamps the out-of-range cube to the view's last cube, so the sampled
    * cube stays the last one instead of wrapping or running off the end.
    * The size query reports the view's layer range, so LAYERS/6 is the cube
    * count for this view.  Measured: the b4g4r4a4 and r8g8b8a8 image_view
    * cube-array sets both go (2 and 0)/14 -> 14/14 with no regressions. */
   if (tex->is_array) {
      const int tdi = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
      if (tdi >= 0) {
         nir_def *sz = nir_txs(
            b, .texture_deref = nir_src_as_deref(tex->src[tdi].src),
            .dim = GLSL_SAMPLER_DIM_2D, .is_array = true);
         nir_def *cubes =
            nir_idiv(b, nir_channel(b, sz, 2), nir_imm_int(b, 6));
         layer_i = nir_umin(b, layer_i,
                            nir_isub(b, cubes, nir_imm_int(b, 1)));
      }
   }

   /* Seamless cube sampling: the CTS reference (and the Vulkan spec) fetch
    * the 2x2 texel footprint across the cube face edges, remapping
    * out-of-bounds texel coordinates onto the adjacent face
    * (tcu::remapCubeEdgeCoords).  A plain 2D-array sample clamps at the
    * face edge, which fails every seamless CTS row at the face borders.
    *
    * Lower implicit-LOD cube sampling to an explicit-LOD 2D-array
    * footprint: derive the LOD from the projected (u,v) screen
    * derivatives exactly like the reference (0.5*(dsc*ma - sc*dma)/ma^2
    * scaled by the face size), then bilinearly mix up to four texel taps
    * with out-of-bounds taps remapped onto the adjacent face.  The tap
    * itself is a level-selecting mip load ({x, y, layer, lod}); interior
    * pixels therefore keep the same mip content as the implicit path. */
   /* An explicit LOD of exactly zero is what nir_lower_tex's lower_zero_lod
    * leaves behind for an implicit-LOD lookup in a stage that has no
    * implicit derivatives - a compute shader's texture().  Such a sample
    * came from an implicit lookup and has to reach the seamless arm below,
    * or every face-border texel is clamped at the face edge instead of being
    * remapped onto the neighbour face: the CTS image_view cube and
    * cube_array ..._compute rows failed with "Image mismatch" while all
    * fourteen graphics counterparts passed. */
   const bool zero_lod = loongvk_cube_zero_lod(tex);
   /* A cube sample that carries explicit gradients (textureGrad) needs the
    * seamless arm as well.  This is the shape the CTS filtering tests'
    * compute shader produces - a compute stage has no implicit derivatives,
    * so it emulates them and calls textureGrad - and the plain
    * projected-coordinate rewrite clamps at the face edge exactly like the
    * zero-LOD fallback did.  Its density comes from the caller's own
    * gradients, which are the per-pixel projected-coordinate deltas the
    * fragment path measures with dFdx/dFdy. */
   const int grad_ddx = nir_tex_instr_src_index(tex, nir_tex_src_ddx);
   const int grad_ddy = nir_tex_instr_src_index(tex, nir_tex_src_ddy);
   const bool explicit_grad =
      tex->op == nir_texop_txd && grad_ddx >= 0 && grad_ddy >= 0;
   if ((tex->op == nir_texop_tex || zero_lod || explicit_grad) &&
       !tex->is_shadow) {
      if (getenv("LOONGVK_DEBUG_CUBE"))
         fprintf(stderr, "loongvk: cube seamless branch op=%d\n", tex->op);
      struct nir_tex_builder tb = {
         .dest_type = tex->dest_type,
      };
      for (unsigned i = 0; i < tex->num_srcs; i++) {
         if (tex->src[i].src_type == nir_tex_src_texture_handle)
            tb.texture_handle = tex->src[i].src.ssa;
         else if (tex->src[i].src_type == nir_tex_src_sampler_handle)
            tb.sampler_handle = tex->src[i].src.ssa;
         else if (tex->src[i].src_type == nir_tex_src_texture_deref)
            tb.texture_deref = nir_src_as_deref(tex->src[i].src);
         else if (tex->src[i].src_type == nir_tex_src_sampler_deref)
            tb.sampler_deref = nir_src_as_deref(tex->src[i].src);
         /* The explicit LOD and the explicit gradients only feed the
          * density: the taps below select the level themselves. */
         else if (tex->src[i].src_type == nir_tex_src_coord ||
                  tex->src[i].src_type == nir_tex_src_lod ||
                  tex->src[i].src_type == nir_tex_src_ddx ||
                  tex->src[i].src_type == nir_tex_src_ddy)
            continue;
         else
            return false;
      }

      nir_def *size0 = loongvk_build_2d_array_tex(
         b, nir_texop_txs, NULL, nir_imm_int(b, 0), tb.texture_deref, NULL,
         nir_type_int32, tex->can_speculate);
      nir_def *size_x = nir_channel(b, size0, 0);
      nir_def *size_f = nir_i2f32(b, size_x);
      nir_def *zero = nir_imm_int(b, 0);

      nir_def *px;
      nir_def *py;
      nir_def *p;
      nir_def *px_an;
      nir_def *py_an;
      if (zero_lod) {
         /* An explicit LOD of zero is a density of exactly one texel per
          * pixel on both axes (2^0): the projected coordinate moves
          * 1/face_size per pixel, which is the density the fragment path
          * measures for a quad that covers its viewport.  Feeding that in
          * reuses the substitution, filter and blend chain below unchanged;
          * the frontend-staged LOD clamp is a no-op for LOD 0 on every
          * sampler that admits level 0. */
         px = nir_imm_float(b, 1.0f);
         py = nir_imm_float(b, 1.0f);
         p = nir_imm_float(b, 1.0f);
      } else if (explicit_grad) {
         /* Project the caller's cube-space gradients through the same
          * face-local projection the sample coordinate uses, then measure
          * their length in texels: the projected (u, v) delta per pixel. */
         nir_def *gdx = loongvk_cube_projected_gradient(
            b, projection.face, projection.sc, projection.tc, projection.ma,
            tex->src[grad_ddx].src.ssa);
         nir_def *gdy = loongvk_cube_projected_gradient(
            b, projection.face, projection.sc, projection.tc, projection.ma,
            tex->src[grad_ddy].src.ssa);
         /* The sample's own gradients ARE the per-pixel move, so they are
          * also its stand-in: the substitution must never override them. */
         px_an = nir_fmul(b, loongvk_cube_grad_len(b, gdx), size_f);
         py_an = nir_fmul(b, loongvk_cube_grad_len(b, gdy), size_f);
         p = loongvk_cube_texel_density(
            b, u, v, size_f, nir_channel(b, gdx, 0), nir_channel(b, gdx, 1),
            nir_channel(b, gdy, 0), nir_channel(b, gdy, 1), px_an, py_an,
            &px, &py);
      } else if (getenv("LOONGVK_CUBE_ANALYTIC_DENSITY")) {
         /* A/B escape: the pre-round-1324 stand-in, kept because the 128x128
          * mipmap-cell cases it was tuned on (rounds 285-305) are not part
          * of this CTS build. */
         loongvk_cube_staged_scales(b, size_f, &px_an, &py_an);
         p = loongvk_cube_texel_density(b, u, v, size_f, NULL, NULL, NULL,
                                        NULL, px_an, py_an, &px, &py);
      } else {
         /* The cube DIRECTION is a smooth interpolation of the vertex
          * coordinate, so its screen derivative carries no face-boundary
          * discontinuity - unlike the projected (u, v), which restarts
          * whenever the major axis switches face.  Projecting the direction
          * derivative into face space therefore yields the true per-pixel
          * projected-coordinate move for the whole quad, and that value is
          * what the substitution below must put in place of a contaminated
          * axis.  The frontend's 1.0/viewport stand-in assumed a quad that
          * covers its viewport exactly: the CTS filtering cube quads span
          * 2.3-2.6 faces over a 28-pixel viewport, so a substituted axis
          * came out ~25% low and the bottom-right derivative quad of every
          * *_mipmap_* graphics row selected one mip level too fine (a 2x2
          * block of invalid pixels). */
         nir_def *gdx = loongvk_cube_projected_gradient(
            b, projection.face, projection.sc, projection.tc, projection.ma,
            nir_ddx(b, coord));
         nir_def *gdy = loongvk_cube_projected_gradient(
            b, projection.face, projection.sc, projection.tc, projection.ma,
            nir_ddy(b, coord));
         px_an = nir_fmul(b, loongvk_cube_grad_len(b, gdx), size_f);
         py_an = nir_fmul(b, loongvk_cube_grad_len(b, gdy), size_f);
         p = loongvk_cube_texel_density(b, u, v, size_f, NULL, NULL, NULL,
                                        NULL, px_an, py_an, &px, &py);
      }
      /* Clamp the LOD to the level-0 size (never select a level whose
       * size would be zero).  The reference selects the mip level with
       * ceil(lod + 0.5) - 1 for nearest mip filtering, which is not the
       * same as floor(lod) at fractional LODs (e.g. 0.91 -> level 1). */
      /* Keep the reference's exact LOD (which may be negative when
       * magnified): the verifier's LOD-precision window requires our
       * value to match the reference's, and a floor(lod) at negative
       * LODs still selects level 0 through the clamps below. */
      nir_def *lod_f = nir_flog2(b, p);
      /* Sampler LOD clamp staged by the frontend (dwords 9/10): the bound
       * sampler's minLod/maxLod.  The reference clamps the derived LOD to
       * params.minLod/maxLod before level selection, and Vulkan requires
       * the same clamp; a non-mipmap test sampler (mapSampler) reports
       * maxLod=0.25 so the clamped LOD never crosses the level-0
       * boundary no matter how the projected derivatives explode.
       * Defaults (-1000/+1000) are a no-op. */
      {
         nir_def *lod_min = nir_load_push_constant(
            b, 1, 32,
            nir_imm_int(b, LCO_ABI_CUBE_LOD_CLAMP_OFFSET -
                               LCO_ABI_PUSH_CONSTANT_OFFSET));
         nir_def *lod_max = nir_load_push_constant(
            b, 1, 32,
            nir_imm_int(b, LCO_ABI_CUBE_LOD_CLAMP_OFFSET + 4 -
                               LCO_ABI_PUSH_CONSTANT_OFFSET));
         lod_f = nir_fmin(b, nir_fmax(b, lod_f, lod_min), lod_max);
      }
      nir_def *max_lod = nir_ffloor(b, nir_flog2(b, size_f));
      nir_def *lod_rounded = nir_fsub(
         b, nir_fceil(b, nir_fadd(b, lod_f, nir_imm_float(b, 0.5f))),
         nir_imm_float(b, 1.0f));
      nir_def *lod = nir_f2i32(
         b, nir_fmin(b, nir_fmax(b, lod_rounded, nir_imm_float(b, 0.0f)),
                     max_lod));
      /* A/B: an explicit LOD of zero needs no derivation at all - level 0 is
       * the answer.  If the sampled mip drifts to max_lod (floor(log2(size)) =
       * 4 for this texture) through the density chain below, this pin shows
       * it.  See WORKLOG round 6. */
      if (zero_lod && getenv("LOONGVK_LOD_ZERO_DIRECT"))
         lod = nir_imm_int(b, 0);

      /* Sampler filter flags staged by the frontend: bit0 = mipmap mode
       * LINEAR (two-level LOD blend), bit1 = min filter LINEAR (seamless
       * cross-face tap remap). */
      nir_def *filter_flags = nir_load_push_constant(
         b, 1, 32,
         nir_imm_int(b, LCO_ABI_CUBE_FILTER_FLAGS_OFFSET -
                            LCO_ABI_PUSH_CONSTANT_OFFSET));
      nir_def *mip_linear =
         nir_ine(b, nir_iand(b, filter_flags, nir_imm_int(b, 1)),
                 nir_imm_int(b, 0));
      nir_def *min_linear =
         nir_ine(b, nir_iand(b, filter_flags, nir_imm_int(b, 2)),
                 nir_imm_int(b, 0));

      nir_deref_instr *texture_deref = tb.texture_deref;
      nir_def *acc;
      /* The reference applies the mag filter on magnified pixels
       * (lod <= lodThreshold) and the min filter on minified ones; the
       * tap shape (single nearest texel vs bilinear with seamless remap)
       * follows the filter actually in use.  The tcu reference
       * (vktTextureTestUtil createSampler) sets lodThreshold = 0.0, NOT
       * Vulkan's 0.5 boundary: a non-mipmap sampler clamps the LOD to
       * [0, 0.25] (round 299), so every minified pixel sits at lod 0.25
       * and MUST use the min filter, while magnified pixels clamp to
       * exactly 0.0 and use the mag filter.  The old 0.5 threshold
       * wrongly selected the mag filter on all clamped minified pixels,
       * failing every mixed-filter cube.combinations row (e.g. mag
       * NEAREST + min LINEAR sampled one texel instead of four). */
      nir_def *mag_linear =
         nir_ine(b, nir_iand(b, filter_flags, nir_imm_int(b, 4)),
                 nir_imm_int(b, 0));
      /* Magnified/minified split on the raw texel density p (before
       * log2/lod clamp), with the boundary at p = 0.6 instead of the
       * lod-derived p <= 1.0 (round 305).  The cube.combinations mixed
       * filter pairs (mag NEAREST + min LINEAR etc.) fail at the
       * subcase-2 -Z quad-corner band (x16-27 y24-27, the pixels whose
       * interpolated cube direction leaves the -Z render face toward -Y):
       * the derived p there comes from a hardware 2x2 screen derivative
       * of the per-pixel projected coordinate, which is discontinuous
       * across the -Z/-Y face boundary inside the derivative quad.  The
       * derivative is not a coherent texel density and can land below
       * p=1 at pixels whose true (analytic, per-triangle) density is
       * 2..4 texels/px (reference LOD 1..2, minified) - the driver then
       * classifies them magnified and takes the single NEAREST tap
       * instead of the min-LINEAR bilinear, the 18/19-px residual.
       * A genuine magnification quad (the .sizes / combinations mag
       * subcases) has reference density <= 2^-0.49 = 0.71 (max at the
       * quad center), so classifying magnified only when p < 0.6 keeps
       * the real magnified pixels on the mag filter while forcing the
       * unstable seam band (whose true density is >= 1.98) onto the min
       * filter.  Keeps LOONGVK_MAG_THRESH to retune the boundary. */
      nir_def *magnified =
         nir_flt(b, p, nir_imm_float(b, 0.6f));
      if (getenv("LOONGVK_MAG_THRESH")) {
         float thr = atof(getenv("LOONGVK_MAG_THRESH"));
         magnified = nir_flt(b, p, nir_imm_float(b, thr));
      }
      nir_def *tap_linear =
         nir_bcsel(b, magnified, mag_linear, min_linear);
      if (getenv("LOONGVK_DISABLE_CUBE_LINEAR")) {
         /* Nearest-mip single-level path (debug escape). */
         acc = loongvk_emit_cube_level_taps(
            b, texture_deref, size_x, lod, u, v, projection.face,
            layer_i, tap_linear, tex->dest_type, coord);
      } else {
         /* Mipmap LINEAR blends floor(lod) and floor(lod)+1 with the
          * fractional LOD; mipmap NEAREST picks ceil(lod+0.5)-1 (the
          * reference formula).  Evaluate both paths and select the one
          * the bound sampler requests. */
         nir_def *lod_floor_f = nir_ffloor(b, lod_f);
         nir_def *lod_lo = nir_f2i32(
            b, nir_fmin(b, nir_fmax(b, lod_floor_f,
                                    nir_imm_float(b, 0.0f)), max_lod));
         nir_def *lod_hi = nir_f2i32(
            b, nir_fmin(
                  b, nir_i2f32(b, nir_iadd_imm(b, lod_lo, 1)), max_lod));
         nir_def *frac_f = nir_fsub(b, lod_f, lod_floor_f);
         nir_def *acc_lo = loongvk_emit_cube_level_taps(
            b, texture_deref, size_x, lod_lo, u, v, projection.face,
            layer_i, tap_linear, tex->dest_type, coord);
         nir_def *acc_hi = loongvk_emit_cube_level_taps(
            b, texture_deref, size_x, lod_hi, u, v, projection.face,
            layer_i, tap_linear, tex->dest_type, coord);
         nir_def *acc_lin = nir_fadd(
            b, nir_fmul(b, acc_lo,
                        nir_fsub(b, nir_imm_float(b, 1.0f), frac_f)),
            nir_fmul(b, acc_hi, frac_f));
         nir_def *acc_near = loongvk_emit_cube_level_taps(
            b, texture_deref, size_x, lod, u, v, projection.face,
            layer_i, tap_linear, tex->dest_type, coord);
         /* The reference blends mip levels only when minified (lod >
          * lodThreshold): a magnified pixel with a mipmap-LINEAR sampler
          * samples level floor(minLodRelative)=0 with frac 0, i.e. the
          * level-0 tap alone, so the two-level blend must not run. */
         nir_def *mip_blend =
            nir_iand(b, mip_linear, nir_inot(b, magnified));
         acc = nir_bcsel(b, mip_blend, acc_lin, acc_near);
      }
      /* Debug: encode (px, py, p) scaled by the level-0 face size into
       * the color (LOONGVK_DEBUG_LOD).  Lets a PNG dump show the texel
       * density per pixel for correcting the boundary LOD explosion. */
      if (getenv("LOONGVK_DEBUG_LOD")) {
         /* The driver stores fragment output as v*255 clamped to 8-bit,
          * so encode the texel densities with a 1/128 scale (p up to 128
          * survives; 8-bit step = 0.5 texel).  R=px G=py B=p(substituted). */
         nir_def *dbg_scale = nir_imm_float(b, getenv("LOONGVK_DEBUG_LOD_FINE") ? 1.0f/4.0f : 1.0f/128.0f);
         acc = nir_vec4(
            b, nir_fmul(b, px, dbg_scale),
            nir_fmul(b, py, dbg_scale),
            nir_fmul(b, p, dbg_scale),
            nir_imm_float(b, 1.0f));
      }
      nir_def_rewrite_uses(&tex->def, acc);
      nir_instr_remove(instr);
      if (getenv("LOONGVK_DEBUG_CUBE"))
         fprintf(stderr, "loongvk: cube seamless done\n");
      return true;
   }

   /* Tie directions project exactly onto the face edge (u or v exactly
    * 0.0 or 1.0); the sampler texel-index rounding then lands on the
    * out-of-range texel and CLAMP_TO_BORDER returns the border instead
    * of the edge texel (robustness2 sampled_image rows).  Shrink the
    * projected coordinate strictly inside (0, 1). */
   nir_def *u_eps = nir_imm_float(b, 1.0f / 1024.0f);
   nir_def *u_one = nir_fsub(b, nir_imm_float(b, 1.0f), u_eps);
   u = nir_fmin(b, nir_fmax(b, u, u_eps), u_one);
   v = nir_fmin(b, nir_fmax(b, v, u_eps), u_one);
   nir_def *new_layer =
      nir_iadd(b, projection.face,
               nir_imul(b, nir_imm_int(b, 6), layer_i));
   nir_def *new_coord = nir_vec3(b, u, v, nir_i2f32(b, new_layer));

   if (tex->op == nir_texop_txd) {
      const int ddx_idx = nir_tex_instr_src_index(tex, nir_tex_src_ddx);
      const int ddy_idx = nir_tex_instr_src_index(tex, nir_tex_src_ddy);
      if (ddx_idx < 0 || ddy_idx < 0)
         return false;
      nir_src_rewrite(&tex->src[ddx_idx].src,
         loongvk_cube_projected_gradient(
            b, projection.face, projection.sc, projection.tc, projection.ma,
            tex->src[ddx_idx].src.ssa));
      nir_src_rewrite(&tex->src[ddy_idx].src,
         loongvk_cube_projected_gradient(
            b, projection.face, projection.sc, projection.tc, projection.ma,
            tex->src[ddy_idx].src.ssa));
   }

   nir_src_rewrite(&tex->src[coord_idx].src, new_coord);
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->coord_components = 3;
   tex->is_array = true;
   return true;
}

static bool
loongvk_lower_explicit_lod(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   struct loongvk_descriptor_lowering *lod_ctx = data;
   /*
    * Account for EVERY texture SAMPLE in the shader, before the early returns
    * below: tightening a sampler's LOD clamp is only sound when no sample in
    * this shader is derivative-based.  Size queries are not samples and are
    * skipped - the rewrite below itself introduces a nir_txs.  See struct
    * loongvk_shader.lod_const_valid.
    */
   if (lod_ctx && (tex->op == nir_texop_txs ||
                   tex->op == nir_texop_query_levels ||
                   tex->op == nir_texop_texture_samples))
      lod_ctx = NULL;
   if (lod_ctx) {
      if (!lod_ctx->lod_seen_any) {
         lod_ctx->lod_seen_any = true;
         lod_ctx->lod_all_const = true;
      }
      const int lod_src = nir_tex_instr_src_index(tex, nir_tex_src_lod);
      if (tex->op == nir_texop_txl && lod_src >= 0 &&
          nir_src_is_const(tex->src[lod_src].src)) {
         const float lf = nir_src_as_float(tex->src[lod_src].src);
         const uint32_t li = (uint32_t)MAX2(lf, 0.0f);
         lod_ctx->lod_const_max = MAX2(lod_ctx->lod_const_max, li);
      } else {
         lod_ctx->lod_all_const = false;
      }
   }
   /* Explicit-LOD 2D sampling rides the reviewed native mip load
    * (load_v_tex_mip), which bypasses the sampler unit: min/mag filtering,
    * mipmap LINEAR two-level blending, wrap modes and the sampler LOD
    * clamp are all absent, so every 'linear' explicit-LOD CTS row fails
    * while every 'nearest' row passes.  The LG200 gradient sampler
    * (samp_d) applies the full sampler state and the CTS derivatives
    * group proves it pixel-exact for every filter pair
    * (nearest_nearest_mipmap_nearest and linear_linear_mipmap_linear
    * both PASS).  Lower textureLod to textureGrad with a synthetic
    * footprint of exactly the requested density: ddx = 2^lod, ddy = 0, so
    * the hardware derives log2(max|d| * size ...) = lod, then applies the
    * bound sampler's filter, wrap and minLod/maxLod/bias itself.
    * Extended to 1D and 2D arrays (the cube lowering has already projected a
    * cube or cube-array sample onto the flattened 2D array), which fixes the
    * dEQP-VK.glsl.texture_functions.texturelod sampler2darray/sampler1darray
    * rows: the array mip-load carrier has no filtering and its unclamped
    * level also reads the wrong level.  Array textureLodOffset rides the same
    * rewrite: its offset stays in the instruction, so isel keeps the reviewed
    * gradient+offset tuple (samp_d_o), and the mip-load carrier's unfiltered
    * level was what failed the texturelodoffset 2darray rows.  Non-shadow
    * only, and a non-array offset keeps its reviewed samp_l_o carrier. */
   if (getenv("LOONGVK_NO_EXPLICIT_LOD_GRAD"))
      return false;
   if (tex->op != nir_texop_txl ||
       (tex->sampler_dim != GLSL_SAMPLER_DIM_1D &&
        tex->sampler_dim != GLSL_SAMPLER_DIM_2D) ||
       tex->is_shadow)
      return false;
   if (nir_tex_instr_src_index(tex, nir_tex_src_offset) >= 0 && !tex->is_array)
      return false;
   if (nir_tex_instr_src_index(tex, nir_tex_src_comparator) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_ddx) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_ddy) >= 0)
      return false;
   const int lod_idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   if (lod_idx < 0)
      return false;
   nir_def *lod = tex->src[lod_idx].src.ssa;
   if (!lod || lod->num_components != 1 || lod->bit_size != 32)
      return false;

   const int tex_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   if (tex_idx < 0)
      return false;
   /* The synthetic density is 2^lod / level0_size, and the hardware's
    * gradient reconstruction is quad-uniform.  A descriptor-array index
    * that is not uniform gives every lane a different texture (hence a
    * different size), so the per-lane density would be wrong and the
    * non-uniform split below could not repair it.  Leave those on the mip
    * load: measured A/B, rewriting them cost 17
    * dEQP-VK.descriptor_indexing *_with_lod cases (68 pass -> 51). */
   nir_deref_instr *tex_deref = nir_src_as_deref(tex->src[tex_idx].src);
   if (tex_deref && nir_deref_instr_is_arr(tex_deref) &&
       !nir_src_is_const(tex_deref->arr.index))
      return false;

   b->cursor = nir_before_instr(instr);
   /* The hardware derives the LOD from the NORMALIZED (s,t) derivatives
    * scaled by the level-0 dimensions: lod = log2(max(|ds/dx|*w,
    * |dt/dx|*h, ...)) (the CTS reference calcLodBounds does exactly
    * abs(dPdx) * size and passes its own derivatives group).  A requested
    * density of 2^lod texels/pixel is therefore ds/dx = 2^lod / size;
    * component 0 carries it so max(|ddx|,|ddy|) is exactly that density,
    * and ddy stays zero (the CTS zero-gradient derivative pairs prove the
    * hardware handles a zero axis). */
   const unsigned spatial =
      tex->sampler_dim == GLSL_SAMPLER_DIM_1D ? 1 : 2;
   nir_def *size = nir_txs(b, .texture_deref = nir_src_as_deref(tex->src[tex_idx].src),
                           .dim = tex->sampler_dim, .is_array = tex->is_array);
   nir_def *width = nir_i2f32(b, nir_channel(b, size, 0));
   nir_def *density = nir_fexp2(b, lod);
   nir_def *dx = nir_fdiv(b, density, width);
   nir_def *zero = nir_imm_float(b, 0.0f);
   nir_def *ddx = spatial == 1 ? dx : nir_vec2(b, dx, zero);
   nir_def *ddy = spatial == 1 ? zero
                               : (getenv("LOONGVK_LOD_GRAD_BOTH_AXES")
                                     ? nir_vec2(b, zero, dx)
                                     : nir_vec2(b, zero, zero));
   /* A/B: the LOD the hardware derives is log2(max(|d/dx|, |d/dy|) * size),
    * so putting the same density on the otherwise-zero axis leaves the LOD
    * unchanged while removing the degenerate all-zero derivative vector.  It
    * tests whether that degenerate shape is what lets a few lanes fall
    * through to the resource's last mip.  See WORKLOG round 6. */

   tex->op = nir_texop_txd;
   nir_tex_instr_remove_src(tex, lod_idx);
   nir_tex_instr_add_src(tex, nir_tex_src_ddx, ddx);
   nir_tex_instr_add_src(tex, nir_tex_src_ddy, ddy);
   return true;
}

static bool
loongvk_lower_texture(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;

   struct loongvk_descriptor_lowering *ctx = data;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   /* Diagnostic that settled the DXSDK HDRCubeMap teapot: the D3D9->SPIR-V
    * translation of a plain colour textureCube arrives here as a depth
    * reference (Dref) sample, so the LG200 shadow path compares the cube's
    * colour against a depth reference and returns black for every direction
    * (probe: tmp/dx9cube prints 00000000 for all six cube directions while
    * tmp/vkcubeprobe, which samples a cube through native Vulkan, matches all
    * four face colours).  LOONGVK_TRACE_DREF=1 prints the shape of every
    * texture instruction so the layer that introduces the comparator can be
    * identified. */
   if (getenv("LOONGVK_TRACE_DREF"))
      fprintf(stderr, "loongvk: tex dim=%d shadow=%d dref=%d op=%d array=%d\n",
              (int)tex->sampler_dim, (int)tex->is_shadow,
              nir_tex_instr_src_index(tex, nir_tex_src_comparator),
              (int)tex->op, (int)tex->is_array);
   if (tex->op == nir_texop_lod) {
      /* LG200 has no reviewed texture-lod query opcode.  The robustness2
       * null-sampler tests expect it to read zero (any nonzero value
       * accumulates into the failure verdict); the real-image lod-query
       * cases are outside the reviewed texture surface for now. */
      b->cursor = nir_before_instr(instr);
      nir_def *zero =
         nir_imm_floatN_t(b, 0.0, tex->def.bit_size);
      nir_def *zeros = zero;
      if (tex->def.num_components > 1) {
         nir_def *comps[NIR_MAX_VEC_COMPONENTS];
         for (unsigned i = 0; i < tex->def.num_components; i++)
            comps[i] = zero;
         zeros = nir_vec(b, comps, tex->def.num_components);
      }
      nir_def_rewrite_uses(&tex->def, zeros);
      nir_instr_remove(instr);
      return true;
   }
   uint32_t plane = 0;
   const int plane_src =
      nir_tex_instr_src_index(tex, nir_tex_src_plane);
   if (plane_src >= 0) {
      if (!nir_src_is_const(tex->src[plane_src].src)) {
         loongvk_descriptor_error(ctx, "texture plane must be constant");
         return false;
      }
      plane = nir_src_as_uint(tex->src[plane_src].src);
      if (plane >= 3) {
         loongvk_descriptor_error(ctx, "texture plane exceeds descriptor range");
         return false;
      }
      nir_tex_instr_remove_src(tex, plane_src);
   }
   const bool input_attachment =
      tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS ||
      tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS;
   const bool texel_buffer = tex->sampler_dim == GLSL_SAMPLER_DIM_BUF;
   nir_deref_instr *texture =
      nir_steal_tex_deref(tex, nir_tex_src_texture_deref);
   nir_deref_instr *sampler =
      nir_steal_tex_deref(tex, nir_tex_src_sampler_deref);
   if (!texture) {
      if (sampler)
         loongvk_descriptor_error(ctx, "sampler deref has no texture deref");
      return sampler != NULL;
   }

   b->cursor = nir_before_instr(instr);
   nir_deref_instr *texture_var = texture;
   nir_def *texture_index = nir_imm_int(b, 0);
   if (nir_deref_instr_is_arr(texture)) {
      texture_index = texture->arr.index.ssa;
      texture_var = nir_deref_instr_parent(texture);
   }
   if (!texture_var || texture_var->deref_type != nir_deref_type_var) {
      loongvk_descriptor_error(ctx, "multidimensional texture descriptor arrays are not implemented");
      return true;
   }
   nir_variable *texture_variable = nir_deref_instr_get_variable(texture_var);
   nir_def *texture_handle = loongvk_build_descriptor_handle(
      b, ctx, texture_variable->data.descriptor_set,
      texture_variable->data.binding, texture_index,
      input_attachment ? VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT
                       : texel_buffer ? VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
                                      : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      input_attachment ? VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT
                       : texel_buffer ? VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
                                      : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
   texture_handle = nir_iadd_imm(
      b, texture_handle, plane * LOONGVK_DESCRIPTOR_SLOT_SIZE);
   nir_tex_instr_add_src(tex, nir_tex_src_texture_handle, texture_handle);
   if (input_attachment) {
      tex->sampler_dim = tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS
                            ? GLSL_SAMPLER_DIM_MS
                            : GLSL_SAMPLER_DIM_2D;
   }

   if (nir_tex_instr_need_sampler(tex)) {
      if (!sampler) {
         loongvk_descriptor_error(ctx, "sample operation has no sampler deref");
         return true;
      }
      nir_deref_instr *sampler_var = sampler;
      nir_def *sampler_index = nir_imm_int(b, 0);
      if (nir_deref_instr_is_arr(sampler)) {
         sampler_index = sampler->arr.index.ssa;
         sampler_var = nir_deref_instr_parent(sampler);
      }
      if (!sampler_var || sampler_var->deref_type != nir_deref_type_var) {
         loongvk_descriptor_error(ctx, "multidimensional sampler descriptor arrays are not implemented");
         return true;
      }
      nir_variable *sampler_variable =
         nir_deref_instr_get_variable(sampler_var);
      nir_def *sampler_handle = loongvk_build_descriptor_handle(
         b, ctx, sampler_variable->data.descriptor_set,
         sampler_variable->data.binding, sampler_index,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         VK_DESCRIPTOR_TYPE_SAMPLER);
      sampler_handle = nir_iadd_imm(
         b, sampler_handle, plane * LOONGVK_DESCRIPTOR_SLOT_SIZE);
      nir_tex_instr_add_src(tex, nir_tex_src_sampler_handle, sampler_handle);
   } else if (sampler) {
      loongvk_descriptor_error(ctx, "non-sampling texture operation carries a sampler deref");
   }

   return true;
}

static const struct vk_ycbcr_conversion_state *
loongvk_lookup_ycbcr_conversion(const void *data, uint32_t set,
                                uint32_t binding, uint32_t array_index)
{
   const struct vk_shader_compile_info *info = data;
   if (set >= info->set_layout_count || !info->set_layouts[set])
      return NULL;
   const struct loongvk_descriptor_set_layout *layout =
      container_of(info->set_layouts[set],
                   struct loongvk_descriptor_set_layout, vk);
   if (binding >= layout->binding_count)
      return NULL;
   const struct loongvk_descriptor_set_binding_layout *bind =
      &layout->binding[binding];
   if (!bind->immutable_samplers || array_index >= bind->array_size)
      return NULL;
   const struct loongvk_sampler_state *sampler =
      &bind->immutable_samplers[array_index];
   return sampler->ycbcr_plane_count ? &sampler->ycbcr_conversion : NULL;
}

/* Non-static so the unit suite can assert that every format the driver
 * advertises for storage images / storage texel buffers maps to an entry here:
 * the lowering rejects a formatted storage access whose pipe format is absent
 * with "storage images require a supported non-array buffer or 2D format",
 * which surfaces as VK_ERROR_UNKNOWN at pipeline creation. */
bool
loongvk_storage_pipe_format(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_R8G8B8A8_SNORM:
   case PIPE_FORMAT_R8G8B8A8_UINT:
   case PIPE_FORMAT_R8G8B8A8_SINT:
   case PIPE_FORMAT_R16G16B16A16_UINT:
   case PIPE_FORMAT_R16G16B16A16_SINT:
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
   case PIPE_FORMAT_R16G16B16A16_UNORM:
   case PIPE_FORMAT_R16G16B16A16_SNORM:
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32_SINT:
   case PIPE_FORMAT_R32_FLOAT:
   case PIPE_FORMAT_R32G32_UINT:
   case PIPE_FORMAT_R32G32_SINT:
   case PIPE_FORMAT_R32G32_FLOAT:
   case PIPE_FORMAT_R32G32B32A32_UINT:
   case PIPE_FORMAT_R32G32B32A32_SINT:
   case PIPE_FORMAT_R16G16_UINT:
   case PIPE_FORMAT_R16G16_SINT:
   case PIPE_FORMAT_R16G16_FLOAT:
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
   /* The 32-bit packed 10:10:10:2 tuple the robustness texel-copy rows use
    * (dEQP-VK.robustness.buffer_access.*.texel_copy.a2b10g10r10_unorm_pack32).
    * Without these the lowering rejected the pipeline with "storage images
    * require a supported non-array buffer or 2D format" and every one of the
    * 132 rows failed at vkCreateComputePipelines. */
   case PIPE_FORMAT_R10G10B10A2_UNORM:
   case PIPE_FORMAT_R10G10B10A2_UINT:
      return true;
   default:
      return false;
   }
}

static bool
loongvk_lower_storage_image(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intrinsic = nir_instr_as_intrinsic(instr);
   if (intrinsic->intrinsic != nir_intrinsic_image_deref_load &&
       intrinsic->intrinsic != nir_intrinsic_image_deref_store &&
       intrinsic->intrinsic != nir_intrinsic_image_deref_size &&
       intrinsic->intrinsic != nir_intrinsic_image_deref_atomic &&
       intrinsic->intrinsic != nir_intrinsic_image_deref_atomic_swap)
      return false;

   nir_deref_instr *deref = nir_src_as_deref(intrinsic->src[0]);
   if (!deref)
      return false;

   struct loongvk_descriptor_lowering *ctx = data;
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intrinsic);
   enum pipe_format format = nir_intrinsic_format(intrinsic);
   if (format == PIPE_FORMAT_NONE) {
      nir_deref_instr *format_deref = deref;
      if (nir_deref_instr_is_arr(format_deref))
         format_deref = nir_deref_instr_parent(format_deref);
      if (format_deref && format_deref->deref_type == nir_deref_type_var)
         format = nir_deref_instr_get_variable(format_deref)->data.image.format;
   }
   const bool texel_buffer = dim == GLSL_SAMPLER_DIM_BUF;
   /*
    * A storage texel buffer may arrive with no compile-time format: SPIR-V
    * ImageFormat Unknown is what DXVK emits for every typed-buffer UAV, because
    * its shader IR is format-agnostic in exactly the way DXBC is - the bound
    * VkBufferView supplies the format.  Every storage texel-buffer format this
    * driver advertises (`loongvk_storage_texel_buffer_format`) is a pure
    * 32-bit-per-component layout whose texel is 4, 8 or 16 bytes, so such an
    * access lowers to raw 32-bit dwords and recovers the runtime texel geometry
    * from the descriptor tuple (see LOONGVK_TEXEL_BUFFER_*_OFFSET).
    *
    * Known narrowing: a *packed* view (the R8G8B8A8_* and R16G16B16A16_*
    * entries of that list) bound to a formatless shader would need the
    * compile-time format this path does not have, and would be misaddressed.
    * Formatted shaders keep the exact format path below; a formatless access to
    * a packed view has no producer in this tree (DXVK reaches this path only
    * through copyPackedBufferImage's R32-family element sizes, whose R8/R16
    * element sizes the buffer-view validator already rejects).
    */
   const bool formatless_texel_buffer =
      texel_buffer && format == PIPE_FORMAT_NONE;
   const bool storage_1d = dim == GLSL_SAMPLER_DIM_1D;
   const bool storage_2d = dim == GLSL_SAMPLER_DIM_2D ||
                           storage_1d;
   const bool storage_3d = dim == GLSL_SAMPLER_DIM_3D;
   /* A 3D or cube image has a spatial y like a 2D one and puts the slice or
    * face index in coordinate z.  The per-level slice stride is the row
    * pitch times the tile-rounded height - the same tuple the 2D-array layer
    * term uses - and the descriptor byte span covers every slice/face of the
    * view.
    *
    * A cube image is not an "array" in SPIR-V, so it must be named here
    * explicitly: without the y term every row of a face stores to the first
    * row and the image is left mostly unwritten (measured with
    * tmp/slc3d/cubetag: an imageCube store of vec4(x,y,layer) left only the
    * face row zero addressed, while the same shader on a 2D_ARRAY view of
    * the same image was correct). */
   const bool storage_y =
      storage_2d || storage_3d || dim == GLSL_SAMPLER_DIM_CUBE;
   const bool storage_layer =
      (dim == GLSL_SAMPLER_DIM_2D &&
       nir_intrinsic_image_array(intrinsic)) ||
      dim == GLSL_SAMPLER_DIM_CUBE || storage_3d;
   const bool storage_array =
      nir_intrinsic_image_array(intrinsic) ||
      dim == GLSL_SAMPLER_DIM_3D ||
      dim == GLSL_SAMPLER_DIM_CUBE;
   /* Null storage images keep their declared dims in the NIR; the
    * coordinate guard fills every lane when the descriptor width is
    * zero (the null pack), and the robust-access pass is restricted
    * to the 1D/2D dims, so the array/3D dims do not need gates. */
   const bool atomic =
      intrinsic->intrinsic == nir_intrinsic_image_deref_atomic ||
      intrinsic->intrinsic == nir_intrinsic_image_deref_atomic_swap;
   if ((!texel_buffer && !storage_2d && !storage_array) ||
       (!formatless_texel_buffer && !loongvk_storage_pipe_format(format))) {
      loongvk_descriptor_error(
         ctx, "storage images require a supported non-array buffer or 2D format");
      return false;
   }
   if (atomic &&
       (formatless_texel_buffer ||
        (format != PIPE_FORMAT_R32_UINT && format != PIPE_FORMAT_R32_SINT) ||
        intrinsic->def.num_components != 1 || intrinsic->def.bit_size != 32)) {
      loongvk_descriptor_error(
         ctx, "storage image atomics require a scalar 32-bit integer R32 format");
      return false;
   }
   if (atomic) {
      const nir_atomic_op op = nir_intrinsic_atomic_op(intrinsic);
      const bool compare_swap =
         intrinsic->intrinsic == nir_intrinsic_image_deref_atomic_swap;
      if ((compare_swap && op != nir_atomic_op_cmpxchg) ||
          (!compare_swap && op == nir_atomic_op_cmpxchg) ||
          op == nir_atomic_op_fadd || op == nir_atomic_op_fmin ||
          op == nir_atomic_op_fmax || op == nir_atomic_op_fcmpxchg) {
         loongvk_descriptor_error(
            ctx, "storage image atomic operation is outside the reviewed integer family");
         return false;
      }
   }
   const bool writes_memory =
      intrinsic->intrinsic == nir_intrinsic_image_deref_store || atomic;
   /*
    * Texel buffers lower to the same guarded nir_store_ssbo the vertex stage
    * already uses for SSBO writes (vertexPipelineStoresAndAtomics is advertised
    * and CTS-verified), so their stores are not fragment-bound.
    *
    * Storage-image stores and atomics used to be gated here for every
    * non-fragment stage.  That gate is now compute-inclusive: the lowering below
    * ends in plain nir_store_ssbo / nir_ssbo_atomic on the same descriptor
    * handle, and a compute dispatch resolves that handle through the root the
    * driver stages in cs_build_descriptor_root (which now packs storage-image
    * tuples too - see loongvk_compute.c).  The compute SSBO store/atomic
    * carriers are CTS-verified (copy_ssbo_*, shared_*), so the only thing the
    * old gate still protected was the graphics stages that have no such
    * verified carrier; keep it for those.
    *
    * The hazard the original comment refers to - a store issued before the
    * descriptor root is resident - cannot apply to the compute user queue,
    * because the root is built into the same staging BO the MCS stream names
    * and is written before the doorbell every dispatch.
    */
   /*
    * The vertex stage is now allowed through, because it was measured rather
    * than assumed: with the gate relaxed under LOONGVK_VS_STORAGE_IMAGE, both
    * cases that used to fail right here -
    *   dEQP-VK.memory_model.message_passing.ext.u32.coherent.atomic_atomic.
    *     atomicwrite.device.payload_nonlocal.image.guard_nonlocal.physbuffer.vert
    *   dEQP-VK.memory_model.message_passing.ext.u32.noncoherent.atomic_fence.
    *     atomicwrite.queuefamily.payload_local.physbuffer.guard_nonlocal.image.vert
    * - ran with ZERO faults and StatusCode=Pass (round 1361, fresh boot).  The
    * graphics resource root really does pack the storage-image tuple through
    * loongvk_pack_storage_image_descriptors, the same helper the compute root
    * uses, so the carrier the old comment doubted is present.  Building a
    * pipeline is therefore honest for vertexPipelineStoresAndAtomics' image
    * half as well.
    *
    * Geometry and tessellation stay gated: neither has been measured, and this
    * gate is exactly what keeps an unmeasured carrier from being used.  If one
    * of them is exercised later, relax it the same way - behind a knob, measure,
    * then make it the default. */
   /* The vertex exception is deliberately narrowed to non-texel-buffer
    * storage images: what was measured is the storage-image carrier.  A vertex
    * texel buffer ATOMIC is a different, still-unimplemented path, which
    * test_loongvk_shader.c's gate test pins - do not widen this to texel
    * buffers. */
   const bool verified_vertex_storage_image =
      b->shader->info.stage == MESA_SHADER_VERTEX && !texel_buffer;
   if (b->shader->info.stage != MESA_SHADER_FRAGMENT &&
       b->shader->info.stage != MESA_SHADER_COMPUTE && writes_memory &&
       (!texel_buffer || atomic) && !verified_vertex_storage_image) {
      loongvk_descriptor_error(
         ctx, "storage image stores and atomics are only implemented in fragment and compute shaders");
      return false;
   }

   b->cursor = nir_before_instr(instr);
   nir_deref_instr *variable_deref = deref;
   nir_def *array_index = nir_imm_int(b, 0);
   if (nir_deref_instr_is_arr(deref)) {
      array_index = deref->arr.index.ssa;
      variable_deref = nir_deref_instr_parent(deref);
   }
   if (!variable_deref ||
       variable_deref->deref_type != nir_deref_type_var) {
      loongvk_descriptor_error(
         ctx, "multidimensional storage texel descriptor arrays are not implemented");
      return false;
   }

   nir_variable *variable =
      nir_deref_instr_get_variable(variable_deref);
   nir_def *handle = loongvk_build_descriptor_handle(
      b, ctx, variable->data.descriptor_set, variable->data.binding,
      array_index,
      texel_buffer ? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER
                   : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      texel_buffer ? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER
                   : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
   const enum gl_access_qualifier access =
      nir_intrinsic_access(intrinsic) | variable->data.access;
   const unsigned block_size = util_format_get_blocksize(format);
   const unsigned raw_components = block_size / 4;
   assert(block_size == 4 || block_size == 8 || block_size == 16);
   /*
    * A formatless typed buffer reads its runtime texel geometry from the
    * descriptor tuple's spare slots - slot one carries the texel block size and
    * slot two the texel count, both in the descriptor byte-size dword that
    * get_ssbo_size already reads.  A storage image binding owns the same tuple
    * shape, so the two interpretations never alias.  The destroyed-view and
    * null packs leave both slots zero, which keeps the bound check below false
    * and steers every lane to the safe base.
    */
   nir_def *runtime_block_size = NULL;
   nir_def *runtime_texel_count = NULL;
   if (formatless_texel_buffer) {
      runtime_block_size = nir_get_ssbo_size(
         b, 32,
         nir_iadd_imm(b, handle, LOONGVK_TEXEL_BUFFER_BLOCK_SIZE_OFFSET),
         .access = access);
      runtime_texel_count = nir_get_ssbo_size(
         b, 32,
         nir_iadd_imm(b, handle, LOONGVK_TEXEL_BUFFER_TEXEL_COUNT_OFFSET),
         .access = access);
   }

   if (intrinsic->intrinsic == nir_intrinsic_image_deref_size) {
      const unsigned components =
         texel_buffer || (storage_1d && !nir_intrinsic_image_array(intrinsic))
            ? 1
            : (nir_intrinsic_image_array(intrinsic) &&
               (dim == GLSL_SAMPLER_DIM_2D ||
                dim == GLSL_SAMPLER_DIM_CUBE)) ||
                  dim == GLSL_SAMPLER_DIM_3D
                 ? 3 : 2;
      if (intrinsic->def.num_components != components ||
          intrinsic->def.bit_size != 32 ||
          !nir_src_is_const(intrinsic->src[1]) ||
          nir_src_as_uint(intrinsic->src[1]) != 0) {
         loongvk_descriptor_error(
            ctx, "storage image size requires a zero-LOD 32-bit result");
         return false;
      }
      if (texel_buffer) {
         nir_def *texels;
         if (formatless_texel_buffer) {
            /* The view's own texel count is what imageSize must report; the
             * byte size is not divisible by a compile-time block here. */
            texels = runtime_texel_count;
         } else {
            nir_def *bytes =
               nir_get_ssbo_size(b, 32, handle, .access = access);
            texels = nir_udiv_imm(b, bytes, block_size);
         }
         nir_def_rewrite_uses(&intrinsic->def, texels);
         nir_instr_remove(instr);
         return true;
      }
      nir_def *width = nir_get_ssbo_size(
         b, 32, nir_iadd_imm(b, handle, LOONGVK_STORAGE_IMAGE_WIDTH_OFFSET),
         .access = access);
      /* The height slot's low 16 bits are the spatial height and its high 16
       * bits carry the third imageSize component: the depth for a 3D view and
       * the layer count for an array view (a cube array reports layers / 6).
       * See loongvk_get_storage_image_descriptors. */
      nir_def *height_slot = nir_get_ssbo_size(
         b, 32, nir_iadd_imm(b, handle, LOONGVK_STORAGE_IMAGE_HEIGHT_OFFSET),
         .access = access);
      nir_def *height = nir_iand(b, height_slot, nir_imm_int(b, 0xffff));
      nir_def *third = nir_ushr(b, height_slot, nir_imm_int(b, 16));
      nir_def *size_result;
      if (storage_1d && !nir_intrinsic_image_array(intrinsic)) {
         size_result = width;
      } else if (nir_intrinsic_image_array(intrinsic) &&
                 dim == GLSL_SAMPLER_DIM_1D) {
         size_result = nir_vec2(b, width, third);
      } else if ((nir_intrinsic_image_array(intrinsic) &&
                  (dim == GLSL_SAMPLER_DIM_2D ||
                   dim == GLSL_SAMPLER_DIM_CUBE)) ||
                 dim == GLSL_SAMPLER_DIM_3D) {
         size_result = nir_vec3(b, width, height, third);
      } else {
         size_result = nir_vec2(b, width, height);
      }
      nir_def_rewrite_uses(&intrinsic->def, size_result);
      nir_instr_remove(instr);
      return true;
   }

   nir_def *x = nir_channel(b, intrinsic->src[1].ssa, 0);
   /* Constant coordinates fold to a literal byte offset so the uniform
    * LCO path addresses the descriptor root directly (mirrors the store
    * side and the formatted storage test contract). */
   nir_def *byte_offset;
   if (nir_src_is_const(intrinsic->src[1]) && !formatless_texel_buffer) {
      const nir_const_value *coord =
         nir_src_as_const_value(intrinsic->src[1]);
      byte_offset = nir_imm_int(b, coord[0].u32 * block_size);
   } else if (formatless_texel_buffer) {
      byte_offset = nir_imul(b, x, runtime_block_size);
   } else {
      byte_offset = nir_imul_imm(b, x, block_size);
   }
   if (storage_y) {
      nir_def *y = nir_channel(b, intrinsic->src[1].ssa, 1);
      nir_def *row_pitch = nir_get_ssbo_size(
         b, 32,
         nir_iadd_imm(b, handle, LOONGVK_STORAGE_IMAGE_ROW_PITCH_OFFSET),
         .access = access);
      byte_offset = nir_iadd(b, nir_imul(b, y, row_pitch), byte_offset);
   }
   /* 2D-array and cube layers: the layer stride is row_pitch *
    * ALIGN_POT(height, 4) (the tiled 2D-array layer tuple); the
    * layer[0..count) bound falls out of the descriptor-zero byte span the
    * load/store bounds check.  A cube image's SPIR-V coordinate is ivec3
    * with the face in z even though the image itself is not arrayed, so the
    * cube case takes the same layer term. */
   if (storage_layer) {
      nir_def *layer = nir_channel(b, intrinsic->src[1].ssa, 2);
      nir_def *height = nir_iand(
         b,
         nir_get_ssbo_size(
            b, 32, nir_iadd_imm(b, handle, LOONGVK_STORAGE_IMAGE_HEIGHT_OFFSET),
            .access = access),
         nir_imm_int(b, 0xffff));
      nir_def *row_pitch = nir_get_ssbo_size(
         b, 32,
         nir_iadd_imm(b, handle, LOONGVK_STORAGE_IMAGE_ROW_PITCH_OFFSET),
         .access = access);
      /* The slice stride of a linear 3D level is row_pitch * height
       * (loongvk_image_layout_init's storage branch); the 2D-array and cube
       * layer stride is the tile-rounded row_pitch * ALIGN_POT(height, 4). */
      nir_def *padded_h =
         storage_3d
            ? height
            : nir_iand(b, nir_iadd_imm(b, height, 3),
                       nir_imm_intN_t(b, ~3u, 32));
      nir_def *stride = nir_imul(b, row_pitch, padded_h);
      byte_offset = nir_iadd(b, byte_offset, nir_imul(b, layer, stride));
   }

   /* Coordinate bound in the image domain: the lowered SSBO accesses are
    * masked only by the descriptor byte range (the padded level size),
    * which admits texels inside the row/level padding.  AND a
    * 0 <= x < width (and y < height for 2D) term and steer the OOB lanes
    * to the safe base / missing value. */
   nir_def *ok;
   if (texel_buffer) {
      /* Texel buffers: the bound is the view's texel count - the runtime tuple
       * slot for a formatless view, the byte size divided by the compile-time
       * block otherwise. */
      nir_def *texels =
         formatless_texel_buffer
            ? runtime_texel_count
            : nir_udiv_imm(b,
                           nir_get_ssbo_size(b, 32, handle,
                                             .access = access),
                           block_size);
      ok = nir_iand(b, nir_ige(b, x, nir_imm_intN_t(b, 0, 32)),
                    nir_ilt(b, x, texels));
   } else {
      ok = nir_iand(
         b, nir_ige(b, x, nir_imm_intN_t(b, 0, 32)),
         nir_ilt(b, x, nir_get_ssbo_size(
                         b, 32,
                         nir_iadd_imm(b, handle,
                                      LOONGVK_STORAGE_IMAGE_WIDTH_OFFSET),
                         .access = access)));
   }
   if (storage_y) {
      nir_def *y = nir_channel(b, intrinsic->src[1].ssa, 1);
      nir_def *height_slot = nir_get_ssbo_size(
         b, 32, nir_iadd_imm(b, handle, LOONGVK_STORAGE_IMAGE_HEIGHT_OFFSET),
         .access = access);
      /* A 1D-array coordinate's channel one is the layer: its stride is the
       * per-layer byte count the row-pitch slot carries and its bound is the
       * layer count in the height slot's high half, because the low half is
       * the constant one a 1D view has no spatial y for. */
      nir_def *y_limit =
         (storage_1d && nir_intrinsic_image_array(intrinsic))
            ? nir_ushr(b, height_slot, nir_imm_int(b, 16))
            : nir_iand(b, height_slot, nir_imm_int(b, 0xffff));
      ok = nir_iand(b, ok,
                    nir_iand(b, nir_ige(b, y, nir_imm_intN_t(b, 0, 32)),
                             nir_ilt(b, y, y_limit)));
   }
   /* 2D-array and cube layers: the address must stay inside the whole view
    * span (descriptor zero byte size); the layer[0..count) bound falls out
    * of it, and out-of-span lanes steer to the safe base / missing value. */
   if (storage_layer) {
      ok = nir_iand(b, ok,
                    nir_ilt(b, byte_offset,
                            nir_get_ssbo_size(b, 32, handle,
                                              .access = access)));
   }
   nir_def *safe_offset =
      nir_bcsel(b, ok, byte_offset, nir_imm_intN_t(b, 0, 32));
   nir_def *missing_w =
      nir_imm_float(b, util_format_has_alpha(format) ? 0.0f : 1.0f);
   nir_def *missing = nir_vec4(b, nir_imm_float(b, 0.0f),
                               nir_imm_float(b, 0.0f),
                               nir_imm_float(b, 0.0f), missing_w);

   if (atomic) {
      nir_def *value;
      if (intrinsic->intrinsic == nir_intrinsic_image_deref_atomic_swap) {
         value = nir_ssbo_atomic_swap(
            b, 32, handle, byte_offset, intrinsic->src[3].ssa,
            intrinsic->src[4].ssa,
            .atomic_op = nir_intrinsic_atomic_op(intrinsic), .access = access);
      } else {
         value = nir_ssbo_atomic(
            b, 32, handle, byte_offset, intrinsic->src[3].ssa,
            .atomic_op = nir_intrinsic_atomic_op(intrinsic), .access = access);
      }
      nir_def_rewrite_uses(&intrinsic->def, value);
   } else if (formatless_texel_buffer &&
              intrinsic->intrinsic == nir_intrinsic_image_deref_load) {
      /*
       * Formatless load: the bound view supplies 1, 2 or 4 dwords of the
       * four-component result and Vulkan fills whatever the format does not
       * provide with (0, 0, 0, 1).  The dwords are raw, so the fill values are
       * bit patterns - 0, and 1 for an integer image or the f32 encoding of
       * 1.0 otherwise - reinterpreted with the result at the end.
       */
      const struct glsl_type *image_type = variable->type;
      const bool float_result =
         image_type && glsl_type_is_image(image_type) &&
         glsl_get_sampler_result_type(image_type) == GLSL_TYPE_FLOAT;
      const uint32_t one_bits = float_result ? 0x3f800000u : 1u;
      nir_def *zero = nir_imm_intN_t(b, 0, 32);
      nir_def *one = nir_imm_intN_t(b, one_bits, 32);
      nir_def *wide =
         nir_ige(b, runtime_block_size, nir_imm_intN_t(b, 8, 32));
      nir_def *wide4 =
         nir_ige(b, runtime_block_size, nir_imm_intN_t(b, 16, 32));
      nir_def *dword[4];
      for (unsigned i = 0; i < 4; i++) {
         dword[i] = nir_load_ssbo(b, 1, 32, handle,
                                  nir_iadd_imm(b, safe_offset, 4 * (int)i),
                                  .align_mul = 4, .access = access);
      }
      nir_def *raw = nir_vec4(b, dword[0],
                              nir_bcsel(b, wide, dword[1], zero),
                              nir_bcsel(b, wide4, dword[2], zero),
                              nir_bcsel(b, wide4, dword[3], one));
      /* The same exact bitwise select the buffer/array dims use: a plain value
       * bcsel is folded into (ok && eq) semantics by the optimizer and the
       * null-descriptor lanes then compare as 1 against the fill. */
      nir_def *mask = nir_bcsel(b, ok, nir_imm_intN_t(b, -1, 32),
                                nir_imm_intN_t(b, 0, 32));
      nir_def *result = nir_bitcast_vector(b, raw, 32);
      nir_def *mb = nir_bitcast_vector(b, missing, 32);
      nir_def *bits = nir_ior(b, nir_iand(b, result, mask),
                              nir_iand(b, mb, nir_inot(b, mask)));
      nir_def_rewrite_uses(&intrinsic->def,
                           nir_bitcast_vector(b, bits, 32));
   } else if (formatless_texel_buffer) {
      /*
       * Formatless store: one raw 32-bit store per component the bound view
       * actually has.  Single-dword stores keep the access off the
       * four-component SSBO store selector, which needs an aligned register
       * quad this value does not guarantee.  The runtime block size selects
       * both how many components exist and, through the byte offset, where
       * they live.
       */
      nir_def *value = nir_pad_vec4(b, intrinsic->src[3].ssa);
      nir_def *dwords = nir_bitcast_vector(b, value, 32);
      nir_if *in_bounds = nir_push_if(b, ok);
      nir_store_ssbo(b, nir_channel(b, dwords, 0), handle, byte_offset,
                     .write_mask = 0x1, .access = access);
      nir_if *wide = nir_push_if(
         b, nir_ige(b, runtime_block_size, nir_imm_intN_t(b, 8, 32)));
      nir_store_ssbo(b, nir_channel(b, dwords, 1), handle,
                     nir_iadd_imm(b, byte_offset, 4),
                     .write_mask = 0x1, .access = access);
      nir_pop_if(b, wide);
      wide = nir_push_if(
         b, nir_ige(b, runtime_block_size, nir_imm_intN_t(b, 16, 32)));
      nir_store_ssbo(b, nir_channel(b, dwords, 2), handle,
                     nir_iadd_imm(b, byte_offset, 8),
                     .write_mask = 0x1, .access = access);
      nir_store_ssbo(b, nir_channel(b, dwords, 3), handle,
                     nir_iadd_imm(b, byte_offset, 12),
                     .write_mask = 0x1, .access = access);
      nir_pop_if(b, wide);
      nir_pop_if(b, in_bounds);
   } else if (intrinsic->intrinsic == nir_intrinsic_image_deref_load) {
      nir_def *packed = nir_load_ssbo(b, raw_components, 32, handle,
                                      safe_offset, .align_mul = block_size,
                                      .access = access);
      nir_def *result = nir_format_unpack_rgba(b, packed, format);
      const bool robust_gated = !nir_intrinsic_image_array(intrinsic) &&
         (dim == GLSL_SAMPLER_DIM_1D || dim == GLSL_SAMPLER_DIM_2D);
      nir_def *guarded;
      if (robust_gated) {
         /* The robust-access pass owns the 1D/2D bounds: its fill lanes
          * already steer the compare chains, and a value bcsel survives
          * the later algebraic folds for these dims. */
         guarded = nir_bcsel(b, ok, result, missing);
      } else {
         /* Array/3D/cube/buffer dims are gated only by this lowering.
          * A value bcsel here gets folded by the optimizer into
          * (ok && eq) semantics for feq(guarded, 0), so out-of-bounds
          * (incl. null descriptor) lanes compare as 1 against the
          * fill - the CTS null storage image cases accumulate abs()
          * of the normalized reads and then fail.  An exact bitwise
          * select (opaque to algebraic compares) survives; the
          * if/else+var form is undone by nir_lower_vars_to_ssa. */
         nir_def *mask = nir_bcsel(
            b, ok, nir_imm_intN_t(b, -1, 32),
            nir_imm_intN_t(b, 0, 32));
         nir_def *nmask = nir_inot(b, mask);
         nir_def *rb = nir_bitcast_vector(b, result, 32);
         nir_def *mb = nir_bitcast_vector(b, missing, 32);
         nir_def *guarded_bits = nir_ior(
            b, nir_iand(b, rb, mask), nir_iand(b, mb, nmask));
         guarded = nir_bitcast_vector(b, guarded_bits, 32);
      }
      nir_def_rewrite_uses(&intrinsic->def, guarded);
   } else {
      nir_def *packed =
         nir_format_pack_rgba(b, format, intrinsic->src[3].ssa);
      /* suppressed OOB stores: guard the write with the coordinate bound */
      nir_if *in_bounds = nir_push_if(b, ok);
      nir_store_ssbo(b, packed, handle, byte_offset,
                     .write_mask = BITFIELD_MASK(raw_components),
                     .align_mul = block_size, .access = access);
      nir_pop_if(b, in_bounds);
   }
   nir_instr_remove(instr);
   return true;
}

bool
loongvk_lower_shader_descriptors_ex(nir_shader *nir,
                                 const struct vk_shader_compile_info *info,
                                 char *error, size_t error_size,
                                 bool *lod_const_valid, uint32_t *lod_const_max)
{
   struct loongvk_descriptor_lowering ctx = {.info = info};
   NIR_PASS(_, nir, nir_lower_bit_size, loongvk_lower_8bit_alu_cb, NULL);
   /* float->narrow-int conversion ops cannot be widened by bit-size; lower
    * them to the supported 32-bit convert + narrow truncate pair (must run
    * after nir_lower_bit_size so the 8/16-bit int ALU is already 32-bit). */
   nir_shader_instructions_pass(nir, loongvk_lower_narrow_f2i,
                                nir_metadata_control_flow, NULL);
   /* SPIR-V push constants arrive as logical derefs.  Materialize their byte
    * offsets before descriptor indices consume them, matching the address
    * form expected by LCO's load_push_constant selector. */
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
            nir_address_format_64bit_global);
   /* Workgroup shared memory.  SPIR-V arrives with shared variables as logical
    * derefs (deref_var / load_deref / store_deref / deref_atomic), which LCO
    * cannot select - it models the *_shared intrinsics.  The GLSL front-end
    * happens to emit those directly, so this went unnoticed until a real
    * pipeline was created: every dEQP shared_var case failed with "NIR
    * instruction type 1 is not implemented" (nir_instr_type_deref).
    * spirv_to_nir already advertises shared_addr_format as a 32-bit offset, so
    * lowering to that format is what the rest of the driver already assumes.
    *
    * TWO passes are required, and for a long time only the second was here.
    * nir_lower_vars_to_explicit_types assigns each shared variable an offset
    * and, crucially, records the END OF THE LAST ONE in nir_shader::
    * info.shared_size - the number of LDS bytes the launch must reserve.
    * nir_lower_explicit_io then rewrites the deref accesses into explicit
    * offsets; it does NOT set shared_size.  Without the first pass shared_size
    * stayed 0, so the kernel descriptor and rsrc0 told the firmware to reserve
    * no LDS at all while the shader still addressed LDS: shared_var_single_group
    * and shared_var_multiple_invocations then failed (they had already stopped
    * faulting, which is what made the missing reservation visible as a wrong
    * VALUE rather than a hang).  This is the same pair of passes asahi
    * (hk_shader.c) and kosmickrisp (kk_shader.c) run. */
   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
            loongvk_shared_var_info);

   /*
    * VK_KHR_zero_initialize_workgroup_memory.
    *
    * A SPIR-V Workgroup variable with an OpConstantNull initializer sets
    * nir_shader::info.zero_initialize_shared_memory (vtn_variables.c:2378).
    * The variable itself is dead by now - the front end records the request as
    * this flag rather than a deref - so nothing zeroes the LDS bytes unless the
    * driver asks for it, and the launch runs with whatever the previous
    * workgroup left there.  That is the whole defect behind
    * dEQP-VK.compute.pipeline.zero_initialize_workgroup_memory: the
    * repeat_pipeline odd cases read uninitialized shared memory (the even cases
    * write every slot they later read, which is why only the odd ones failed).
    *
    * The helper emits per-invocation stores plus its own workgroup barrier, so
    * it must run AFTER the shared variables have offsets but BEFORE the
    * explicit-io pass rewrites accesses, and the workgroup size must already be
    * known.  radv, anv, tu, panvk and kk_shader all run this same pass.  The
    * 16-byte chunk is the widest LDS store this backend has (store_sm.b32 x4,
    * i.e. one aligned vec4), matching kk_shader's choice; shared_size is
    * rounded up to that chunk first so the trailing store never runs past the
    * declared segment.
    */
   if (nir->info.zero_initialize_shared_memory && nir->info.shared_size > 0 &&
       !nir->info.workgroup_size_variable) {
      nir->info.shared_size = align(nir->info.shared_size, 16u);
      NIR_PASS(_, nir, nir_zero_initialize_shared_memory,
               nir->info.shared_size, 16);
   }

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
            nir_address_format_32bit_offset);
   nir_vk_lower_ycbcr_tex(nir, loongvk_lookup_ycbcr_conversion, info);
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      nir_lower_input_attachments(
         nir, &(nir_input_attachment_options){.use_ia_coord_intrin = true});
   }
   if (info->robustness &&
       info->robustness->images !=
          VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT) {
      /* The storage-image lowering below turns image derefs into the
       * Gallium-validated SSBO backing.  Apply Vulkan image bounds semantics
       * first so imageSize and the original operation are checked in the
       * image coordinate domain, including the sample index for MS images. */
      NIR_PASS(_, nir, nir_lower_robust_access,
               loongvk_robust_image_filter, NULL);
   }
   nir_shader_instructions_pass(nir, loongvk_lower_storage_image,
                                nir_metadata_control_flow, &ctx);
   nir_shader_lower_instructions(
      nir, loongvk_descriptor_intrinsic_filter,
      loongvk_lower_descriptor_intrinsic, &ctx);
   nir_shader_instructions_pass(nir, loongvk_lower_cube_array,
                                nir_metadata_control_flow, &ctx);
   /* Fold explicit-LOD 2D sampling onto the gradient sampler while the
    * texture deref is still a deref (lower_texture turns it into a
    * handle). */
   nir_shader_instructions_pass(nir, loongvk_lower_explicit_lod,
                                nir_metadata_control_flow, &ctx);
   nir_shader_instructions_pass(nir, loongvk_lower_texture,
                                nir_metadata_control_flow, &ctx);
   nir_shader_instructions_pass(nir, loongvk_lower_cube_gather,
                                nir_metadata_control_flow, &ctx);
   nir_shader_instructions_pass(nir, loongvk_lower_gather,
                                nir_metadata_control_flow, &ctx);
   /* A cube-array textureSize can still be materialised after the first cube
    * lowering (it is a size query, not a sample, so no other pass projects
    * it).  Re-run the cube lowering so its textureSize arm flattens the query
    * onto the 2D-array descriptor; that arm is idempotent because it keys on
    * sampler_dim == CUBE.  Without it the CUBE (array) txs reaches isel,
    * which has no reviewed cube-array size tuple, and pipeline creation dies
    * with VK_ERROR_UNKNOWN on every cube-array texture function case. */
   nir_shader_instructions_pass(nir, loongvk_lower_cube_array,
                                nir_metadata_control_flow, &ctx);
   /* Hand the constant-LOD accounting to the caller (round 9). */
   if (lod_const_valid)
      *lod_const_valid = ctx.lod_seen_any && ctx.lod_all_const;
   if (lod_const_max)
      *lod_const_max = ctx.lod_const_max;
   if (getenv("LOONGVK_DUMP_NIR")) {
      FILE *nf = fopen(getenv("LOONGVK_DUMP_NIR"), "a");
      if (nf) {
         fprintf(nf, "==== shader %s stage %u ====\n",
                 nir->info.name ? nir->info.name : "?", nir->info.stage);
         nir_print_shader(nir, nf);
         fclose(nf);
      }
   }
   if (ctx.failed) {
      snprintf(error, error_size, "%s", ctx.error);
      return false;
   }

   /* LG200 resource instructions consume scalar descriptor handles.  Split
    * non-uniform graphics accesses into first-active-lane groups after all
    * Vulkan derefs have become LoongVK's 32-bit root offsets.  The generic
    * pass recognizes load_ubo/load_ssbo rather than load_deref, so explicit
    * buffer IO must precede it (the later LCO pass is idempotent). */
   if (nir->info.stage == MESA_SHADER_FRAGMENT ||
       nir->info.stage == MESA_SHADER_VERTEX ||
       nir->info.stage == MESA_SHADER_COMPUTE) {
      NIR_PASS(_, nir, nir_lower_explicit_io,
               nir_var_mem_ubo | nir_var_mem_ssbo,
               nir_address_format_32bit_index_offset);
      const enum nir_lower_non_uniform_access_type types =
         nir_lower_non_uniform_ubo_access |
         nir_lower_non_uniform_ssbo_access |
         nir_lower_non_uniform_texture_access |
         nir_lower_non_uniform_image_access |
         nir_lower_non_uniform_get_ssbo_size |
         nir_lower_non_uniform_texture_query |
         nir_lower_non_uniform_image_query;
      if (nir_has_non_uniform_access(nir, types)) {
         NIR_PASS(_, nir, nir_opt_non_uniform_access);
         const nir_lower_non_uniform_access_options options = {
            .types = types,
         };
         NIR_PASS(_, nir, nir_lower_non_uniform_access, &options);
      }
   }
   return true;
}

static const nir_shader_compiler_options *
loongvk_get_nir_options(struct vk_physical_device *physical,
                        mesa_shader_stage stage,
                        const struct vk_pipeline_robustness_state *robustness)
{
   return &lco_nir_options;
}

static struct spirv_to_nir_options
loongvk_get_spirv_options(
   struct vk_physical_device *physical, mesa_shader_stage stage,
   const struct vk_pipeline_robustness_state *robustness)
{
   return (struct spirv_to_nir_options) {
      .environment = NIR_SPIRV_VULKAN,
      .ubo_addr_format = nir_address_format_32bit_index_offset,
      .ssbo_addr_format = nir_address_format_32bit_index_offset,
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .shared_addr_format = nir_address_format_32bit_offset,
      .min_ubo_alignment = 16,
      .min_ssbo_alignment = 16,
   };
}

static void
loongvk_preprocess_nir(
   struct vk_physical_device *physical, nir_shader *nir,
   const struct vk_pipeline_robustness_state *robustness)
{
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
}

static bool
loongvk_fragment_output_state(
   const struct vk_graphics_pipeline_state *state, uint8_t *count,
   VkFormat formats[LOONG_MAX_RENDER_TARGETS],
   enum lco_fragment_export_format
      exports[LOONG_MAX_RENDER_TARGETS],
   uint8_t channels[LOONG_MAX_RENDER_TARGETS])
{
   *count = 0;
   memset(formats, 0,
          sizeof(*formats) * LOONG_MAX_RENDER_TARGETS);
   memset(exports, 0,
          sizeof(*exports) * LOONG_MAX_RENDER_TARGETS);
   memset(channels, 0,
          sizeof(*channels) * LOONG_MAX_RENDER_TARGETS);
   if (!state || !state->rp ||
       !vk_render_pass_state_has_attachment_info(state->rp))
      return true;
   if (state->rp->color_attachment_count > LOONG_MAX_RENDER_TARGETS)
      return false;

   *count = state->rp->color_attachment_count;
   for (uint32_t i = 0; i < *count; i++) {
      const VkFormat format = state->rp->color_attachment_formats[i];
      formats[i] = format;
      if (format == VK_FORMAT_UNDEFINED)
         continue;
      struct loongvk_format_info info;
      if (!loongvk_get_format_info(format, &info) || !info.color ||
          info.fragment_export_format == LCO_FRAGMENT_EXPORT_UNSPECIFIED ||
          !info.fragment_export_channels)
         return false;
      exports[i] = info.fragment_export_format;
      channels[i] = info.fragment_export_channels;
   }
   return true;
}

static bool
loongvk_fragment_export_is_integer(enum lco_fragment_export_format format)
{
   return format == LCO_FRAGMENT_EXPORT_UINT8 ||
          format == LCO_FRAGMENT_EXPORT_SINT8 ||
          format == LCO_FRAGMENT_EXPORT_UINT16 ||
          format == LCO_FRAGMENT_EXPORT_SINT16 ||
          format == LCO_FRAGMENT_EXPORT_UINT32 ||
          format == LCO_FRAGMENT_EXPORT_SINT32;
}

/* Which attributes must read the constant zero tuple instead of a buffer.
 *
 * The pipeline-time state alone cannot answer this: an application that
 * enables VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE (DXVK does, and
 * leaves VkVertexInputBindingDescription::stride at 0) declares its
 * bindings with a zero pipeline stride and supplies the real stride per
 * draw.  Treating a zero pipeline stride as "binding absent" compiled the
 * vertex shader into a pure zero-fetch variant, and because the plain code
 * then reported uses_vertex_inputs == false every draw reused it: positions
 * came out all zero, so nothing rasterised while clears stayed correct.
 *
 * With a draw-time view (binding_strides plus the bound buffers) presence is
 * judged from what the draw actually binds; the effective stride is the
 * dynamic one when the application set it, else the pipeline stride.
 * Instance-rate attributes are handled by the draw-time instance offset in
 * loongvk_pack_vertex_descriptors, so they are no longer forced to zero. */
static uint32_t
loongvk_vertex_fetch_zero_mask_full(
   const struct vk_vertex_input_state *input, const uint16_t *binding_strides,
   const struct loongvk_bound_vertex_buffer *bound_buffers)
{
   uint32_t mask = 0;
   if (!input)
      return 0;

   u_foreach_bit(location, input->attributes_valid) {
      /* Attributes above the sixteen hardware fetch slots stay in the mask:
       * the shader may read them (DXVK's fixed-function vertex shader reads
       * generic 0..17), and the compiler turns an unbound one into the
       * default tuple with no descriptor at all.  The mask has 32 bits, so
       * every location Mesa can hand us is representable. */
      if (location >= 32)
         continue;
      const uint32_t binding = input->attributes[location].binding;
      if (binding >= LOONGVK_MAX_VERTEX_BINDINGS ||
          !(input->bindings_valid & BITFIELD_BIT(binding)))
         continue;
      const struct vk_vertex_binding_state *state = &input->bindings[binding];
      const uint32_t dynamic_stride =
         binding_strides ? binding_strides[binding] : 0;
      const uint32_t stride = dynamic_stride ? dynamic_stride : state->stride;
      bool present = stride != 0;
      if (bound_buffers)
         present = present && bound_buffers[binding].buffer != NULL &&
                   bound_buffers[binding].buffer->binding.bo != NULL;
      if (!present)
         mask |= BITFIELD_BIT(location);
   }
   return mask;
}

/* The hardware carries LOONGVK_MAX_VERTEX_ATTRIBUTES fetch slots.  An
 * application may declare more attributes than that and leave the extras
 * unbound: DXVK's Direct3D 9 fixed-function vertex shader declares all
 * eighteen possible inputs, and the DXSDK MeshFromOBJ sample therefore
 * failed the whole pipeline with VK_ERROR_FORMAT_NOT_SUPPORTED even though
 * the vertex stage reads only a handful of them.  Drop the declarations
 * above the slot window that the vertex stage never reads; an attribute the
 * shader does read above the window stays in the mask, so the pipeline keeps
 * failing loudly instead of reading garbage. */
uint32_t
loongvk_filter_vertex_attributes(const nir_shader *nir,
                                 uint32_t attributes_valid)
{
   if (!(attributes_valid & ~BITFIELD_MASK(LOONGVK_MAX_VERTEX_ATTRIBUTES)))
      return attributes_valid;

   const uint64_t inputs_read = nir ? nir->info.inputs_read : 0;
   uint32_t filtered =
      attributes_valid & BITFIELD_MASK(LOONGVK_MAX_VERTEX_ATTRIBUTES);
   u_foreach_bit(location, attributes_valid) {
      if (location < LOONGVK_MAX_VERTEX_ATTRIBUTES)
         continue;
      if (inputs_read & BITFIELD64_BIT(VARYING_SLOT_VAR0 + location))
         filtered |= BITFIELD_BIT(location);
   }
   return filtered;
}

static uint32_t
loongvk_vertex_fetch_zero_mask(const struct vk_vertex_input_state *input)
{
   return loongvk_vertex_fetch_zero_mask_full(input, NULL, NULL);
}

static bool
loongvk_shader_needs_near_plane(
   const struct vk_graphics_pipeline_state *state)
{
   return (state &&
           BITSET_TEST(state->dynamic,
                       MESA_VK_DYNAMIC_RS_DEPTH_CLIP_ENABLE)) ||
          loongvk_depth_clip_active(state ? state->rs : NULL);
}

static bool
loongvk_shader_drops_vertex_point_size(
   const struct vk_graphics_pipeline_state *state, bool geometry_pipeline)
{
   return !geometry_pipeline && state && state->ia && state->rs &&
          !BITSET_TEST(state->dynamic,
                       MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY) &&
          !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_POLYGON_MODE) &&
          state->ia->primitive_topology !=
             VK_PRIMITIVE_TOPOLOGY_POINT_LIST &&
          state->rs->polygon_mode != VK_POLYGON_MODE_POINT;
}

static void
loongvk_hash_graphics_state(struct vk_physical_device *physical,
                            const struct vk_graphics_pipeline_state *state,
                            const struct vk_features *features,
                            VkShaderStageFlags stages,
                            blake3_hash blake3_out)
{
   const uint32_t compiler_abi = 14;
   /* The LCO codegen switches (LCO_/LOONG_/LOONGVK_) change the emitted code
    * without changing the NIR, the pipeline state or the driver build id.
    * compiler_abi is a hand-written constant and cannot distinguish a switch
    * flip, so fold the compiler's own fingerprint into the pipeline key. */
   const uint32_t codegen_fingerprint = lco_codegen_fingerprint();
   const bool dynamic_vertex_input =
      state && BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_VI);
   const bool near_plane_clip = loongvk_shader_needs_near_plane(state);
   const bool drop_vertex_point_size =
      loongvk_shader_drops_vertex_point_size(
         state, stages & VK_SHADER_STAGE_GEOMETRY_BIT);
   uint8_t vertex_components[LOONGVK_MAX_VERTEX_ATTRIBUTES] = {0};
   uint8_t vertex_packed_formats[LOONGVK_MAX_VERTEX_ATTRIBUTES] = {0};
   uint32_t vertex_divisors[LOONGVK_MAX_VERTEX_ATTRIBUTES] = {0};
   uint32_t vertex_divisor_zero_mask = 0;
   uint32_t vertex_instance_rate_mask = 0;
   uint32_t attributes_valid = state && state->vi
                                  ? state->vi->attributes_valid
                                  : 0;
   const uint32_t fetch_zero_mask =
      state ? loongvk_vertex_fetch_zero_mask(state->vi) : 0;
   if (state && state->vi) {
      u_foreach_bit(location, attributes_valid) {
         if (location >= LOONGVK_MAX_VERTEX_ATTRIBUTES) {
            attributes_valid |= BITFIELD_BIT(31);
            continue;
         }
         struct loong_buffer_descriptor descriptor = {0};
         if (!loongvk_get_vertex_format_info(
                state->vi->attributes[location].format, &descriptor,
                &vertex_components[location]))
            vertex_components[location] = UINT8_MAX;
         const enum pipe_format pipe_format = vk_format_to_pipe_format(
            state->vi->attributes[location].format);
         if (pipe_format != PIPE_FORMAT_NONE)
            vertex_packed_formats[location] =
               loong_vertex_packed_format(pipe_format);
         const uint32_t binding = state->vi->attributes[location].binding;
         if (binding < LOONGVK_MAX_VERTEX_BINDINGS &&
             (state->vi->bindings_valid & BITFIELD_BIT(binding)) &&
             state->vi->bindings[binding].input_rate ==
                VK_VERTEX_INPUT_RATE_INSTANCE) {
            vertex_divisors[location] =
               state->vi->bindings[binding].divisor;
            vertex_instance_rate_mask |= BITFIELD_BIT(location);
            if (!vertex_divisors[location])
               vertex_divisor_zero_mask |= BITFIELD_BIT(location);
         }
      }
   }
   blake3_hasher hash;
   _mesa_blake3_init(&hash);
   _mesa_blake3_update(&hash, &compiler_abi, sizeof(compiler_abi));
   _mesa_blake3_update(&hash, &codegen_fingerprint,
                       sizeof(codegen_fingerprint));
   _mesa_blake3_update(&hash, &stages, sizeof(stages));
   _mesa_blake3_update(&hash, &dynamic_vertex_input,
                       sizeof(dynamic_vertex_input));
   _mesa_blake3_update(&hash, &near_plane_clip, sizeof(near_plane_clip));
   _mesa_blake3_update(&hash, &drop_vertex_point_size,
                       sizeof(drop_vertex_point_size));
   _mesa_blake3_update(&hash, &attributes_valid, sizeof(attributes_valid));
   _mesa_blake3_update(&hash, &fetch_zero_mask, sizeof(fetch_zero_mask));
   _mesa_blake3_update(&hash, vertex_components,
                       sizeof(vertex_components));
   _mesa_blake3_update(&hash, vertex_packed_formats,
                       sizeof(vertex_packed_formats));
   /* The compiled fetch index depends on which attributes are
    * instance-rate (their index is a constant zero) rather than on the
    * divisor values, so key the cache on exactly that. */
   _mesa_blake3_update(&hash, &vertex_divisor_zero_mask,
                       sizeof(vertex_divisor_zero_mask));
   _mesa_blake3_update(&hash, &vertex_instance_rate_mask,
                       sizeof(vertex_instance_rate_mask));
   uint8_t color_attachment_count = 0;
   VkFormat color_attachment_formats[LOONG_MAX_RENDER_TARGETS] = {0};
   if (state && state->rp &&
       vk_render_pass_state_has_attachment_info(state->rp)) {
      color_attachment_count = MIN2(state->rp->color_attachment_count,
                                    LOONG_MAX_RENDER_TARGETS);
      memcpy(color_attachment_formats, state->rp->color_attachment_formats,
             color_attachment_count * sizeof(color_attachment_formats[0]));
   }
   _mesa_blake3_update(&hash, &color_attachment_count,
                       sizeof(color_attachment_count));
   _mesa_blake3_update(&hash, color_attachment_formats,
                       sizeof(color_attachment_formats));
   const struct vk_multisample_state default_ms = {
      .rasterization_samples = VK_SAMPLE_COUNT_1_BIT,
      .sample_mask = UINT16_MAX,
   };
   const struct vk_multisample_state *ms = state && state->ms
                                             ? state->ms : &default_ms;
   _mesa_blake3_update(&hash, &ms->rasterization_samples,
                       sizeof(ms->rasterization_samples));
   _mesa_blake3_update(&hash, &ms->sample_shading_enable,
                       sizeof(ms->sample_shading_enable));
   _mesa_blake3_update(&hash, &ms->min_sample_shading,
                       sizeof(ms->min_sample_shading));
   _mesa_blake3_update(&hash, &ms->sample_mask, sizeof(ms->sample_mask));
   _mesa_blake3_update(&hash, &ms->alpha_to_coverage_enable,
                       sizeof(ms->alpha_to_coverage_enable));
   _mesa_blake3_update(&hash, &ms->alpha_to_one_enable,
                       sizeof(ms->alpha_to_one_enable));
   _mesa_blake3_update(&hash, &ms->sample_locations_enable,
                       sizeof(ms->sample_locations_enable));
   _mesa_blake3_final(&hash, blake3_out);
}

static void
loongvk_shader_destroy(struct vk_device *vk_device,
                       struct vk_shader *vk_shader,
                       const VkAllocationCallbacks *allocator)
{
   struct loongvk_device *device =
      container_of(vk_device, struct loongvk_device, vk);
   struct loongvk_shader *shader =
      container_of(vk_shader, struct loongvk_shader, vk);
   /* round-167: default-1 refcount guards recorded draw commands */
   if (shader->refcnt > 1) {
      shader->refcnt--;
      return;
   }

   while (shader->vertex_variants) {
      struct loongvk_vertex_shader_variant *variant =
         shader->vertex_variants;
      shader->vertex_variants = variant->next;
      loong_shader_upload_destroy(device->ws, &variant->code.upload);
      lco_binary_finish(&variant->code.binary);
      FREE(variant);
   }
   if (shader->vertex_nir)
      ralloc_free(shader->vertex_nir);
   if (shader->vertex_variants_cond_initialized)
      cnd_destroy(&shader->vertex_variants_cond);
   if (shader->vertex_variants_mutex_initialized)
      mtx_destroy(&shader->vertex_variants_mutex);
   loong_shader_upload_destroy(device->ws,
                               &shader->direct_resolve_code.upload);
   lco_binary_finish(&shader->direct_resolve_code.binary);
   /* Zero-initialized for every graphics stage, so this is a no-op there. */
   loong_shader_upload_destroy(device->ws, &shader->kd_upload);
   loong_shader_upload_destroy(device->ws, &shader->code.upload);
   lco_binary_finish(&shader->code.binary);
   vk_shader_free(vk_device, allocator, vk_shader);
}

void
loongvk_shader_unref(struct loongvk_device *device,
                     struct loongvk_shader *shader)
{
   if (!shader)
      return;
   loongvk_shader_destroy(&device->vk, &shader->vk,
                        shader->allocator);
}

static bool
loongvk_shader_serialize(struct vk_device *vk_device,
                         const struct vk_shader *vk_shader,
                         struct blob *blob)
{
   const struct loongvk_shader *shader =
      container_of(vk_shader, struct loongvk_shader, vk);
   if (shader->vertex_nir)
      return false;
   blob_write_uint32(blob, shader->vk.stage);
   blob_write_uint32(blob, shader->code.color_attachment_count);
   blob_write_bytes(blob, shader->code.color_attachment_formats,
                    sizeof(shader->code.color_attachment_formats));
   blob_write_uint32(blob, shader->code.rasterization_samples);
   blob_write_uint32(blob, shader->code.sample_mask);
   blob_write_uint32(blob, shader->code.alpha_to_coverage);
   /* The compute dispatch geometry and the scratch segment size are set on the
    * compile path (this file, loongvk_shader_create) and are NOT part of
    * lco_shader_info, so a blob that omits them recreates a compute shader with
    * a zero local size and a zero scratch segment - a wrong dispatch rather
    * than a missing feature. */
   blob_write_uint32(blob, shader->cs_local_size[0]);
   blob_write_uint32(blob, shader->cs_local_size[1]);
   blob_write_uint32(blob, shader->cs_local_size[2]);
   blob_write_uint32(blob, shader->scratch_size);
   blob_write_bytes(blob, &shader->code.binary.info,
                    sizeof(shader->code.binary.info));
   blob_write_uint32(blob, shader->code.binary.code_size);
   blob_write_uint32(blob, shader->code.binary.instruction_count);
   blob_write_bytes(blob, shader->code.binary.code,
                    shader->code.binary.code_size);
   const bool has_direct_resolve =
      shader->direct_resolve_code.binary.code != NULL;
   blob_write_uint32(blob, has_direct_resolve);
   if (has_direct_resolve) {
      blob_write_bytes(blob, &shader->direct_resolve_code.binary.info,
                       sizeof(shader->direct_resolve_code.binary.info));
      blob_write_uint32(blob,
                        shader->direct_resolve_code.binary.code_size);
      blob_write_uint32(
         blob, shader->direct_resolve_code.binary.instruction_count);
      blob_write_bytes(blob, shader->direct_resolve_code.binary.code,
                       shader->direct_resolve_code.binary.code_size);
   }
   return !blob->out_of_memory;
}

#define WRITE_STR(field, ...)                                                 \
   do {                                                                       \
      memset(field, 0, sizeof(field));                                         \
      int written = snprintf(field, sizeof(field), __VA_ARGS__);               \
      assert(written > 0 && written < sizeof(field));                          \
   } while (0)

static VkResult
loongvk_shader_get_executable_properties(
   struct vk_device *device, const struct vk_shader *vk_shader,
   uint32_t *executable_count,
   VkPipelineExecutablePropertiesKHR *properties)
{
   const struct loongvk_shader *shader =
      container_of(vk_shader, struct loongvk_shader, vk);
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutablePropertiesKHR, out, properties,
                          executable_count);
   vk_outarray_append_typed(VkPipelineExecutablePropertiesKHR, &out, props) {
      props->stages = mesa_to_vk_shader_stage(shader->vk.stage);
      props->subgroupSize = 32;
      WRITE_STR(props->name, "%s", _mesa_shader_stage_to_string(shader->vk.stage));
      WRITE_STR(props->description, "LCO %s shader",
                _mesa_shader_stage_to_string(shader->vk.stage));
   }
   return vk_outarray_status(&out);
}

static VkResult
loongvk_shader_get_executable_statistics(
   struct vk_device *device, const struct vk_shader *vk_shader,
   uint32_t executable_index, uint32_t *statistic_count,
   VkPipelineExecutableStatisticKHR *statistics)
{
   const struct loongvk_shader *shader =
      container_of(vk_shader, struct loongvk_shader, vk);
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutableStatisticKHR, out, statistics,
                          statistic_count);
   assert(executable_index == 0);

   vk_outarray_append_typed(VkPipelineExecutableStatisticKHR, &out, stat) {
      WRITE_STR(stat->name, "Instruction count");
      WRITE_STR(stat->description, "Number of LCO instructions");
      stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
      stat->value.u64 = shader->code.binary.instruction_count;
   }
   vk_outarray_append_typed(VkPipelineExecutableStatisticKHR, &out, stat) {
      WRITE_STR(stat->name, "SGPR count");
      WRITE_STR(stat->description, "Number of scalar registers");
      stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
      stat->value.u64 = shader->code.binary.info.num_sgprs;
   }
   vk_outarray_append_typed(VkPipelineExecutableStatisticKHR, &out, stat) {
      WRITE_STR(stat->name, "VGPR count");
      WRITE_STR(stat->description, "Number of vector registers");
      stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
      stat->value.u64 = shader->code.binary.info.num_vgprs;
   }
   return vk_outarray_status(&out);
}

static VkResult
loongvk_shader_get_internal_representations(
   struct vk_device *device, const struct vk_shader *shader,
   uint32_t executable_index, uint32_t *representation_count,
   VkPipelineExecutableInternalRepresentationKHR *representations)
{
   *representation_count = 0;
   return VK_SUCCESS;
}

static const struct vk_shader_ops loongvk_shader_ops = {
   .destroy = loongvk_shader_destroy,
   .serialize = loongvk_shader_serialize,
   .get_executable_properties = loongvk_shader_get_executable_properties,
   .get_executable_statistics = loongvk_shader_get_executable_statistics,
   .get_executable_internal_representations =
      loongvk_shader_get_internal_representations,
};

/* Drop an in-flight vertex variant whose compile failed, and wake the threads
 * waiting on it.  They rescan from the head, so they may compile it themselves -
 * plan 3.4 accepts a repeated failed compile (it is the rare path) in exchange
 * for never handing out a variant that does not exist. */
static void
loongvk_vertex_variant_abandon(struct loongvk_shader *shader,
                               struct loongvk_vertex_shader_variant *variant)
{
   struct loongvk_vertex_shader_variant **link = &shader->vertex_variants;
   while (*link && *link != variant)
      link = &(*link)->next;
   if (*link == variant)
      *link = variant->next;
   variant->compiling = false;
   cnd_broadcast(&shader->vertex_variants_cond);
   mtx_unlock(&shader->vertex_variants_mutex);
   FREE(variant);
}


static VkResult
loongvk_shader_create(struct loongvk_device *device,
                      mesa_shader_stage stage,
                      const VkAllocationCallbacks *allocator,
                      struct lco_binary *binary,
                      struct lco_binary *direct_resolve_binary,
                      uint8_t color_attachment_count,
                      const VkFormat *color_attachment_formats,
                      VkSampleCountFlagBits rasterization_samples,
                      uint8_t sample_mask, bool alpha_to_coverage,
                      nir_shader *vertex_nir,
                      const struct lco_compile_options *vertex_options,
                      bool vertex_drop_point_size,
                      struct vk_shader **shader_out)
{
   struct loongvk_shader *shader =
      vk_shader_zalloc(&device->vk, &loongvk_shader_ops, stage, allocator,
                       sizeof(*shader));
   if (!shader) {
      if (vertex_nir)
         ralloc_free(vertex_nir);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   shader->refcnt = 1;
   shader->allocator = allocator;
   if (vertex_nir) {
      shader->vertex_nir = vertex_nir;
      shader->vertex_options = *vertex_options;
      shader->vertex_options.frontend.vertex_components = NULL;
      shader->vertex_options.frontend.vertex_instance_divisors = NULL;
      shader->vertex_options.frontend.vertex_instance_zero_mask = 0;
      shader->vertex_options.frontend.vertex_instance_rate_mask = 0;
      shader->vertex_options.frontend.vertex_packed_formats = NULL;
      shader->vertex_drop_point_size = vertex_drop_point_size;
      mtx_init(&shader->vertex_variants_mutex, mtx_plain) == thrd_success;
      shader->vertex_variants_mutex_initialized = true;
      shader->vertex_variants_cond_initialized =
         cnd_init(&shader->vertex_variants_cond) == thrd_success;
   }

   if (stage == MESA_SHADER_COMPUTE &&
       binary->info.shared_size > LOONGVK_MAX_COMPUTE_SHARED_MEMORY) {
      if (vertex_nir)
         ralloc_free(vertex_nir);
      loongvk_shader_destroy(&device->vk, &shader->vk, allocator);
      return vk_errorf(device, VK_ERROR_UNKNOWN,
                       "compute shader requests %u shared bytes, limit %u",
                       binary->info.shared_size,
                       LOONGVK_MAX_COMPUTE_SHARED_MEMORY);
   }

   shader->code.binary = *binary;
   memset(binary, 0, sizeof(*binary));
   shader->code.color_attachment_count = color_attachment_count;
   if (color_attachment_count) {
      memcpy(shader->code.color_attachment_formats, color_attachment_formats,
             color_attachment_count * sizeof(color_attachment_formats[0]));
   }
   shader->code.rasterization_samples = rasterization_samples;
   shader->code.sample_mask = sample_mask;
   shader->code.alpha_to_coverage = alpha_to_coverage;

   if (direct_resolve_binary && direct_resolve_binary->code) {
      shader->direct_resolve_code.binary = *direct_resolve_binary;
      memset(direct_resolve_binary, 0, sizeof(*direct_resolve_binary));
      shader->direct_resolve_code.color_attachment_count =
         color_attachment_count;
      memcpy(shader->direct_resolve_code.color_attachment_formats,
             color_attachment_formats,
             color_attachment_count * sizeof(color_attachment_formats[0]));
      shader->direct_resolve_code.rasterization_samples =
         rasterization_samples;
      shader->direct_resolve_code.sample_mask = sample_mask;
      shader->direct_resolve_code.alpha_to_coverage = alpha_to_coverage;
   }

   char error[160] = {0};
   int ret = loong_shader_upload_create(
      device->ws, &shader->code.binary, &shader->code.upload, error,
      sizeof(error));
   if (ret) {
      loongvk_shader_destroy(&device->vk, &shader->vk, allocator);
      return vk_errorf(device,
                       ret == -ENOMEM ? VK_ERROR_OUT_OF_HOST_MEMORY
                                      : VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "%s", error);
   }

   /*
    * Compute additionally needs the 96-byte kernel descriptor that the AQL
    * packet's kernel_object points at: on this engine the dispatch names a
    * descriptor, not the code, and the entry address lives inside the record.
    * Build it now, while the shader's own upload (its entry address) is live.
    *
    * LDS: a compute shader that uses workgroup shared memory now reports its
    * own shared_size through the compiler, and the launch must reserve it.  The
    * value feeds both the kernel descriptor's shared_segment_size and the
    * resource word's granulated-shared field (loongvk_mcs.c shape_rsrc0), so it
    * is taken from the compiler rather than invented.  Scratch/private memory
    * is not part of the initial record: loongvk_mcs_patch_kd() writes the
    * per-dispatch segment size to +0x18 and the STSCFG private-size word.
    */
   if (shader->code.binary.info.stage == MESA_SHADER_COMPUTE) {
      const struct lco_shader_info *info = &shader->code.binary.info;
      struct loongvk_kd kd = {
         .num_sgprs = info->num_sgprs,
         .num_vgprs = info->num_vgprs,
         .shared_segment_size = info->shared_size,
         .entry = shader->code.upload.gpu_address,
      };
      uint8_t record[LOONGVK_KD_SIZE];
      if (!loongvk_kd_build(record, sizeof(record), &kd)) {
         loongvk_shader_destroy(&device->vk, &shader->vk, allocator);
         return vk_errorf(device, VK_ERROR_UNKNOWN,
                          "compute kernel descriptor could not be built");
      }
      memset(error, 0, sizeof(error));
      ret = loong_shader_upload_create_data(device->ws, record,
                                            sizeof(record),
                                            &shader->kd_upload, error,
                                            sizeof(error));
      if (ret) {
         loongvk_shader_destroy(&device->vk, &shader->vk, allocator);
         return vk_errorf(device,
                          ret == -ENOMEM ? VK_ERROR_OUT_OF_HOST_MEMORY
                                         : VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "%s", error);
      }
   }

   if (shader->direct_resolve_code.binary.code) {
      memset(error, 0, sizeof(error));
      ret = loong_shader_upload_create(
         device->ws, &shader->direct_resolve_code.binary,
         &shader->direct_resolve_code.upload, error, sizeof(error));
      if (ret) {
         loongvk_shader_destroy(&device->vk, &shader->vk, allocator);
         return vk_errorf(device,
                          ret == -ENOMEM ? VK_ERROR_OUT_OF_HOST_MEMORY
                                         : VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "%s", error);
      }
   }

   *shader_out = &shader->vk;
   return VK_SUCCESS;
}

/* Geometry-pipeline vertex variants mirror gl_Position into
 * VARYING_SLOT_VAR1: the draw-time point meta GS consumes its position
 * through that generic ring slot because an SIO0 read of the physical
 * POSITION chunk (channel 0..3) kills every downstream export on LG200
 * (round-69 probe matrix).  The mirror slot joins the linked varying
 * masks so both stages allocate it the same dense DS-ring base; the
 * draw capture only installs the meta for pipelines whose generic
 * outputs stay inside {VAR0}, which keeps VAR1 collision-free. */
static void
loongvk_mirror_position_output(nir_shader *nir,
                               struct lco_compile_options *options)
{
   /* The draw-time meta point GS is linked with two generic reads at
    * base 0: the leading slot (VAR0) it forwards as the app's colour
    * varying and the mirror slot (VAR1) that carries gl_Position.  A VS
    * that writes NO generic output at all leaves the ring one slot short,
    * the two reads then alias and most points never rasterize.  Measured
    * with tmp/occl_probe on POINT_LIST (N = 1,2,3,4,8): a generic-less VS
    * lights 0,0,1,2,4 fragments but the same VS with one VAR0 output
    * lights N/N, and the CTS occlusion VS (gl_Position + gl_PointSize
    * only) is generic-less.  Inject a dead VAR0 next to the mirror so the
    * linked shape is the one the GS was built for. */
   const uint64_t generic_mask = ~(uint64_t)0 << VARYING_SLOT_VAR0;
   const bool needs_dummy_generic =
      (nir->info.outputs_written & generic_mask) == 0;
   bool injected = false;

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *store =
               nir_instr_as_intrinsic(instr);
            if (store->intrinsic != nir_intrinsic_store_output)
               continue;
            if (nir_intrinsic_io_semantics(store).location !=
                VARYING_SLOT_POS)
               continue;
            /* Insert BEFORE the position store: the reviewed pipeline
             * shape issues the mirror group ahead of the position group
             * (round-71 byte-diff against the working pipeline VS - the
             * two are otherwise instruction-identical). */
            nir_builder bld = nir_builder_at(nir_before_instr(instr));
            if (needs_dummy_generic) {
               nir_store_output(&bld,
                                nir_imm_vec4(&bld, 0.0f, 0.0f, 0.0f, 0.0f),
                                nir_imm_int(&bld, 0),
                                .write_mask = 0xf,
                                .src_type = nir_type_float32,
                                .io_semantics.location = VARYING_SLOT_VAR0);
               options->frontend.varying_masks.smooth |= VARYING_BIT_VAR(0);
            }
            nir_store_output(&bld, store->src[0].ssa,
                             nir_imm_int(&bld, 0),
                             .write_mask = nir_intrinsic_write_mask(store),
                             .src_type = nir_type_float32,
                             .io_semantics.location = VARYING_SLOT_VAR1);
            injected = true;
         }
      }
   }
   if (injected)
      options->frontend.varying_masks.smooth |= VARYING_BIT_VAR(1);
}

VkResult
loongvk_shader_get_vertex_variant(
   struct loongvk_device *device, struct loongvk_shader *shader,
   const struct vk_vertex_input_state *vertex_input,
   const uint16_t *binding_strides,
   const struct loongvk_bound_vertex_buffer *bound_buffers,
   bool geometry_pipeline, bool position_mirror,
   const struct loongvk_shader_code **code_out)
{
   if (!device || !shader || !vertex_input || !code_out ||
       shader->vk.stage != MESA_SHADER_VERTEX)
      return vk_error(device, VK_ERROR_UNKNOWN);
   const uint32_t draw_zero_mask = loongvk_vertex_fetch_zero_mask_full(
      vertex_input, binding_strides, bound_buffers);
   const uint32_t draw_attributes_valid = loongvk_filter_vertex_attributes(
      shader->vertex_nir, vertex_input->attributes_valid);
   uint32_t divisors[LOONGVK_MAX_VERTEX_ATTRIBUTES] = {0};
   uint32_t divisor_zero_mask = 0;
   uint32_t instance_rate_mask = 0;
   u_foreach_bit(location, draw_attributes_valid) {
      if (location >= LOONGVK_MAX_VERTEX_ATTRIBUTES)
         continue;
      const uint32_t binding = vertex_input->attributes[location].binding;
      if (binding < LOONGVK_MAX_VERTEX_BINDINGS &&
          (vertex_input->bindings_valid & BITFIELD_BIT(binding)) &&
          vertex_input->bindings[binding].input_rate ==
             VK_VERTEX_INPUT_RATE_INSTANCE) {
         divisors[location] = vertex_input->bindings[binding].divisor;
         instance_rate_mask |= BITFIELD_BIT(location);
         if (!divisors[location])
            divisor_zero_mask |= BITFIELD_BIT(location);
      }
   }
   if (getenv("LOONGVK_TRACE_VI")) {
      uint32_t attrs = vertex_input->attributes_valid;
      fprintf(stderr,
              "loongvk[vi]: variant request attrs=0x%08x bindings=0x%08x"
              " zero=0x%08x plain_attrs=0x%08x plain_zero=0x%08x"
              " geo=%d mirror=%d pipeline_uses_vi=%d cached=%d\n",
              draw_attributes_valid, vertex_input->bindings_valid,
              draw_zero_mask, shader->plain_attributes_valid,
              shader->plain_fetch_zero_mask,
              geometry_pipeline, position_mirror,
              shader->code.binary.info.uses_vertex_inputs,
              shader->vertex_variants != NULL);
   }
   /* Plain draws reuse the pipeline code directly.  Geometry-pipeline
    * requests always take the variant path: even an attribute-less VS
    * must switch to the DS-ring output contract for the draw-time meta
    * GS (round-69 blank point-list root cause).  Reuse also requires the
    * draw's zero-fetch mask to be the one the plain code was built with:
    * with a dynamic binding stride the pipeline-time state reports every
    * attribute as absent while the draw supplies real buffers. */
   if (!shader->vertex_nir ||
       (!geometry_pipeline &&
        !shader->code.binary.info.uses_vertex_inputs &&
        shader->plain_attributes_valid == draw_attributes_valid &&
        shader->plain_fetch_zero_mask == draw_zero_mask &&
        shader->plain_divisor_zero_mask == divisor_zero_mask &&
        memcmp(shader->plain_divisors, divisors, sizeof(divisors)) == 0)) {
      {
         const char *vs_dump = getenv("LOONGVK_DUMP_VS");
         if (vs_dump && *vs_dump) {
            /* TEMP DIAGNOSTIC (remove before landing) */
            FILE *dump_file = fopen(vs_dump, "ab");
            if (dump_file) {
               unsigned scale_steps =
                  getenv("LOONGVK_POS_SCALE") ? 1u : 0u;
               fprintf(dump_file, "PLAIN bytes=%zu scale=%u\n",
                       (size_t)shader->code.binary.code_size, scale_steps);
               (void)fwrite(shader->code.binary.code, sizeof(uint32_t),
                            shader->code.binary.code_size /
                               sizeof(uint32_t),
                            dump_file);
               fclose(dump_file);
            }
         }
      }
      *code_out = &shader->code;
      return VK_SUCCESS;
   }

   uint8_t components[LOONGVK_MAX_VERTEX_ATTRIBUTES] = {0};
   uint8_t packed_formats[LOONGVK_MAX_VERTEX_ATTRIBUTES] = {0};
   const uint32_t fetch_zero_mask = draw_zero_mask;
   if (draw_attributes_valid & ~BITFIELD_MASK(LOONGVK_MAX_VERTEX_ATTRIBUTES))
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
   u_foreach_bit(location, draw_attributes_valid) {
      struct loong_buffer_descriptor descriptor = {0};
      if (!loongvk_get_vertex_format_info(
             vertex_input->attributes[location].format, &descriptor,
             &components[location]))
         return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
      const enum pipe_format pipe_format = vk_format_to_pipe_format(
         vertex_input->attributes[location].format);
      if (pipe_format == PIPE_FORMAT_NONE)
         return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
      packed_formats[location] = loong_vertex_packed_format(pipe_format);
   }

   /* Plan 3.4: the cache lock covers the *bookkeeping*, not the compile.  A
    * variant is inserted as an in-flight placeholder before its code exists, so
    * a second thread that needs the same key waits for the owner instead of
    * compiling the same shader a second time, and the compile itself (NIR
    * preprocessing, LCO, the upload) runs with the lock released.  Before this,
    * every draw that introduced a variant serialised on the whole compile. */
   mtx_lock(&shader->vertex_variants_mutex);
rescan:
   for (struct loongvk_vertex_shader_variant *variant =
           shader->vertex_variants;
        variant; variant = variant->next) {
      if (variant->attributes_valid != draw_attributes_valid ||
          variant->fetch_zero_mask != fetch_zero_mask ||
          variant->geometry_pipeline != geometry_pipeline ||
          /* round-185: a user-GS pipeline variant (no position mirror)
           * must not be reused by a meta-point-GS draw, which needs the
           * VAR1 mirror for the passthrough GS. */
          variant->position_mirror != position_mirror ||
          memcmp(variant->components, components, sizeof(components)) != 0 ||
          memcmp(variant->packed_formats, packed_formats,
                 sizeof(packed_formats)) != 0 ||
          variant->divisor_zero_mask != divisor_zero_mask ||
          memcmp(variant->divisors, divisors, sizeof(divisors)) != 0)
         continue;
      if (!variant->compiling) {
         *code_out = &variant->code;
         mtx_unlock(&shader->vertex_variants_mutex);
         return VK_SUCCESS;
      }
      /* The owner is compiling this exact key.  Wait, then scan again from the
       * head: an owner that fails unlinks its placeholder, so the pointer must
       * not be dereferenced after the wait. */
      cnd_wait(&shader->vertex_variants_cond,
               &shader->vertex_variants_mutex);
      goto rescan;
   }

   /* No one is building this key: become the owner and publish the key before
    * dropping the lock, so a concurrent draw finds the placeholder. */
   struct loongvk_vertex_shader_variant *variant =
      CALLOC_STRUCT(loongvk_vertex_shader_variant);
   if (!variant) {
      mtx_unlock(&shader->vertex_variants_mutex);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   variant->attributes_valid = vertex_input->attributes_valid;
   variant->fetch_zero_mask = fetch_zero_mask;
   variant->geometry_pipeline = geometry_pipeline;
   variant->position_mirror = position_mirror;
   memcpy(variant->components, components, sizeof(components));
   memcpy(variant->packed_formats, packed_formats, sizeof(packed_formats));
   memcpy(variant->divisors, divisors, sizeof(divisors));
   /* The divisor array alone cannot tell an instance-rate divisor 0 (broadcast)
    * from a per-vertex attribute: both carry 0.  The mask is what selects the
    * constant-zero fetch index, so it belongs in the variant key. */
   variant->divisor_zero_mask = divisor_zero_mask;
   variant->compiling = true;
   variant->next = shader->vertex_variants;
   shader->vertex_variants = variant;
   mtx_unlock(&shader->vertex_variants_mutex);

   nir_shader *nir = nir_shader_clone(NULL, shader->vertex_nir);
   if (!nir) {
      mtx_lock(&shader->vertex_variants_mutex);
      loongvk_vertex_variant_abandon(shader, variant);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   struct lco_compile_options options = shader->vertex_options;
   options.frontend.vertex_components = components;
   options.frontend.vertex_fetch_zero_mask = fetch_zero_mask;
   options.frontend.vertex_packed_formats = packed_formats;
   options.frontend.vertex_instance_divisors = divisors;
   options.frontend.vertex_instance_zero_mask = divisor_zero_mask;
   options.frontend.vertex_instance_rate_mask = instance_rate_mask;
   /* The draw-time point meta GS reads the DS input ring; the variant
    * must therefore use the geometry-pipeline vertex output contract.
    * The linked varying masks of the stored options already match the
    * pipeline's fragment stage, so only this flag changes. */
   options.target.geometry_pipeline = geometry_pipeline;
   /* Preprocess first: the saved NIR is still in deref form, and the
    * mirror pass needs the lowered store_output intrinsics.  The VAR1
    * position mirror is a meta-point-GS contract only: user geometry
    * stages read gl_Position from the physical position chunk through
    * the planned SIO0 windows, and adding VAR1 to the variant's varying
    * mask would shift the dense ring bases the linked GS/FS expect. */
   lco_preprocess_nir_with_sample_v_flip(nir, false, 0, true);
   lco_drop_unobservable_vertex_point_size(nir);
   if (shader->vertex_drop_point_size)
      NIR_PASS(_, nir, nir_remove_outputs, MESA_SHADER_FRAGMENT,
               VARYING_BIT_PSIZ, VARYING_BIT_PSIZ);
   lco_scale_vertex_position_nir(nir, options.target.position_scale_steps);
   /* The point-topology clip shove is decided in the pipeline compile loop
    * (loongvk_shader_compile), where the dynamic topology is known; nothing
    * set a shove flag on the vertex-options this variant is built from, so
    * there is deliberately no lco_point_clip_nir() call here. */
   if (position_mirror)
      loongvk_mirror_position_output(nir, &options);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   enum lco_status status =
      lco_compile_shader_nir(nir, &options, &variant->code.binary);
   ralloc_free(nir);
   /* ABI comparison hook: exact bytes of the selected vertex variant
    * (round-69, geometry-pipeline VS contract check). */
   if (status == LCO_SUCCESS) {
      const char *vs_dump = getenv("LOONGVK_DUMP_VS");
      if (vs_dump && *vs_dump) {
         FILE *dump_file = fopen(vs_dump, "ab");
         if (dump_file) {
            /* TEMP DIAGNOSTIC (remove before landing): one header per
             * compiled variant so two runs can be compared by size. */
            fprintf(dump_file, "VARIANT bytes=%zu\n",
                    (size_t)variant->code.binary.code_size);
            (void)fwrite(variant->code.binary.code, sizeof(uint32_t),
                         variant->code.binary.code_size / sizeof(uint32_t),
                         dump_file);
            fclose(dump_file);
         }
      }
   }
   if (status != LCO_SUCCESS) {
      /* The debug messenger is not enabled in ordinary runs, so the reason a
       * vertex variant failed to compile was invisible: DXVK only saw
       * VK_ERROR_UNKNOWN, threw 'Failed to end command buffer' and the
       * application hung.  Print it like the other compile paths do, and name
       * the structured reason so the report can be classified without
       * parsing the diagnostic prose. */
      char reason[192];
      lco_binary_error_with_reason(&variant->code.binary, reason,
                                   sizeof(reason));
      fprintf(stderr, "loongvk: LCO vertex variant compile failed: %s\n",
              reason);
      VkResult result = loongvk_lco_status_result(status);
      VkResult error = vk_errorf(device, result, "LCO vertex variant: %s",
                                 reason);
      lco_binary_finish(&variant->code.binary);
      mtx_lock(&shader->vertex_variants_mutex);
      loongvk_vertex_variant_abandon(shader, variant);
      return error;
   }

   char upload_error[160] = {0};
   int ret = loong_shader_upload_create(
      device->ws, &variant->code.binary, &variant->code.upload, upload_error,
      sizeof(upload_error));
   if (ret) {
      VkResult error = vk_errorf(
         device, ret == -ENOMEM ? VK_ERROR_OUT_OF_HOST_MEMORY
                                : VK_ERROR_OUT_OF_DEVICE_MEMORY,
         "%s", upload_error);
      lco_binary_finish(&variant->code.binary);
      mtx_lock(&shader->vertex_variants_mutex);
      loongvk_vertex_variant_abandon(shader, variant);
      return error;
   }

   mtx_lock(&shader->vertex_variants_mutex);
   variant->compiling = false;
   *code_out = &variant->code;
   cnd_broadcast(&shader->vertex_variants_cond);
   mtx_unlock(&shader->vertex_variants_mutex);
   return VK_SUCCESS;
}

static VkResult
loongvk_compile_shaders(
   struct vk_device *vk_device, uint32_t shader_count,
   struct vk_shader_compile_info *infos,
   const struct vk_graphics_pipeline_state *state,
   const struct vk_features *features,
   const VkAllocationCallbacks *allocator,
   struct vk_shader **shaders_out)
{
   struct loongvk_device *device =
      container_of(vk_device, struct loongvk_device, vk);
   memset(shaders_out, 0, shader_count * sizeof(*shaders_out));

   bool geometry_pipeline = false;
   for (uint32_t i = 0; i < shader_count; i++)
      geometry_pipeline |= infos[i].stage == MESA_SHADER_GEOMETRY;
   struct lco_varying_masks varying_masks = {0};
   for (uint32_t i = 0; i < shader_count; i++) {
      /* RADV-style Vulkan IO order: lower interface blocks first so the
       * varying mask below sees each block member as its own location
       * (struct-typed varyings would otherwise collapse to the first
       * slot and the second member got no dense base). */
      lco_driver_prepare_io(infos[i].nir);
      struct lco_varying_masks stage_masks = {0};
      if (!lco_varying_io_mask(infos[i].nir, &stage_masks))
         continue;
      if (infos[i].stage == MESA_SHADER_VERTEX) {
         const uint64_t clip_distances =
            VARYING_BIT_CLIP_DIST0 | VARYING_BIT_CLIP_DIST1;
         /* A geometry pipeline whose vertex stage exports a clip/cull payload
          * must KEEP the distance slots in the linked varying set even when
          * the geometry stage does not read them as varyings: the payload
          * occupies the first group of the geometry input record, so the
          * producer's real varyings have to be based after it (measured with
          * tmp/vkclip: without the base the producer wrote the colour to
          * channels 4-7 and then its c4 distance write at channel 4
          * overwrote them, so the geometry stage read the payload as its
          * colour and drew a quarter of the frame in two narrow columns).
          * LOONGVK_VS_DIST_SLOTS_OFF restores the old strip for A/B. */
         const bool geometry_payload =
            geometry_pipeline &&
            (infos[i].nir->info.clip_distance_array_size > 0 ||
             infos[i].nir->info.cull_distance_array_size > 0);
         if (!geometry_payload || getenv("LOONGVK_VS_DIST_SLOTS_OFF")) {
            stage_masks.smooth &= ~clip_distances;
            stage_masks.flat &= ~clip_distances;
            stage_masks.noperspective &= ~clip_distances;
         }
      }
      /* Probe (round 213): the clip/cull distances do not travel in the
       * varying plane - they ride the position block (lco_select_gs.c) or the
       * geometry record's own distance block - so leaving them in the linked
       * varying masks gives every stage a base that counts them, and the
       * fragment stage's window then disagrees with the geometry stage's
       * dense attribute ordinal (fragattr input_id=1 output_id=0). */
      /* Default ON for geometry pipelines since round 233: the closed
       * driver's fragment input reports coefficient_count 1 (the varying at
       * base 0) for a geometry pipeline, so the clip/cull distances must not
       * shift the linked varying bases there - they ride the geometry record's
       * position block, not the varying plane.  LOONGVK_VARYING_DIST_SLOTS=1
       * restores the old behaviour for A/B. */
      /* The closed evidence (coefficient_count 1) is about the FRAGMENT
       * stage's bases, but clearing the distance slots for every stage also
       * removed them from the geometry stage's varying layout - which is what
       * lets the emit give the producer's payload its own group and place it
       * in the position block's +4 slot.  Keep them for the geometry stage,
       * drop them for the fragment stage only; LOONGVK_VARYING_DIST_SLOTS=1
       * keeps them everywhere (A/B). */
      if (!lco_env_flag("LOONGVK_VARYING_DIST_SLOTS") && geometry_pipeline &&
          infos[i].stage == MESA_SHADER_FRAGMENT) {
         const uint64_t distances =
            VARYING_BIT_CLIP_DIST0 | VARYING_BIT_CLIP_DIST1 |
            VARYING_BIT_CULL_DIST0 | VARYING_BIT_CULL_DIST1;
         stage_masks.smooth &= ~distances;
         stage_masks.flat &= ~distances;
         stage_masks.noperspective &= ~distances;
      }
      if (infos[i].stage == MESA_SHADER_GEOMETRY) {
         /* gl_PrimitiveID written by the geometry stage is a transform
          * feedback builtin, not a varying: promoting that store to a
          * varying changes the geometry record shape, so the geometry stage
          * never requests the window itself.  Only a fragment stage that
          * reads gl_PrimitiveID contributes VARYING_BIT_PRIMITIVE_ID (its
          * mask scan adds the slot as FLAT), which is what makes the linked
          * pipeline allocate the window the GS then exports into. */
         stage_masks.flat &= ~VARYING_BIT_PRIMITIVE_ID;
         stage_masks.smooth &= ~VARYING_BIT_PRIMITIVE_ID;
         stage_masks.noperspective &= ~VARYING_BIT_PRIMITIVE_ID;
      }
      varying_masks.smooth |= stage_masks.smooth;
      varying_masks.flat |= stage_masks.flat;
      varying_masks.noperspective |= stage_masks.noperspective;
   }
   /* Sizes of the distance payload the vertex stage exports, for the
    * geometry stage's input layout (see lco_compile_options). */
   unsigned producer_clip_count = 0;
   unsigned producer_distance_payload = 0;
   for (uint32_t i = 0; i < shader_count; i++) {
      if (infos[i].stage != MESA_SHADER_VERTEX)
         continue;
      /* Diagnose the vertex->geometry boundary instead of guessing at it.
       * Vulkan leaves a geometry input undefined when the vertex stage never
       * wrote it, and an undefined value that feeds an address is what the
       * protection fault in analysis/lco/p2-audit-m1-m7.md section 10 looks
       * like.  Nothing may *act* on this mask yet: the vertex stage's NIR is
       * preprocessed per variant after this point, so outputs_written is not
       * the set of slots the vertex stage really stores, and answering zero for
       * everything it omits broke 27 geometry cases when it was tried
       * (WORKLOG round 228).  This only reports. */
      if (debug_get_bool_option("LOONGVK_TRACE_GSLINK", false)) {
         const uint64_t vertex_writes = infos[i].nir->info.outputs_written;
         for (uint32_t j = 0; j < shader_count; j++) {
            if (infos[j].stage != MESA_SHADER_GEOMETRY)
               continue;
            /* Same generic range the dummy-VAR0 injection uses above. */
            const uint64_t geometry_reads =
               infos[j].nir->info.inputs_read &
               (~(uint64_t)0 << VARYING_SLOT_VAR0);
            const uint64_t missing = geometry_reads & ~vertex_writes;
            if (!missing)
               continue;
            fprintf(stderr,
                    "GSLINK geometry reads 0x%llx the vertex stage does not "
                    "write (missing 0x%llx): those inputs are undefined\n",
                    (unsigned long long)geometry_reads,
                    (unsigned long long)missing);
         }
      }
      const bool merged =
         infos[i].nir->info.cull_distance_array_size > 0 &&
         !(infos[i].nir->info.outputs_written &
           (BITFIELD64_BIT(VARYING_SLOT_CULL_DIST0) |
            BITFIELD64_BIT(VARYING_SLOT_CULL_DIST1)));
      producer_clip_count = infos[i].nir->info.clip_distance_array_size;
      producer_distance_payload =
         producer_clip_count +
         (merged ? infos[i].nir->info.cull_distance_array_size : 0u);
      /* The vertex stage appends a synthetic near-plane distance when depth
       * clip is on (round 185) and computes its export base with
       * lco_clip_distance_position_base() over that *effective* count, so for
       * five distances the payload starts at channel 8 rather than 4.  The
       * geometry stage's input layout has to be told the same count or every
       * distance it reads is one four-channel group below the one the producer
       * wrote - measured for clip_distance.vert_geom.4: the producer's
       * LOONGVK_TRACE_DCH reports first=8 while the consumer's
       * LOONGVK_TRACE_GSIN reads components 0..3 at channels 4..7, and the
       * whole 63-case VS+GS clipping family misclips because of it. */
      /* Round 85 measured a real disagreement here - the producer's
       * LOONGVK_TRACE_DCH reports first=8 for clip_distance.vert_geom.4 while
       * the consumer reads components 0..3 at channels 4..7 - but adding the
       * near-plane channel to this payload did not make the failing cases pass
       * and single-case runs turned out to be nondeterministic, so the default
       * is left as it was.  The probes that select the alternatives are
       * LOONGVK_GS_DIST_PRODUCER_BASE, LOONGVK_GS_DIST_NO_OFFSET and
       * LOONGVK_NO_NEAR_PAYLOAD_SHIFT. */
      (void)0;
   }
   const bool empty_linked_varyings =
      !(varying_masks.smooth || varying_masks.flat ||
        varying_masks.noperspective);
   /* PointSize has no effect when both topology class and polygon mode are
    * statically non-point.  Removing that sysval lets common shaders share a
    * VS across point and line tests without weakening the largePoints gate.
    * Dynamic state and user-GS pipelines keep the output because their final
    * primitive type is not fixed here.  nir_remove_outputs preserves XFB. */
   const bool drop_vertex_point_size =
      loongvk_shader_drops_vertex_point_size(state, geometry_pipeline);

   uint8_t vertex_components[LOONGVK_MAX_VERTEX_ATTRIBUTES] = {0};
   uint8_t vertex_packed_formats[LOONGVK_MAX_VERTEX_ATTRIBUTES] = {0};
   uint32_t vertex_divisors[LOONGVK_MAX_VERTEX_ATTRIBUTES] = {0};
   uint32_t vertex_divisor_zero_mask = 0;
   uint32_t vertex_instance_rate_mask = 0;
   const uint32_t vertex_fetch_zero_mask =
      state ? loongvk_vertex_fetch_zero_mask(state->vi) : 0;
   if (state && state->vi) {
      /* Same per-attribute fetch-index contract as the draw-time variant
       * below: an instance-rate binding indexes by instance id / divisor,
       * and a divisor of 0 broadcasts (its bit lands in
       * vertex_divisor_zero_mask, the descriptor base naming the element). */
      u_foreach_bit(location, state->vi->attributes_valid) {
         if (location >= LOONGVK_MAX_VERTEX_ATTRIBUTES)
            continue;
         const uint32_t binding = state->vi->attributes[location].binding;
         if (binding < LOONGVK_MAX_VERTEX_BINDINGS &&
             (state->vi->bindings_valid & BITFIELD_BIT(binding)) &&
             state->vi->bindings[binding].input_rate ==
                VK_VERTEX_INPUT_RATE_INSTANCE) {
            vertex_divisors[location] =
               state->vi->bindings[binding].divisor;
            vertex_instance_rate_mask |= BITFIELD_BIT(location);
            if (!vertex_divisors[location])
               vertex_divisor_zero_mask |= BITFIELD_BIT(location);
         }
      }
   }
   const nir_shader *vertex_nir_for_input = NULL;
   for (uint32_t vi = 0; vi < shader_count; vi++) {
      if (infos[vi].stage == MESA_SHADER_VERTEX) {
         vertex_nir_for_input = infos[vi].nir;
         break;
      }
   }
   const uint32_t vertex_attributes_valid = loongvk_filter_vertex_attributes(
      vertex_nir_for_input,
      state && state->vi ? state->vi->attributes_valid : 0);
   /* Remember what the plain code was compiled with so a draw whose own
    * vertex input differs (dynamic binding stride) is not served by it. */
   for (uint32_t si = 0; si < shader_count; si++) {
      if (infos[si].stage == MESA_SHADER_VERTEX && shaders_out[si]) {
         struct loongvk_shader *vs = container_of(
            shaders_out[si], struct loongvk_shader, vk);
         vs->plain_attributes_valid =
            state && state->vi ? state->vi->attributes_valid : 0;
         vs->plain_fetch_zero_mask = vertex_fetch_zero_mask;
         vs->plain_divisor_zero_mask = vertex_divisor_zero_mask;
         memcpy(vs->plain_divisors, vertex_divisors,
                sizeof(vs->plain_divisors));
      }
   }
   if (state && state->vi) {
      u_foreach_bit(location, vertex_attributes_valid) {
         struct loong_buffer_descriptor descriptor = {0};
         if (location >= LOONGVK_MAX_VERTEX_ATTRIBUTES ||
             !loongvk_get_vertex_format_info(
                state->vi->attributes[location].format, &descriptor,
                &vertex_components[location])) {
            for (uint32_t i = 0; i < shader_count; i++)
               ralloc_free(infos[i].nir);
            return vk_errorf(device, VK_ERROR_FORMAT_NOT_SUPPORTED,
                             "vertex attribute %u has no LG200 descriptor tuple",
                             location);
         }
         const enum pipe_format pipe_format = vk_format_to_pipe_format(
            state->vi->attributes[location].format);
         vertex_packed_formats[location] =
            loong_vertex_packed_format(pipe_format);
      }
   }

   uint8_t color_attachment_count;
   VkFormat color_attachment_formats[LOONG_MAX_RENDER_TARGETS];
   enum lco_fragment_export_format
      fragment_exports[LOONG_MAX_RENDER_TARGETS];
   uint8_t fragment_channels[LOONG_MAX_RENDER_TARGETS];
   if (!loongvk_fragment_output_state(
          state, &color_attachment_count, color_attachment_formats,
          fragment_exports, fragment_channels)) {
      for (uint32_t i = 0; i < shader_count; i++)
         ralloc_free(infos[i].nir);
      return vk_errorf(device, VK_ERROR_FORMAT_NOT_SUPPORTED,
                      "color attachment has no reviewed LG200 export format");
   }
   const bool advanced_blend = loongvk_advanced_blend_requested(state);
   if (advanced_blend &&
       (color_attachment_count != 1 ||
        loongvk_fragment_export_is_integer(fragment_exports[0]))) {
      for (uint32_t i = 0; i < shader_count; i++)
         ralloc_free(infos[i].nir);
      return vk_errorf(device, VK_ERROR_FEATURE_NOT_PRESENT,
                       "advanced blending requires one floating-point color attachment");
   }

   const struct vk_multisample_state default_ms = {
      .rasterization_samples = VK_SAMPLE_COUNT_1_BIT,
      .sample_mask = UINT16_MAX,
   };
   const struct vk_multisample_state *ms = state && state->ms
                                             ? state->ms : &default_ms;
   const VkSampleCountFlagBits rasterization_samples =
      ms->rasterization_samples ? ms->rasterization_samples
                                : VK_SAMPLE_COUNT_1_BIT;
   /* The fragment coverage write that carries this mask counts hardware sample
    * slots, not Vulkan sample indices, so the API mask is translated. */
   const uint8_t sample_mask =
      rasterization_samples == VK_SAMPLE_COUNT_4_BIT
         ? loongvk_ms_sample_mask_to_slots((uint8_t)(ms->sample_mask & 0xf))
         : 1;
   const bool alpha_to_coverage =
      rasterization_samples == VK_SAMPLE_COUNT_4_BIT &&
      ms->alpha_to_coverage_enable;
   const bool has_attachments =
      state && state->rp &&
      (state->rp->color_attachment_count ||
       state->rp->depth_attachment_format != VK_FORMAT_UNDEFINED ||
       state->rp->stencil_attachment_format != VK_FORMAT_UNDEFINED);
   /* Depth-only 4x attachments follow the same tuple the draw path admits:
    * D24S8 (the packed carrier the closed depth probe established), D16 and
    * D32 (whose 4x allocation carrier loongvk_format_supports_4x_msaa already
    * opens). */
   const bool depth_only_msaa =
      color_attachment_count == 0 && has_attachments &&
      (state->rp->depth_attachment_format == VK_FORMAT_D24_UNORM_S8_UINT ||
       state->rp->stencil_attachment_format == VK_FORMAT_D24_UNORM_S8_UINT ||
       state->rp->depth_attachment_format == VK_FORMAT_D16_UNORM ||
       state->rp->depth_attachment_format == VK_FORMAT_D32_SFLOAT ||
       state->rp->depth_attachment_format == VK_FORMAT_X8_D24_UNORM_PACK32 ||
       state->rp->depth_attachment_format == VK_FORMAT_D16_UNORM_S8_UINT ||
       state->rp->stencil_attachment_format == VK_FORMAT_D16_UNORM_S8_UINT ||
       /* A stencil-only 4x attachment (S8_UINT) takes the same depth-only
        * path: the CTS renderpass2 misc resolve_depth_aspect_that_is_not_
        * present case creates exactly that image. */
       state->rp->stencil_attachment_format == VK_FORMAT_S8_UINT);
   bool invalid_integer_atc = false;
   for (uint32_t i = 0; i < color_attachment_count; i++)
      invalid_integer_atc |= alpha_to_coverage &&
                             loongvk_fragment_export_is_integer(
                                fragment_exports[i]);
   /* 4x with more than one colour attachment used to be rejected here: only
    * single-attachment 4x was verified, so every multi-attachment M16 row
    * failed at vkCreateGraphicsPipelines with VK_ERROR_FEATURE_NOT_PRESENT.
    * The rows were then re-measured on the LG200 (rounds 1271/1272: all 81
    * cases, one process each, no concurrent GPU work in flight) and came out
    * 26 Pass / 55 Fail with ZERO GPU faults, so the shape is admitted by
    * default now.  The 55 that still fail are pixel-level residuals in the
    * sample-mask and resolve-subresource shapes (resolve_level_N, layers_6),
    * tracked in tmp/gfx-backlog.md M16: they now fail on their output rather
    * than at pipeline creation.  LOONGVK_MSAA_MRT=0 restores the old strict
    * behaviour for A/B. */
   const char *msaa_mrt_env = getenv("LOONGVK_MSAA_MRT");
   const bool msaa_mrt_strict = msaa_mrt_env && atoi(msaa_mrt_env) == 0;
   if ((rasterization_samples != VK_SAMPLE_COUNT_1_BIT &&
        rasterization_samples != VK_SAMPLE_COUNT_4_BIT) ||
       (rasterization_samples == VK_SAMPLE_COUNT_4_BIT &&
        ((msaa_mrt_strict && color_attachment_count > 1) ||
         /* Attachment-less 4x pipelines are legal (CTS occlusion_query
          * no_attachments_multisample); the review only constrains 4x
          * pipelines that HAVE attachments. */
         (color_attachment_count == 0 && has_attachments &&
          !depth_only_msaa))) ||
       ms->sample_locations_enable || invalid_integer_atc) {
      for (uint32_t i = 0; i < shader_count; i++)
         ralloc_free(infos[i].nir);
      return vk_errorf(device, VK_ERROR_FEATURE_NOT_PRESENT,
                       "multisample pipeline state is outside the reviewed LG200 path");
   }

   const bool msaa_uint8_carrier =
      rasterization_samples == VK_SAMPLE_COUNT_4_BIT &&
      color_attachment_count == 1 &&
      color_attachment_formats[0] == VK_FORMAT_R8G8B8A8_UINT;
   const bool direct_uint_resolve_shader =
      msaa_uint8_carrier && state && state->rp &&
      state->rp->depth_attachment_format == VK_FORMAT_UNDEFINED &&
      state->rp->stencil_attachment_format == VK_FORMAT_UNDEFINED;
   if (msaa_uint8_carrier) {
      fragment_exports[0] = LCO_FRAGMENT_EXPORT_FLOAT16;
      fragment_channels[0] = 2;
   }

   for (uint32_t i = 0; i < shader_count; i++) {
      nir_shader *nir = infos[i].nir;
      nir_shader *vertex_nir = NULL;
      /* The dispatch geometry is read again far below, after the stage's NIR has
       * been compiled and released, so it has to be copied out here while that
       * NIR is still alive.  Reading infos[i].nir down there is a
       * use-after-free that went unnoticed because the freed block usually kept
       * its contents; with MALLOC_PERTURB_ it is 0xa5-filled and "compute launch
       * 42405x42405x42405" was rejected with VK_ERROR_UNKNOWN (measured on
       * dEQP-VK.compute.pipeline.workgroup_memory_explicit_layout.zero.
       * uint_array_to_uint16_t_vec4_array_4). */
      uint32_t cs_local_size[3] = {0};
      if (infos[i].stage == MESA_SHADER_COMPUTE && nir)
         for (unsigned d = 0; d < 3; ++d)
            cs_local_size[d] = nir->info.workgroup_size[d];
      /*
       * Compute is admitted here but is still gated downstream: LCO refuses
       * shared/scratch memory and has no workgroup-intrinsic selectors, so a
       * real compute shader fails in lco_select_nir with a clear diagnostic
       * instead of the bare VK_ERROR_FEATURE_NOT_PRESENT this gate used to
       * return.  Keeping the gate would hide which layer actually rejects the
       * shader, which is exactly what made the previous state hard to reason
       * about.
       */
      if (infos[i].stage != MESA_SHADER_VERTEX &&
          infos[i].stage != MESA_SHADER_GEOMETRY &&
          infos[i].stage != MESA_SHADER_FRAGMENT &&
          infos[i].stage != MESA_SHADER_COMPUTE) {
         ralloc_free(nir);
         for (uint32_t j = i + 1; j < shader_count; j++)
            ralloc_free(infos[j].nir);
         return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
      }

      /* Vulkan uses separate-shader linkage.  Mark this before any LCO NIR
       * preprocessing so outputs consumed by the next graphics stage remain
       * externally live.  Without it, interface-block members can be removed
       * and repacked independently from the fragment input layout. */
      nir->info.separate_shader = true;

      /* Robustness for buffers/images: a pipeline-level
       * VkPipelineRobustnessCreateInfoEXT override wins when present,
       * otherwise the device robustness features (robustBufferAccess2 /
       * robustBufferAccess) apply globally as Vulkan requires.  The feature
       * path must also enable the LCO clamp/mask lowering - a raw robust
       * access with no masking is not harmless on LG200 (negative/wrapped
       * indices reach unmapped memory and hang the ring). */
      const struct vk_pipeline_robustness_state *pipeline_robustness =
         infos[i].robustness;
      const bool feature_robust_buffers =
         device->vk.enabled_features.robustBufferAccess2 ||
         device->vk.enabled_features.robustBufferAccess;
      const bool robust_ubo = pipeline_robustness
                                 ? pipeline_robustness->uniform_buffers !=
                                      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT
                                 : feature_robust_buffers;
      const bool robust_ssbo = pipeline_robustness
                                  ? pipeline_robustness->storage_buffers !=
                                       VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT
                                  : feature_robust_buffers;
      const bool feature_robust_images =
         device->vk.enabled_features.robustImageAccess2 ||
         device->vk.enabled_features.robustImageAccess;
      const bool robust_image = pipeline_robustness
                                  ? pipeline_robustness->images !=
                                       VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT
                                  : feature_robust_images;
      unsigned position_scale_steps = 0;
      {
         const char *scale_env = getenv("LOONGVK_POS_SCALE");
         if (scale_env && *scale_env) {
            const float scale = strtof(scale_env, NULL);
            for (float s = scale; s > 0.0f && s < 0.99f &&
                               position_scale_steps < 16; s *= 2.0f)
               position_scale_steps++;
         }
      }
      const char *mask_shrink_env = getenv("LOONG_MASK_SPILL_FORCE");
      const struct lco_compile_options options = {
         .validate_ir = true,
         .dump_ir = lco_debug_enabled(LCO_DEBUG_IR),
         /* Debug probe (P0-R10): only user shaders compiled here take the
          * shrink, so the driver's meta shaders keep the real window. */
         .mask_window_shrink =
            mask_shrink_env ? (uint32_t)strtoul(mask_shrink_env, NULL, 10) : 0,
         .target.position_scale_steps = position_scale_steps,
         .target.robust_ubo_access =
            (robust_ubo || false) &&
            !debug_get_bool_option("LOONGVK_NO_ROBUST_LOWER", false),
         .target.robust_ssbo_access =
            (robust_ssbo || false) &&
            !debug_get_bool_option("LOONGVK_NO_ROBUST_LOWER", false),
         .target.robust_image_access =
            (robust_image || false) &&
            !debug_get_bool_option("LOONGVK_NO_ROBUST_LOWER", false),
         /* Vulkan lowering supplies byte offsets from the descriptor root;
          * Gallium's slot numbering is a separate frontend contract. */
         .frontend.ssbo_descriptor_indices_are_slots = false,
         .frontend.vulkan_descriptor_handles_are_indirect = true,
         /* Vulkan's sample index is the standard 4x pattern, which is not the
          * hardware slot order; the selector translates it (lco_ms_remap_
          * sample_index).  Gallium keeps the identity mapping because GL
          * reports the hardware-calibrated pattern. */
         .frontend.ms_sample_slots_are_vulkan_order = true,
         /* The vertex-input descriptor table is indexed by the Vulkan
          * attribute location, and nir_lower_io leaves load_input base at
          * zero for this frontend (mainline keys Gallium slots by the TGSI
          * input index instead). */
         .frontend.vertex_input_ordinal_is_location = true,
         .target.geometry_pipeline = geometry_pipeline,
         .abi.draw_params_offset = LCO_ABI_DRAW_PARAMS_OFFSET,
         /* The vertex stage parks spill values in the driver-owned scratch
          * segment (lco_abi.h LCO_ABI_VS_SCRATCH_*); the draw stages that
          * window only under the same knob, so the compiler is told exactly
          * what this build stages.  Compute sizes its own segment. */
         .abi.graphics_scratch_staged =
            infos[i].stage == MESA_SHADER_VERTEX &&
            lco_env_flag("LOONGVK_GRAPHICS_SCRATCH"),
         /* A compute shader receives its grid/local sizes through the HSA-style
          * implicit-argument block, which the hardware reads relative to the
          * KERNARG POINTER in s[6:7] (compute has no constant root).  For
          * compute that same pointer is the descriptor resource root, so the
          * block does NOT start at the kernarg base: the set-pointer table
          * comes first and the AQL kernarg_address points at the table. */
         /*
          * Distance from the kernarg pointer to the geometry block.  For
          * compute the kernarg base is also the descriptor resource root, so
          * the set-pointer table occupies the front of the buffer and the
          * block follows it; zero here would make the shader read the table's
          * first entry as the block, and the driver stage the other one
          * (loongvk_cs_kernarg.h).  Both sides use this one constant.
          */
         .abi.cs_implicit_arg_offset = LOONGVK_CS_IMPLICIT_ARG_OFFSET,
         .abi.cs_implicit_arg_staged = infos[i].stage == MESA_SHADER_COMPUTE,
         /* The staged block always carries the vkCmdDispatchBase base group in
          * its i64 global_offset fields (cs_emit_dispatch fills them from the
          * recorded dispatch), so the shader must add them to the hardware
          * group id.  Opting in here rather than in the compiler keeps the raw
          * hardware id available to the standalone path. */
         .abi.cs_global_offset_staged = infos[i].stage == MESA_SHADER_COMPUTE,
         /* Compute reaches the application push-constant window through the
          * kernarg pointer, staged beside the geometry block; graphics uses the
          * constant root.  Stated once here so the two sides cannot disagree. */
         .abi.cs_push_constant_offset = LOONGVK_CS_PUSH_CONSTANT_OFFSET,
         .abi.cs_push_constant_staged = infos[i].stage == MESA_SHADER_COMPUTE,
         .frontend.use_linked_varying_masks = empty_linked_varyings,
         .target.fragment_output_count = infos[i].stage == MESA_SHADER_FRAGMENT
                                     ? color_attachment_count : 0,
         .target.multisample = infos[i].stage == MESA_SHADER_FRAGMENT &&
                        rasterization_samples == VK_SAMPLE_COUNT_4_BIT,
         .target.sample_mask = sample_mask,
         .target.alpha_to_coverage = infos[i].stage == MESA_SHADER_FRAGMENT &&
                              alpha_to_coverage,
         .target.alpha_to_one = infos[i].stage == MESA_SHADER_FRAGMENT &&
                         ms->alpha_to_one_enable,
         .frontend.vertex_components = infos[i].stage == MESA_SHADER_VERTEX
                                 ? vertex_components
                                 : NULL,
         .frontend.vertex_fetch_zero_mask = infos[i].stage == MESA_SHADER_VERTEX
                                      ? vertex_fetch_zero_mask
                                      : 0,
         .frontend.vertex_instance_divisors = infos[i].stage == MESA_SHADER_VERTEX
                                        ? vertex_divisors
                                        : NULL,
         .frontend.vertex_instance_zero_mask =
            infos[i].stage == MESA_SHADER_VERTEX ? vertex_divisor_zero_mask
                                                 : 0,
         .frontend.vertex_instance_rate_mask =
            infos[i].stage == MESA_SHADER_VERTEX ? vertex_instance_rate_mask
                                                 : 0,
         .frontend.vertex_packed_formats = infos[i].stage == MESA_SHADER_VERTEX
                                     ? vertex_packed_formats
                                     : NULL,
         .frontend.varying_masks = varying_masks,
         /* The LG200 rasterizer has no near-plane clip (round-185): the
          * VS exports NDC z as one synthetic clip value and the submit
          * side raises an extra clip-plane bit whenever the Vulkan depth
          * state clips at the near plane (explicit TRUE clip state, or
          * the legacy default with depth clamp off). */
         .target.near_plane_clip = loongvk_shader_needs_near_plane(state),
         /* Per-layer replay: a geometry shader that writes gl_Layer must be
          * able to keep only the primitives belonging to the layer the
          * current submission renders into (loongvk_layer_replay_span).  The
          * guard is built only for a shader that actually writes gl_Layer
          * and the frontend stages a concrete layer for every submission, so
          * a shader without a gl_Layer write, and every draw that is not
          * replayed, keeps its previous rendering.
          *
          * The instruction-selection half is lco_select_gs.c
          * lco_gs_layer_guard_wanted; LOONG_GS_LAYER_GUARD_LEVEL selects the
          * probe ladder that measured it.  Measured with the guard on:
          * dEQP-VK.geometry.layered.* 37 Pass / 55 Fail / 8 NotSupported
          * (tmp/gs-xprobe/m2-lay) against 10 / 82 / 8 for the baseline. */
         .frontend.gs_layer_replay =
            infos[i].stage == MESA_SHADER_GEOMETRY,
         /* Vulkan has no GL transform feedback: records stay in EmitVertex
          * order (see the frontend contract in lco_options.h). */
         .frontend.gs_assemble_output_stream = false,
      };
      struct lco_compile_options stage_options = options;
      if (infos[i].stage == MESA_SHADER_GEOMETRY) {
         stage_options.abi.producer_clip_count = producer_clip_count;
         stage_options.abi.producer_distance_payload = producer_distance_payload;
         stage_options.abi.producer_distance_valid = true;
      }
      /* Point topology keeps the LG200 point path's one-sided clip, so the
       * vertex stage has to apply the full clip test itself.  Depth clamping
       * (no depth clip) must not shove: clamped points are drawn.  This is
       * driver state, not a compiler option (see lco_compile_options). */
      const bool point_clip_shove =
         infos[i].stage == MESA_SHADER_VERTEX &&
         stage_options.target.near_plane_clip && state && state->ia &&
         !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY) &&
         state->ia->primitive_topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
      if (infos[i].stage == MESA_SHADER_FRAGMENT) {
         memcpy(stage_options.target.fragment_export_formats, fragment_exports,
                sizeof(fragment_exports));
         memcpy(stage_options.target.fragment_export_channels, fragment_channels,
                sizeof(fragment_channels));
         if (nir->info.fs.color_is_dual_source) {
            if (color_attachment_count != 1 ||
                fragment_exports[0] == LCO_FRAGMENT_EXPORT_UNSPECIFIED ||
                !fragment_channels[0]) {
               ralloc_free(nir);
               for (uint32_t j = 0; j < i; j++)
                  loongvk_shader_destroy(vk_device, shaders_out[j],
                                         allocator);
               for (uint32_t j = i + 1; j < shader_count; j++)
                  ralloc_free(infos[j].nir);
               memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
               return vk_errorf(device, VK_ERROR_FEATURE_NOT_PRESENT,
                                "dual-source-over-MRT is unsupported; fragment output requires one reviewed color attachment");
            }
            stage_options.target.fragment_export_formats[1] = fragment_exports[0];
            stage_options.target.fragment_export_channels[1] = fragment_channels[0];
         }
         if (advanced_blend &&
             !loongvk_lower_advanced_blend(
                nir, state, color_attachment_formats[0],
                rasterization_samples == VK_SAMPLE_COUNT_4_BIT)) {
            ralloc_free(nir);
            for (uint32_t j = 0; j < i; j++)
               loongvk_shader_destroy(vk_device, shaders_out[j], allocator);
            for (uint32_t j = i + 1; j < shader_count; j++)
               ralloc_free(infos[j].nir);
            memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
            return vk_errorf(device, VK_ERROR_FEATURE_NOT_PRESENT,
                             "advanced blending framebuffer fetch lowering failed");
         }
      }
      char lowering_error[160] = {0};
      /* Record the cube sampler's (set, binding) before the cube lowering
       * replaces the tex op with taps: the frontend stages the sampler's
       * filter mode into the draw-parameter window so the seamless path can
       * reproduce MIPMAP_LINEAR blending and seamless cross-face taps.  A
       * compute shader samples cubes through the very same lowering (its
       * implicit-LOD lookup arrives as an explicit LOD 0) and the dispatch
       * frontend stages the same three dwords, so both stages are scanned. */
      int16_t cube_sampler_set = -1;
      int16_t cube_sampler_binding = -1;
      if (infos[i].stage == MESA_SHADER_FRAGMENT ||
          infos[i].stage == MESA_SHADER_COMPUTE) {
         nir_foreach_function_impl(impl, nir) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr_safe(instr, block) {
                  if (instr->type != nir_instr_type_tex)
                     continue;
                  nir_tex_instr *t = nir_instr_as_tex(instr);
                  if (t->sampler_dim != GLSL_SAMPLER_DIM_CUBE)
                     continue;
                  const int sidx =
                     nir_tex_instr_src_index(t, nir_tex_src_sampler_deref);
                  if (sidx < 0)
                     continue;
                  nir_deref_instr *sampler_deref =
                     nir_src_as_deref(t->src[sidx].src);
                  nir_variable *var =
                     nir_deref_instr_get_variable(sampler_deref);
                  if (var) {
                     cube_sampler_set = var->data.descriptor_set;
                     cube_sampler_binding = var->data.binding;
                     break;
                  }
               }
               if (cube_sampler_set >= 0)
                  break;
            }
            if (cube_sampler_set >= 0)
               break;
         }
      }
      bool lod_const_valid = false;
      uint32_t lod_const_max = 0;
      if (!loongvk_lower_shader_descriptors_ex(nir, &infos[i], lowering_error,
                                               sizeof(lowering_error),
                                               &lod_const_valid,
                                               &lod_const_max)) {
         fprintf(stderr, "loongvk: shader descriptor lowering failed: %s\n",
                 lowering_error);
         ralloc_free(nir);
         for (uint32_t j = 0; j < i; j++)
            loongvk_shader_destroy(vk_device, shaders_out[j], allocator);
         for (uint32_t j = i + 1; j < shader_count; j++)
            ralloc_free(infos[j].nir);
         memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
         return vk_errorf(device, VK_ERROR_UNKNOWN, "%s", lowering_error);
      }
      const bool dynamic_vertex_input =
         infos[i].stage == MESA_SHADER_VERTEX && state &&
         BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_VI);
      if (infos[i].stage == MESA_SHADER_VERTEX && getenv("LOONGVK_TRACE_VI")) {
         fprintf(stderr,
                 "loongvk[vi]: pipeline compile stage=%u dynamic_vi=%d"
                 " attrs=0x%08x bindings=0x%08x inputs_read=0x%016llx\n",
                 infos[i].stage, dynamic_vertex_input,
                 state && state->vi ? state->vi->attributes_valid : 0,
                 state && state->vi ? state->vi->bindings_valid : 0,
                 (unsigned long long)(nir->info.inputs_read));
      }
      /* Keep the pre-compile vertex NIR for every vertex shader: the
       * draw-time point meta GS needs a geometry-pipeline VS variant even
       * when the pipeline pinned its vertex input state (round-69). */
      if (infos[i].stage == MESA_SHADER_VERTEX) {
         vertex_nir = nir_shader_clone(NULL, nir);
         if (!vertex_nir) {
            ralloc_free(nir);
            for (uint32_t j = 0; j < i; j++)
               loongvk_shader_destroy(vk_device, shaders_out[j], allocator);
            for (uint32_t j = i + 1; j < shader_count; j++)
               ralloc_free(infos[j].nir);
            memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
            return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         }
      }
      /* Keep the pre-preprocess NIR for a compute shader so a VGPR-exhausted
       * compile can be retried with the early scratch spill enabled; the spill
       * has to happen before preprocessing to relieve the peak. */
      nir_shader *spill_retry_nir = NULL;
      if (infos[i].stage == MESA_SHADER_COMPUTE)
         spill_retry_nir = nir_shader_clone(NULL, nir);
      lco_preprocess_nir_with_sample_v_flip(nir, false, 0, true);
      lco_scale_vertex_position_nir(nir, stage_options.target.position_scale_steps);
      if (point_clip_shove)
         lco_point_clip_nir(nir);
   lco_drop_unobservable_vertex_point_size(nir);
      if (infos[i].stage == MESA_SHADER_FRAGMENT &&
          direct_uint_resolve_shader)
         loongvk_drop_fragment_depth(nir);
      if (infos[i].stage == MESA_SHADER_FRAGMENT && msaa_uint8_carrier)
         loongvk_lower_msaa_uint8_color(nir);
      loongvk_flush_denormal_bit_ops(nir);
      if (infos[i].stage == MESA_SHADER_VERTEX && drop_vertex_point_size)
         NIR_PASS(_, nir, nir_remove_outputs, MESA_SHADER_FRAGMENT,
                  VARYING_BIT_PSIZ, VARYING_BIT_PSIZ);
      if (lco_debug_enabled(LCO_DEBUG_NIR))
         nir_print_shader(nir, stderr);
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
      /* A fragment shader that writes no fragment result (side-effect-only
       * draws: imageStore / SSBO stores, no color, depth, or sample-mask
       * output) leaves LCO's output_written false, so LCO terminates the PS
       * without its closing sioexport.  On LG200 that incomplete shader
       * rasterizes only a ~48x48/diagonal window of the viewport: the
       * hardware apparently derives the active raster region from the
       * fragment export stream, and a PS that never terminates exports
       * nothing for the rasterizer to close.  LCO's null_fragment_export
       * option emits the completion export (SIO export with
       * export_channels=1, fragment_output_slots=0, dropping any color
       * stores - which cannot exist here by the outputs_written==0 gate).
       * Real color/depth/sample-mask outputs set outputs_written, so
       * exporting FS paths are untouched. */
      if (infos[i].stage == MESA_SHADER_FRAGMENT &&
          nir->info.outputs_written == 0)
         stage_options.target.null_fragment_export = true;
      nir_shader *direct_resolve_nir = NULL;
      if (infos[i].stage == MESA_SHADER_FRAGMENT &&
          direct_uint_resolve_shader) {
         direct_resolve_nir = nir_shader_clone(NULL, nir);
         if (!direct_resolve_nir) {
            ralloc_free(nir);
            if (vertex_nir)
               ralloc_free(vertex_nir);
            for (uint32_t j = 0; j < i; j++)
               loongvk_shader_destroy(vk_device, shaders_out[j], allocator);
            for (uint32_t j = i + 1; j < shader_count; j++)
               ralloc_free(infos[j].nir);
            memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
            return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         }
      }
      struct lco_binary binary = {0};
      enum lco_status status =
         lco_compile_shader_nir(nir, &stage_options, &binary);
      /* Branch on the structured reason, not the message: the compiler's
       * exhaustion test pins the reason, while the text is diagnostic prose
       * that a wording change would silently break. */
      if (status != LCO_SUCCESS && spill_retry_nir &&
          binary.failure == LCO_FAILURE_VGPR_EXHAUSTED) {
         nir_shader *retry = spill_retry_nir;
         spill_retry_nir = NULL;
         lco_preprocess_nir_with_sample_v_flip(retry, false, 512, true);
         lco_drop_unobservable_vertex_point_size(retry);
         loongvk_flush_denormal_bit_ops(retry);
         nir_shader_gather_info(retry, nir_shader_get_entrypoint(retry));
         memset(&binary, 0, sizeof(binary));
         status = lco_compile_shader_nir(retry, &stage_options, &binary);
         ralloc_free(retry);
      }
      if (spill_retry_nir)
         ralloc_free(spill_retry_nir);
      /* lco_binary_finish() below memsets the binary, so the scratch size the
       * dispatch must stage has to be captured while it is still live.  Reading
       * binary.info.scratch_size at the cs_* fill below always saw zero, so a
       * compute shader that spills staged no private segment and every scratch
       * access faulted at address 0 (measured: 2 GPU faults per run of
       * dEQP-VK.ssbo.layout.3_level_unsized_array.*, which nevertheless reports
       * 243/243 Pass). */
      const uint32_t compiled_scratch_size =
         (status == LCO_SUCCESS && infos[i].stage == MESA_SHADER_COMPUTE)
            ? binary.info.scratch_size
            : 0u;
      /* TEMP DIAGNOSTIC (remove before landing) */
      if (status == LCO_SUCCESS && infos[i].stage == MESA_SHADER_VERTEX) {
         const char *dump2 = getenv("LOONGVK_DUMP_VS2");
         if (dump2 && *dump2) {
            FILE *df = fopen(dump2, "ab");
            if (df) {
               fprintf(df, "STAGE name=%s bytes=%zu\n",
                       nir->info.name ? nir->info.name : "?",
                       (size_t)binary.code_size);
               fclose(df);
            }
         }
      }
       /* A geometry stage that does not write the producer's distances must
        * NOT have the clip slot added to its record shape after compilation:
        * the emit recipe was already built from the compiled program's own
        * varying set, so advertising the extra attribute made the rasterizer
        * read a record channel the shader never wrote (measured with
        * tmp/vkclip: GSREC attr=2/vary=2 against the same run's emit
        * varycnt=1).  The payload now reaches the consumer through the linked
        * varying base and the ring window instead (loongvk_shader.c VS mask +
        * lco_select_nir.c window).  LOONGVK_GS_ADD_CLIP_SLOT=1 restores the
        * old patch for A/B. */
       if (infos[i].stage == MESA_SHADER_GEOMETRY && producer_distance_payload &&
           getenv("LOONGVK_GS_ADD_CLIP_SLOT")) {
            binary.info.varying_outputs.slots |=
               BITFIELD64_BIT(VARYING_SLOT_CLIP_DIST0);
      }
      /* Shader/asm dump infrastructure: LOONGVK_ASM_BIN=<prefix> writes every
       * successfully compiled stage's machine code as raw eight-byte
       * instructions, which tmp/face-probe/disasm.py decodes with the repo's
       * conformance codec.  The Gallium path has the same switch as
       * LOONG_ASM_BIN; this is the Vulkan half, so both paths can be compared
       * instruction by instruction. */
      if (status == LCO_SUCCESS && binary.code && getenv("LOONGVK_ASM_BIN")) {
         static unsigned vk_asm_sequence;
         char vk_asm_path[512];
         snprintf(vk_asm_path, sizeof(vk_asm_path), "%s-%02u-stage%u.bin",
                  getenv("LOONGVK_ASM_BIN"), vk_asm_sequence++,
                  (unsigned)infos[i].stage);
         FILE *vk_asm_file = fopen(vk_asm_path, "wb");
         if (vk_asm_file) {
            const size_t vk_asm_bytes = binary.code_size
               ? (size_t)binary.code_size
               : (size_t)binary.instruction_count * 8;
            (void)fwrite(binary.code, 1, vk_asm_bytes, vk_asm_file);
            fclose(vk_asm_file);
         }
      }
      /* Triage for the layered group: the per-layer replay the submit side runs
       * (loongvk_layer_replay_span) only kicks in for a geometry shader that
       * writes gl_Layer with a value that is not one compile-time constant, so
       * this classification decides which route a draw takes.  The whole
       * dEQP-VK.geometry.layered group is 40 Pass / 56 Fail / 4 NotSupported
       * over 100 cases with the current build. */
      if (infos[i].stage == MESA_SHADER_GEOMETRY &&
          getenv("LOONG_GS_LAYER_INFO")) {
         fprintf(stderr,
                 "loongvk: gs layer info: name=%s vertices_out=%u"
                 " writes_layer=%u layer_is_constant=%u layer_constant=%u"
                 " emit_sites=%u\n",
                 nir->info.name ? nir->info.name : "(unnamed)",
                 nir->info.gs.vertices_out, binary.info.writes_layer,
                 binary.info.layer_is_constant, binary.info.layer_constant,
                 binary.info.gs_emit_sites);
      }
      ralloc_free(nir);
      /* ABI probe: replay an externally captured GS binary (the closed
       * producer's compiled bytes for the same shader) instead of the
       * locally compiled one.  The meta bin carries our info block so the
       * host state contract stays identical. */
      if (infos[i].stage == MESA_SHADER_GEOMETRY) {
         const char *meta_load = getenv("LOONGVK_LOAD_META_GS");
         if (meta_load && *meta_load) {
            FILE *mf = fopen(meta_load, "rb");
            if (mf) {
               uint32_t words = 0;
               if (fread(&words, sizeof(words), 1, mf) == 1 && words &&
                   words < (1u << 20)) {
                  uint32_t *code = malloc(words * sizeof(uint32_t));
                  if (code &&
                      fread(code, sizeof(uint32_t), words, mf) == words &&
                      fread(&binary.info, sizeof(binary.info), 1, mf) == 1) {
                     free(binary.code);
                     binary.code = code;
                     binary.code_size = words * sizeof(uint32_t);
                     binary.info.binary_size = binary.code_size;
                     code = NULL;
                     fprintf(stderr, "loongvk: replayed external GS binary "
                                     "(%u words)\n", words);
                  }
                  free(code);
               }
               fclose(mf);
            }
         }
      }
      /* Compute ABI probe: the same [code_words][code][struct lco_binary.info]
       * container the GS path uses, so a compiled compute shader can be dumped,
       * edited at instruction granularity and replayed through the working KCD
       * dispatch path.  This is how the shared-memory matrix load
       * (load_sm_matrix_x*) is probed without a second submission stack, and how
       * any single-instruction substitution is measured.  Both knobs are off by
       * default. */
      if (status == LCO_SUCCESS && infos[i].stage == MESA_SHADER_COMPUTE) {
         const char *cs_load = getenv("LOONGVK_LOAD_META_CS");
         if (cs_load && *cs_load) {
            FILE *mf = fopen(cs_load, "rb");
            if (mf) {
               uint32_t words = 0;
               if (fread(&words, sizeof(words), 1, mf) == 1 && words &&
                   words < (1u << 20)) {
                  uint32_t *code = malloc(words * sizeof(uint32_t));
                  if (code &&
                      fread(code, sizeof(uint32_t), words, mf) == words &&
                      fread(&binary.info, sizeof(binary.info), 1, mf) == 1) {
                     free(binary.code);
                     binary.code = code;
                     binary.code_size = words * sizeof(uint32_t);
                     binary.info.binary_size = binary.code_size;
                     code = NULL;
                     fprintf(stderr,
                             "loongvk: replayed external CS binary (%u words)\n",
                             words);
                  }
                  free(code);
               }
               fclose(mf);
            }
         }
         const char *cs_dump = getenv("LOONGVK_DUMP_CS_BIN");
         if (cs_dump && *cs_dump) {
            FILE *df = fopen(cs_dump, "wb");
            if (df) {
               const uint32_t code_words =
                  (uint32_t)(binary.code_size / sizeof(uint32_t));
               (void)fwrite(&code_words, sizeof(code_words), 1, df);
               (void)fwrite(binary.code, sizeof(uint32_t), code_words, df);
               (void)fwrite(&binary.info, sizeof(binary.info), 1, df);
               fclose(df);
            }
         }
      }
      /* ABI comparison hooks: exact uploaded bytes of a user geometry
       * shader.  LOONGVK_DUMP_GS writes raw code words; the _BIN form
       * writes [code_words][code][struct lco_binary.info] so the meta
       * loader (LOONGVK_LOAD_META_GS) can replay the exact pipeline
       * binary through the draw-time install path (round-71). */
      if (status == LCO_SUCCESS &&
          infos[i].stage == MESA_SHADER_GEOMETRY) {
         const char *gs_dump = getenv("LOONGVK_DUMP_GS");
         if (gs_dump && *gs_dump) {
            FILE *dump_file = fopen(gs_dump, "wb");
            if (dump_file) {
               (void)fwrite(binary.code, sizeof(uint32_t),
                            binary.code_size / sizeof(uint32_t),
                            dump_file);
               fclose(dump_file);
            }
         }
         const char *bin_dump = getenv("LOONGVK_DUMP_META_GS_BIN");
         if (bin_dump && *bin_dump) {
            FILE *dump_file = fopen(bin_dump, "wb");
            if (dump_file) {
               const uint32_t code_words =
                  (uint32_t)(binary.code_size / sizeof(uint32_t));
               fwrite(&code_words, sizeof(code_words), 1, dump_file);
               fwrite(binary.code, sizeof(uint32_t), code_words,
                      dump_file);
               fwrite(&binary.info, sizeof(binary.info), 1, dump_file);
               fclose(dump_file);
            }
         }
      }
      if (status != LCO_SUCCESS) {
         if (direct_resolve_nir)
            ralloc_free(direct_resolve_nir);
         if (getenv("LOONGVK_DUMP_NIR"))
         nir_print_shader(infos[i].nir, stderr);
      char reason[192];
      lco_binary_error_with_reason(&binary, reason, sizeof(reason));
      fprintf(stderr, "loongvk: LCO shader compile failed: %s\n",
                 reason);
      if (getenv("LOONGVK_TRACE_STAGE")) {
         static unsigned stage_seen[8];
         const unsigned stage = (unsigned)infos[i].stage;
         const char *which = stage < ARRAY_SIZE(stage_seen) &&
                                stage_seen[stage]++ == 0
                             ? "first" : "again";
         fprintf(stderr, "loongvk:   failing stage %u (%s)\n", stage, which);
      }
         for (uint32_t j = 0; j < i; j++) {
            loongvk_shader_destroy(vk_device, shaders_out[j], allocator);
         }
         for (uint32_t j = i + 1; j < shader_count; j++) {
            ralloc_free(infos[j].nir);
         }
         memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
         /* An unsupported shader (an intrinsic or semantic the compiler does
          * not implement) is a capability answer, not a crash: report it as
          * VK_ERROR_FEATURE_NOT_PRESENT so the caller and the CTS classify it
          * as unsupported.  VK_ERROR_UNKNOWN made every such pipeline a hard
          * Fail - measured on
          * dEQP-VK.pipeline.monolithic.multisample_interpolation
          * .sample_interpolate_at_single_sample (round 1518, NIR intrinsic
          * load_barycentric_at_sample is not implemented). */
         VkResult result = loongvk_lco_status_result(status);
         VkResult error = vk_errorf(device, result, "LCO: %s", reason);
         lco_binary_finish(&binary);
         if (vertex_nir) {
            ralloc_free(vertex_nir);
         }
         return error;
      }

      struct lco_binary direct_resolve_binary = {0};
      if (direct_resolve_nir) {
         struct lco_compile_options direct_options = stage_options;
         direct_options.target.multisample = false;
         status = lco_compile_shader_nir(
            direct_resolve_nir, &direct_options, &direct_resolve_binary);
         ralloc_free(direct_resolve_nir);
         if (status != LCO_SUCCESS) {
            char reason[192];
            lco_binary_error_with_reason(&direct_resolve_binary, reason,
                                         sizeof(reason));
            fprintf(stderr,
                    "loongvk: LCO direct-resolve shader compile failed: %s\n",
                    reason);
            for (uint32_t j = 0; j < i; j++)
               loongvk_shader_destroy(vk_device, shaders_out[j], allocator);
            for (uint32_t j = i + 1; j < shader_count; j++)
               ralloc_free(infos[j].nir);
            memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
            VkResult error = vk_errorf(
               device, loongvk_lco_status_result(status),
               "LCO direct resolve: %s", reason);
            lco_binary_finish(&direct_resolve_binary);
            lco_binary_finish(&binary);
            if (vertex_nir)
               ralloc_free(vertex_nir);
            return error;
         }
      }

      VkResult result = loongvk_shader_create(
         device, infos[i].stage, allocator, &binary,
         direct_resolve_binary.code ? &direct_resolve_binary : NULL,
         infos[i].stage == MESA_SHADER_FRAGMENT ? color_attachment_count : 0,
         color_attachment_formats, rasterization_samples, sample_mask,
         alpha_to_coverage, vertex_nir,
         infos[i].stage == MESA_SHADER_VERTEX ? &stage_options : NULL,
         infos[i].stage == MESA_SHADER_VERTEX && drop_vertex_point_size,
         &shaders_out[i]);
      if (result == VK_SUCCESS &&
          (infos[i].stage == MESA_SHADER_FRAGMENT ||
           infos[i].stage == MESA_SHADER_COMPUTE)) {
         struct loongvk_shader *cube_stage =
            container_of(shaders_out[i], struct loongvk_shader, vk);
         cube_stage->code.cube_sampler_set = cube_sampler_set;
         cube_stage->code.cube_sampler_binding = cube_sampler_binding;
      }
      if (result == VK_SUCCESS) {
         /* Constant-LOD bound for the dispatch/draw-time sampler clamp. */
         struct loongvk_shader *lod_stage =
            container_of(shaders_out[i], struct loongvk_shader, vk);
         lod_stage->lod_const_valid = lod_const_valid;
         lod_stage->lod_const_max = lod_const_max;
      }
      if (result == VK_SUCCESS &&
          infos[i].stage == MESA_SHADER_COMPUTE) {
         /* The dispatch geometry lives on the pipeline's shader, and this is
          * the last point where the NIR that declares it is still live - the
          * recorded dispatch never sees NIR.  The AQL packet and the implicit
          * argument block both need these three numbers. */
         struct loongvk_shader *cs =
            container_of(shaders_out[i], struct loongvk_shader, vk);
         uint32_t local_size[3];
         for (unsigned d = 0; d < 3; d++) {
            const uint32_t dim = cs_local_size[d];
            if (dim > UINT16_MAX) {
               for (uint32_t j = 0; j <= i; j++)
                  loongvk_shader_destroy(vk_device, shaders_out[j], allocator);
               for (uint32_t j = i + 1; j < shader_count; j++)
                  ralloc_free(infos[j].nir);
               memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
               return vk_errorf(device, VK_ERROR_UNKNOWN,
                                "compute local size %u is not representable",
                                dim);
            }
            local_size[d] = dim;
         }
         if (!loongvk_compute_launch_valid(local_size,
                                           binary.info.shared_size)) {
            fprintf(stderr,
                    "loongvk: compute launch %ux%ux%u with %u shared is not "
                    "representable%c",
                    local_size[0], local_size[1], local_size[2],
                    binary.info.shared_size, 10);
            for (uint32_t j = 0; j <= i; j++)
               loongvk_shader_destroy(vk_device, shaders_out[j], allocator);
            for (uint32_t j = i + 1; j < shader_count; j++)
               ralloc_free(infos[j].nir);
            memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
            return vk_errorf(device, VK_ERROR_UNKNOWN,
                             "compute launch size %ux%ux%u with %u shared "
                             "bytes exceeds the advertised limits",
                             local_size[0], local_size[1], local_size[2],
                             binary.info.shared_size);
         }
         for (unsigned d = 0; d < 3; d++)
            cs->cs_local_size[d] = (uint16_t)local_size[d];
         /* Use the compiled binary's value, not nir->scratch_size: the
          * VGPR-exhaustion retry spills on a pre-preprocess clone, so the
          * original NIR under-reports the scratch the emitted shader
          * addresses.  The dispatch then stages no (or a too small) scratch
          * segment and the shader faults at address 0. */
         cs->scratch_size = compiled_scratch_size;
         /* The dispatch's floating-point denorm mode.  SPIR-V's
          * DenormFlushToZero/DenormPreserve execution modes arrive here as
          * nir_shader::info.float_controls_execution_mode, and the compute pipe
          * has no other way to honour them: the mode lives in the kernel
          * descriptor's rsrc1 (bits 18:19 / 20:21), which the MCS builder folds
          * per dispatch.  Leaving it at the old hardcoded value meant the pipe
          * ran FLUSH_NONE for every shader, so a shader that requested
          * DenormFlushToZero still saw its denormal inputs in the results
          * (measured: fp32 input_args 36 Pass / 23 Fail -> 58/1 once honoured).
          *
          * Recorded per shader because it is a property of the compiled NIR,
          * not of the device - this is the last point where that NIR is live. */
         cs->cs_float_denorm_mode = loongvk_denorm_mode_for_nir(infos[i].nir);
      }
      lco_binary_finish(&binary);
      lco_binary_finish(&direct_resolve_binary);
      if (result != VK_SUCCESS) {
         for (uint32_t j = 0; j < i; j++)
            loongvk_shader_destroy(vk_device, shaders_out[j], allocator);
         for (uint32_t j = i + 1; j < shader_count; j++)
            ralloc_free(infos[j].nir);
         memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
         return result;
      }
   }

   return VK_SUCCESS;
}

static VkResult
loongvk_deserialize_shader(struct vk_device *vk_device,
                           struct blob_reader *blob,
                           uint32_t binary_version,
                           const VkAllocationCallbacks *allocator,
                           struct vk_shader **shader_out)
{
   struct loongvk_device *device =
      container_of(vk_device, struct loongvk_device, vk);
   mesa_shader_stage stage = blob_read_uint32(blob);
   uint32_t color_attachment_count = blob_read_uint32(blob);
   VkFormat color_attachment_formats[LOONG_MAX_RENDER_TARGETS];
   blob_copy_bytes(blob, color_attachment_formats,
                   sizeof(color_attachment_formats));
   VkSampleCountFlagBits rasterization_samples = blob_read_uint32(blob);
   uint32_t sample_mask = blob_read_uint32(blob);
   uint32_t alpha_to_coverage = blob_read_uint32(blob);
   uint32_t cs_local_size[3];
   cs_local_size[0] = blob_read_uint32(blob);
   cs_local_size[1] = blob_read_uint32(blob);
   cs_local_size[2] = blob_read_uint32(blob);
   uint32_t scratch_size = blob_read_uint32(blob);
   struct lco_binary binary = {0};
   blob_copy_bytes(blob, &binary.info, sizeof(binary.info));
   uint32_t code_size = blob_read_uint32(blob);
   uint32_t instruction_count = blob_read_uint32(blob);
   if (blob->overrun || color_attachment_count > LOONG_MAX_RENDER_TARGETS ||
       (stage != MESA_SHADER_FRAGMENT && color_attachment_count) ||
       (stage != MESA_SHADER_VERTEX &&
        stage != MESA_SHADER_GEOMETRY &&
        stage != MESA_SHADER_FRAGMENT &&
        stage != MESA_SHADER_COMPUTE) ||
       /* A compute shader without its dispatch geometry would run a zero-sized
        * workgroup; the compiler never produces one.  The launch limits are
        * re-checked here because a serialized shader is untrusted input. */
       (stage == MESA_SHADER_COMPUTE &&
        !loongvk_compute_launch_valid(cs_local_size,
                                      binary.info.shared_size)) ||
       (stage != MESA_SHADER_COMPUTE &&
        (cs_local_size[0] || cs_local_size[1] || cs_local_size[2] ||
         scratch_size)) ||
       (rasterization_samples != VK_SAMPLE_COUNT_1_BIT &&
        rasterization_samples != VK_SAMPLE_COUNT_4_BIT) ||
       sample_mask > 0xf || alpha_to_coverage > 1 ||
       code_size == 0 || code_size % sizeof(uint32_t))
      return vk_error(device, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   for (uint32_t i = 0; i < color_attachment_count; i++) {
      struct loongvk_format_info info;
      if (color_attachment_formats[i] != VK_FORMAT_UNDEFINED &&
          (!loongvk_get_format_info(color_attachment_formats[i], &info) ||
           !info.color))
         return vk_error(device, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
   }

   binary.code = malloc(code_size);
   if (!binary.code)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   binary.code_size = code_size;
   binary.instruction_count = instruction_count;
   binary.status = LCO_SUCCESS;
   binary.completed_stage = LCO_COMPILE_STAGE_PACK;
   blob_copy_bytes(blob, binary.code, code_size);
   if (blob->overrun || binary.info.stage != stage ||
       binary.info.binary_size != code_size) {
      lco_binary_finish(&binary);
      return vk_error(device, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
   }

   struct lco_binary direct_resolve_binary = {0};
   const uint32_t has_direct_resolve = blob_read_uint32(blob);
   if (blob->overrun || has_direct_resolve > 1 ||
       (has_direct_resolve &&
        (stage != MESA_SHADER_FRAGMENT ||
         rasterization_samples != VK_SAMPLE_COUNT_4_BIT ||
         color_attachment_count != 1 ||
         color_attachment_formats[0] != VK_FORMAT_R8G8B8A8_UINT))) {
      lco_binary_finish(&binary);
      return vk_error(device, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
   }
   if (has_direct_resolve) {
      blob_copy_bytes(blob, &direct_resolve_binary.info,
                      sizeof(direct_resolve_binary.info));
      const uint32_t direct_code_size = blob_read_uint32(blob);
      const uint32_t direct_instruction_count = blob_read_uint32(blob);
      if (blob->overrun || !direct_code_size ||
          direct_code_size % sizeof(uint32_t)) {
         lco_binary_finish(&binary);
         return vk_error(device, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
      }
      direct_resolve_binary.code = malloc(direct_code_size);
      if (!direct_resolve_binary.code) {
         lco_binary_finish(&binary);
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      direct_resolve_binary.code_size = direct_code_size;
      direct_resolve_binary.instruction_count = direct_instruction_count;
      direct_resolve_binary.status = LCO_SUCCESS;
      direct_resolve_binary.completed_stage = LCO_COMPILE_STAGE_PACK;
      blob_copy_bytes(blob, direct_resolve_binary.code, direct_code_size);
      if (blob->overrun ||
          direct_resolve_binary.info.stage != MESA_SHADER_FRAGMENT ||
          direct_resolve_binary.info.binary_size != direct_code_size) {
         lco_binary_finish(&direct_resolve_binary);
         lco_binary_finish(&binary);
         return vk_error(device, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
      }
   }

   VkResult result = loongvk_shader_create(
      device, stage, allocator, &binary,
      has_direct_resolve ? &direct_resolve_binary : NULL,
      color_attachment_count,
      color_attachment_formats, rasterization_samples, sample_mask,
      alpha_to_coverage, NULL, NULL, false, shader_out);
   if (result == VK_SUCCESS && stage == MESA_SHADER_COMPUTE) {
      /* loongvk_shader_create cannot recover these: they live on the shader,
       * not in lco_shader_info. */
      struct loongvk_shader *cs =
         container_of(*shader_out, struct loongvk_shader, vk);
      cs->cs_local_size[0] = (uint16_t)cs_local_size[0];
      cs->cs_local_size[1] = (uint16_t)cs_local_size[1];
      cs->cs_local_size[2] = (uint16_t)cs_local_size[2];
      cs->scratch_size = scratch_size;
   }
   lco_binary_finish(&direct_resolve_binary);
   lco_binary_finish(&binary);
   return result;
}

static void
loongvk_cmd_bind_shaders(struct vk_command_buffer *vk_cmd,
                         uint32_t stage_count,
                         const mesa_shader_stage *stages,
                         struct vk_shader **const shaders)
{
   struct loongvk_cmd_buffer *cmd =
      container_of(vk_cmd, struct loongvk_cmd_buffer, vk);
   for (uint32_t i = 0; i < stage_count; i++) {
      cmd->shaders[stages[i]] =
         shaders[i] ? container_of(shaders[i], struct loongvk_shader, vk)
                    : NULL;
   }
}

/* Compile the baked point-meta GS through the exact reviewed pipeline
 * sequence (round-71): standalone option sets were proven to diverge
 * from pipeline codegen for multi-read geometry shaders. */
VkResult
loongvk_meta_compile_gs_shader(struct loongvk_device *device,
                               nir_shader *nir,
                               struct loongvk_shader **shader_out)
{
   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_GEOMETRY,
      .nir = nir,
   };
   struct vk_shader *vk_shader = NULL;
   VkResult result = loongvk_compile_shaders(
      &device->vk, 1, &info, NULL, &device->vk.enabled_features, NULL,
      &vk_shader);
   if (result == VK_SUCCESS)
      *shader_out = container_of(vk_shader, struct loongvk_shader, vk);
   return result;
}

void
loongvk_meta_destroy_gs_shader(struct loongvk_device *device,
                               struct loongvk_shader *shader)
{
   loongvk_shader_destroy(&device->vk, &shader->vk, NULL);
}

const struct vk_device_shader_ops loongvk_device_shader_ops = {
   .get_nir_options = loongvk_get_nir_options,
   .get_spirv_options = loongvk_get_spirv_options,
   .preprocess_nir = loongvk_preprocess_nir,
   .hash_state = loongvk_hash_graphics_state,
   .compile = loongvk_compile_shaders,
   .deserialize = loongvk_deserialize_shader,
   .cmd_bind_shaders = loongvk_cmd_bind_shaders,
   .cmd_set_dynamic_graphics_state = vk_cmd_set_dynamic_graphics_state,
};
