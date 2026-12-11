/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_exec_lower.h"
#include "lco_flags.h"
#include "lco_debug.h"
#include "lco_instruction_selection.h"

static enum lco_status
lco_materialize_global_zero_base(struct lco_isel_context *ctx,
                                 struct lco_index zero_base[2], char *error,
                                 size_t error_size);


/* Looks up a descriptor load already emitted in this block.  Returns true
 * and fills \p descriptor on a hit. */
static bool
lco_descriptor_cache_lookup(struct lco_isel_context *ctx, uint32_t offset,
                            struct lco_index descriptor[4], bool allow)
{
   if (!allow || !ctx->builder.block)
      return false;
   for (unsigned e = 0; e < ctx->descriptor_cache_count; ++e) {
      const struct lco_isel_descriptor_cache_entry *entry =
         &ctx->descriptor_cache[e];
      if (entry->block != ctx->builder.block || entry->offset != offset)
         continue;
      memcpy(descriptor, entry->descriptor, sizeof(entry->descriptor));
      return true;
   }
   return false;
}

static void
lco_descriptor_cache_insert(struct lco_isel_context *ctx, uint32_t offset,
                            const struct lco_index descriptor[4], bool allow)
{
   if (!allow || !ctx->builder.block)
      return;

   /* Later blocks may emit another load into an earlier loop preheader.
    * Keep the block in the lookup key and evict the oldest insertion once
    * the cache fills. All cached values are immutable within their block. */
   if (ctx->descriptor_cache_count == LCO_ISEL_DESCRIPTOR_CACHE_SIZE) {
      --ctx->descriptor_cache_count;
      memmove(ctx->descriptor_cache, ctx->descriptor_cache + 1,
              ctx->descriptor_cache_count * sizeof(ctx->descriptor_cache[0]));
   }
   struct lco_isel_descriptor_cache_entry *entry =
      &ctx->descriptor_cache[ctx->descriptor_cache_count++];
   entry->block = ctx->builder.block;
   entry->offset = offset;
   memcpy(entry->descriptor, descriptor, sizeof(entry->descriptor));
}

enum lco_status
lco_load_buffer_descriptor(struct lco_isel_context *ctx,
                           uint32_t descriptor_offset,
                           struct lco_index descriptor[4], char *error,
                           size_t error_size)
{
   /* Both handle forms read the same fixed descriptor window. */
   const bool cacheable = true;
   if (lco_descriptor_cache_lookup(ctx, descriptor_offset, descriptor,
                                   cacheable))
      return LCO_SUCCESS;

   for (unsigned i = 0; i < 4; i++)
      descriptor[i] = lco_temp(ctx->program, LCO_REG_SGPR);

   if (ctx->options &&
       ctx->options->frontend.vulkan_descriptor_handles_are_indirect) {
      struct lco_index base[2], offset;
      enum lco_status status = lco_resolve_vulkan_descriptor_address(
         ctx, lco_constant(descriptor_offset), 0, base, &offset, error,
         error_size);
      if (status != LCO_SUCCESS)
         return status;
      if (!lco_load_private_record(&ctx->builder, descriptor, base[0], base[1], offset)) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to load indirect buffer descriptor");
      }
      lco_descriptor_cache_insert(ctx, descriptor_offset, descriptor,
                                  cacheable);
      return LCO_SUCCESS;
   }

   if (!lco_load_root_record(&ctx->builder, descriptor, LCO_ABI_CONST_ROOT_LO,
                             descriptor_offset)) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to load buffer descriptor");
   }
   lco_descriptor_cache_insert(ctx, descriptor_offset, descriptor, cacheable);
   return LCO_SUCCESS;
}


enum lco_status
lco_load_texture_buffer_descriptor(struct lco_isel_context *ctx,
                                   uint32_t descriptor_offset,
                                   struct lco_index descriptor[4], char *error,
                                   size_t error_size)
{
   for (unsigned i = 0; i < 4; i++)
      descriptor[i] = lco_temp(ctx->program, LCO_REG_SGPR);

   if (ctx->options &&
       ctx->options->frontend.vulkan_descriptor_handles_are_indirect) {
      struct lco_index base[2], offset;
      enum lco_status status = lco_resolve_vulkan_descriptor_address(
         ctx, lco_constant(descriptor_offset), 0, base, &offset, error,
         error_size);
      if (status != LCO_SUCCESS)
         return status;
      if (!lco_load_private_record(&ctx->builder, descriptor, base[0], base[1], offset)) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to load indirect texture buffer descriptor");
      }
      return LCO_SUCCESS;
   }

   if (!lco_load_root_record(&ctx->builder, descriptor, LCO_ABI_FS_RESOURCE_ROOT_LO,
                             descriptor_offset)) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to load texture buffer descriptor");
   }
   return LCO_SUCCESS;
}


enum lco_status
lco_load_texture_buffer_descriptor_dynamic(struct lco_isel_context *ctx,
                                           struct lco_index descriptor_index,
                                           struct lco_index descriptor[4],
                                           char *error, size_t error_size)
{
   if (ctx->options &&
       ctx->options->frontend.vulkan_descriptor_handles_are_indirect) {
      struct lco_index base[2], offset;
      enum lco_status status = lco_resolve_vulkan_descriptor_address(
         ctx, descriptor_index, 0, base, &offset, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      for (unsigned i = 0; i < 4; i++)
         descriptor[i] = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_load_s_flat_w4(
             &ctx->builder, descriptor[0], descriptor[1], descriptor[2],
             descriptor[3], base[0], base[1], offset)) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to load indirect dynamic texture buffer descriptor");
      }
      return LCO_SUCCESS;
   }

   const struct lco_index computed[2] = {
      lco_temp(ctx->program, LCO_REG_SGPR),
      lco_temp(ctx->program, LCO_REG_SGPR),
   };
   const struct lco_index root_lo =
      lco_fixed(LCO_REG_SGPR, LCO_ABI_FS_RESOURCE_ROOT_LO);
   const struct lco_index root_hi =
      lco_fixed(LCO_REG_SGPR, LCO_ABI_FS_RESOURCE_ROOT_LO + 1);
   if (!lco_build_s_add_i32(&ctx->builder, computed[0], root_lo,
                            descriptor_index) ||
       /* s_add_i32 does not provide a typed carry to the following
        * s_addc.  Recompute it explicitly from the wrapped low word. */
       !lco_build_s_cmp_lt_u32(&ctx->builder,
                               lco_scc(), computed[0],
                                         root_lo) ||
       !lco_build_s_addc_u32(
          &ctx->builder, computed[1], root_hi,
          lco_constant(0), lco_scc())) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to compute a dynamic texture-buffer descriptor address");
   }
   const struct lco_index address[2] = {
      lco_temp(ctx->program, LCO_REG_SGPR),
      lco_temp(ctx->program, LCO_REG_SGPR),
   };
   if (!lco_build_p_parallelcopy_s2(&ctx->builder, address[0], address[1],
                                    computed[0], computed[1])) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to align a dynamic texture-buffer descriptor address");
   }
   for (unsigned i = 0; i < 4; i++)
      descriptor[i] = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_load_s_flat_w4(
           &ctx->builder, descriptor[0], descriptor[1], descriptor[2],
           descriptor[3], address[0], address[1], lco_constant(0))) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to load a dynamic texture-buffer descriptor");
   }
   return LCO_SUCCESS;
}


static enum lco_status
lco_materialize_dynamic_const_root(struct lco_isel_context *ctx,
                                   struct lco_index low,
                                   struct lco_index address[2], char *error,
                                   size_t error_size)
{
   address[0] = lco_temp(ctx->program, LCO_REG_SGPR);
   address[1] = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_p_parallelcopy_s2(
          &ctx->builder, address[0], address[1], low,
          lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO + 1))) {
      const enum lco_status status =
         lco_builder_failure(ctx);
      return lco_isel_error(error, error_size, status,
                            "failed to materialize the dynamic root address");
   }
   return LCO_SUCCESS;
}


static enum lco_status
lco_load_buffer_descriptor_dynamic(struct lco_isel_context *ctx,
                                   struct lco_index descriptor_index,
                                   struct lco_index descriptor[4], char *error,
                                   size_t error_size)
{
   if (ctx->options &&
       ctx->options->frontend.vulkan_descriptor_handles_are_indirect) {
      struct lco_index base[2], offset;
      enum lco_status status = lco_resolve_vulkan_descriptor_address(
         ctx, descriptor_index, 0, base, &offset, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      for (unsigned i = 0; i < 4; i++)
         descriptor[i] = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_load_s_flat_w4(
             &ctx->builder, descriptor[0], descriptor[1], descriptor[2],
             descriptor[3], base[0], base[1], offset)) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to load indirect dynamic buffer descriptor");
      }
      return LCO_SUCCESS;
   }

   /* The hydrated constant root is the 0x100000000 resource VA, so the low
    * word carries every byte offset below 4 GiB and the high word stays at
    * the root high word. */
   const struct lco_index offset = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_s_add_i32(&ctx->builder, offset,
                            lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO),
                            descriptor_index)) {
      const enum lco_status status =
         lco_builder_failure(ctx);
      return lco_isel_error(error, error_size, status,
                            "failed to compute the descriptor address");
   }
   struct lco_index address[2];
   enum lco_status status = lco_materialize_dynamic_const_root(
      ctx, offset, address, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   for (unsigned i = 0; i < 4; i++)
      descriptor[i] = lco_temp(ctx->program, LCO_REG_SGPR);

   if (!lco_build_load_s_flat_w4(
           &ctx->builder, descriptor[0], descriptor[1], descriptor[2],
           descriptor[3], address[0], address[1], lco_constant(0))) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to load a dynamic buffer descriptor");
   }
   return LCO_SUCCESS;
}


static bool
lco_clip_record_handle(const struct lco_isel_context *ctx, uint64_t handle)
{
   return handle == LCO_ABI_CLIP_RECORD_HANDLE &&
          (ctx->program->stage == MESA_SHADER_VERTEX || ctx->program->stage == MESA_SHADER_GEOMETRY);
}

static enum lco_status
lco_resolve_dynamic_descriptor_slot(struct lco_isel_context *ctx,
                                    struct lco_index handle,
                                    struct lco_index pointer[2],
                                    struct lco_index *slot_offset,
                                    char *error, size_t error_size)
{
   const bool cacheable = handle.kind == LCO_INDEX_TEMP && !handle.modifiers;
   if (cacheable && ctx->descriptor_pointer_block == ctx->builder.block &&
       ctx->descriptor_pointer_handle.value == handle.value) {
      memcpy(pointer, ctx->descriptor_set_pointer, sizeof(ctx->descriptor_set_pointer));
      *slot_offset = ctx->descriptor_slot_offset;
      return LCO_SUCCESS;
   }

   struct lco_builder *b = &ctx->builder;
   const unsigned set_bits = util_bitcount(LCO_ABI_VK_DESCRIPTOR_SET_MASK);
   const unsigned stride_shift = util_logbase2(LCO_ABI_VK_DESCRIPTOR_POINTER_STRIDE);
   const struct lco_index root_lo = lco_fixed(LCO_REG_SGPR, LCO_ABI_FS_RESOURCE_ROOT_LO);
   const struct lco_index root_hi = lco_fixed(LCO_REG_SGPR, LCO_ABI_FS_RESOURCE_ROOT_LO + 1);
   const struct lco_index set = lco_temp(ctx->program, LCO_REG_SGPR);
   const struct lco_index displacement = lco_temp(ctx->program, LCO_REG_SGPR);
   const struct lco_index lo = lco_temp(ctx->program, LCO_REG_SGPR);
   const struct lco_index hi = lco_temp(ctx->program, LCO_REG_SGPR);
   const struct lco_index aligned_lo = lco_temp(ctx->program, LCO_REG_SGPR);
   const struct lco_index aligned_hi = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index words[4];
   for (unsigned i = 0; i < ARRAY_SIZE(words); ++i)
      words[i] = lco_temp(ctx->program, LCO_REG_SGPR);
   *slot_offset = lco_temp(ctx->program, LCO_REG_SGPR);

   if (!lco_build_s_bfe_u32(b, set, handle,
                             lco_constant(LCO_ABI_VK_DESCRIPTOR_SET_SHIFT),
                             lco_constant(set_bits)) ||
       !lco_build_s_sll_b32(b, displacement, set, lco_constant(stride_shift)) ||
       !lco_build_s_add_i32(b, lo, root_lo, displacement) ||
       !lco_build_s_cmp_lt_u32(b, lco_scc(), lo, root_lo) ||
       !lco_build_s_addc_u32(b, hi, root_hi, lco_constant(0), lco_scc()) ||
       !lco_build_p_parallelcopy_s2(b, aligned_lo, aligned_hi, lo, hi) ||
       !lco_build_load_s_flat_w4(b, words[0], words[1], words[2], words[3],
                                  aligned_lo, aligned_hi, lco_constant(0)) ||
       !lco_build_s_and_imm_b32(b, *slot_offset, handle,
                                 lco_constant(LCO_ABI_VK_DESCRIPTOR_OFFSET_MASK)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to resolve the dynamic descriptor slot");

   pointer[0] = words[0];
   pointer[1] = words[1];
   if (cacheable) {
      ctx->descriptor_pointer_block = ctx->builder.block;
      ctx->descriptor_pointer_handle = handle;
      memcpy(ctx->descriptor_set_pointer, pointer, sizeof(ctx->descriptor_set_pointer));
      ctx->descriptor_slot_offset = *slot_offset;
   }
   return LCO_SUCCESS;
}

enum lco_status
lco_resolve_vulkan_descriptor_address(struct lco_isel_context *ctx,
                                      struct lco_index handle,
                                      uint32_t extra_offset,
                                      struct lco_index base[2],
                                      struct lco_index *imm_offset,
                                      char *error, size_t error_size)
{
   if (!ctx->options ||
       !ctx->options->frontend.vulkan_descriptor_handles_are_indirect ||
       !imm_offset || extra_offset > LCO_ABI_VK_DESCRIPTOR_OFFSET_MASK)
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid indirect descriptor resolver state");

   if (handle.kind == LCO_INDEX_CONSTANT) {
      const bool gs_records = handle.value == LCO_ABI_LAYER_RECORD_HANDLE &&
                              ctx->program->stage == MESA_SHADER_GEOMETRY;
      const bool fs_invocations = handle.value == LCO_ABI_FS_INVOCATIONS_HANDLE &&
                                  ctx->program->stage == MESA_SHADER_FRAGMENT;
      const bool clip_records = lco_clip_record_handle(ctx, handle.value);
      const bool outline_depth = handle.value == LCO_ABI_OUTLINE_DEPTH_HANDLE &&
                                 ctx->program->stage == MESA_SHADER_FRAGMENT;
      if (gs_records || fs_invocations || clip_records || outline_depth) {
         base[0] = lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO);
         base[1] = lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO + 1);
         uint32_t offset = LCO_ABI_FS_INVOCATIONS_DESCRIPTOR_OFFSET;
         if (clip_records)
            offset = LCO_ABI_CLIP_RECORD_DESCRIPTOR_OFFSET;
         if (gs_records)
            offset = LCO_ABI_LAYER_RECORD_DESCRIPTOR_OFFSET;
         if (outline_depth)
            offset = LCO_ABI_QUERY_DESCRIPTOR_OFFSET;
         *imm_offset = lco_constant(offset + extra_offset);
         return LCO_SUCCESS;
      }
      uint32_t pointer_offset;
      uint32_t offset;
      if (handle.value == LCO_ABI_ADVANCED_BLEND_DESCRIPTOR_HANDLE) {
         pointer_offset = LCO_ABI_ADVANCED_BLEND_POINTER_OFFSET;
         offset = extra_offset;
      } else {
         const uint32_t set =
            handle.value >> LCO_ABI_VK_DESCRIPTOR_SET_SHIFT;
         offset = (handle.value & LCO_ABI_VK_DESCRIPTOR_OFFSET_MASK) +
                  extra_offset;
         if (set > LCO_ABI_VK_DESCRIPTOR_SET_MASK ||
             offset > LCO_ABI_VK_DESCRIPTOR_OFFSET_MASK)
            return lco_isel_error(
               error, error_size, LCO_ERROR_UNSUPPORTED,
               "indirect descriptor handle exceeds set window");
         pointer_offset = set * LCO_ABI_VK_DESCRIPTOR_POINTER_STRIDE;
      }

      struct lco_index pointer[4];
      for (unsigned i = 0; i < ARRAY_SIZE(pointer); i++)
         pointer[i] = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_load_root_record(&ctx->builder, pointer, LCO_ABI_FS_RESOURCE_ROOT_LO,
                                pointer_offset))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to load indirect descriptor set pointer");
      if (offset <= UINT16_MAX) {
         base[0] = pointer[0];
         base[1] = pointer[1];
         *imm_offset = lco_constant(offset);
         return LCO_SUCCESS;
      }

      struct lco_index computed[2] = {
         lco_temp(ctx->program, LCO_REG_SGPR),
         lco_temp(ctx->program, LCO_REG_SGPR),
      };
      base[0] = lco_temp(ctx->program, LCO_REG_SGPR);
      base[1] = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_add_imm_i32(&ctx->builder, computed[0], pointer[0],
                                   lco_constant(offset)) ||
          !lco_build_s_cmp_lt_u32(&ctx->builder,
                                  lco_scc(), computed[0],
                                            pointer[0]) ||
          !lco_build_s_addc_u32(&ctx->builder, computed[1], pointer[1],
                                lco_constant(0),
                                lco_scc()) ||
          !lco_build_p_parallelcopy_s2(&ctx->builder, base[0], base[1],
                                       computed[0], computed[1]))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to fold a large descriptor offset");
      *imm_offset = lco_constant(0);
      return LCO_SUCCESS;
   }

   if (!lco_is_sgpr_value(handle))
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "indirect descriptor handle must be scalar SGPR");

   struct lco_index pointer[2], masked_offset;
   enum lco_status status =
      lco_resolve_dynamic_descriptor_slot(ctx, handle, pointer, &masked_offset,
                                          error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   struct lco_index offset = masked_offset;
   if (extra_offset)
      offset = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index computed[2] = {
      lco_temp(ctx->program, LCO_REG_SGPR),
      lco_temp(ctx->program, LCO_REG_SGPR),
   };
   base[0] = lco_temp(ctx->program, LCO_REG_SGPR);
   base[1] = lco_temp(ctx->program, LCO_REG_SGPR);
   if ((extra_offset &&
        !lco_build_s_add_imm_i32(&ctx->builder, offset, masked_offset,
                                 lco_constant(extra_offset))) ||
       !lco_build_s_add_i32(&ctx->builder, computed[0], pointer[0], offset) ||
       !lco_build_s_cmp_lt_u32(&ctx->builder,
                               lco_scc(), computed[0],
                                         pointer[0]) ||
       !lco_build_s_addc_u32(&ctx->builder, computed[1], pointer[1],
                             lco_constant(0), lco_scc()) ||
       !lco_build_p_parallelcopy_s2(&ctx->builder, base[0], base[1],
                                    computed[0], computed[1]))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to compute indirect descriptor address");

   *imm_offset = lco_constant(0);
   return LCO_SUCCESS;
}


static enum lco_status
lco_select_robust_ubo_load(struct lco_isel_context *ctx,
                           nir_intrinsic_instr *intrinsic,
                           const struct lco_index descriptor[4],
                           struct lco_index byte_offset, char *error,
                           size_t error_size)
{
   const bool wide = intrinsic->def.bit_size == 64;
   const unsigned words = wide ? 2 : intrinsic->def.num_components;
   struct lco_index loaded[LCO_ISEL_MAX_COMPONENTS] = {0};

   for (unsigned i = 0; i < words; ++i) {
      enum lco_status status = lco_build_robust_buffer_load(
         ctx, byte_offset, i * sizeof(uint32_t), sizeof(uint32_t), descriptor,
         &loaded[i], error, error_size);
      if (status != LCO_SUCCESS)
         return status;
   }

   struct lco_isel_value value = {
      .num_components = wide ? 1 : words,
      .bit_size = intrinsic->def.bit_size,
      .contiguity = LCO_ISEL_CONTIGUITY_SCATTERED,
   };
   for (unsigned i = 0; i < words; ++i)
      value.components[i] = loaded[i];
   if (!lco_set_ssa(ctx, &intrinsic->def, value)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid robust load_ubo SSA definition");
   }
   ctx->program->uses_ubo = true;
   return LCO_SUCCESS;
}


static enum lco_status
lco_select_vector_ubo_load(struct lco_isel_context *ctx,
                           nir_intrinsic_instr *intrinsic,
                           const struct lco_index descriptor[4],
                           struct lco_index byte_offset, char *error,
                           size_t error_size)
{
   if ((intrinsic->def.bit_size != 32 && intrinsic->def.bit_size != 64) ||
       !intrinsic->def.num_components ||
       intrinsic->def.num_components > LCO_ISEL_MAX_COMPONENTS ||
       (intrinsic->def.bit_size == 64 &&
        intrinsic->def.num_components > 1)) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "divergent UBO load requires 1-4 component 32-bit or scalar 64-bit data");
   }

   if (intrinsic->def.bit_size == 64) {
      struct lco_index lo = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index hi = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_load_v_buff_b64(&ctx->builder, lo, hi, byte_offset,
                                     descriptor[0], lco_constant(0))) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to build a divergent 64-bit UBO load");
      }
      const struct lco_isel_value value = {
         .num_components = 1,
         .bit_size = 64,
         .contiguity = LCO_ISEL_CONTIGUITY_SCATTERED,
         .components = {lo, hi},
      };
      if (!lco_set_ssa(ctx, &intrinsic->def, value))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid divergent 64-bit UBO SSA definition");
      ctx->program->uses_ubo = true;
      return LCO_SUCCESS;
   }

   struct lco_isel_value value = {
      .num_components = intrinsic->def.num_components,
      .bit_size = 32,
   };
   for (unsigned i = 0; i < value.num_components; ++i)
      value.components[i] = lco_temp(ctx->program, LCO_REG_VGPR);

   struct lco_instr *load = NULL;
   switch (value.num_components) {
   case 1:
      load = lco_build_load_v_buff_b32(
         &ctx->builder, value.components[0], byte_offset, descriptor[0],
         lco_constant(0));
      break;
   case 2:
      load = lco_build_load_v_buff_b64(
         &ctx->builder, value.components[0], value.components[1],
         byte_offset, descriptor[0], lco_constant(0));
      break;
   case 3:
      load = lco_build_load_v_buff_b96(
         &ctx->builder, value.components[0], value.components[1],
         value.components[2], byte_offset, descriptor[0], lco_constant(0));
      break;
   case 4:
      load = lco_build_load_v_buff_b128(
         &ctx->builder, value.components[0], value.components[1],
         value.components[2], value.components[3], byte_offset, descriptor[0],
         lco_constant(0));
      break;
   }
   if (!load) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to build divergent UBO load");
   }
   if (!lco_set_ssa(ctx, &intrinsic->def, value))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid divergent UBO SSA definition");
   ctx->program->uses_ubo = true;
   return LCO_SUCCESS;
}


enum lco_status
lco_select_graphics_load_constant(struct lco_isel_context *ctx,
                                  nir_intrinsic_instr *intrinsic,
                                  char *error, size_t error_size)
{
   struct lco_isel_value index;
   if ((ctx->program->stage != MESA_SHADER_VERTEX &&
        ctx->program->stage != MESA_SHADER_FRAGMENT) ||
       !ctx->options || !ctx->options->frontend.vulkan_descriptor_handles_are_indirect ||
       !lco_get_ssa(ctx, intrinsic->src[0].ssa, &index) ||
       index.num_components != 1 || index.bit_size != 32)
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "shader constants require a Vulkan graphics root and a 32-bit offset");

   struct lco_index descriptor[4];
   for (unsigned i = 0; i < 4; i++)
      descriptor[i] = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_load_root_record(&ctx->builder, descriptor, LCO_ABI_CONST_ROOT_LO,
                             LCO_ABI_SHADER_CONSTANTS_OFFSET))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to load the shader constant descriptor");
   struct lco_index offset;
   enum lco_status status = lco_materialize_vgpr(ctx, index.components[0],
                                                  &offset, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   const uint32_t base = nir_intrinsic_base(intrinsic);
   if (base) {
      struct lco_index adjusted = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_add_imm_u32(&ctx->builder, adjusted, offset, lco_constant(base)))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to form the shader constant offset");
      offset = adjusted;
   }
   return lco_select_vector_ubo_load(ctx, intrinsic, descriptor, offset,
                                      error, error_size);
}

static bool
lco_ubo_load_needs_vector_result(const struct lco_isel_context *ctx,
                                 const nir_intrinsic_instr *intrinsic)
{
   const unsigned block = intrinsic->instr.block->index;
   return intrinsic->def.divergent ||
          (block < ctx->divergent_loop_plan.block_count &&
           lco_divloop_role(&ctx->divergent_loop_plan, block,
                            LCO_DIVLOOP_ROLE_BREAK));
}


static enum lco_status
lco_select_ubo_load_at(struct lco_isel_context *ctx,
                       nir_intrinsic_instr *intrinsic,
                       const struct lco_index descriptor[4], uint64_t byte_offset,
                       char *error, size_t error_size)
{
   if ((ctx->program->stage != MESA_SHADER_VERTEX &&
        ctx->program->stage != MESA_SHADER_FRAGMENT &&
        ctx->program->stage != MESA_SHADER_GEOMETRY &&
        ctx->program->stage != MESA_SHADER_COMPUTE) ||
       (intrinsic->def.bit_size != 32 && intrinsic->def.bit_size != 64) ||
       !intrinsic->def.num_components ||
       intrinsic->def.num_components > LCO_ISEL_MAX_COMPONENTS ||
       (intrinsic->def.bit_size == 64 &&
        intrinsic->def.num_components > 1)) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "UBO load requires up to eight 32-bit components or "
                            "one 64-bit scalar of buffer data");
   }

   const uint64_t alignment = intrinsic->def.bit_size == 64 ? 8 : 4;
   if (byte_offset & (alignment - 1)) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "robust UBO load requires an aligned offset");
   }

   if (ctx->options && ctx->options->pipeline.robust_ubo_access &&
       !(nir_intrinsic_access(intrinsic) & LCO_ACCESS_CHECKED_BYTE_RANGE)) {
      if (byte_offset > UINT32_MAX) {
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "robust UBO byte offset exceeds 32 bits");
      }
      return lco_select_robust_ubo_load(ctx, intrinsic, descriptor,
                                        lco_constant((uint32_t)byte_offset),
                                        error, error_size);
   }

   if (lco_ubo_load_needs_vector_result(ctx, intrinsic)) {
      if (byte_offset > UINT32_MAX) {
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "divergent UBO byte offset exceeds 32 bits");
      }
      struct lco_index address;
      enum lco_status status = lco_materialize_vgpr(
         ctx, lco_constant((uint32_t)byte_offset), &address, error,
         error_size);
      if (status != LCO_SUCCESS)
         return status;
      return lco_select_vector_ubo_load(ctx, intrinsic, descriptor, address,
                                        error, error_size);
   }

   const unsigned components = intrinsic->def.num_components;
   if (intrinsic->def.bit_size == 64) {
      /* Scalar 64-bit load: two 32-bit scalar constant-buffer reads. */
      if (byte_offset & 7) {
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "64-bit load_ubo requires an aligned offset");
      }
      struct lco_index lo = lco_temp(ctx->program, LCO_REG_SGPR);
      struct lco_index hi = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_load_s_buff_w1(
             &ctx->builder, lo, descriptor[0], descriptor[1], descriptor[2],
             descriptor[3], lco_constant(byte_offset)) ||
          !lco_build_load_s_buff_w1(
             &ctx->builder, hi, descriptor[0], descriptor[1], descriptor[2],
             descriptor[3], lco_constant(byte_offset + 4))) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to build a 64-bit constant-buffer load");
      }
      const struct lco_isel_value value = {
         .num_components = 1,
         .bit_size = 64,
         .contiguity = LCO_ISEL_CONTIGUITY_SCATTERED,
         .components = {lo, hi},
      };
      if (!lco_set_ssa(ctx, &intrinsic->def, value))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid 64-bit load_ubo SSA definition");
      ctx->program->uses_ubo = true;
      return LCO_SUCCESS;
   }

   const uint64_t last_offset = byte_offset + (components - 1) * 4;
   if ((byte_offset & 3) || last_offset > LCO_SCALAR_MEMORY_OFFSET_MAX) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "load_ubo range is outside the aligned 20-bit scalar-load window");
   }

   /* Sized by the component cap, not by the vec4 the fast path uses: the
    * scalar fallback below fills one entry per component, and the gate above
    * admits up to LCO_ISEL_MAX_COMPONENTS of them. */
   struct lco_index loaded[LCO_ISEL_MAX_COMPONENTS];
   const unsigned first_component = (byte_offset & 15) / 4;
   const bool fits_one_vec4 =
      components <= 4 && first_component + components <= 4;
   /* Register-pressure retry: a four-register group has to be 4-aligned and
    * holds all four words until the last component is read, so a
    * component-major consumer fragments the SGPR file.  The scalar path below
    * has neither constraint. */
   const bool scalar_rows =
      ctx->options && ctx->options->scalar_ubo_rows;
   if (components > 1 && fits_one_vec4 && !scalar_rows) {
      for (unsigned i = 0; i < 4; ++i)
         loaded[i] = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_load_s_buff_w4(
             &ctx->builder, loaded[0], loaded[1], loaded[2], loaded[3],
             descriptor[0], descriptor[1], descriptor[2], descriptor[3],
             lco_constant(byte_offset & ~UINT64_C(15)))) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to build vector constant-buffer load");
      }
   } else {
      for (unsigned i = 0; i < components; ++i) {
         loaded[i] = lco_temp(ctx->program, LCO_REG_SGPR);
         if (!lco_build_load_s_buff_w1(
                &ctx->builder, loaded[i], descriptor[0], descriptor[1],
                descriptor[2], descriptor[3],
                lco_constant(byte_offset + i * 4))) {
            return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                                  "failed to build scalar constant-buffer load");
         }
      }
   }

   struct lco_isel_value value = {
      .num_components = components,
      .bit_size = 32,
   };
   for (unsigned i = 0; i < components; ++i)
      value.components[i] = loaded[(components > 1 && fits_one_vec4 &&
                                    !scalar_rows)
                                      ? first_component + i
                                      : i];
   if (!lco_set_ssa(ctx, &intrinsic->def, value))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid load_ubo SSA definition");
   ctx->program->uses_ubo = true;
   return LCO_SUCCESS;
}


/* Fold a wave-uniform offset into the descriptor base for a scalar buffer
 * load. The scalar row leaves the byte-size field unenforced. The caller
 * routes robust loads through explicit bounds checking. */
static enum lco_status
lco_select_uniform_dynamic_ubo_load(struct lco_isel_context *ctx,
                                    nir_intrinsic_instr *intrinsic,
                                    const struct lco_index descriptor[4],
                                    struct lco_index offset, char *error,
                                    size_t error_size)
{
   const unsigned components = intrinsic->def.num_components;
   const unsigned bit_size = intrinsic->def.bit_size;
   if ((bit_size != 32 && !(bit_size == 64 && components == 1)) ||
       !components || components > LCO_ISEL_MAX_COMPONENTS)
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "uniform dynamic UBO load requires 32-bit "
                            "components or one scalar 64-bit value");

   struct lco_index shifted_base[2] = {
      lco_temp(ctx->program, LCO_REG_SGPR),
      lco_temp(ctx->program, LCO_REG_SGPR),
   };
   if (!lco_build_s_add_u32(&ctx->builder, shifted_base[0], descriptor[0],
                            offset) ||
       !lco_build_s_cmp_lt_u32(&ctx->builder,
                               lco_scc(), shifted_base[0],
                               descriptor[0]) ||
       !lco_build_s_addc_u32(&ctx->builder, shifted_base[1], descriptor[1],
                             lco_constant(0),
                             lco_scc())) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to fold a uniform dynamic UBO offset into "
                            "the descriptor base");
   }

   /* Put the shifted base and the original size and flags into a naturally
    * aligned scalar descriptor group. */
   struct lco_index shifted[4];
   for (unsigned i = 0; i < 4; ++i)
      shifted[i] = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_p_parallelcopy_s4(&ctx->builder, shifted[0], shifted[1],
                                    shifted[2], shifted[3], shifted_base[0],
                                    shifted_base[1], descriptor[2], descriptor[3]))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to align a uniform dynamic UBO descriptor group");

   struct lco_isel_value value = {
      .num_components = components,
      .bit_size = bit_size,
   };
   const unsigned words = components * (bit_size / 32);
   for (unsigned i = 0; i < words; ++i)
      value.components[i] = lco_temp(ctx->program, LCO_REG_SGPR);

   /* The shifted descriptor starts at the access. Only use a wide load
    * for a complete aligned row, and honor scalar-row allocation retry. */
   if (words == 4 && nir_intrinsic_align(intrinsic) >= 16 &&
       !(ctx->options && ctx->options->scalar_ubo_rows)) {
      if (!lco_build_load_s_buff_w4(
             &ctx->builder, value.components[0], value.components[1],
             value.components[2], value.components[3], shifted[0], shifted[1],
             shifted[2], shifted[3], lco_constant(0)))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to build a uniform dynamic UBO row load");
   } else {
      for (unsigned i = 0; i < words; ++i) {
         if (!lco_build_load_s_buff_w1(
                &ctx->builder, value.components[i], shifted[0],
                shifted[1], shifted[2], shifted[3],
                lco_constant(i * 4)))
            return lco_isel_error(
               error, error_size, lco_builder_failure(ctx) ,
               "failed to build a uniform dynamic constant-buffer load");
      }
   }
   if (!lco_set_ssa(ctx, &intrinsic->def, value))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid uniform dynamic UBO SSA definition");
   ctx->program->uses_ubo = true;
   return LCO_SUCCESS;
}


static enum lco_status
lco_select_dynamic_ubo_load(struct lco_isel_context *ctx,
                            nir_intrinsic_instr *intrinsic,
                            const struct lco_index descriptor[4], char *error,
                            size_t error_size)
{
   /* The per-lane buffer load is stage-agnostic; a geometry shader can read a
    * UBO member dynamically (an ivec4 member with a runtime component index),
    * so admit them here.  Compute reaches the same per-lane form for a
    * dynamically indexed UBO member. */
   const bool supported_stage =
      ctx->program->stage == MESA_SHADER_VERTEX ||
      ctx->program->stage == MESA_SHADER_FRAGMENT ||
      ctx->program->stage == MESA_SHADER_GEOMETRY ||
      ctx->program->stage == MESA_SHADER_COMPUTE;
   if (!supported_stage ||
       (intrinsic->def.bit_size != 32 && intrinsic->def.bit_size != 64) ||
       !intrinsic->def.num_components ||
       intrinsic->def.num_components > LCO_ISEL_MAX_COMPONENTS ||
       (intrinsic->def.bit_size == 64 &&
        intrinsic->def.num_components > 1)) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "dynamic UBO load requires up to eight 32-bit "
                            "components or one 64-bit scalar of buffer data");
   }

   struct lco_isel_value offset;
   if (!lco_get_ssa(ctx, intrinsic->src[1].ssa, &offset) ||
       offset.num_components != 1 || offset.bit_size != 32) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "dynamic UBO byte offset must be scalar 32-bit SSA");
   }

   /* A wave-uniform offset stays in the scalar file: the access moves to the
    * buffer row with the offset folded into the descriptor base.  Robust accesses keep the vector row, whose clamp path
    * reads the descriptor bound explicitly. */
   if (lco_is_sgpr_value(offset.components[0]) &&
       !(ctx->options && ctx->options->pipeline.robust_ubo_access))
      return lco_select_uniform_dynamic_ubo_load(ctx, intrinsic, descriptor,
                                                 offset.components[0], error,
                                                 error_size);

   struct lco_index byte_offset;
   /* load_v_buff takes a per-lane VGPR address.  Uniform loop indices are
    * represented as SGPR values in LCO, so do not pass them through the VOP
    * selector unchanged. */
   enum lco_status status = lco_materialize_vgpr(
      ctx, offset.components[0], &byte_offset, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   if (ctx->options && ctx->options->pipeline.robust_ubo_access &&
       !(nir_intrinsic_access(intrinsic) & LCO_ACCESS_CHECKED_BYTE_RANGE)) {
      return lco_select_robust_ubo_load(ctx, intrinsic, descriptor,
                                        byte_offset, error, error_size);
   }

   return lco_select_vector_ubo_load(ctx, intrinsic, descriptor, byte_offset,
                                     error, error_size);
}


static uint32_t
lco_ubo_descriptor_base(const struct lco_isel_context *ctx)
{
   switch (ctx->program->stage) {
   case MESA_SHADER_COMPUTE:
      return LCO_ABI_CS_UBO_DESCRIPTOR_OFFSET;
   case MESA_SHADER_VERTEX:
      return LCO_ABI_VS_UBO_DESCRIPTOR_OFFSET;
   case MESA_SHADER_GEOMETRY:
      return LCO_ABI_GS_UBO_DESCRIPTOR_OFFSET;
   default:
      return LCO_ABI_FS_UBO_DESCRIPTOR_OFFSET;
   }
}


/* Translate a Gallium UBO descriptor index (0 = ordinary uniforms,
 * 1..12 = uniform blocks) to the const-root byte offset of its packed
 * descriptor. */
static enum lco_status
lco_ubo_descriptor_offset(const struct lco_isel_context *ctx,
                          uint32_t descriptor_index, uint32_t *offset,
                          char *error, size_t error_size)
{
   if (!descriptor_index) {
      *offset = 0;
      return LCO_SUCCESS;
   }
   if (descriptor_index > LCO_ABI_MAX_UBO_DESCRIPTORS) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "UBO descriptor index exceeds the packed table");
   }
   *offset = lco_ubo_descriptor_base(ctx) +
             (descriptor_index - 1) * LCO_ABI_UBO_DESCRIPTOR_STRIDE;
   return LCO_SUCCESS;
}


static enum lco_status
lco_load_ubo_descriptor_dynamic(struct lco_isel_context *ctx,
                                struct lco_index descriptor_index,
                                struct lco_index descriptor[4], char *error,
                                size_t error_size)
{
   const uint32_t base = lco_ubo_descriptor_base(ctx);
   struct lco_index slot = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index scaled = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index relative = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index offset = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_s_sub_imm_i32(&ctx->builder, slot, descriptor_index,
                                lco_constant(1)) ||
       !lco_build_s_mul_imm_i32(&ctx->builder, scaled, slot,
                                lco_constant(LCO_ABI_UBO_DESCRIPTOR_STRIDE)) ||
       !lco_build_s_add_imm_i32(&ctx->builder, relative, scaled,
                                lco_constant(base)) ||
       !lco_build_s_add_i32(&ctx->builder, offset,
                            lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO),
                            relative)) {
      const enum lco_status status =
         lco_builder_failure(ctx);
      return lco_isel_error(error, error_size, status,
                            "failed to compute the UBO descriptor address");
   }
   struct lco_index address[2];
   enum lco_status status = lco_materialize_dynamic_const_root(
      ctx, offset, address, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   for (unsigned i = 0; i < 4; ++i)
      descriptor[i] = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_load_s_flat_w4(
          &ctx->builder, descriptor[0], descriptor[1], descriptor[2],
          descriptor[3], address[0], address[1], lco_constant(0))) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to load a dynamic UBO descriptor");
   }
   return LCO_SUCCESS;
}


static uint32_t
lco_ssbo_descriptor_base(const struct lco_isel_context *ctx)
{
   return ctx->program->stage == MESA_SHADER_COMPUTE
             ? LCO_ABI_CS_SSBO_DESCRIPTOR_OFFSET
             : ctx->program->stage == MESA_SHADER_VERTEX
                  ? LCO_ABI_VS_SSBO_DESCRIPTOR_OFFSET
                  : ctx->program->stage == MESA_SHADER_GEOMETRY
                       ? LCO_ABI_GS_SSBO_DESCRIPTOR_OFFSET
                       : LCO_ABI_FS_SSBO_DESCRIPTOR_OFFSET;
}


static enum lco_status
lco_ssbo_descriptor_offset(const struct lco_isel_context *ctx,
                           uint32_t descriptor_index, uint32_t *offset,
                           char *error, size_t error_size)
{
   if (descriptor_index >= LCO_ABI_MAX_SSBO_DESCRIPTORS) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "SSBO descriptor index exceeds the packed table");
   }
   *offset = lco_ssbo_descriptor_base(ctx) +
             descriptor_index * LCO_ABI_SSBO_DESCRIPTOR_STRIDE;
   return LCO_SUCCESS;
}


static enum lco_status
lco_load_ssbo_descriptor_dynamic(struct lco_isel_context *ctx,
                                 struct lco_index descriptor_index,
                                 struct lco_index descriptor[4], char *error,
                                 size_t error_size)
{
   struct lco_index slot = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index scaled = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index relative = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index offset = lco_temp(ctx->program, LCO_REG_SGPR);
   /* Resource-array OOB is undefined in GL, but clamping here prevents an
    * untrusted dynamic slot from escaping the packed descriptor table. */
   if (!lco_build_s_min_imm_u32(
          &ctx->builder, slot, descriptor_index,
          lco_constant(LCO_ABI_MAX_SSBO_DESCRIPTORS - 1)) ||
       !lco_build_s_mul_imm_i32(
          &ctx->builder, scaled, slot,
          lco_constant(LCO_ABI_SSBO_DESCRIPTOR_STRIDE)) ||
       !lco_build_s_add_imm_i32(
          &ctx->builder, relative, scaled,
          lco_constant(lco_ssbo_descriptor_base(ctx))) ||
       !lco_build_s_add_i32(
          &ctx->builder, offset,
          lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO), relative)) {
      const enum lco_status status =
         lco_builder_failure(ctx);
      return lco_isel_error(error, error_size, status,
                            "failed to compute the SSBO descriptor address");
   }
   struct lco_index address[2];
   enum lco_status status = lco_materialize_dynamic_const_root(
      ctx, offset, address, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   for (unsigned i = 0; i < 4; ++i)
      descriptor[i] = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_load_s_flat_w4(
          &ctx->builder, descriptor[0], descriptor[1], descriptor[2],
          descriptor[3], address[0], address[1], lco_constant(0))) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to load a dynamic SSBO descriptor");
   }
   return LCO_SUCCESS;
}


/* Fetch the four-word buffer descriptor for one memory intrinsic.
 *
 * Three callers (the atomic, the compare-swap and the 64-bit paths) choose
 * between the same three loaders with the same arguments - the largest copy in
 * the tree according to cleanliness.py --list.  The choice is one rule, so it
 * lives here: a constant descriptor offset, an SSBO slot index, or a dynamic
 * buffer index. */
static enum lco_status
lco_fetch_buffer_descriptor(struct lco_isel_context *ctx, bool const_descriptor,
                            uint32_t descriptor_offset,
                            struct lco_index descriptor_index,
                            struct lco_index descriptor[4], char *error,
                            size_t error_size)
{
   if (const_descriptor)
      return lco_load_buffer_descriptor(ctx, descriptor_offset, descriptor,
                                        error, error_size);
   if (ctx->options && ctx->options->frontend.ssbo_descriptor_indices_are_slots)
      return lco_load_ssbo_descriptor_dynamic(ctx, descriptor_index, descriptor,
                                              error, error_size);
   return lco_load_buffer_descriptor_dynamic(ctx, descriptor_index, descriptor,
                                             error, error_size);
}


enum lco_status
lco_select_load_ubo(struct lco_isel_context *ctx,
                    nir_intrinsic_instr *intrinsic, char *error,
                    size_t error_size)
{
   struct lco_index descriptor[4];
   enum lco_status status;
   const bool descriptor_slots =
      ctx->options && ctx->options->frontend.ubo_descriptor_indices_are_slots;
   const bool indirect_descriptors =
      ctx->options &&
      ctx->options->frontend.vulkan_descriptor_handles_are_indirect;
   if (nir_src_is_const(intrinsic->src[0])) {
      const uint32_t descriptor_value = nir_src_as_uint(intrinsic->src[0]);
      uint32_t descriptor_offset = descriptor_value;
      if (descriptor_slots) {
         status = lco_ubo_descriptor_offset(
            ctx, descriptor_value, &descriptor_offset, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      } else if (indirect_descriptors
                    ? (descriptor_value >
                          ((LCO_ABI_VK_DESCRIPTOR_SET_MASK
                            << LCO_ABI_VK_DESCRIPTOR_SET_SHIFT) |
                           LCO_ABI_VK_DESCRIPTOR_OFFSET_MASK) ||
                       (descriptor_value & 0xf))
                    : descriptor_value > 0xfffff) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "UBO descriptor exceeds the reviewed root window");
      }
      status = lco_load_buffer_descriptor(
         ctx, descriptor_offset, descriptor, error, error_size);
   } else {
      if (nir_src_num_components(intrinsic->src[0]) != 1) {
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "load_ubo descriptor must be a scalar index");
      }
      struct lco_isel_value descriptor_index;
      if (!lco_get_ssa(ctx, intrinsic->src[0].ssa, &descriptor_index) ||
          descriptor_index.num_components != 1 ||
          descriptor_index.bit_size != 32 ||
          !lco_is_sgpr_value(descriptor_index.components[0])) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "load_ubo descriptor index must be a scalar 32-bit SGPR");
      }
      status = descriptor_slots
                  ? lco_load_ubo_descriptor_dynamic(
                       ctx, descriptor_index.components[0], descriptor, error,
                       error_size)
                  : lco_load_buffer_descriptor_dynamic(
                       ctx, descriptor_index.components[0], descriptor, error,
                       error_size);
   }
   if (status != LCO_SUCCESS)
      return status;

   if (!nir_src_is_const(intrinsic->src[1]))
      return lco_select_dynamic_ubo_load(ctx, intrinsic, descriptor, error,
                                         error_size);

   return lco_select_ubo_load_at(ctx, intrinsic, descriptor,
                                 nir_src_as_uint(intrinsic->src[1]), error,
                                 error_size);
}


enum lco_status
lco_select_load_ubo_vec4(struct lco_isel_context *ctx,
                         nir_intrinsic_instr *intrinsic, char *error,
                         size_t error_size)
{
   const bool descriptor_slots =
      ctx->options && ctx->options->frontend.ubo_descriptor_indices_are_slots;
   const bool indirect_descriptors =
      ctx->options &&
      ctx->options->frontend.vulkan_descriptor_handles_are_indirect;
   const uint32_t descriptor_value =
      nir_src_is_const(intrinsic->src[0])
         ? nir_src_as_uint(intrinsic->src[0]) : 0;
   if (!nir_src_is_const(intrinsic->src[0]) ||
       (descriptor_slots &&
        descriptor_value > LCO_ABI_MAX_UBO_DESCRIPTORS) ||
       (!descriptor_slots &&
        (indirect_descriptors
            ? (descriptor_value >
                  ((LCO_ABI_VK_DESCRIPTOR_SET_MASK
                    << LCO_ABI_VK_DESCRIPTOR_SET_SHIFT) |
                   LCO_ABI_VK_DESCRIPTOR_OFFSET_MASK) ||
               (descriptor_value & 0xf))
            : descriptor_value > 0xfffff)) ||
       !nir_src_is_const(intrinsic->src[1])) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "load_ubo_vec4 requires a constant descriptor and byte offset");
   }

   const uint64_t vec4_offset =
      (uint64_t)nir_intrinsic_base(intrinsic) +
      nir_src_as_uint(intrinsic->src[1]);
   const uint64_t component = nir_intrinsic_component(intrinsic);
   if (component + intrinsic->def.num_components > 4 ||
       vec4_offset > UINT64_MAX / 16) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "load_ubo_vec4 range is invalid");
   }

   uint32_t descriptor_offset = nir_src_as_uint(intrinsic->src[0]);
   enum lco_status status = LCO_SUCCESS;
   if (descriptor_slots) {
      status = lco_ubo_descriptor_offset(
         ctx, nir_src_as_uint(intrinsic->src[0]), &descriptor_offset, error,
         error_size);
      if (status != LCO_SUCCESS)
         return status;
   }
   struct lco_index descriptor[4];
   status = lco_load_buffer_descriptor(
      ctx, descriptor_offset, descriptor, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   return lco_select_ubo_load_at(ctx, intrinsic, descriptor,
                                 vec4_offset * 16 + component * 4, error,
                                 error_size);
}


/* Defined below (shared with the SSBO paths): build one flat scalar load of
 * 1-4 dwords from a 64-bit vector address and a scalar zero base. */
static struct lco_instr *
lco_build_global_load_group(struct lco_isel_context *ctx,
                            struct lco_index result[4], unsigned dwords,
                            const struct lco_index address[2],
                            const struct lco_index zero_base[2]);

/* Common flat push-constant load: one 16-byte scalar load off the stage
 * root pair, then the SSA value. */
static enum lco_status
lco_emit_flat_push_constant_load(struct lco_isel_context *ctx,
                                 nir_intrinsic_instr *intrinsic,
                                 unsigned root_lo, uint32_t push_base,
                                 uint64_t byte_offset, bool wide,
                                 unsigned components, char *error,
                                 size_t error_size)
{
struct lco_index loaded[4];
const unsigned first_component = (byte_offset & 15) / 4;
const unsigned loaded_components = wide ? 2 : components;
const bool fits_one_vec4 = first_component + loaded_components <= 4;
if (!fits_one_vec4) {
   return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                         "wide push-constant load crosses a staged vec4 boundary");
}
for (unsigned i = 0; i < 4; ++i)
   loaded[i] = lco_temp(ctx->program, LCO_REG_SGPR);
if (!lco_load_root_record(&ctx->builder, loaded, root_lo,
                          push_base + (byte_offset & ~15))) {
   return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                         "failed to build push-constant load");
}

struct lco_isel_value value = {
   .num_components = wide ? 1 : components,
   .bit_size = wide ? 64 : 32,
};
for (unsigned i = 0; i < loaded_components; ++i)
   value.components[i] = loaded[fits_one_vec4 ? first_component + i : i];
if (!lco_set_ssa(ctx, &intrinsic->def, value))
   return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                         "invalid push-constant SSA definition");
ctx->program->uses_ubo = true;
   return LCO_SUCCESS;
}

static bool
lco_push_row_has_scalar_use(const nir_def *def)
{
   nir_foreach_use(use, def) {
      const nir_instr *instr = nir_src_use_instr(use);
      if (instr->type != nir_instr_type_alu)
         continue;
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      const nir_alu_type base_type =
         nir_alu_type_get_base_type(nir_op_infos[alu->op].output_type);
      if (!alu->def.divergent && !nir_op_is_vec_or_mov(alu->op) &&
          (base_type == nir_type_int || base_type == nir_type_uint ||
           base_type == nir_type_bool))
         return true;
   }
   return false;
}

static enum lco_status
lco_select_uniform_compute_push_row(struct lco_isel_context *ctx,
                                    nir_intrinsic_instr *intrinsic,
                                    struct lco_index offset, uint32_t staging_offset,
                                    char *error, size_t error_size)
{
   const struct lco_index root_lo = lco_fixed(LCO_REG_SGPR, LCO_ABI_CS_KERNARG_SGPR_LO);
   const struct lco_index root_hi = lco_fixed(LCO_REG_SGPR, LCO_ABI_CS_KERNARG_SGPR_LO + 1);
   const struct lco_index lo = lco_temp(ctx->program, LCO_REG_SGPR);
   const struct lco_index hi = lco_temp(ctx->program, LCO_REG_SGPR);
   const struct lco_index pair_lo = lco_temp(ctx->program, LCO_REG_SGPR);
   const struct lco_index pair_hi = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_isel_value value = {.num_components = 4, .bit_size = 32};
   for (unsigned i = 0; i < 4; ++i)
      value.components[i] = lco_temp(ctx->program, LCO_REG_SGPR);

   if (!lco_build_s_add_u32(&ctx->builder, lo, root_lo, offset) ||
       !lco_build_s_cmp_lt_u32(&ctx->builder, lco_scc(), lo, root_lo) ||
       !lco_build_s_addc_u32(&ctx->builder, hi, root_hi, lco_constant(0), lco_scc()) ||
       !lco_build_p_parallelcopy_s2(&ctx->builder, pair_lo, pair_hi, lo, hi) ||
       !lco_build_load_s_flat_w4(&ctx->builder, value.components[0], value.components[1],
                                value.components[2], value.components[3], pair_lo,
                                pair_hi, lco_constant(staging_offset)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to build a uniform compute push-constant row");

   if (!lco_set_ssa(ctx, &intrinsic->def, value))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid uniform compute push-constant SSA definition");
   ctx->program->uses_ubo = true;
   return LCO_SUCCESS;
}

enum lco_status
lco_select_load_push_constant(struct lco_isel_context *ctx,
                              nir_intrinsic_instr *intrinsic, char *error,
                              size_t error_size)
{
   const bool wide = intrinsic->def.bit_size == 64;
   const bool graphics_stage =
      ctx->program->stage == MESA_SHADER_VERTEX ||
      ctx->program->stage == MESA_SHADER_GEOMETRY ||
      ctx->program->stage == MESA_SHADER_FRAGMENT;
   /* Compute has no constant-root register: its push constants are staged in
    * the kernarg buffer and reached through s[6:7], so they take the separate
    * path below rather than being refused.  See the caller's note. */
   const bool compute_staged =
      ctx->program->stage == MESA_SHADER_COMPUTE && ctx->options &&
      ctx->options->abi.cs_push_constant_staged;
   if ((!graphics_stage && !compute_staged) ||
       (!wide && intrinsic->def.bit_size != 32) ||
       !intrinsic->def.num_components ||
       intrinsic->def.num_components > LCO_ISEL_MAX_COMPONENTS ||
       (wide && intrinsic->def.num_components != 1)) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "push-constant loads require 1-4 component 32-bit or scalar 64-bit data from a staged source");
   }
   const unsigned components = intrinsic->def.num_components;
   const uint32_t base_offset = nir_intrinsic_base(intrinsic);
   const bool dynamic_offset = !nir_src_is_const(intrinsic->src[0]);
   uint32_t byte_offset = dynamic_offset ? 0 :
      (uint32_t)nir_src_as_uint(intrinsic->src[0]) + base_offset;
   const uint64_t access_size = wide ? 8 : (uint64_t)components * 4;
   const uint64_t declared_end = (uint64_t)base_offset +
      (nir_intrinsic_range(intrinsic) ? nir_intrinsic_range(intrinsic) :
       access_size);
   const uint64_t end_offset = (uint64_t)byte_offset + access_size;
   /* Compute stages the same 256-byte window, but at the driver-chosen offset
    * inside the kernarg buffer rather than at the graphics constant-root
    * offset, and it is reached through s[6:7] instead of s[4:5].  There are no
    * draw parameters after it, so the graphics hidden-field carve-out below
    * does not apply. */
   const uint32_t push_base =
      compute_staged ? ctx->options->abi.cs_push_constant_offset
                     : LCO_ABI_PUSH_CONSTANT_OFFSET;
   const unsigned root_lo =
      compute_staged ? LCO_ABI_CS_KERNARG_SGPR_LO : LCO_ABI_CONST_ROOT_LO;
   if (compute_staged) {
      if (dynamic_offset) {
         /* Compute push constants use the kernarg pointer in s[6:7]. Keep
          * an aligned uniform row scalar when later ALU can use it there. */
         struct lco_isel_value dynamic_value;
         if (!lco_get_ssa(ctx, intrinsic->src[0].ssa, &dynamic_value) ||
             dynamic_value.num_components != 1 ||
             dynamic_value.bit_size != 32) {
            return lco_isel_error(
               error, error_size, LCO_ERROR_UNSUPPORTED,
               "dynamic push-constant offset must be scalar 32-bit SSA");
         }
         const uint32_t staging_offset = push_base + base_offset;
         if (!wide && components == 4 && !(staging_offset & 15) &&
             staging_offset <= 0xfffff && nir_intrinsic_align(intrinsic) >= 16 &&
             nir_intrinsic_range(intrinsic) && declared_end <= LCO_ABI_PUSH_CONSTANT_MAX &&
             lco_is_sgpr_value(dynamic_value.components[0]) &&
             lco_push_row_has_scalar_use(&intrinsic->def)) {
            return lco_select_uniform_compute_push_row(
               ctx, intrinsic, dynamic_value.components[0], staging_offset, error, error_size);
         }
         struct lco_index offset_index;
         enum lco_status offset_status = lco_materialize_vgpr(
            ctx, dynamic_value.components[0], &offset_index, error, error_size);
         if (offset_status != LCO_SUCCESS)
            return offset_status;
         if (staging_offset) {
            struct lco_index adjusted = lco_temp(ctx->program, LCO_REG_VGPR);
            if (!lco_build_v_add_imm_u32(&ctx->builder, adjusted, offset_index,
                                         lco_constant(staging_offset)))
               return lco_isel_error(
                  error, error_size, lco_builder_failure(ctx) ,
                  "failed to form the dynamic push-constant offset");
            offset_index = adjusted;
         }
         const struct lco_index base_lo =
            lco_fixed(LCO_REG_SGPR, LCO_ABI_CS_KERNARG_SGPR_LO);
         const struct lco_index base_hi =
            lco_fixed(LCO_REG_SGPR, LCO_ABI_CS_KERNARG_SGPR_LO + 1);
         const struct lco_index low = lco_temp(ctx->program, LCO_REG_VGPR);
         const struct lco_index carry = lco_temp(ctx->program, LCO_REG_SGPR);
         const struct lco_index high = lco_temp(ctx->program, LCO_REG_VGPR);
         struct lco_index address[2] = {
            lco_temp(ctx->program, LCO_REG_VGPR),
            lco_temp(ctx->program, LCO_REG_VGPR),
         };
         if (!lco_build_v_add_u32(&ctx->builder, low, carry, base_lo,
                                  offset_index) ||
             !lco_build_v_addc_u32(&ctx->builder, high, base_hi, lco_constant(0), carry) ||
             !lco_build_p_parallelcopy2(&ctx->builder, address[0], address[1],
                                        low, high))
            return lco_isel_error(
               error, error_size, lco_builder_failure(ctx) ,
               "failed to form the dynamic push-constant address");
         struct lco_index zero_base[2];
         enum lco_status zero_status = lco_materialize_global_zero_base(
            ctx, zero_base, error, error_size);
         if (zero_status != LCO_SUCCESS)
            return zero_status;
         struct lco_isel_value dynamic_loaded = {
            .num_components = components,
            .bit_size = wide ? 64 : 32,
         };
         const unsigned dynamic_dwords = wide ? 2 : components;
         struct lco_index dynamic_regs[4];
         if (dynamic_dwords > ARRAY_SIZE(dynamic_regs))
            return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                                  "dynamic push-constant load exceeds a vector row");
         for (unsigned i = 0; i < dynamic_dwords; ++i)
            dynamic_regs[i] = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_global_load_group(ctx, dynamic_regs, dynamic_dwords,
                                          address, zero_base))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                                  "failed to build the dynamic push-constant load");
         for (unsigned i = 0; i < components; ++i)
            dynamic_loaded.components[i] = dynamic_regs[i];
         if (!lco_set_ssa(ctx, &intrinsic->def, dynamic_loaded))
            return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                                  "invalid dynamic push-constant SSA definition");
         ctx->program->uses_ubo = true;
         return LCO_SUCCESS;
      }
      /* Compute has no draw-parameter block, but it has a driver-hidden
       * window at the same relative position: the scratch segment address and
       * the two factors that linearise a dispatch (see lco_abi.h).  Only a
       * zero-range driver-generated access may reach it. */
      const bool driver_hidden_scratch =
         nir_intrinsic_range(intrinsic) == 0 &&
         byte_offset >= LCO_ABI_CS_HIDDEN_OFFSET &&
         (uint64_t)byte_offset + access_size <=
            LCO_ABI_CS_HIDDEN_OFFSET + LCO_ABI_CS_HIDDEN_SIZE;
      /* The draw-parameter dwords that follow the public window resolve
       * against the same root in every stage: the cube lowering's viewport
       * scales, sampler filter flags and LOD clamp all live there.  Compute
       * has no draw-parameter block - the frontend leaves that span cleared -
       * but the accesses still have to be admitted, or a compute shader that
       * samples a cube cannot be compiled at all.  This is exactly the window
       * the graphics arm below calls driver_hidden_draw_param. */
      const bool driver_hidden_draw_param =
         nir_intrinsic_range(intrinsic) == 0 &&
         byte_offset >= LCO_ABI_CS_HIDDEN_OFFSET &&
         (uint64_t)byte_offset + access_size <=
            LCO_ABI_CS_HIDDEN_OFFSET + LCO_ABI_DRAW_PARAMS_SIZE;
      const bool hidden_window =
         driver_hidden_scratch || driver_hidden_draw_param;
      if ((byte_offset & 3) ||
          (end_offset > LCO_ABI_PUSH_CONSTANT_MAX && !hidden_window) ||
          (declared_end > LCO_ABI_PUSH_CONSTANT_MAX && !hidden_window)) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "push-constant range is outside the staged 256-byte window");
      }
   } else {
      const uint32_t hidden_offset =
         LCO_ABI_DRAW_PARAMS_OFFSET - LCO_ABI_PUSH_CONSTANT_OFFSET;
      /* Driver-generated private fields (for example the advanced-blend
       * stride) use a zero NIR range and live immediately after the public
       * Vulkan window.  SPIR-V push-constant accesses carry a non-zero range;
       * keep those accesses strictly inside the advertised window. */
      const bool public_range = nir_intrinsic_range(intrinsic) != 0;
      const bool driver_hidden_draw_param =
         !dynamic_offset && byte_offset >= hidden_offset &&
         (uint64_t)byte_offset + access_size <=
            hidden_offset + LCO_ABI_DRAW_PARAMS_SIZE;
      if ((!dynamic_offset && (byte_offset & 3)) ||
          (!dynamic_offset && end_offset > LCO_ABI_PUSH_CONSTANT_MAX &&
           !driver_hidden_draw_param) ||
          (public_range && declared_end > LCO_ABI_PUSH_CONSTANT_MAX) ||
          (!public_range && !driver_hidden_draw_param &&
           declared_end > LCO_ABI_PUSH_CONSTANT_MAX) ||
          (dynamic_offset && (nir_intrinsic_align_mul(intrinsic) &
                              ((wide ? 8u : 4u) - 1u)))) {
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "push-constant range is outside the staged 256-byte window");
      }

      if (dynamic_offset) {
         struct lco_isel_value offset;
         if (!lco_get_ssa(ctx, intrinsic->src[0].ssa, &offset) ||
             offset.num_components != 1 || offset.bit_size != 32) {
            return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                                  "dynamic push-constant offset must be scalar 32-bit SSA");
         }

         struct lco_index address;
         enum lco_status status = lco_materialize_vgpr(
            ctx, offset.components[0], &address, error, error_size);
         if (status != LCO_SUCCESS)
            return status;

         const uint64_t root_offset =
            (uint64_t)LCO_ABI_PUSH_CONSTANT_OFFSET + base_offset;
         if (root_offset > UINT32_MAX)
            return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                                  "dynamic push-constant root offset overflows 32 bits");
         if (root_offset) {
            struct lco_index adjusted = lco_temp(ctx->program, LCO_REG_VGPR);
            if (!lco_build_v_add_imm_u32(&ctx->builder, adjusted, address,
                                         lco_constant((uint32_t)root_offset))) {
               return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                                     "failed to form dynamic push-constant address");
            }
            address = adjusted;
         }

         struct lco_index descriptor[4] = {
            lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO),
            lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO + 1),
            lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO + 2),
            lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO + 3),
         };
         /* The hydrated constant root is also a four-dword buffer
          * descriptor.  Use the vector buffer form for a dynamic byte address;
          * flat loads only carry an immediate offset in their encoded
          * tuple. */
         return lco_select_vector_ubo_load(ctx, intrinsic, descriptor, address,
                                           error, error_size);
      }
   }

   /* Common flat path: the staged window is read with one 16-byte-wide scalar
    * load.  Only the base register pair differs between stages - the graphics
    * constant root (s[4:5]) and compute's kernarg pointer (s[6:7]). */
   return lco_emit_flat_push_constant_load(ctx, intrinsic, root_lo,
                                           push_base, byte_offset, wide,
                                           components, error, error_size);
}


static enum lco_status
lco_build_zero_buffer_address(struct lco_isel_context *ctx,
                              struct lco_index *address, char *error,
                              size_t error_size)
{
   *address = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_mov_b32(&ctx->builder, *address, lco_constant(0))) {
      const enum lco_status status =
         lco_builder_failure(ctx);
      return lco_isel_error(error, error_size, status,
                            "failed to materialize the zero buffer address");
   }
   return LCO_SUCCESS;
}


static enum lco_status
lco_get_ssbo_address(struct lco_isel_context *ctx,
                     nir_intrinsic_instr *intrinsic,
                     unsigned descriptor_src, unsigned offset_src,
                     unsigned first_component, unsigned components,
                     unsigned component_bytes,
                     bool *const_descriptor, uint32_t *descriptor_offset,
                     struct lco_index *descriptor_index,
                     struct lco_index *address, uint32_t *imm_offset,
                     char *error, size_t error_size)
{
   if (!components ||
       (component_bytes != 1 && component_bytes != 2 &&
        component_bytes != 4 && component_bytes != 8)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "SSBO access has an invalid component size");
   }
   const bool descriptor_slots =
      ctx->options && ctx->options->frontend.ssbo_descriptor_indices_are_slots;
   if (ctx->program->stage != MESA_SHADER_VERTEX &&
       ctx->program->stage != MESA_SHADER_GEOMETRY &&
       ctx->program->stage != MESA_SHADER_FRAGMENT &&
       ctx->program->stage != MESA_SHADER_COMPUTE) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "SSBO access requires a reviewed buffer carrier for the stage");
   }
   if (nir_intrinsic_offset_shift(intrinsic) ||
       nir_src_num_components(intrinsic->src[descriptor_src]) != 1) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "SSBO descriptor must be a scalar index");
   }

   if (nir_src_is_const(intrinsic->src[descriptor_src])) {
      const uint64_t descriptor =
         nir_src_as_uint(intrinsic->src[descriptor_src]);
      const bool private_descriptor =
         ctx->options &&
         ctx->options->frontend.vulkan_descriptor_handles_are_indirect &&
         (descriptor == LCO_ABI_ADVANCED_BLEND_DESCRIPTOR_HANDLE ||
          descriptor == LCO_ABI_LAYER_RECORD_HANDLE ||
          (descriptor == LCO_ABI_OUTLINE_DEPTH_HANDLE && ctx->program->stage == MESA_SHADER_FRAGMENT) ||
          lco_clip_record_handle(ctx, descriptor));
      if (descriptor_slots) {
         enum lco_status status = lco_ssbo_descriptor_offset(
            ctx, descriptor, descriptor_offset, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      } else if (!private_descriptor &&
                 (descriptor >
                     ((LCO_ABI_VK_DESCRIPTOR_SET_MASK
                       << LCO_ABI_VK_DESCRIPTOR_SET_SHIFT) |
                      LCO_ABI_VK_DESCRIPTOR_OFFSET_MASK) ||
                  (descriptor & 15))) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "SSBO descriptor exceeds the aligned 20-bit root offset");
      } else {
         *descriptor_offset = descriptor;
      }
      *const_descriptor = true;
   } else {
      struct lco_isel_value descriptor_value;
      if (!lco_get_ssa(ctx, intrinsic->src[descriptor_src].ssa,
                       &descriptor_value) ||
          descriptor_value.num_components != 1 ||
          descriptor_value.bit_size != 32 ||
          !lco_is_sgpr_value(descriptor_value.components[0])) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "SSBO descriptor index must be a scalar 32-bit SGPR");
      }
      *const_descriptor = false;
      *descriptor_index = descriptor_value.components[0];
   }

   if (nir_src_num_components(intrinsic->src[offset_src]) != 1) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "SSBO byte offset must be scalar");
   }

   if (nir_src_is_const(intrinsic->src[offset_src])) {
      const uint64_t base_offset = nir_src_as_uint(intrinsic->src[offset_src]);
      const uint64_t offset =
         base_offset + (uint64_t)first_component * component_bytes;
      if (offset > UINT32_MAX) {
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "SSBO offset is out of range");
      }
      if (offset & (component_bytes - 1)) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            component_bytes == 2
               ? "SSBO byte offset must be 2-byte aligned"
               : (component_bytes == 4
                     ? "SSBO byte offset must be 4-byte aligned"
                     : "SSBO byte offset must be 8-byte aligned"));
      }
      if (offset > 0xfff) {
         /* The constant is folded into a register address. */
         enum lco_status status = lco_materialize_vgpr(
            ctx, lco_constant((uint32_t)offset), address, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         *imm_offset = 0;
         return LCO_SUCCESS;
      }
      enum lco_status status =
         lco_build_zero_buffer_address(ctx, address, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      *imm_offset = offset;
      return LCO_SUCCESS;
   }

   /* Dynamic byte offset: the v_buff form takes a VGPR address plus an
    * immediate tail. */
   struct lco_isel_value offset_value;
   if (!lco_get_ssa(ctx, intrinsic->src[offset_src].ssa, &offset_value) ||
       offset_value.num_components != 1 || offset_value.bit_size != 32) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "SSBO dynamic offset must be scalar 32-bit SSA");
   }
   if (nir_intrinsic_has_align(intrinsic) &&
       ((nir_intrinsic_align_mul(intrinsic) & (component_bytes - 1)) ||
        (nir_intrinsic_align_offset(intrinsic) & (component_bytes - 1)))) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         component_bytes == 2
            ? "SSBO dynamic offset requires 2-byte alignment"
            : (component_bytes == 4
                  ? "SSBO dynamic offset requires 4-byte alignment"
                  : "SSBO dynamic offset requires 8-byte alignment"));
   }
   /* Buffer vector loads/stores require a VGPR address.  Interpolated
    * offsets already arrive in a VGPR, but uniform-derived offsets are
    * SGPRs and must be copied explicitly; accepting an SGPR here lets the
    * builder reject the instruction later with an opaque load failure. */
   enum lco_status status = lco_materialize_vgpr(
      ctx, offset_value.components[0], address, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   *imm_offset = first_component * component_bytes;
   return LCO_SUCCESS;
}


static enum lco_status
lco_materialize_vgpr_tuple(struct lco_isel_context *ctx,
                           const struct lco_isel_value *value,
                           unsigned first_component, unsigned components,
                           struct lco_index tuple[4], char *error,
                           size_t error_size)
{
   /* Whether the tuple is already contiguous is a fact about the value, read
    * from the program's value table instead of from a selector-local flag that
    * dies when selection ends. */
   bool already_consecutive = lco_isel_value_is_linear(ctx, value);
   for (unsigned i = 0; i < components; ++i) {
      tuple[i] = value->components[first_component + i];
      already_consecutive &= lco_is_vgpr_value(tuple[i]);
   }
   if (already_consecutive)
      return LCO_SUCCESS;

   if (components == 1)
      return lco_materialize_vgpr(ctx, tuple[0], &tuple[0], error,
                                  error_size);

   struct lco_index sources[4];
   for (unsigned i = 0; i < components; ++i) {
      sources[i] = tuple[i];
      if (!lco_is_vop_source(sources[i]) &&
          sources[i].kind != LCO_INDEX_CONSTANT) {
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "SSBO store value cannot form a VGPR tuple");
      }
      tuple[i] = lco_temp(ctx->program, LCO_REG_VGPR);
   }

   struct lco_instr *copy = NULL;
   switch (components) {
   case 2:
      copy = lco_build_p_parallelcopy2(&ctx->builder, tuple[0], tuple[1],
                                       sources[0], sources[1]);
      break;
   case 3:
      copy = lco_build_p_parallelcopy3(
         &ctx->builder, tuple[0], tuple[1], tuple[2], sources[0], sources[1],
         sources[2]);
      break;
   case 4:
      copy = lco_build_p_parallelcopy4(
         &ctx->builder, tuple[0], tuple[1], tuple[2], tuple[3], sources[0],
         sources[1], sources[2], sources[3]);
      break;
   }
   if (!copy) {
      const enum lco_status status =
         lco_builder_failure(ctx);
      return lco_isel_error(error, error_size, status,
                            "failed to materialize an SSBO store tuple");
   }
   return LCO_SUCCESS;
}


static enum lco_status
lco_begin_robust_ssbo_write(struct lco_isel_context *ctx,
                            struct lco_index address, uint32_t imm_offset,
                            unsigned access_size,
                            const struct lco_index descriptor[4],
                            struct lco_index *saved_exec, bool *masked,
                            struct lco_index *valid_out,
                            char *error, size_t error_size)
{
   *masked = ctx->options && ctx->options->pipeline.robust_ssbo_access;
   if (valid_out)
      *valid_out = (struct lco_index){0};
   if (!*masked)
      return LCO_SUCCESS;

   struct lco_index valid_value;
   enum lco_status status = lco_build_robust_buffer_access_valid(
      ctx, address, imm_offset, access_size, descriptor, &valid_value, error,
      error_size);
   if (status != LCO_SUCCESS)
      return status;
   if (valid_out)
      *valid_out = valid_value;

   const struct lco_index valid = lco_temp(ctx->program, LCO_REG_LANE_MASK);
   if (!lco_build_v_cmp_lg_i32(&ctx->builder, valid, valid_value, lco_constant(0)) ||
       !lco_lower_restrict_members(&ctx->builder, valid, saved_exec)) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to mask a robust SSBO write");
   }
   return LCO_SUCCESS;
}


static enum lco_status
lco_begin_exact_fragment_write(struct lco_isel_context *ctx,
                               nir_intrinsic_instr *intrinsic,
                               struct lco_index *saved_exec, bool *masked,
                               char *error, size_t error_size)
{
   *masked = ctx->program->stage == MESA_SHADER_FRAGMENT &&
             ctx->program->uses_wqm &&
             !(nir_intrinsic_has_access(intrinsic) &&
               (nir_intrinsic_access(intrinsic) & ACCESS_INCLUDE_HELPERS));
   if (!*masked)
      return LCO_SUCCESS;

   if (!lco_lower_begin_exact(&ctx->builder, ctx->region_mask, saved_exec)) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to enter exact mode for a fragment memory write");
   }
   return LCO_SUCCESS;
}


static enum lco_status
lco_end_exact_fragment_write(struct lco_isel_context *ctx,
                             struct lco_index saved_exec, bool masked,
                             char *error, size_t error_size)
{
   if (!masked)
      return LCO_SUCCESS;
   if (!lco_lower_restore_members(&ctx->builder, saved_exec)) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to restore WQM after a fragment memory write");
   }
   return LCO_SUCCESS;
}


static enum lco_status
lco_end_robust_ssbo_write(struct lco_isel_context *ctx,
                          struct lco_index saved_exec, bool masked,
                          char *error, size_t error_size)
{
   if (!masked)
      return LCO_SUCCESS;
   if (!lco_lower_restore_members(&ctx->builder, saved_exec)) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to restore p0 after a robust SSBO write");
   }
   return LCO_SUCCESS;
}


/* The flat carrier's scalar offset field holds the architectural zero source,
 * so every global access needs a zero SGPR pair next to its absolute address.
 * A pair per access is two real moves after SSA elimination, and one of them is
 * followed by a check that only waits for the previous access.  The value is a
 * constant, so the first access materializes the pair and every later access
 * reuses it; the check goes with the single definition instead of the uses. */
static enum lco_status
lco_materialize_global_zero_base(struct lco_isel_context *ctx,
                                 struct lco_index zero_base[2], char *error,
                                 size_t error_size)
{
   if (ctx->global_zero_base_valid &&
       ctx->global_zero_base_block == ctx->builder.block) {
      zero_base[0] = ctx->global_zero_base[0];
      zero_base[1] = ctx->global_zero_base[1];
      return LCO_SUCCESS;
   }

   /* No base: the flat rows take the architectural zero selector 0x66 as an
    * encoding constant, so the IR names it directly instead of materializing
    * two registers that the packer would then have to overwrite.  The slot
    * stays in the instruction so a future base form can pass a real SGPR
    * pair (radv/aco: SADDR; null means zero base). */
   (void)ctx;
   (void)error;
   (void)error_size;
   zero_base[0] = lco_constant(0);
   zero_base[1] = lco_constant(0);
   ctx->global_zero_base[0] = zero_base[0];
   ctx->global_zero_base[1] = zero_base[1];
   ctx->global_zero_base_block = ctx->builder.block;
   ctx->global_zero_base_valid = true;
   return LCO_SUCCESS;
}


/* A uniform address can stay in the scalar file until the memory operand. */
static bool
lco_global_address_is_sgpr(const struct lco_index pair[2])
{
   return lco_is_sgpr_value(pair[0]) && lco_is_sgpr_value(pair[1]);
}

static enum lco_status
lco_copy_global_pair_to_vgpr(struct lco_isel_context *ctx,
                             const struct lco_index pair[2],
                             struct lco_index address[2], char *error,
                             size_t error_size)
{
   address[0] = lco_temp(ctx->program, LCO_REG_VGPR);
   address[1] = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_p_parallelcopy2(&ctx->builder, address[0], address[1],
                                  pair[0], pair[1])) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to move a uniform 64-bit global address "
                            "into the flat carrier's VGPR pair");
   }
   return LCO_SUCCESS;
}

static enum lco_status
lco_materialize_global_address(struct lco_isel_context *ctx, nir_src source,
                               struct lco_index address[2],
                               struct lco_index zero_base[2], char *error,
                               size_t error_size)
{
   struct lco_isel_value value;
   if (!lco_get_ssa(ctx, source.ssa, &value) || value.num_components != 1 ||
       value.bit_size != 64) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "global memory address must be scalar 64-bit SSA");
   }

   /* A uniform address keeps its pair in the scalar file; lco_offset_global_address
    * does the arithmetic there and copies to VGPR only at the flat instruction.
    * Divergent and constant addresses keep the VGPR pair. */
   if (lco_is_sgpr_value(value.components[0]) &&
       lco_is_sgpr_value(value.components[1])) {
      address[0] = value.components[0];
      address[1] = value.components[1];
   } else {
      enum lco_status status = lco_materialize_wide_vgpr_pair(
         ctx, &value, 0, address, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
   }

   return lco_materialize_global_zero_base(ctx, zero_base, error, error_size);
}


static enum lco_status
lco_offset_global_address(struct lco_isel_context *ctx,
                          const struct lco_index base[2], uint32_t byte_offset,
                          struct lco_index address[2], char *error,
                          size_t error_size)
{
   /* A uniform base stays in the scalar file: its 64-bit add is an
    * s_add_u32 + s_cmp_lt_u32 + s_addc_u32 chain, whose carry lives in SCC. */
   const bool uniform_base = lco_global_address_is_sgpr(base);
   if (!byte_offset) {
      if (uniform_base)
         return lco_copy_global_pair_to_vgpr(ctx, base, address, error,
                                             error_size);
      address[0] = base[0];
      address[1] = base[1];
      return LCO_SUCCESS;
   }

   if (uniform_base) {
      struct lco_index low = lco_temp(ctx->program, LCO_REG_SGPR);
      struct lco_index high = lco_temp(ctx->program, LCO_REG_SGPR);
      bool built;
      if (byte_offset <= INT32_MAX) {
         built = lco_build_s_add_imm_i32(&ctx->builder, low, base[0],
                                         lco_constant(byte_offset));
      } else {
         struct lco_index offset = lco_temp(ctx->program, LCO_REG_SGPR);
         built = lco_build_s_mov_imm_b32(&ctx->builder, offset,
                                         lco_constant(byte_offset)) &&
                 lco_build_s_add_u32(&ctx->builder, low, base[0], offset);
      }
      if (!built ||
          !lco_build_s_cmp_lt_u32(&ctx->builder,
                                  lco_scc(), low,
                                  base[0]) ||
          !lco_build_s_addc_u32(&ctx->builder, high, base[1],
                                lco_constant(0),
                                lco_scc())) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to offset a uniform 64-bit global "
                               "address in the scalar file");
      }
      const struct lco_index scalar[2] = {low, high};
      return lco_copy_global_pair_to_vgpr(ctx, scalar, address, error,
                                          error_size);
   }

   /* An offset the VOP source field can spell inline goes straight into the
    * add.  Materializing it into a VGPR first costs a v_mov_imm_b32 per site,
    * and subgroupbroadcast_bvec3 (8613 instructions against the 8191 limit)
    * carries ~192 of them; offsets outside the field keep the register form so
    * the packer never has to reject a legal address. */
   uint32_t selector = 0;
   const bool inline_offset =
      lco_vop_constant_selector(byte_offset, &selector);
   struct lco_index offset;
   if (inline_offset) {
      offset = lco_constant(byte_offset);
   } else {
      enum lco_status status = lco_materialize_vgpr(
         ctx, lco_constant(byte_offset), &offset, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
   }

   const struct lco_index carry = lco_temp(ctx->program, LCO_REG_SGPR);
   address[0] = lco_temp(ctx->program, LCO_REG_VGPR);
   address[1] = lco_temp(ctx->program, LCO_REG_VGPR);
   /* The inline constant takes the wider source slot; byte offsets are added,
    * so the operand order does not change the result or the carry.  The pair
    * is defined here rather than gathered afterwards: the allocator places
    * both words as one aligned run and the copy disappears at lowering. */
   const struct lco_index src0 = inline_offset ? offset : base[0];
   const struct lco_index src1 = inline_offset ? base[0] : offset;
   if (!lco_build_p_addr_add(&ctx->builder, address[0], address[1], carry,
                             src0, src1, base[1], lco_constant(0))) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to offset a 64-bit global address");
   }
   return LCO_SUCCESS;
}


static struct lco_instr *
lco_build_global_load_group(struct lco_isel_context *ctx,
                            struct lco_index result[4], unsigned dwords,
                            const struct lco_index address[2],
                            const struct lco_index zero_base[2])
{
   switch (dwords) {
   case 1:
      return lco_build_load_v_flat_b32(
         &ctx->builder, result[0], address[0], address[1], zero_base[0],
         zero_base[1]);
   case 2:
      return lco_build_load_v_flat_b64(
         &ctx->builder, result[0], result[1], address[0], address[1],
         zero_base[0], zero_base[1]);
   case 3:
      return lco_build_load_v_flat_b96(
         &ctx->builder, result[0], result[1], result[2], address[0], address[1],
         zero_base[0], zero_base[1]);
   case 4:
      return lco_build_load_v_flat_b128(
         &ctx->builder, result[0], result[1], result[2], result[3], address[0],
         address[1], zero_base[0], zero_base[1]);
   default:
      return NULL;
   }
}


static unsigned
lco_global_access_alignment(const nir_intrinsic_instr *intrinsic,
                            uint32_t byte_offset)
{
   if (!nir_intrinsic_has_align(intrinsic))
      return intrinsic->def.bit_size / 8;

   const uint32_t align_mul = nir_intrinsic_align_mul(intrinsic);
   const uint32_t align_offset =
      (nir_intrinsic_align_offset(intrinsic) + byte_offset) % align_mul;
   return nir_combined_align(align_mul, align_offset);
}


static unsigned
lco_global_dword_group(const nir_intrinsic_instr *intrinsic,
                       uint32_t byte_offset, unsigned available)
{
   const unsigned alignment =
      lco_global_access_alignment(intrinsic, byte_offset);
   if (alignment < 4)
      return 0;

   unsigned dwords = MIN2(available, 4);
   while (dwords > 1 && dwords * 4 > alignment)
      dwords--;
   return dwords;
}


/* Workgroup shared-memory load and store.
 *
 * NIR gives load_shared/store_shared a byte offset relative to the workgroup
 * segment (the front end scales a dword index by 4).  LG200's shared-memory
 * instructions take that offset in a VGPR, so the only work here is
 * materializing the address into one and choosing the access width.  No
 * descriptor and no base register are involved: the launch supplies the
 * segment, which is why the kernel descriptor's shared_segment_size has to be
 * filled in for these shaders (loongvk_shader.c).
 *
 * Only the widths the backend supports for compute are accepted.  A mismatch
 * is reported rather than guessed, because the address unit is a byte and a
 * wrong width would read a neighbour's value. */

static enum lco_status
lco_select_shared_address(struct lco_isel_context *ctx, nir_intrinsic_instr *intrinsic,
                          unsigned src, struct lco_index *address, char *error, size_t error_size)
{
   struct lco_isel_value offset;
   if (!lco_get_ssa(ctx, intrinsic->src[src].ssa, &offset) ||
       offset.num_components != 1 || offset.bit_size != 32)
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "shared-memory offset must be a 32-bit value");

   struct lco_index value = offset.components[0];
   unsigned base = nir_intrinsic_base(intrinsic);
   if (value.kind == LCO_INDEX_CONSTANT)
      return lco_materialize_vgpr(ctx, lco_constant(value.value + base), address, error, error_size);
   enum lco_status status = lco_materialize_vgpr(ctx, value, address, error, error_size);
   if (status != LCO_SUCCESS || !base)
      return status;
   struct lco_index adjusted = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_add_imm_u32(&ctx->builder, adjusted, *address, lco_constant(base)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx), "failed to add shared base");
   *address = adjusted;
   return LCO_SUCCESS;
}

/* Emit one store within the application's workgroup allocation. */
static enum lco_status
lco_select_shared_scalar_store(struct lco_isel_context *ctx,
                               const struct lco_isel_value *value,
                               unsigned first_slot, struct lco_index address,
                               unsigned bit_size, char *error,
                               size_t error_size)
{
   struct lco_index data[4];
   enum lco_status status = lco_materialize_vgpr_tuple(
      ctx, value, first_slot, bit_size == 64 ? 2 : 1, data, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   struct lco_instr *store;
   if (bit_size == 64) {
      store = lco_build_store_sm_b64(&ctx->builder, data[0], data[1], address);
   } else {
      const enum lco_opcode opcode =
         bit_size == 8    ? LCO_OPCODE_STORE_SM_B8
         : bit_size == 16 ? LCO_OPCODE_STORE_SM_B16
                          : LCO_OPCODE_STORE_SM_B32;
      const struct lco_index srcs[2] = { data[0], address };
      store = lco_builder_insert(&ctx->builder, opcode, 0, NULL, 2, srcs);
   }
   if (!store) {
      return lco_isel_error(
         error, error_size,
         lco_builder_failure(ctx),
         "shared-memory store could not be encoded");
   }
   return LCO_SUCCESS;
}

/* Emit exactly one LDS load of the given width at @address. */
static enum lco_status
lco_select_shared_scalar_load(struct lco_isel_context *ctx,
                              struct lco_index destination,
                              struct lco_index address, unsigned bit_size,
                              char *error, size_t error_size)
{
   const enum lco_opcode opcode =
      bit_size == 8    ? LCO_OPCODE_LOAD_SM_U8
      : bit_size == 16 ? LCO_OPCODE_LOAD_SM_U16
                       : LCO_OPCODE_LOAD_SM_B32;
   const struct lco_index defs[1] = { destination };
   const struct lco_index srcs[1] = { address };
   struct lco_instr *load = lco_builder_insert(&ctx->builder, opcode, 1, defs, 1, srcs);
   if (!load) {
      return lco_isel_error(
         error, error_size,
         lco_builder_failure(ctx),
         "shared-memory load could not be encoded");
   }
   return LCO_SUCCESS;
}

/* The vectorised shared access: per-lane scalar loads/stores assembled into
 * the SSA value.  Always returns; the scalar path below handles components 1. */
static enum lco_status
lco_select_shared_access_vector(struct lco_isel_context *ctx,
                                nir_intrinsic_instr *intrinsic, bool is_store,
                                unsigned bit_size, unsigned components,
                                unsigned slots, struct lco_index address,
                                char *error, size_t error_size)
{
   enum lco_status status = LCO_SUCCESS;
   /* A 64-bit lane needs two destination slots and its own LDS form, but it
    * splits the same way: one load_sm_b64/store_sm_b64 per lane, address
    * advanced by 8.  The 64-bit pair is stored lo-then-hi, matching the
    * components[] layout lco_select_load_const establishes for 64-bit
    * vectors (components[i*2], components[i*2+1]). */
   const unsigned lane_slots = bit_size == 64 ? 2 : 1;
   const nir_src offset = intrinsic->src[is_store ? 1 : 0];
   const unsigned base = nir_intrinsic_base(intrinsic);
   const bool aligned_pair = nir_src_is_const(offset)
      ? (nir_src_as_uint(offset) + base) % 8 == 0
      : base % 8 == 0 && nir_intrinsic_align(intrinsic) >= 8;

   /* Two adjacent 32-bit lanes are one 8-byte LDS access, and going through
    * load_sm_b64 is what puts the pair in an ALIGNED VGPR pair: the opcode
    * declares a two-register definition group, while two independent
    * load_sm_b32 destinations are only consecutive by luck.  A packed vector
    * consumer then sees an unaligned tuple and the packer refuses it.  Only
    * when the NIR alignment allows a wider access - a 4-byte-aligned pair must
    * stay two scalar loads. */
   if (!is_store && bit_size == 32 && (components == 2 || components == 4) &&
       aligned_pair) {
      struct lco_index group[4];
      for (unsigned lane = 0; lane < components; lane += 2) {
         struct lco_index lo = lco_temp(ctx->program, LCO_REG_VGPR);
         struct lco_index hi = lco_temp(ctx->program, LCO_REG_VGPR);
         if (lane > 0) {
            struct lco_index next = lco_temp(ctx->program, LCO_REG_VGPR);
            if (!lco_build_v_add_imm_u32(&ctx->builder, next, address,
                                         lco_constant(8))) {
               return lco_isel_error(
                  error, error_size, lco_builder_failure(ctx) ,
                  "failed to advance a vector LDS address");
            }
            address = next;
         }
         struct lco_instr *load =
            lco_build_load_sm_b64(&ctx->builder, lo, hi, address);
         if (!load) {
            return lco_isel_error(
               error, error_size,
               lco_builder_failure(ctx),
               "shared-memory 64-bit vector load could not be encoded");
         }
         group[lane] = lo;
         group[lane + 1] = hi;
      }
      struct lco_isel_value value = {
         .num_components = components,
         .bit_size = 32,
      };
      if (components == 4) {
         /* There is no 128-bit LDS form, so the quad is two 64-bit loads, each
          * only a 2-aligned pair.  A packed 128-bit consumer needs the whole
          * quad 4-aligned, which a parallel copy's destination group provides
          * because it is allocated with the group's alignment. */
         for (unsigned i = 0; i < 4; ++i)
            value.components[i] = lco_temp(ctx->program, LCO_REG_VGPR);
         struct lco_instr *copy = lco_build_p_parallelcopy4(
            &ctx->builder, value.components[0], value.components[1],
            value.components[2], value.components[3], group[0], group[1],
            group[2], group[3]);
         if (!copy) {
            return lco_isel_error(
               error, error_size,
               lco_builder_failure(ctx),
               "failed to align a vector LDS quad");
         }
      } else {
         value.components[0] = group[0];
         value.components[1] = group[1];
      }
      ctx->program->uses_shared = true;
      if (!lco_set_ssa(ctx, &intrinsic->def, value)) {
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid shared-memory vector load SSA definition");
      }
      return LCO_SUCCESS;
   }

   struct lco_isel_value stored = { 0 };
   if (is_store &&
       (!lco_get_ssa(ctx, intrinsic->src[0].ssa, &stored) ||
        stored.num_components != components)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid shared-memory vector store value");
   }

   struct lco_isel_value loaded_value = {
      .num_components = components,
      .bit_size = bit_size,
   };
   const unsigned write_mask = is_store ? nir_intrinsic_write_mask(intrinsic)
                                        : BITFIELD_MASK(components);
   unsigned address_lane = 0;
   for (unsigned lane = 0; lane < components; ) {
      if (!(write_mask & BITFIELD_BIT(lane))) {
         ++lane;
         continue;
      }
      const bool pair = is_store && bit_size == 32 && aligned_pair &&
                        !(lane & 1) && lane + 1 < components &&
                        (write_mask & BITFIELD_BIT(lane + 1));
      if (lane != address_lane) {
         struct lco_index next = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_add_imm_u32(&ctx->builder, next, address,
                                      lco_constant((lane - address_lane) * (bit_size / 8u)))) {
            return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                                  "failed to advance a vector LDS address");
         }
         address = next;
         address_lane = lane;
      }
      if (is_store) {
         status = lco_select_shared_scalar_store(
            ctx, &stored, lane * lane_slots, address, pair ? 64 : bit_size,
            error, error_size);
      } else if (bit_size == 64) {
         struct lco_index lo = lco_temp(ctx->program, LCO_REG_VGPR);
         struct lco_index hi = lco_temp(ctx->program, LCO_REG_VGPR);
         struct lco_instr *load = lco_build_load_sm_b64(
            &ctx->builder, lo, hi, address);
         if (!load) {
            return lco_isel_error(
               error, error_size,
               lco_builder_failure(ctx),
               "shared-memory 64-bit load could not be encoded");
         }
         status = LCO_SUCCESS;
         loaded_value.components[lane * lane_slots] = lo;
         loaded_value.components[lane * lane_slots + 1] = hi;
      } else {
         struct lco_index loaded = lco_temp(ctx->program, LCO_REG_VGPR);
         status = lco_select_shared_scalar_load(
            ctx, loaded, address, bit_size, error, error_size);
         if (status == LCO_SUCCESS)
            loaded_value.components[lane] = loaded;
      }
      if (status != LCO_SUCCESS)
         return status;
      lane += pair ? 2 : 1;
   }
   ctx->program->uses_shared = true;
   if (is_store)
      return LCO_SUCCESS;
   if (!lco_set_ssa(ctx, &intrinsic->def, loaded_value)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid shared-memory vector load SSA definition");
   }
   return LCO_SUCCESS;
}

static void
lco_mark_shared_access(const struct lco_isel_context *ctx,
                       const nir_intrinsic_instr *intrinsic, bool store,
                       bool atomic, unsigned component, unsigned width,
                       struct lco_instr *access, unsigned element_bytes)
{
   if (!access || lco_opcode_infos[access->opcode].mem_space != LCO_MEM_SPACE_LDS)
      return;
   const unsigned address_src = atomic ? 0 : (store ? 1 : 0);
   const nir_src address = intrinsic->src[address_src];
   if (nir_src_is_const(address)) {
      const uint64_t offset = (uint64_t)nir_src_as_uint(address) +
                              nir_intrinsic_base(intrinsic) +
                              (uint64_t)component * element_bytes;
      access->lds_offset = offset > UINT32_MAX ? UINT32_MAX : (unsigned)offset;
      access->lds_bytes = width * element_bytes;
   } else {
      /* A dynamic shared address may cover any byte in the application's
       * declared window. Keep the conservative interval used by the physical
       * wait model. */
      access->lds_offset = 0;
      access->lds_bytes = ctx->nir->info.shared_size;
      /* An aligned dynamic vector may touch any row, but each piece of it
       * has fixed byte positions within the row in every invocation. */
      if (!atomic && nir_intrinsic_align_mul(intrinsic) >= 16 &&
          nir_intrinsic_base(intrinsic) % 16 == 0) {
         const unsigned first = nir_intrinsic_align_offset(intrinsic) +
                                component * element_bytes;
         for (unsigned i = 0; i < width * element_bytes; ++i)
            access->lds_byte_mask |= BITFIELD_BIT((first + i) % 16);
      }
   }
}

static enum lco_status
lco_select_shared_access(struct lco_isel_context *ctx,
                         nir_intrinsic_instr *intrinsic, bool is_store,
                         char *error, size_t error_size)
{
   if (ctx->program->stage != MESA_SHADER_COMPUTE)
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "shared memory is a compute-workgroup resource on LG200");

   nir_def *data = is_store ? intrinsic->src[0].ssa : &intrinsic->def;
   const unsigned components = data->num_components;
   const unsigned bit_size = data->bit_size;
   const unsigned offset_src = is_store ? 1 : 0;
   /* At most four components, and at most two of them 64-bit, per LDS
    * access: lco_isel_value holds LCO_ISEL_MAX_COMPONENTS slots and a 64-bit
    * component occupies two.  The vector branch below splits a wider access
    * into one LDS instruction per lane, sized by the element, so a 64x4 access
    * is four load_sm_b64/store_sm_b64 pairs and needs no LDS form wider than
    * 64 bits.  The bound is the slot capacity, which LCO_ISEL_MAX_COMPONENTS
    * sizes together with the array, so indexing components[] stays in
    * range. */
   const unsigned slots = bit_size == 64 ? 2 : 1;
   if (!components || components > LCO_ISEL_MAX_COMPONENTS ||
       (bit_size != 8 && bit_size != 16 && bit_size != 32 && bit_size != 64) ||
       components * slots > LCO_ISEL_MAX_COMPONENTS) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "shared memory access exceeds the component slots");
   }

   struct lco_index address;
   enum lco_status status = lco_select_shared_address(ctx, intrinsic, offset_src, &address, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   /* LG200 supports at most eight bytes per LDS instruction. */
   if (components > 1)
      return lco_select_shared_access_vector(ctx, intrinsic, is_store,
                                             bit_size, components, slots,
                                             address, error, error_size);

   const bool wide = bit_size == 64;
   if (is_store) {
      struct lco_isel_value value;
      if (!lco_get_ssa(ctx, intrinsic->src[0].ssa, &value))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid shared-memory store value");
      ctx->program->uses_shared = true;
      return lco_select_shared_scalar_store(ctx, &value, 0, address, bit_size,
                                            error, error_size);
   }

   struct lco_isel_value value = {
      .num_components = components,
      .bit_size = bit_size,
      .contiguity = wide ? LCO_ISEL_CONTIGUITY_LINEAR : LCO_ISEL_CONTIGUITY_SCATTERED,
   };
   value.components[0] = lco_temp(ctx->program, LCO_REG_VGPR);
   if (wide)
      value.components[1] = lco_temp(ctx->program, LCO_REG_VGPR);

   struct lco_instr *load;
   if (wide) {
      load = lco_build_load_sm_b64(&ctx->builder, value.components[0],
                                   value.components[1], address);
   } else {
      const enum lco_opcode opcode =
         bit_size == 8    ? LCO_OPCODE_LOAD_SM_U8
         : bit_size == 16 ? LCO_OPCODE_LOAD_SM_U16
                          : LCO_OPCODE_LOAD_SM_B32;
      const struct lco_index defs[1] = { value.components[0] };
      const struct lco_index srcs[1] = { address };
      load = lco_builder_insert(&ctx->builder, opcode, 1, defs, 1, srcs);
   }
   if (!load)
      return lco_isel_error(
         error, error_size,
         lco_builder_failure(ctx),
         "shared-memory load could not be encoded");
   if (!lco_set_ssa(ctx, &intrinsic->def, value))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid shared-memory load SSA definition");
   ctx->program->uses_shared = true;
   return LCO_SUCCESS;
}



/* Workgroup shared-memory atomic.
 *
 * NIR carries it as shared_atomic(offset, operand) with an ATOMIC_OP index.
 * The address is again a byte offset in a VGPR and the returned old value is a
 * VGPR result.  Only the operations LG200 has an encoding for are accepted;
 * anything else is reported rather than approximated, because these are
 * read-modify-write operations and a wrong opcode silently corrupts data. */
static enum lco_status
lco_select_shared_atomic(struct lco_isel_context *ctx,
                         nir_intrinsic_instr *intrinsic, char *error,
                         size_t error_size)
{
   if (ctx->program->stage != MESA_SHADER_COMPUTE)
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "shared atomics are a compute-workgroup resource on LG200");

   const unsigned bit_size = intrinsic->def.bit_size;
   if (intrinsic->def.num_components != 1 ||
       (bit_size != 32 && bit_size != 64)) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "shared atomics require one 32/64-bit result");
   }
   const bool wide = bit_size == 64;

   const nir_atomic_op op = nir_intrinsic_atomic_op(intrinsic);
   enum lco_opcode opcode = LCO_OPCODE_COUNT;
   switch (op) {
   case nir_atomic_op_iadd:
      opcode = wide ? LCO_OPCODE_ATOMIC_SM_ADD_U64
                    : LCO_OPCODE_ATOMIC_SM_ADD_U32;
      break;
   case nir_atomic_op_imin:
      opcode = wide ? LCO_OPCODE_ATOMIC_SM_MIN_I64
                    : LCO_OPCODE_ATOMIC_SM_MIN_I32;
      break;
   case nir_atomic_op_umin:
      opcode = wide ? LCO_OPCODE_ATOMIC_SM_MIN_U64
                    : LCO_OPCODE_ATOMIC_SM_MIN_U32;
      break;
   case nir_atomic_op_imax:
      opcode = wide ? LCO_OPCODE_ATOMIC_SM_MAX_I64
                    : LCO_OPCODE_ATOMIC_SM_MAX_I32;
      break;
   case nir_atomic_op_umax:
      opcode = wide ? LCO_OPCODE_ATOMIC_SM_MAX_U64
                    : LCO_OPCODE_ATOMIC_SM_MAX_U32;
      break;
   case nir_atomic_op_iand:
      opcode = wide ? LCO_OPCODE_ATOMIC_SM_AND_B64
                    : LCO_OPCODE_ATOMIC_SM_AND_B32;
      break;
   case nir_atomic_op_ior:
      opcode = wide ? LCO_OPCODE_ATOMIC_SM_OR_B64
                    : LCO_OPCODE_ATOMIC_SM_OR_B32;
      break;
   case nir_atomic_op_ixor:
      opcode = wide ? LCO_OPCODE_ATOMIC_SM_XOR_B64
                    : LCO_OPCODE_ATOMIC_SM_XOR_B32;
      break;
   case nir_atomic_op_xchg:
      opcode = wide ? LCO_OPCODE_ATOMIC_SM_SWAP_B64
                    : LCO_OPCODE_ATOMIC_SM_SWAP_B32;
      break;
   case nir_atomic_op_inc_wrap:
      opcode = wide ? LCO_OPCODE_ATOMIC_SM_INC_U64
                    : LCO_OPCODE_ATOMIC_SM_INC_U32;
      break;
   case nir_atomic_op_dec_wrap:
      opcode = wide ? LCO_OPCODE_ATOMIC_SM_DEC_U64
                    : LCO_OPCODE_ATOMIC_SM_DEC_U32;
      break;
   case nir_atomic_op_cmpxchg:
      opcode = wide ? LCO_OPCODE_ATOMIC_SM_CMPSWAP_EQ_U64
                    : LCO_OPCODE_ATOMIC_SM_CMPSWAP_EQ_U32;
      break;
   default:
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "this shared atomic has no reviewed LG200 encoding");
   }

   struct lco_index address;
   enum lco_status status = lco_select_shared_address(ctx, intrinsic, 0, &address, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

    /* NIR gives src[1] as the first data parameter and src[2] as the second,
     * which only compare-swap has: GLSL atomicCompSwap(mem, compare, data)
     * therefore arrives as src[1]=compare (the EXPECTED value) and src[2]=the
     * DESIRED value.  The LG200 encoding wants (expected, desired, address),
     * with the expected value in VA8 and the desired one in VK8. */
   const bool cmpswap = op == nir_atomic_op_cmpxchg;
   struct lco_isel_value operand;
   if (!lco_get_ssa(ctx, intrinsic->src[1].ssa, &operand) ||
       operand.num_components != 1 || operand.bit_size != bit_size)
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "shared-atomic operand width mismatch");
   struct lco_index data_lo, data_hi = {0};
   status = lco_materialize_vgpr(ctx, operand.components[0], &data_lo, error,
                                 error_size);
   if (status != LCO_SUCCESS)
      return status;
   if (wide) {
      status = lco_materialize_vgpr(ctx, operand.components[1], &data_hi,
                                    error, error_size);
      if (status != LCO_SUCCESS)
         return status;
   }

   struct lco_index desired_lo, desired_hi = {0};
   if (cmpswap) {
      struct lco_isel_value desired;
      if (!lco_get_ssa(ctx, intrinsic->src[2].ssa, &desired) ||
          desired.num_components != 1 ||
          desired.bit_size != bit_size)
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "shared compare-swap desired width mismatch");
      status = lco_materialize_vgpr(ctx, desired.components[0], &desired_lo,
                                    error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      if (wide) {
         status = lco_materialize_vgpr(ctx, desired.components[1], &desired_hi,
                                       error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      }
   }

   struct lco_isel_value value = {
      .num_components = 1,
      .bit_size = bit_size,
      .contiguity = wide ? LCO_ISEL_CONTIGUITY_LINEAR : LCO_ISEL_CONTIGUITY_SCATTERED,
   };
   value.components[0] = lco_temp(ctx->program, LCO_REG_VGPR);
   if (wide)
      value.components[1] = lco_temp(ctx->program, LCO_REG_VGPR);

   struct lco_instr *atomic;
   if (cmpswap && wide) {
      const struct lco_index srcs[5] = { data_lo,       data_hi,
                                         desired_lo,    desired_hi, address };
      atomic = lco_builder_insert(&ctx->builder, opcode, 2, value.components, 5,
                                  srcs);
   } else if (cmpswap) {
      const struct lco_index srcs[3] = { data_lo, desired_lo, address };
      atomic = lco_builder_insert(&ctx->builder, opcode, 1, value.components, 3,
                                  srcs);
   } else if (wide) {
      const struct lco_index srcs[3] = { data_lo, data_hi, address };
      atomic = lco_builder_insert(&ctx->builder, opcode, 2,
                                  value.components, 3, srcs);
   } else {
      const struct lco_index srcs[2] = { data_lo, address };
      atomic = lco_builder_insert(&ctx->builder, opcode, 1,
                                  value.components, 2, srcs);
   }
   if (!atomic)
      return lco_isel_error(
         error, error_size,
         lco_builder_failure(ctx),
         "shared-memory atomic could not be encoded");
   if (!lco_set_ssa(ctx, &intrinsic->def, value))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid shared-atomic SSA definition");
   ctx->program->uses_shared = true;
   return LCO_SUCCESS;
}


enum lco_status
lco_select_shared_memory(struct lco_isel_context *ctx, nir_intrinsic_instr *intrinsic,
                         char *error, size_t error_size)
{
   const bool store = intrinsic->intrinsic == nir_intrinsic_store_shared;
   const bool atomic = !store && intrinsic->intrinsic != nir_intrinsic_load_shared;
   struct lco_block *block = ctx->builder.block;
   const size_t first = block->instruction_count;
   enum lco_status status = atomic ? lco_select_shared_atomic(ctx, intrinsic, error, error_size)
                                   : lco_select_shared_access(ctx, intrinsic, store, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   /* Every piece of a split access is within the NIR access. Dynamic
    * indices can touch the declared application window; the spiller
    * reserves its slots beyond that window. */
   const nir_def *data = store ? intrinsic->src[0].ssa : &intrinsic->def;
   const unsigned element_bytes = data->bit_size / 8;
   const unsigned write_mask = store ? nir_intrinsic_write_mask(intrinsic) : 0;
   unsigned component = 0;
   for (size_t i = first; i < block->instruction_count; ++i) {
      struct lco_instr *instr = block->instructions[i];
      if (lco_opcode_infos[instr->opcode].mem_space != LCO_MEM_SPACE_LDS)
         continue;
      while (store && component < data->num_components &&
             !(write_mask & BITFIELD_BIT(component)))
         ++component;
      if (component >= data->num_components)
         break;
      const unsigned width = (instr->opcode == LCO_OPCODE_LOAD_SM_B64 ||
                              instr->opcode == LCO_OPCODE_STORE_SM_B64) &&
                             data->bit_size == 32 ? 2 : 1;
      lco_mark_shared_access(ctx, intrinsic, store, atomic, component, width,
                             instr, element_bytes);
      component += width;
   }
   return LCO_SUCCESS;
}

enum lco_status
lco_select_load_global(struct lco_isel_context *ctx,
                       nir_intrinsic_instr *intrinsic, char *error,
                       size_t error_size)
{
   const unsigned components = intrinsic->def.num_components;
   const unsigned bit_size = intrinsic->def.bit_size;
   const unsigned slots_per_component = bit_size == 64 ? 2 : 1;
    /* Compute uses this carrier for its scratch memory: the accesses are
     * flattened to absolute addresses before selection (the driver's scratch
     * lowering), and the instruction is the same absolute flat form.  The ISA
     * row is classed compute-buffer, so no new encoding is involved. */
   if ((ctx->program->stage != MESA_SHADER_VERTEX &&
        ctx->program->stage != MESA_SHADER_GEOMETRY &&
        ctx->program->stage != MESA_SHADER_FRAGMENT &&
        ctx->program->stage != MESA_SHADER_COMPUTE) ||
       !components || components > 4 ||
       components * slots_per_component > LCO_ISEL_MAX_COMPONENTS ||
       (bit_size != 8 && bit_size != 16 && bit_size != 32 && bit_size != 64)) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "global loads require 1-4 component 8/16/32/64-bit data from a stage with the absolute flat carrier");
   }

   struct lco_index base[2], zero_base[2];
   enum lco_status status = lco_materialize_global_address(
      ctx, intrinsic->src[0], base, zero_base, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   struct lco_isel_value value = {
      .num_components = components,
      .bit_size = bit_size,
      .contiguity = components == 1 ? LCO_ISEL_CONTIGUITY_LINEAR : LCO_ISEL_CONTIGUITY_SCATTERED,
   };
   const uint32_t base_offset = intrinsic->intrinsic == nir_intrinsic_load_global_offset
      ? nir_src_as_uint(intrinsic->src[1]) : 0;
   const unsigned total_slots = components * slots_per_component;
   unsigned first_slot = 0;
   while (first_slot < total_slots) {
      const uint32_t byte_offset =
         bit_size < 32 ? first_slot * (bit_size / 8) : first_slot * 4;
      const unsigned slots =
         bit_size < 32
            ? 1
            : lco_global_dword_group(intrinsic, byte_offset,
                                     total_slots - first_slot);
      if (!slots ||
          (bit_size == 16 &&
           lco_global_access_alignment(intrinsic, byte_offset) < 2)) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "global load must be lowered to an aligned S5 access width");
      }
      struct lco_index address[2];
      status = lco_offset_global_address(
         ctx, base, base_offset + byte_offset, address, error, error_size);
      if (status != LCO_SUCCESS)
         return status;

      if (bit_size < 32) {
         value.components[first_slot] =
            lco_temp(ctx->program, LCO_REG_VGPR);
         struct lco_instr *load =
            bit_size == 8
               ? lco_build_load_v_flat_u8(
                    &ctx->builder, value.components[first_slot], address[0],
                    address[1], zero_base[0], zero_base[1])
               : lco_build_load_v_flat_u16(
                    &ctx->builder, value.components[first_slot], address[0],
                    address[1], zero_base[0], zero_base[1]);
         if (!load) {
            return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                                  "failed to build a narrow global load");
         }
         first_slot++;
         continue;
      }

      struct lco_index result[4] = {0};
      for (unsigned i = 0; i < slots; ++i)
         result[i] = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_global_load_group(ctx, result, slots, address, zero_base)) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to build a global load group");
      }
      for (unsigned i = 0; i < slots; ++i)
         value.components[first_slot + i] = result[i];
      first_slot += slots;
   }

   if (!lco_set_ssa(ctx, &intrinsic->def, value))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid global load SSA definition");
   ctx->program->uses_ssbo = true;
   return LCO_SUCCESS;
}


static struct lco_instr *
lco_build_global_store_group(struct lco_isel_context *ctx,
                             const struct lco_index data[4], unsigned dwords,
                             const struct lco_index address[2],
                             const struct lco_index zero_base[2])
{
   switch (dwords) {
   case 1:
      return lco_build_store_v_flat_b32(
         &ctx->builder, data[0], address[0], address[1], zero_base[0],
         zero_base[1]);
   case 2:
      return lco_build_store_v_flat_b64(
         &ctx->builder, data[0], data[1], address[0], address[1], zero_base[0],
         zero_base[1]);
   case 3:
      return lco_build_store_v_flat_b96(
         &ctx->builder, data[0], data[1], data[2], address[0], address[1],
         zero_base[0], zero_base[1]);
   case 4:
      return lco_build_store_v_flat_b128(
         &ctx->builder, data[0], data[1], data[2], data[3], address[0],
         address[1], zero_base[0], zero_base[1]);
   default:
      return NULL;
   }
}


enum lco_status
lco_select_store_global(struct lco_isel_context *ctx,
                        nir_intrinsic_instr *intrinsic, char *error,
                        size_t error_size)
{
   struct lco_isel_value value;
    /* See lco_select_load_global: compute uses the absolute flat carrier for
     * its scratch memory, whose accesses are flattened to absolute addresses
     * before selection. */
   if ((ctx->program->stage != MESA_SHADER_VERTEX &&
        ctx->program->stage != MESA_SHADER_GEOMETRY &&
        ctx->program->stage != MESA_SHADER_FRAGMENT &&
        ctx->program->stage != MESA_SHADER_COMPUTE) ||
       !lco_get_ssa(ctx, intrinsic->src[0].ssa, &value) ||
       !value.num_components || value.num_components > 4 ||
       value.num_components * (value.bit_size == 64 ? 2 : 1) >
          LCO_ISEL_MAX_COMPONENTS ||
       (value.bit_size != 8 && value.bit_size != 16 && value.bit_size != 32 &&
        value.bit_size != 64)) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "global stores require 1-4 component 8/16/32/64-bit data from a stage with the absolute flat carrier");
   }

   struct lco_index base[2], zero_base[2];
   enum lco_status status = lco_materialize_global_address(
      ctx, intrinsic->src[1], base, zero_base, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   struct lco_index saved_exec = {0};
   bool exact_masked = false;
   status = lco_begin_exact_fragment_write(
      ctx, intrinsic, &saved_exec, &exact_masked, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   const unsigned slots_per_component = value.bit_size == 64 ? 2 : 1;
   const uint32_t base_offset = intrinsic->intrinsic == nir_intrinsic_store_global_offset
      ? nir_src_as_uint(intrinsic->src[2]) : 0;
   const unsigned write_mask = nir_intrinsic_write_mask(intrinsic);
   for (unsigned component = 0; component < value.num_components;) {
      if (!(write_mask & BITFIELD_BIT(component))) {
         component++;
         continue;
      }
      unsigned run = 1;
      while (component + run < value.num_components &&
             (write_mask & BITFIELD_BIT(component + run)))
         run++;

      unsigned first_slot = component * slots_per_component;
      unsigned remaining_slots = run * slots_per_component;
      while (remaining_slots) {
         const uint32_t byte_offset =
            value.bit_size < 32 ? first_slot * (value.bit_size / 8)
                                : first_slot * 4;
         const unsigned slots =
            value.bit_size < 32
               ? 1
               : lco_global_dword_group(intrinsic, byte_offset,
                                        remaining_slots);
         if (!slots ||
             (value.bit_size == 16 &&
              lco_global_access_alignment(intrinsic, byte_offset) < 2)) {
            return lco_isel_error(
               error, error_size, LCO_ERROR_UNSUPPORTED,
               "global store must be lowered to an aligned S5 access width");
         }
         struct lco_index address[2];
         status = lco_offset_global_address(
            ctx, base, base_offset + byte_offset, address, error, error_size);
         if (status != LCO_SUCCESS)
            return status;

         if (value.bit_size < 32) {
            struct lco_index data;
            status = lco_materialize_vgpr(
               ctx, value.components[first_slot], &data, error, error_size);
            if (status != LCO_SUCCESS)
               return status;
            struct lco_instr *store =
               value.bit_size == 8
                  ? lco_build_store_v_flat_b8(
                       &ctx->builder, data, address[0], address[1], zero_base[0],
                       zero_base[1])
                  : lco_build_store_v_flat_b16(
                       &ctx->builder, data, address[0], address[1], zero_base[0],
                       zero_base[1]);
            if (!store) {
               return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                                     "failed to build a narrow global store");
            }
            first_slot++;
            remaining_slots--;
            continue;
         }

         struct lco_index data[4] = {0};
         status = lco_materialize_vgpr_tuple(
            ctx, &value, first_slot, slots, data, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         if (!lco_build_global_store_group(ctx, data, slots, address,
                                           zero_base)) {
            return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                                  "failed to build a global store group");
         }
         first_slot += slots;
         remaining_slots -= slots;
      }
      component += run;
   }

   status = lco_end_exact_fragment_write(
      ctx, saved_exec, exact_masked, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   ctx->program->uses_ssbo = true;
   return LCO_SUCCESS;
}


static enum lco_opcode
lco_flat_atomic_opcode(nir_atomic_op op, bool wide)
{
   switch (op) {
   case nir_atomic_op_iadd:
      return wide ? LCO_OPCODE_ATOMIC_V_FLAT_ADD_I64
                  : LCO_OPCODE_ATOMIC_V_FLAT_ADD_I32;
   case nir_atomic_op_isub:
      return wide ? LCO_OPCODE_ATOMIC_V_FLAT_SUB_I64
                  : LCO_OPCODE_ATOMIC_V_FLAT_SUB_I32;
   case nir_atomic_op_iand:
      return wide ? LCO_OPCODE_ATOMIC_V_FLAT_AND_B64
                  : LCO_OPCODE_ATOMIC_V_FLAT_AND_B32;
   case nir_atomic_op_ior:
      return wide ? LCO_OPCODE_ATOMIC_V_FLAT_OR_B64
                  : LCO_OPCODE_ATOMIC_V_FLAT_OR_B32;
   case nir_atomic_op_ixor:
      return wide ? LCO_OPCODE_ATOMIC_V_FLAT_XOR_B64
                  : LCO_OPCODE_ATOMIC_V_FLAT_XOR_B32;
   case nir_atomic_op_xchg:
      return wide ? LCO_OPCODE_ATOMIC_V_FLAT_SWAP_B64
                  : LCO_OPCODE_ATOMIC_V_FLAT_SWAP_B32;
   case nir_atomic_op_imin:
      return wide ? LCO_OPCODE_ATOMIC_V_FLAT_MIN_I64
                  : LCO_OPCODE_ATOMIC_V_FLAT_MIN_I32;
   case nir_atomic_op_umin:
      return wide ? LCO_OPCODE_ATOMIC_V_FLAT_MIN_U64
                  : LCO_OPCODE_ATOMIC_V_FLAT_MIN_U32;
   case nir_atomic_op_imax:
      return wide ? LCO_OPCODE_ATOMIC_V_FLAT_MAX_I64
                  : LCO_OPCODE_ATOMIC_V_FLAT_MAX_I32;
   case nir_atomic_op_umax:
      return wide ? LCO_OPCODE_ATOMIC_V_FLAT_MAX_U64
                  : LCO_OPCODE_ATOMIC_V_FLAT_MAX_U32;
   case nir_atomic_op_inc_wrap:
      return wide ? LCO_OPCODE_ATOMIC_V_FLAT_INC_U64
                  : LCO_OPCODE_ATOMIC_V_FLAT_INC_U32;
   case nir_atomic_op_dec_wrap:
      return wide ? LCO_OPCODE_ATOMIC_V_FLAT_DEC_U64
                  : LCO_OPCODE_ATOMIC_V_FLAT_DEC_U32;
   case nir_atomic_op_cmpxchg:
      return wide ? LCO_OPCODE_ATOMIC_V_FLAT_CMPSWAP_B64
                  : LCO_OPCODE_ATOMIC_V_FLAT_CMPSWAP_B32;
   default:
      return LCO_OPCODE_COUNT;
   }
}


static enum lco_opcode
lco_buff_atomic_opcode(nir_atomic_op op, bool wide)
{
   switch (op) {
   case nir_atomic_op_iadd:
      return wide ? LCO_OPCODE_ATOMIC_V_BUFF_ADD_I64
                  : LCO_OPCODE_ATOMIC_V_BUFF_ADD_I32;
   case nir_atomic_op_isub:
      return wide ? LCO_OPCODE_ATOMIC_V_BUFF_SUB_I64
                  : LCO_OPCODE_ATOMIC_V_BUFF_SUB_I32;
   case nir_atomic_op_iand:
      return wide ? LCO_OPCODE_ATOMIC_V_BUFF_AND_B64
                  : LCO_OPCODE_ATOMIC_V_BUFF_AND_B32;
   case nir_atomic_op_ior:
      return wide ? LCO_OPCODE_ATOMIC_V_BUFF_OR_B64
                  : LCO_OPCODE_ATOMIC_V_BUFF_OR_B32;
   case nir_atomic_op_ixor:
      return wide ? LCO_OPCODE_ATOMIC_V_BUFF_XOR_B64
                  : LCO_OPCODE_ATOMIC_V_BUFF_XOR_B32;
   case nir_atomic_op_xchg:
      return wide ? LCO_OPCODE_ATOMIC_V_BUFF_SWAP_B64
                  : LCO_OPCODE_ATOMIC_V_BUFF_SWAP_B32;
   case nir_atomic_op_imin:
      return wide ? LCO_OPCODE_ATOMIC_V_BUFF_MIN_I64
                  : LCO_OPCODE_ATOMIC_V_BUFF_MIN_I32;
   case nir_atomic_op_umin:
      return wide ? LCO_OPCODE_ATOMIC_V_BUFF_MIN_U64
                  : LCO_OPCODE_ATOMIC_V_BUFF_MIN_U32;
   case nir_atomic_op_imax:
      return wide ? LCO_OPCODE_ATOMIC_V_BUFF_MAX_I64
                  : LCO_OPCODE_ATOMIC_V_BUFF_MAX_I32;
   case nir_atomic_op_umax:
      return wide ? LCO_OPCODE_ATOMIC_V_BUFF_MAX_U64
                  : LCO_OPCODE_ATOMIC_V_BUFF_MAX_U32;
   case nir_atomic_op_inc_wrap:
      return wide ? LCO_OPCODE_ATOMIC_V_BUFF_INC_U64
                  : LCO_OPCODE_ATOMIC_V_BUFF_INC_U32;
   case nir_atomic_op_dec_wrap:
      return wide ? LCO_OPCODE_ATOMIC_V_BUFF_DEC_U64
                  : LCO_OPCODE_ATOMIC_V_BUFF_DEC_U32;
   case nir_atomic_op_cmpxchg:
      return wide ? LCO_OPCODE_ATOMIC_V_BUFF_CMPSWAP_B64
                  : LCO_OPCODE_ATOMIC_V_BUFF_CMPSWAP_B32;
   default:
      return LCO_OPCODE_COUNT;
   }
}


static enum lco_status
lco_build_flat_buffer_address(struct lco_isel_context *ctx,
                              const struct lco_index descriptor[4],
                              struct lco_index byte_offset,
                              struct lco_index address[2],
                              char *error, size_t error_size)
{
   const struct lco_index carry = lco_temp(ctx->program, LCO_REG_SGPR);
   /* The descriptor's second word packs stride above the 48-bit base.
    * Extract the base before adding the carry from the byte offset. */
   const struct lco_index base_hi = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_s_bfe_u32(&ctx->builder, base_hi, descriptor[1],
                            lco_constant(0), lco_constant(16))) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to form an absolute flat SSBO address");
   }

   address[0] = lco_temp(ctx->program, LCO_REG_VGPR);
   address[1] = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_p_addr_add(&ctx->builder, address[0], address[1], carry,
                             byte_offset, descriptor[0], base_hi,
                             lco_constant(0))) {
      return lco_isel_error(
         error, error_size, lco_builder_failure(ctx),
         "failed to materialize a flat SSBO address pair");
   }
   return LCO_SUCCESS;
}


static enum lco_status
lco_finish_robust_atomic_result(struct lco_isel_context *ctx,
                                struct lco_index valid_value,
                                bool robust_masked,
                                const struct lco_index raw[2],
                                const struct lco_index fallback[2],
                                unsigned components,
                                struct lco_index result[2], char *error,
                                size_t error_size)
{
   for (unsigned i = 0; i < components; ++i)
      result[i] = raw[i];
   if (!robust_masked)
      return LCO_SUCCESS;

   const struct lco_index valid =
      lco_temp(ctx->program, LCO_REG_LANE_MASK);
   if (!lco_build_v_cmp_lg_i32(&ctx->builder, valid, valid_value,
                               lco_constant(0))) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to rebuild a robust atomic result mask");
   }
   for (unsigned i = 0; i < components; ++i) {
      result[i] = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_select_b32(&ctx->builder, result[i], raw[i],
                                  fallback[i], valid)) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to select a robust atomic result");
      }
   }
   return LCO_SUCCESS;
}


/* The flat compare-swap arm: it already returns on success, so the helper
 * ends with the arm's own return. */
static enum lco_status
lco_emit_flat_atomic_cmpswap(struct lco_isel_context *ctx,
                             nir_intrinsic_instr *intrinsic, bool wide,
                             const struct lco_index address[2],
                             const struct lco_index zero_base[2],
                             unsigned narrow_size,
                             struct lco_index saved_exec,
                             struct lco_index valid_value,
                             bool robust_masked, char *error,
                             size_t error_size)
{
   enum lco_status status = LCO_SUCCESS;
   struct lco_isel_value compare, replacement;
   if (!lco_get_ssa(ctx, intrinsic->src[2].ssa, &compare) ||
       compare.num_components != 1 ||
       compare.bit_size != intrinsic->def.bit_size ||
       !lco_get_ssa(ctx, intrinsic->src[3].ssa, &replacement) ||
       replacement.num_components != 1 ||
       replacement.bit_size != intrinsic->def.bit_size) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "LG200 flat compare-swap requires scalar operands matching its result width");
   }

   if (wide) {
      struct lco_isel_value sources = {
         .num_components = 4,
         .bit_size = 32,
         .contiguity = LCO_ISEL_CONTIGUITY_SCATTERED,
         .components = {compare.components[0], compare.components[1],
                        replacement.components[0],
                        replacement.components[1]},
      };
      struct lco_index data[4] = {0};
      status = lco_materialize_vgpr_tuple(ctx, &sources, 0, 4, data, error,
                                          error_size);
      if (status != LCO_SUCCESS)
         return status;
      const struct lco_index raw_result[2] = {
         lco_temp(ctx->program, LCO_REG_VGPR),
         lco_temp(ctx->program, LCO_REG_VGPR),
      };
      if (!lco_build_atomic_v_flat_cmpswap_b64(
             &ctx->builder, raw_result[0], raw_result[1], data[0], data[1],
             data[2], data[3], address[0], address[1], zero_base[0],
             zero_base[1])) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to build a 64-bit flat compare-swap");
      }
      status = lco_end_robust_ssbo_write(
         ctx, saved_exec, robust_masked, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      const struct lco_index fallback[2] = {
         lco_constant(0), lco_constant(0),
      };
      struct lco_index result[2];
      status = lco_finish_robust_atomic_result(
         ctx, valid_value, robust_masked, raw_result, fallback, 2,
         result, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      const struct lco_isel_value value = {
         .num_components = 1,
         .bit_size = 64,
         .components = {result[0], result[1]},
      };
      if (!lco_set_ssa(ctx, &intrinsic->def, value))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid 64-bit flat compare-swap result");
   } else {
      struct lco_isel_value sources = {
         .num_components = 2,
         .bit_size = 32,
         .contiguity = LCO_ISEL_CONTIGUITY_SCATTERED,
         .components = {compare.components[0], replacement.components[0]},
      };
      struct lco_index data[4] = {0};
      status = lco_materialize_vgpr_tuple(ctx, &sources, 0, 2, data, error,
                                          error_size);
      if (status != LCO_SUCCESS)
         return status;
      const struct lco_index raw_result =
         lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_atomic_v_flat_cmpswap_b32(
             &ctx->builder, raw_result, data[0], data[1], address[0], address[1],
             zero_base[0], zero_base[1])) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to build a 32-bit flat compare-swap");
      }
      status = lco_end_robust_ssbo_write(
         ctx, saved_exec, robust_masked, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      const struct lco_index raw[2] = {raw_result};
      const struct lco_index fallback[2] = {
         narrow_size ? data[0] : lco_constant(0),
      };
      struct lco_index result[2];
      status = lco_finish_robust_atomic_result(
         ctx, valid_value, robust_masked, raw, fallback, 1, result,
         error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      const struct lco_isel_value value = {
         .num_components = 1,
         .bit_size = 32,
         .components = {result[0]},
      };
      if (!lco_set_ssa(ctx, &intrinsic->def, value))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid 32-bit flat compare-swap result");
   }
   ctx->program->uses_ssbo = true;
   return LCO_SUCCESS;
}

static enum lco_status
lco_select_ssbo_atomic_flat(struct lco_isel_context *ctx,
                            nir_intrinsic_instr *intrinsic,
                            const struct lco_index descriptor[4],
                            struct lco_index byte_offset, char *error,
                            size_t error_size)
{
   const bool wide = intrinsic->def.bit_size == 64;
   const nir_atomic_op op = nir_intrinsic_atomic_op(intrinsic);
   const enum lco_opcode opcode = lco_flat_atomic_opcode(op, wide);
   if (opcode == LCO_OPCODE_COUNT) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "LG200 PS flat atomic operation is not reviewed");
   }

   struct lco_index address[2];
   /* The flat atomic packer encodes the architectural zero selector. */
   const struct lco_index zero_base[2] = {lco_constant(0), lco_constant(0)};
   enum lco_status status = lco_build_flat_buffer_address(
      ctx, descriptor, byte_offset, address, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   const unsigned access = nir_intrinsic_access(intrinsic);
   const unsigned narrow_size =
      !wide && (access & LCO_ACCESS_NARROW_STORE_8)
         ? 1
         : (!wide && (access & LCO_ACCESS_NARROW_STORE_16) ? 2 : 0);
   struct lco_index saved_exec = {0};
   struct lco_index valid_value = {0};
   bool robust_masked = false;
   if (narrow_size || (ctx->options && ctx->options->pipeline.robust_ssbo_access)) {
      status = lco_begin_robust_ssbo_write(
         ctx, byte_offset, 0, narrow_size ? narrow_size : (wide ? 8 : 4),
         descriptor, &saved_exec, &robust_masked, &valid_value, error,
         error_size);
   }
   if (status != LCO_SUCCESS)
      return status;

   if (op == nir_atomic_op_cmpxchg)
      return lco_emit_flat_atomic_cmpswap(ctx, intrinsic, wide, address,
                                          zero_base, narrow_size, saved_exec,
                                          valid_value, robust_masked, error,
                                          error_size);

   struct lco_isel_value source;
   if (!lco_get_ssa(ctx, intrinsic->src[2].ssa, &source) ||
       source.num_components != 1 || source.bit_size != intrinsic->def.bit_size) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "LG200 flat atomic data must be a scalar matching its result width");
   }

   struct lco_instr *atomic = NULL;
   if (wide) {
      struct lco_index data[2];
      status = lco_materialize_wide_vgpr_pair(ctx, &source, 0, data, error,
                                              error_size);
      if (status != LCO_SUCCESS)
         return status;
      const struct lco_index result[2] = {
         lco_temp(ctx->program, LCO_REG_VGPR),
         lco_temp(ctx->program, LCO_REG_VGPR),
      };
#define LCO_BUILD_FLAT64_CASE(OP, name)                                      \
   case LCO_OPCODE_ATOMIC_V_FLAT_##OP:                                      \
      atomic = lco_build_atomic_v_flat_##name(                              \
         &ctx->builder, result[0], result[1], data[0], data[1], address[0], \
         address[1], zero_base[0], zero_base[1]);                           \
      break
      switch (opcode) {
         LCO_BUILD_FLAT64_CASE(ADD_I64, add_i64);
         LCO_BUILD_FLAT64_CASE(AND_B64, and_b64);
         LCO_BUILD_FLAT64_CASE(OR_B64, or_b64);
         LCO_BUILD_FLAT64_CASE(XOR_B64, xor_b64);
         LCO_BUILD_FLAT64_CASE(SWAP_B64, swap_b64);
         LCO_BUILD_FLAT64_CASE(SUB_I64, sub_i64);
         LCO_BUILD_FLAT64_CASE(MIN_I64, min_i64);
         LCO_BUILD_FLAT64_CASE(MIN_U64, min_u64);
         LCO_BUILD_FLAT64_CASE(MAX_I64, max_i64);
         LCO_BUILD_FLAT64_CASE(MAX_U64, max_u64);
         LCO_BUILD_FLAT64_CASE(INC_U64, inc_u64);
         LCO_BUILD_FLAT64_CASE(DEC_U64, dec_u64);
      default:
         break;
      }
#undef LCO_BUILD_FLAT64_CASE
      if (!atomic) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to build a 64-bit flat atomic");
      }
      status = lco_end_robust_ssbo_write(
         ctx, saved_exec, robust_masked, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      const struct lco_index fallback[2] = {
         lco_constant(0), lco_constant(0),
      };
      struct lco_index returned[2];
      status = lco_finish_robust_atomic_result(
         ctx, valid_value, robust_masked, result, fallback, 2, returned,
         error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      const struct lco_isel_value value = {
         .num_components = 1,
         .bit_size = 64,
         .components = {returned[0], returned[1]},
      };
      if (!lco_set_ssa(ctx, &intrinsic->def, value))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid 64-bit flat atomic result");
   } else {
      struct lco_index data;
      status = lco_materialize_vgpr(ctx, source.components[0], &data, error,
                                    error_size);
      if (status != LCO_SUCCESS)
         return status;
      const struct lco_index result =
         lco_temp(ctx->program, LCO_REG_VGPR);
       /* LG200 PS buffer atomics are per-lane read-modify-write under the
        * full lane mask: every active lane updates its own address and
        * returns its own old value, so the mask must not be narrowed to lane
        * 0. */

#define LCO_BUILD_FLAT32_CASE(OP, name)                              \
   case LCO_OPCODE_ATOMIC_V_FLAT_##OP:                              \
      atomic = lco_build_atomic_v_flat_##name(                      \
         &ctx->builder, result, data, address[0], address[1],       \
         zero_base[0], zero_base[1]);                               \
      break
      switch (opcode) {
         LCO_BUILD_FLAT32_CASE(ADD_I32, add_i32);
         LCO_BUILD_FLAT32_CASE(AND_B32, and_b32);
         LCO_BUILD_FLAT32_CASE(OR_B32, or_b32);
         LCO_BUILD_FLAT32_CASE(XOR_B32, xor_b32);
         LCO_BUILD_FLAT32_CASE(SWAP_B32, swap_b32);
         LCO_BUILD_FLAT32_CASE(SUB_I32, sub_i32);
         LCO_BUILD_FLAT32_CASE(MIN_I32, min_i32);
         LCO_BUILD_FLAT32_CASE(MIN_U32, min_u32);
         LCO_BUILD_FLAT32_CASE(MAX_I32, max_i32);
         LCO_BUILD_FLAT32_CASE(MAX_U32, max_u32);
         LCO_BUILD_FLAT32_CASE(INC_U32, inc_u32);
         LCO_BUILD_FLAT32_CASE(DEC_U32, dec_u32);
      default:
         break;
      }
#undef LCO_BUILD_FLAT32_CASE
      if (!atomic) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to build a 32-bit flat atomic");
      }
      status = lco_end_robust_ssbo_write(
         ctx, saved_exec, robust_masked, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      const struct lco_index raw[2] = {result};
      const struct lco_index fallback[2] = {lco_constant(0)};
      struct lco_index returned[2];
      status = lco_finish_robust_atomic_result(
         ctx, valid_value, robust_masked, raw, fallback, 1, returned,
         error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      const struct lco_isel_value value = {
         .num_components = 1,
         .bit_size = 32,
         .components = {returned[0]},
      };
      if (!lco_set_ssa(ctx, &intrinsic->def, value))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid 32-bit flat atomic result");
   }
   ctx->program->uses_ssbo = true;
   return LCO_SUCCESS;
}


/* Absolute-address (flat) global atomic.
 *
 * nir_intrinsic_global_atomic carries the full 64-bit address in src[0] and the
 * data parameter in src[1] (src[2] is compare-swap's second parameter).  That
 * is the same format-7 flat tuple the SSBO selector emits, so the operation
 * table and the generated builders are shared; only the address
 * materialization differs.  Unlike the SSBO form there is no descriptor, so
 * no robust-range rebuild applies: the address is the caller's absolute
 * pointer and an out-of-range access is the caller's own undefined
 * behaviour.
 *
 * The destination register receives the value read before the update and the
 * flat data register is left untouched. */
static enum lco_status
lco_select_global_atomic(struct lco_isel_context *ctx,
                         nir_intrinsic_instr *intrinsic, char *error,
                         size_t error_size)
{
   if (ctx->program->stage != MESA_SHADER_VERTEX &&
       ctx->program->stage != MESA_SHADER_GEOMETRY &&
       ctx->program->stage != MESA_SHADER_FRAGMENT &&
       ctx->program->stage != MESA_SHADER_COMPUTE) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "global atomics require a stage with the absolute flat carrier");
   }
   if (intrinsic->def.num_components != 1 ||
       (intrinsic->def.bit_size != 32 && intrinsic->def.bit_size != 64)) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "global atomics require one 32/64-bit result");
   }

   const bool wide = intrinsic->def.bit_size == 64;
   const nir_atomic_op op = nir_intrinsic_atomic_op(intrinsic);
   const enum lco_opcode opcode = lco_flat_atomic_opcode(op, wide);
   if (opcode == LCO_OPCODE_COUNT) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "this global atomic has no reviewed LG200 flat encoding");
   }
   const bool cmpswap = op == nir_atomic_op_cmpxchg;

   struct lco_isel_value data;
   if (!lco_get_ssa(ctx, intrinsic->src[1].ssa, &data) ||
       data.num_components != 1 ||
       data.bit_size != intrinsic->def.bit_size) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "global-atomic data width mismatch");
   }
   struct lco_isel_value desired = {0};
   if (cmpswap &&
       (!lco_get_ssa(ctx, intrinsic->src[2].ssa, &desired) ||
        desired.num_components != 1 ||
        desired.bit_size != intrinsic->def.bit_size)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "global compare-swap desired width mismatch");
   }

   struct lco_index address[2], zero_base[2];
   enum lco_status status = lco_materialize_global_address(
      ctx, intrinsic->src[0], address, zero_base, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   /* The flat atomic rows take their address pair from the vector file; a
    * uniform (SGPR) pair is copied once, without any vector add-with-carry. */
   if (lco_global_address_is_sgpr(address)) {
      struct lco_index vgpr[2];
      status = lco_copy_global_pair_to_vgpr(ctx, address, vgpr, error,
                                            error_size);
      if (status != LCO_SUCCESS)
         return status;
      address[0] = vgpr[0];
      address[1] = vgpr[1];
   }

   struct lco_index result[2] = {0};
   result[0] = lco_temp(ctx->program, LCO_REG_VGPR);
   if (wide)
      result[1] = lco_temp(ctx->program, LCO_REG_VGPR);
   struct lco_instr *atomic = NULL;

   if (cmpswap) {
      struct lco_index slots[4] = {0};
      if (wide) {
         const struct lco_isel_value sources = {
            .num_components = 4,
            .bit_size = 32,
            .contiguity = LCO_ISEL_CONTIGUITY_SCATTERED,
            .components = {data.components[0], data.components[1],
                           desired.components[0], desired.components[1]},
         };
         status = lco_materialize_vgpr_tuple(ctx, &sources, 0, 4, slots,
                                             error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         atomic = lco_build_atomic_v_flat_cmpswap_b64(
            &ctx->builder, result[0], result[1], slots[0], slots[1], slots[2],
            slots[3], address[0], address[1], zero_base[0], zero_base[1]);
      } else {
         const struct lco_isel_value sources = {
            .num_components = 2,
            .bit_size = 32,
            .contiguity = LCO_ISEL_CONTIGUITY_SCATTERED,
            .components = {data.components[0], desired.components[0]},
         };
         status = lco_materialize_vgpr_tuple(ctx, &sources, 0, 2, slots,
                                             error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         atomic = lco_build_atomic_v_flat_cmpswap_b32(
            &ctx->builder, result[0], slots[0], slots[1], address[0],
            address[1], zero_base[0], zero_base[1]);
      }
   } else if (wide) {
      struct lco_index slots[2];
      status = lco_materialize_wide_vgpr_pair(ctx, &data, 0, slots, error,
                                              error_size);
      if (status != LCO_SUCCESS)
         return status;
#define LCO_GLOBAL_FLAT64_CASE(OP, name)                                     \
      case LCO_OPCODE_ATOMIC_V_FLAT_##OP:                                    \
         atomic = lco_build_atomic_v_flat_##name(                            \
            &ctx->builder, result[0], result[1], slots[0], slots[1],         \
            address[0], address[1], zero_base[0], zero_base[1]);             \
         break
      switch (opcode) {
         LCO_GLOBAL_FLAT64_CASE(ADD_I64, add_i64);
         LCO_GLOBAL_FLAT64_CASE(AND_B64, and_b64);
         LCO_GLOBAL_FLAT64_CASE(OR_B64, or_b64);
         LCO_GLOBAL_FLAT64_CASE(XOR_B64, xor_b64);
         LCO_GLOBAL_FLAT64_CASE(SWAP_B64, swap_b64);
         LCO_GLOBAL_FLAT64_CASE(SUB_I64, sub_i64);
         LCO_GLOBAL_FLAT64_CASE(MIN_I64, min_i64);
         LCO_GLOBAL_FLAT64_CASE(MIN_U64, min_u64);
         LCO_GLOBAL_FLAT64_CASE(MAX_I64, max_i64);
         LCO_GLOBAL_FLAT64_CASE(MAX_U64, max_u64);
         LCO_GLOBAL_FLAT64_CASE(INC_U64, inc_u64);
         LCO_GLOBAL_FLAT64_CASE(DEC_U64, dec_u64);
      default:
         break;
      }
#undef LCO_GLOBAL_FLAT64_CASE
   } else {
      struct lco_index slot;
      status = lco_materialize_vgpr(ctx, data.components[0], &slot, error,
                                    error_size);
      if (status != LCO_SUCCESS)
         return status;
#define LCO_GLOBAL_FLAT32_CASE(OP, name)                                     \
      case LCO_OPCODE_ATOMIC_V_FLAT_##OP:                                    \
         atomic = lco_build_atomic_v_flat_##name(                            \
            &ctx->builder, result[0], slot, address[0], address[1],          \
            zero_base[0], zero_base[1]);                                     \
         break
      switch (opcode) {
         LCO_GLOBAL_FLAT32_CASE(ADD_I32, add_i32);
         LCO_GLOBAL_FLAT32_CASE(AND_B32, and_b32);
         LCO_GLOBAL_FLAT32_CASE(OR_B32, or_b32);
         LCO_GLOBAL_FLAT32_CASE(XOR_B32, xor_b32);
         LCO_GLOBAL_FLAT32_CASE(SWAP_B32, swap_b32);
         LCO_GLOBAL_FLAT32_CASE(SUB_I32, sub_i32);
         LCO_GLOBAL_FLAT32_CASE(MIN_I32, min_i32);
         LCO_GLOBAL_FLAT32_CASE(MIN_U32, min_u32);
         LCO_GLOBAL_FLAT32_CASE(MAX_I32, max_i32);
         LCO_GLOBAL_FLAT32_CASE(MAX_U32, max_u32);
         LCO_GLOBAL_FLAT32_CASE(INC_U32, inc_u32);
         LCO_GLOBAL_FLAT32_CASE(DEC_U32, dec_u32);
      default:
         break;
      }
#undef LCO_GLOBAL_FLAT32_CASE
   }

   if (!atomic) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to build a global atomic");
   }
   const struct lco_isel_value value = {
      .num_components = 1,
      .bit_size = wide ? 64 : 32,
      .components = {result[0], result[1]},
   };
   if (!lco_set_ssa(ctx, &intrinsic->def, value))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid global-atomic SSA definition");
   ctx->program->uses_ssbo = true;
   return LCO_SUCCESS;
}


/* The buffer compare-swap arm: the two 32-bit halves packed for the LDS
 * form, or the 64-bit pair.  Returns success; the caller returns it too. */
static enum lco_status
lco_emit_ssbo_atomic_cmpswap(struct lco_isel_context *ctx,
                             nir_intrinsic_instr *intrinsic, bool wide,
                             uint64_t byte_offset,
                             const struct lco_index descriptor[4],
                             struct lco_index scalar_offset, char *error,
                             size_t error_size)
{
   enum lco_status status = LCO_SUCCESS;
   if (wide) {
      struct lco_isel_value compare;
      struct lco_isel_value replacement;
      if (!lco_get_ssa(ctx, intrinsic->src[2].ssa, &compare) ||
          compare.num_components != 1 || compare.bit_size != 64 ||
          !lco_get_ssa(ctx, intrinsic->src[3].ssa, &replacement) ||
          replacement.num_components != 1 || replacement.bit_size != 64) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "LG200 64-bit compare-swap requires scalar pair operands");
      }
      struct lco_index compare_pair[2], replacement_pair[2];
      status = lco_materialize_wide_vgpr_pair(
         ctx, &compare, 0, compare_pair, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      status = lco_materialize_wide_vgpr_pair(
         ctx, &replacement, 0, replacement_pair, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      const struct lco_index pair[4] = {
         compare_pair[0], compare_pair[1], replacement_pair[0],
         replacement_pair[1],
      };
      const struct lco_index result_pair[4] = {
         lco_temp(ctx->program, LCO_REG_VGPR),
         lco_temp(ctx->program, LCO_REG_VGPR),
         lco_temp(ctx->program, LCO_REG_VGPR),
         lco_temp(ctx->program, LCO_REG_VGPR),
      };
      if (!lco_build_atomic_v_buff_cmpswap_b64(
             &ctx->builder, result_pair[0], result_pair[1], result_pair[2],
             result_pair[3], pair[0], pair[1], pair[2], pair[3],
             descriptor[0], descriptor[1], descriptor[2], descriptor[3],
             scalar_offset, lco_constant((uint32_t)byte_offset))) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to build LG200 64-bit buffer compare-swap");
      }
      const struct lco_isel_value result = {
         .num_components = 1,
         .bit_size = 64,
         .components = {result_pair[0], result_pair[1]},
      };
      if (!lco_set_ssa(ctx, &intrinsic->def, result))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid 64-bit buffer compare-swap SSA definition");
   } else {
      struct lco_isel_value pair_value;
      memset(&pair_value, 0, sizeof(pair_value));
      if (!lco_get_ssa(ctx, intrinsic->src[2].ssa, &pair_value) ||
          pair_value.num_components != 1 || pair_value.bit_size != 32) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "LG200 compare-swap requires a scalar compare value");
      }
      struct lco_isel_value replacement;
      if (!lco_get_ssa(ctx, intrinsic->src[3].ssa, &replacement) ||
          replacement.num_components != 1 || replacement.bit_size != 32) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "LG200 compare-swap requires a scalar replacement value");
      }
      struct lco_isel_value pair_sources = {
         .num_components = 2,
         .bit_size = 32,
         .contiguity = LCO_ISEL_CONTIGUITY_SCATTERED,
         .components = {pair_value.components[0], replacement.components[0]},
      };
      struct lco_index pair[4] = {0};
      status = lco_materialize_vgpr_tuple(ctx, &pair_sources, 0, 2, pair,
                                          error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      const struct lco_index result_pair[2] = {
         lco_temp(ctx->program, LCO_REG_VGPR),
         lco_temp(ctx->program, LCO_REG_VGPR),
      };
      if (!lco_build_atomic_v_buff_cmpswap_b32(
             &ctx->builder, result_pair[0], result_pair[1], pair[0], pair[1],
             descriptor[0], descriptor[1], descriptor[2], descriptor[3],
             scalar_offset, lco_constant((uint32_t)byte_offset))) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to build LG200 buffer compare-swap");
      }
      const struct lco_isel_value result = {
         .num_components = 1,
         .bit_size = 32,
         .contiguity = LCO_ISEL_CONTIGUITY_SCATTERED,
         .components = {result_pair[0]},
      };
      if (!lco_set_ssa(ctx, &intrinsic->def, result))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid buffer compare-swap SSA definition");
   }
   ctx->program->uses_ssbo = true;
   return LCO_SUCCESS;
}

/* The non-compare-swap SSBO atomic arm: the scalar/pair data value, the
 * buffer or flat opcode and the result SSA definition.  Marks the shader
 * as using an SSBO on success, like the arm did when it fell through. */
static enum lco_status
lco_emit_ssbo_atomic_simple(struct lco_isel_context *ctx,
                            nir_intrinsic_instr *intrinsic,
                            enum lco_opcode opcode, bool wide,
                            uint64_t byte_offset,
                            const struct lco_index descriptor[4],
                            struct lco_index scalar_offset, char *error,
                            size_t error_size)
{
   enum lco_status status = LCO_SUCCESS;
   struct lco_isel_value data;
   if (!lco_get_ssa(ctx, intrinsic->src[2].ssa, &data) ||
       data.num_components != 1 || data.bit_size != (wide ? 64 : 32)) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         wide ? "LG200 64-bit buffer atomics require a scalar pair data value"
              : "LG200 buffer atomics require scalar 32-bit data");
   }

   if (wide) {
      struct lco_index data_pair[2];
      status = lco_materialize_wide_vgpr_pair(
         ctx, &data, 0, data_pair, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      const struct lco_index result_pair[2] = {
         lco_temp(ctx->program, LCO_REG_VGPR),
         lco_temp(ctx->program, LCO_REG_VGPR),
      };
      struct lco_instr *atomic = NULL;
      switch (opcode) {
      case LCO_OPCODE_ATOMIC_V_BUFF_ADD_I64:
         atomic = lco_build_atomic_v_buff_add_i64(
            &ctx->builder, result_pair[0], result_pair[1], data_pair[0],
            data_pair[1], descriptor[0], descriptor[1], descriptor[2],
            descriptor[3], scalar_offset,
            lco_constant((uint32_t)byte_offset));
         break;
      case LCO_OPCODE_ATOMIC_V_BUFF_AND_B64:
         atomic = lco_build_atomic_v_buff_and_b64(
            &ctx->builder, result_pair[0], result_pair[1], data_pair[0],
            data_pair[1], descriptor[0], descriptor[1], descriptor[2],
            descriptor[3], scalar_offset,
            lco_constant((uint32_t)byte_offset));
         break;
      case LCO_OPCODE_ATOMIC_V_BUFF_OR_B64:
         atomic = lco_build_atomic_v_buff_or_b64(
            &ctx->builder, result_pair[0], result_pair[1], data_pair[0],
            data_pair[1], descriptor[0], descriptor[1], descriptor[2],
            descriptor[3], scalar_offset,
            lco_constant((uint32_t)byte_offset));
         break;
      case LCO_OPCODE_ATOMIC_V_BUFF_XOR_B64:
         atomic = lco_build_atomic_v_buff_xor_b64(
            &ctx->builder, result_pair[0], result_pair[1], data_pair[0],
            data_pair[1], descriptor[0], descriptor[1], descriptor[2],
            descriptor[3], scalar_offset,
            lco_constant((uint32_t)byte_offset));
         break;
      case LCO_OPCODE_ATOMIC_V_BUFF_SWAP_B64:
         atomic = lco_build_atomic_v_buff_swap_b64(
            &ctx->builder, result_pair[0], result_pair[1], data_pair[0],
            data_pair[1], descriptor[0], descriptor[1], descriptor[2],
            descriptor[3], scalar_offset,
            lco_constant((uint32_t)byte_offset));
         break;
      case LCO_OPCODE_ATOMIC_V_BUFF_SUB_I64:
         atomic = lco_build_atomic_v_buff_sub_i64(
            &ctx->builder, result_pair[0], result_pair[1], data_pair[0],
            data_pair[1], descriptor[0], descriptor[1], descriptor[2],
            descriptor[3], scalar_offset,
            lco_constant((uint32_t)byte_offset));
         break;
      case LCO_OPCODE_ATOMIC_V_BUFF_MIN_I64:
         atomic = lco_build_atomic_v_buff_min_i64(
            &ctx->builder, result_pair[0], result_pair[1], data_pair[0],
            data_pair[1], descriptor[0], descriptor[1], descriptor[2],
            descriptor[3], scalar_offset,
            lco_constant((uint32_t)byte_offset));
         break;
      case LCO_OPCODE_ATOMIC_V_BUFF_MIN_U64:
         atomic = lco_build_atomic_v_buff_min_u64(
            &ctx->builder, result_pair[0], result_pair[1], data_pair[0],
            data_pair[1], descriptor[0], descriptor[1], descriptor[2],
            descriptor[3], scalar_offset,
            lco_constant((uint32_t)byte_offset));
         break;
      case LCO_OPCODE_ATOMIC_V_BUFF_MAX_I64:
         atomic = lco_build_atomic_v_buff_max_i64(
            &ctx->builder, result_pair[0], result_pair[1], data_pair[0],
            data_pair[1], descriptor[0], descriptor[1], descriptor[2],
            descriptor[3], scalar_offset,
            lco_constant((uint32_t)byte_offset));
         break;
      case LCO_OPCODE_ATOMIC_V_BUFF_MAX_U64:
         atomic = lco_build_atomic_v_buff_max_u64(
            &ctx->builder, result_pair[0], result_pair[1], data_pair[0],
            data_pair[1], descriptor[0], descriptor[1], descriptor[2],
            descriptor[3], scalar_offset,
            lco_constant((uint32_t)byte_offset));
         break;
      case LCO_OPCODE_ATOMIC_V_BUFF_INC_U64:
         atomic = lco_build_atomic_v_buff_inc_u64(
            &ctx->builder, result_pair[0], result_pair[1], data_pair[0],
            data_pair[1], descriptor[0], descriptor[1], descriptor[2],
            descriptor[3], scalar_offset,
            lco_constant((uint32_t)byte_offset));
         break;
      case LCO_OPCODE_ATOMIC_V_BUFF_DEC_U64:
         atomic = lco_build_atomic_v_buff_dec_u64(
            &ctx->builder, result_pair[0], result_pair[1], data_pair[0],
            data_pair[1], descriptor[0], descriptor[1], descriptor[2],
            descriptor[3], scalar_offset,
            lco_constant((uint32_t)byte_offset));
         break;
      default:
         break;
      }
      if (!atomic) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to build LG200 64-bit buffer atomic");
      }
      const struct lco_isel_value result = {
         .num_components = 1,
         .bit_size = 64,
         .components = {result_pair[0], result_pair[1]},
      };
      if (!lco_set_ssa(ctx, &intrinsic->def, result))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid 64-bit buffer atomic SSA definition");
      ctx->program->uses_ssbo = true;
      return LCO_SUCCESS;
   }
   struct lco_index data_source;
   status = lco_prepare_vop_source(ctx, data.components[0], &data_source,
                                   error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   const struct lco_index data_reg =
      lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_mov_b32(&ctx->builder, data_reg, data_source)) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to copy buffer atomic data into VD");
   }
   const struct lco_index result_reg =
      lco_temp(ctx->program, LCO_REG_VGPR);
   struct lco_instr *atomic = NULL;
   switch (opcode) {
   case LCO_OPCODE_ATOMIC_V_BUFF_ADD_I32:
      atomic = lco_build_atomic_v_buff_add_i32(
         &ctx->builder, result_reg, data_reg, descriptor[0], descriptor[1],
         descriptor[2], descriptor[3], scalar_offset,
         lco_constant((uint32_t)byte_offset));
      break;
   case LCO_OPCODE_ATOMIC_V_BUFF_AND_B32:
      atomic = lco_build_atomic_v_buff_and_b32(
         &ctx->builder, result_reg, data_reg, descriptor[0], descriptor[1],
         descriptor[2], descriptor[3], scalar_offset,
         lco_constant((uint32_t)byte_offset));
      break;
   case LCO_OPCODE_ATOMIC_V_BUFF_OR_B32:
      atomic = lco_build_atomic_v_buff_or_b32(
         &ctx->builder, result_reg, data_reg, descriptor[0], descriptor[1],
         descriptor[2], descriptor[3], scalar_offset,
         lco_constant((uint32_t)byte_offset));
      break;
   case LCO_OPCODE_ATOMIC_V_BUFF_XOR_B32:
      atomic = lco_build_atomic_v_buff_xor_b32(
         &ctx->builder, result_reg, data_reg, descriptor[0], descriptor[1],
         descriptor[2], descriptor[3], scalar_offset,
         lco_constant((uint32_t)byte_offset));
      break;
   case LCO_OPCODE_ATOMIC_V_BUFF_SWAP_B32:
      atomic = lco_build_atomic_v_buff_swap_b32(
         &ctx->builder, result_reg, data_reg, descriptor[0], descriptor[1],
         descriptor[2], descriptor[3], scalar_offset,
         lco_constant((uint32_t)byte_offset));
      break;
   case LCO_OPCODE_ATOMIC_V_BUFF_SUB_I32:
      atomic = lco_build_atomic_v_buff_sub_i32(
         &ctx->builder, result_reg, data_reg, descriptor[0], descriptor[1],
         descriptor[2], descriptor[3], scalar_offset,
         lco_constant((uint32_t)byte_offset));
      break;
   case LCO_OPCODE_ATOMIC_V_BUFF_MIN_I32:
      atomic = lco_build_atomic_v_buff_min_i32(
         &ctx->builder, result_reg, data_reg, descriptor[0], descriptor[1],
         descriptor[2], descriptor[3], scalar_offset,
         lco_constant((uint32_t)byte_offset));
      break;
   case LCO_OPCODE_ATOMIC_V_BUFF_MIN_U32:
      atomic = lco_build_atomic_v_buff_min_u32(
         &ctx->builder, result_reg, data_reg, descriptor[0], descriptor[1],
         descriptor[2], descriptor[3], scalar_offset,
         lco_constant((uint32_t)byte_offset));
      break;
   case LCO_OPCODE_ATOMIC_V_BUFF_MAX_I32:
      atomic = lco_build_atomic_v_buff_max_i32(
         &ctx->builder, result_reg, data_reg, descriptor[0], descriptor[1],
         descriptor[2], descriptor[3], scalar_offset,
         lco_constant((uint32_t)byte_offset));
      break;
   case LCO_OPCODE_ATOMIC_V_BUFF_MAX_U32:
      atomic = lco_build_atomic_v_buff_max_u32(
         &ctx->builder, result_reg, data_reg, descriptor[0], descriptor[1],
         descriptor[2], descriptor[3], scalar_offset,
         lco_constant((uint32_t)byte_offset));
      break;
   case LCO_OPCODE_ATOMIC_V_BUFF_INC_U32:
      atomic = lco_build_atomic_v_buff_inc_u32(
         &ctx->builder, result_reg, data_reg, descriptor[0], descriptor[1],
         descriptor[2], descriptor[3], scalar_offset,
         lco_constant((uint32_t)byte_offset));
      break;
   case LCO_OPCODE_ATOMIC_V_BUFF_DEC_U32:
      atomic = lco_build_atomic_v_buff_dec_u32(
         &ctx->builder, result_reg, data_reg, descriptor[0], descriptor[1],
         descriptor[2], descriptor[3], scalar_offset,
         lco_constant((uint32_t)byte_offset));
      break;
   default:
      break;
   }
   if (!atomic) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to build LG200 buffer atomic");
   }
   const struct lco_isel_value result = {
      .num_components = 1,
      .bit_size = 32,
      .contiguity = LCO_ISEL_CONTIGUITY_SCATTERED,
      .components = {result_reg},
   };
   if (!lco_set_ssa(ctx, &intrinsic->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid buffer atomic SSA definition");
   ctx->program->uses_ssbo = true;
   return LCO_SUCCESS;
}

static enum lco_status
lco_select_ssbo_atomic(struct lco_isel_context *ctx,
                       nir_intrinsic_instr *intrinsic, char *error,
                       size_t error_size)
{
    /* The device advertises vertexPipelineStoresAndAtomics, which covers the
     * atomic forms too.  The sequence below is stage-generic: it rides the same
     * SSBO descriptor root and address builder the store path uses, and that
     * root already serves every graphics stage for loads and stores.  The
     * geometry stage is left out on purpose: a geometry atomic selects and
     * assembles a pipeline, but the submit path then rejects the batch with
     * VK_ERROR_FEATURE_NOT_PRESENT, so it stays fail-closed until that carrier
     * is wired. */
   if (ctx->program->stage != MESA_SHADER_FRAGMENT &&
       ctx->program->stage != MESA_SHADER_VERTEX &&
       ctx->program->stage != MESA_SHADER_GEOMETRY &&
       ctx->program->stage != MESA_SHADER_COMPUTE) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "LG200 SSBO atomics are only implemented for the vertex, fragment, "
         "geometry and compute stage carriers");
   }
   if (intrinsic->def.num_components != 1 ||
       (intrinsic->def.bit_size != 32 && intrinsic->def.bit_size != 64)) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "LG200 PS atomics require one 32/64-bit result");
   }

   const bool constant_offset = nir_src_is_const(intrinsic->src[1]);
   const uint64_t byte_offset =
      constant_offset ? nir_src_as_uint(intrinsic->src[1]) : 0;
   const nir_atomic_op op = nir_intrinsic_atomic_op(intrinsic);
   const bool wide = intrinsic->def.bit_size == 64;
   const bool cmpswap = op == nir_atomic_op_cmpxchg;
   const unsigned byte_alignment = intrinsic->def.bit_size / 8;
   if (constant_offset && (byte_offset & (byte_alignment - 1))) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         intrinsic->def.bit_size == 64
            ? "LG200 PS 64-bit atomics require an 8-byte aligned byte offset"
            : "LG200 PS atomics require a 4-byte aligned byte offset");
   }

    /* Reuse the descriptor/root contract.  The helper also materializes a
     * zero VGPR for the ordinary buffer path; the atomic form intentionally
     * uses scalar RK8 and therefore does not consume it. */
   bool const_descriptor;
   uint32_t descriptor_offset, imm_offset;
   struct lco_index descriptor_index, unused_address;
   enum lco_status status = lco_get_ssbo_address(
      ctx, intrinsic, 0, 1, 0, 1, intrinsic->def.bit_size / 8,
      &const_descriptor, &descriptor_offset,
      &descriptor_index, &unused_address, &imm_offset, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
    /* The LG200 format-7 flat tuple has the standard return/update contract.
     * The older v_buff family has operation-specific deltas (and is not a
     * Vulkan atomic carrier), so a Vulkan descriptor must always use the
     * absolute-address flat form.  The legacy v_buff path stays available to
     * Gallium callers until its separate contract is retired. */
   const bool use_flat_address =
      ctx->options && ctx->options->frontend.vulkan_descriptor_handles_are_indirect
         ? true
         : (cmpswap && !wide) || !constant_offset || byte_offset > 0xfff;
   if (!use_flat_address && imm_offset != byte_offset) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "LG200 PS buffer atomic offset did not remain in the immediate field");
   }

   struct lco_index descriptor[4];
   status = lco_fetch_buffer_descriptor(ctx, const_descriptor, descriptor_offset,
                                        descriptor_index, descriptor, error,
                                        error_size);
   if (status != LCO_SUCCESS)
      return status;

   if (use_flat_address) {
      struct lco_index flat_offset = unused_address;
      if (constant_offset && imm_offset) {
         status = lco_materialize_vgpr(ctx, lco_constant(imm_offset),
                                       &flat_offset, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      }
      return lco_select_ssbo_atomic_flat(ctx, intrinsic, descriptor,
                                         flat_offset, error, error_size);
   }

    /* The canonical carrier uses a zero scalar address.  Keeping it in a
     * temporary SGPR avoids borrowing the FS resource-root registers while
     * retaining the exact RK8/VQ8/bl1 tuple. */
   const struct lco_index scalar_offset =
      lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_s_mov_imm_b32(&ctx->builder, scalar_offset,
                                lco_constant(0))) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to materialize the atomic scalar offset");
   }

   const enum lco_opcode opcode = lco_buff_atomic_opcode(op, wide);
   if (opcode == LCO_OPCODE_COUNT) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "LG200 PS buffer atomic operation is not reviewed");
   }

   if (cmpswap) {
      return lco_emit_ssbo_atomic_cmpswap(ctx, intrinsic, wide, byte_offset,
                                          descriptor, scalar_offset, error,
                                          error_size);
   }
   return lco_emit_ssbo_atomic_simple(ctx, intrinsic, opcode, wide,
                                      byte_offset, descriptor, scalar_offset,
                                      error, error_size);
}

static enum lco_status
lco_select_buffer_atomic(struct lco_isel_context *ctx,
                                nir_intrinsic_instr *intrinsic, char *error,
                                size_t error_size)
{
   const bool wide = intrinsic->def.bit_size == 64;
   const nir_atomic_op op = nir_intrinsic_atomic_op(intrinsic);
   const enum lco_opcode opcode = lco_buff_atomic_opcode(op, wide);
   if (opcode == LCO_OPCODE_COUNT)
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "unsupported LG200 Vulkan buffer atomic");

   struct lco_index descriptor[4];
   struct lco_builder body = ctx->builder;
   nir_loop *outer_loop = NULL;
   const bool constant_handle = nir_src_is_const(intrinsic->src[0]);
   if (constant_handle) {
      for (nir_cf_node *node = intrinsic->instr.block->cf_node.parent; node;
           node = node->parent) {
         if (node->type == nir_cf_node_loop)
            outer_loop = nir_cf_node_as_loop(node);
      }
   }
   if (outer_loop) {
      /* A draw's private descriptor is immutable. Load it once before
       * entering the outermost loop so no back edge reissues scalar loads. */
      nir_block *preheader = nir_loop_predecessor_block(outer_loop);
      ctx->builder = lco_builder_init(ctx->program,
                                     lco_selected_block(ctx, preheader));
   }
   struct lco_index descriptor_index = {0};
   if (!constant_handle) {
      struct lco_isel_value handle;
      if (!lco_get_ssa(ctx, intrinsic->src[0].ssa, &handle) ||
          handle.num_components != 1 || handle.bit_size != 32 ||
          !lco_is_sgpr_value(handle.components[0]))
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "atomic descriptor requires a scalar handle");
      descriptor_index = handle.components[0];
   }
   enum lco_status status = lco_fetch_buffer_descriptor(
      ctx, constant_handle, constant_handle ? nir_src_as_uint(intrinsic->src[0]) : 0,
      descriptor_index, descriptor, error, error_size);
   ctx->builder = body;
   if (status != LCO_SUCCESS)
      return status;

   struct lco_index scalar_offset;
   if (nir_src_is_const(intrinsic->src[1])) {
      scalar_offset = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_mov_imm_b32(&ctx->builder, scalar_offset,
                                   lco_constant(nir_src_as_uint(intrinsic->src[1]))))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to materialize the atomic offset");
   } else {
      struct lco_isel_value offset;
      if (!lco_get_ssa(ctx, intrinsic->src[1].ssa, &offset) ||
          !lco_is_sgpr_value(offset.components[0]))
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "atomic offset requires a scalar register");
      scalar_offset = offset.components[0];
   }

   if (op == nir_atomic_op_cmpxchg)
      return lco_emit_ssbo_atomic_cmpswap(ctx, intrinsic, wide, 0, descriptor,
                                          scalar_offset, error, error_size);
   return lco_emit_ssbo_atomic_simple(ctx, intrinsic, opcode, wide, 0,
                                      descriptor, scalar_offset, error, error_size);
}

enum lco_status
lco_select_load_ssbo(struct lco_isel_context *ctx,
                     nir_intrinsic_instr *intrinsic, char *error,
                     size_t error_size)
{
   const unsigned components = intrinsic->def.num_components;
   const unsigned bit_size = intrinsic->def.bit_size;
   if (!components || components > 4 ||
       (bit_size != 32 && !(bit_size == 16 && components == 1) &&
        !(bit_size == 8 && components == 1))) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "SSBO load requires 1-4 32-bit components, one aligned 16-bit component, or one 8-bit component");
   }

   bool const_descriptor;
   uint32_t descriptor_offset, imm_offset;
   struct lco_index descriptor_index, address;
   enum lco_status status = lco_get_ssbo_address(
      ctx, intrinsic, 0, 1, 0, components, bit_size / 8, &const_descriptor,
      &descriptor_offset, &descriptor_index, &address, &imm_offset, error,
      error_size);
   if (status != LCO_SUCCESS)
      return status;

   struct lco_index descriptor[4];
   status = lco_fetch_buffer_descriptor(ctx, const_descriptor, descriptor_offset,
                                        descriptor_index, descriptor, error,
                                        error_size);
   if (status != LCO_SUCCESS)
      return status;

   struct lco_isel_value value = {
      .num_components = components,
      .bit_size = bit_size,
   };
   for (unsigned i = 0; i < components; ++i)
      value.components[i] = lco_temp(ctx->program, LCO_REG_VGPR);

   if (ctx->options && ctx->options->pipeline.robust_ssbo_access &&
       !(nir_intrinsic_access(intrinsic) & LCO_ACCESS_CHECKED_BYTE_RANGE)) {
      const unsigned component_bytes = bit_size / 8;
      value.contiguity = LCO_ISEL_CONTIGUITY_SCATTERED;
      for (unsigned i = 0; i < components; ++i) {
         const uint64_t component_offset =
            (uint64_t)imm_offset + (uint64_t)i * component_bytes;
         if (component_offset > UINT32_MAX) {
            return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                                  "robust SSBO load offset overflows 32 bits");
         }
         status = lco_build_robust_buffer_load(
            ctx, address, (uint32_t)component_offset, component_bytes,
            descriptor, &value.components[i], error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      }
      if (!lco_set_ssa(ctx, &intrinsic->def, value)) {
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid robust load_ssbo SSA definition");
      }
      ctx->program->uses_ssbo = true;
      return LCO_SUCCESS;
   }

   struct lco_instr *load = NULL;
   if (bit_size == 8) {
      if (!nir_src_is_const(intrinsic->src[1]) ||
          nir_src_as_uint(intrinsic->src[1]) > 0xfff) {
         /* The native u8 buffer load only encodes an immediate offset. */
         status = lco_build_buffer_byte_load(ctx, address, descriptor[0],
                                             value.components[0], error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         if (!lco_set_ssa(ctx, &intrinsic->def, value))
            return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                                  "invalid byte load_ssbo SSA definition");
         ctx->program->uses_ssbo = true;
         return LCO_SUCCESS;
      }
      load = lco_build_load_v_buff_u8(&ctx->builder, value.components[0],
                                      descriptor[0], lco_constant(imm_offset));
   } else if (bit_size == 16) {
      load = lco_build_load_v_buff_u16(
         &ctx->builder, value.components[0], address, descriptor[0],
         lco_constant(imm_offset));
   } else {
   switch (components) {
   case 1:
      load = lco_build_load_v_buff_b32(
         &ctx->builder, value.components[0], address, descriptor[0],
         lco_constant(imm_offset));
      break;
   case 2:
      load = lco_build_load_v_buff_b64(
         &ctx->builder, value.components[0], value.components[1], address,
         descriptor[0], lco_constant(imm_offset));
      break;
   case 3:
      load = lco_build_load_v_buff_b96(
         &ctx->builder, value.components[0], value.components[1],
         value.components[2], address, descriptor[0],
         lco_constant(imm_offset));
      break;
   case 4:
      load = lco_build_load_v_buff_b128(
         &ctx->builder, value.components[0], value.components[1],
         value.components[2], value.components[3], address, descriptor[0],
         lco_constant(imm_offset));
      break;
   }
   }
   if (!load) {
      fprintf(stderr,
              "lco: SSBO load builder detail comps=%u address_kind=%u address_class=%u descriptor_kind=%u descriptor_class=%u imm=%u error=%u\n",
              components, address.kind, address.reg_class, descriptor[0].kind,
              descriptor[0].reg_class, imm_offset, ctx->builder.error);
      const enum lco_status builder_status =
         lco_builder_failure(ctx);
      return lco_isel_error(error, error_size, builder_status,
                            "failed to build SSBO load");
   }
   if (!lco_set_ssa(ctx, &intrinsic->def, value))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid load_ssbo SSA definition");
   ctx->program->uses_ssbo = true;
   return LCO_SUCCESS;
}


/* Emit one contiguous run of an SSBO store.  A vector component selection
 * such as "v3a[0].xz" is not contiguous, so the caller splits the write mask
 * into runs and each run re-derives its byte address from its own first
 * component. */
static enum lco_status
lco_emit_ssbo_store_run(struct lco_isel_context *ctx,
                        nir_intrinsic_instr *intrinsic,
                        const struct lco_isel_value *value,
                        unsigned first_component, unsigned components,
                        char *error, size_t error_size)
{
   const unsigned component_bytes = value->bit_size / 8;
   bool const_descriptor;
   uint32_t descriptor_offset, imm_offset;
   struct lco_index descriptor_index, address;
   enum lco_status status = lco_get_ssbo_address(
      ctx, intrinsic, 1, 2, first_component, components, component_bytes,
      &const_descriptor, &descriptor_offset, &descriptor_index, &address,
      &imm_offset, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   struct lco_index data[4];
   status = lco_materialize_vgpr_tuple(
      ctx, value, first_component, components, data, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   struct lco_index descriptor[4];
   status = lco_fetch_buffer_descriptor(ctx, const_descriptor, descriptor_offset,
                                        descriptor_index, descriptor, error,
                                        error_size);
   if (status != LCO_SUCCESS)
      return status;

   struct lco_index saved_exec = {0};
   bool masked = false;
   status = lco_begin_robust_ssbo_write(
      ctx, address, imm_offset, components * component_bytes, descriptor,
      &saved_exec, &masked, NULL, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   struct lco_instr *store = NULL;
   if (value->bit_size == 8 && ctx->program->stage == MESA_SHADER_COMPUTE &&
       ctx->options && ctx->options->frontend.vulkan_descriptor_handles_are_indirect) {
      /* A byte store writes exactly the addressed field; adjacent lanes may
       * own the other bytes of the same word. Use the CPIPE flat byte store
       * with the same 48-bit base and offset as a descriptor-backed atomic. */
      struct lco_index flat_offset = address;
      if (imm_offset) {
         /* Single-component byte stores only have an immediate for a
          * constant offset, in which case address holds zero. */
         status = lco_materialize_vgpr(ctx, lco_constant(imm_offset),
                                       &flat_offset, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      }
      struct lco_index flat[2];
      status = lco_build_flat_buffer_address(ctx, descriptor, flat_offset, flat,
                                             error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      store = lco_build_store_v_flat_b8(&ctx->builder, data[0], flat[0], flat[1],
                                        lco_constant(0), lco_constant(0));
   } else if (value->bit_size == 8) {
       /* The 8-bit store names its byte offset in RA8, so unlike the load it
        * keeps the ordinary VGPR address and works for dynamic offsets. */
      store = lco_build_store_v_buff_b8(
         &ctx->builder, data[0], address, descriptor[0],
         lco_constant(imm_offset));
   } else if (value->bit_size == 16) {
      store = lco_build_store_v_buff_b16(
         &ctx->builder, data[0], address, descriptor[0],
         lco_constant(imm_offset));
   } else {
   switch (components) {
   case 1:
      store = lco_build_store_v_buff_b32(
         &ctx->builder, data[0], address, descriptor[0],
         lco_constant(imm_offset));
      break;
   case 2:
      store = lco_build_store_v_buff_b64(
         &ctx->builder, data[0], data[1], address, descriptor[0],
         lco_constant(imm_offset));
      break;
   case 3:
      store = lco_build_store_v_buff_b96(
         &ctx->builder, data[0], data[1], data[2], address, descriptor[0],
         lco_constant(imm_offset));
      break;
   case 4:
      store = lco_build_store_v_buff_b128(
         &ctx->builder, data[0], data[1], data[2], data[3], address,
         descriptor[0], lco_constant(imm_offset));
      break;
   }
   }
   if (!store) {
      const enum lco_status builder_status =
         lco_builder_failure(ctx);
      return lco_isel_error(error, error_size, builder_status,
                            "failed to build SSBO store");
   }
   status = lco_end_robust_ssbo_write(ctx, saved_exec, masked, error,
                                      error_size);
   return status;
}


static enum lco_status
lco_select_store_ssbo(struct lco_isel_context *ctx,
                      nir_intrinsic_instr *intrinsic, char *error,
                      size_t error_size)
{
    /* The store sequence below is stage-generic and rides the same descriptor
     * root as the SSBO load, which every graphics stage already uses.  The
     * vertex stage is included because the device advertises
     * VkPhysicalDeviceFeatures::vertexPipelineStoresAndAtomics
     * (loongvk_physical_device.c) and the descriptor_indexing vertex prolog
     * stores its results through an SSBO.  Fragment and geometry keep their
     * existing carriers; this only widens the same sequence to the vertex
     * stage, whose SSBO load carrier is already in use. */
   if (ctx->program->stage != MESA_SHADER_FRAGMENT &&
       ctx->program->stage != MESA_SHADER_GEOMETRY &&
       ctx->program->stage != MESA_SHADER_VERTEX &&
       ctx->program->stage != MESA_SHADER_COMPUTE) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "SSBO stores are only implemented for the vertex, fragment, "
         "geometry and compute stage carriers");
   }
   struct lco_isel_value value;
   if (!lco_get_ssa(ctx, intrinsic->src[0].ssa, &value) ||
       !value.num_components || value.num_components > 4 ||
       (value.bit_size != 32 &&
        !(value.bit_size == 16 && value.num_components == 1) &&
         !(value.bit_size == 8 && value.num_components == 1))) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "SSBO store requires 1-4 32-bit components, one aligned 16-bit component, or one 8-bit component");
   }

   const unsigned write_mask = nir_intrinsic_write_mask(intrinsic);
   if (!write_mask ||
       (write_mask & ~BITFIELD_MASK(value.num_components))) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "SSBO store has an invalid write mask");
   }
   /* A component selection such as "v3a[0].xz" sets a non-contiguous write
    * mask.  The hardware store forms carry 1..4 consecutive 32-bit lanes, so
    * split the mask into maximal runs and store each run at its own byte
    * address (the LCO MC layer lowers each into a separate store). */
   unsigned remaining = write_mask;
   while (remaining) {
      const unsigned first_component = __builtin_ctz(remaining);
      /* Width of this run: consecutive set bits starting at first_component. */
      unsigned components = 0;
      while (components < 4 &&
             (remaining & (1u << (first_component + components))))
         ++components;
      enum lco_status status = lco_emit_ssbo_store_run(
         ctx, intrinsic, &value, first_component, components, error,
         error_size);
      if (status != LCO_SUCCESS)
         return status;
      remaining &= ~(BITFIELD_MASK(components) << first_component);
   }
   ctx->program->uses_ssbo = true;
   return LCO_SUCCESS;
}


enum lco_status
lco_select_atomic_exact(struct lco_isel_context *ctx,
                             nir_intrinsic_instr *intrinsic, char *error,
                             size_t error_size)
{
   struct lco_index saved_exec = {0};
   bool masked = false;
   enum lco_status status = lco_begin_exact_fragment_write(
      ctx, intrinsic, &saved_exec, &masked, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   if (intrinsic->intrinsic == nir_intrinsic_global_atomic ||
       intrinsic->intrinsic == nir_intrinsic_global_atomic_swap)
      status = lco_select_global_atomic(ctx, intrinsic, error, error_size);
   else if (intrinsic->intrinsic == nir_intrinsic_buffer_atomic_loonggpu ||
            intrinsic->intrinsic == nir_intrinsic_buffer_atomic_swap_loonggpu)
      status = lco_select_buffer_atomic(ctx, intrinsic, error, error_size);
   else
      status = lco_select_ssbo_atomic(ctx, intrinsic, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   return lco_end_exact_fragment_write(ctx, saved_exec, masked, error,
                                       error_size);
}


enum lco_status
lco_select_store_ssbo_exact(struct lco_isel_context *ctx,
                            nir_intrinsic_instr *intrinsic, char *error,
                            size_t error_size)
{
   struct lco_index saved_exec = {0};
   bool masked = false;
   enum lco_status status = lco_begin_exact_fragment_write(
      ctx, intrinsic, &saved_exec, &masked, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   status = lco_select_store_ssbo(ctx, intrinsic, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   return lco_end_exact_fragment_write(ctx, saved_exec, masked, error,
                                       error_size);
}


enum lco_status
lco_select_get_buffer_size(struct lco_isel_context *ctx,
                           nir_intrinsic_instr *intrinsic, bool storage,
                           char *error, size_t error_size)
{
   /* UBO and SSBO sizes use the same descriptor root for these stages. */
   if (intrinsic->def.num_components != 1 || intrinsic->def.bit_size != 32 ||
       nir_src_num_components(intrinsic->src[0]) != 1 ||
       (ctx->program->stage != MESA_SHADER_VERTEX &&
        ctx->program->stage != MESA_SHADER_FRAGMENT &&
        ctx->program->stage != MESA_SHADER_GEOMETRY &&
        ctx->program->stage != MESA_SHADER_COMPUTE)) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         storage
            ? "get_ssbo_size requires a scalar 32-bit buffer descriptor"
            : "get_ubo_size requires a scalar 32-bit buffer descriptor");
   }

   const bool descriptor_slots =
      ctx->options &&
      (storage ? ctx->options->frontend.ssbo_descriptor_indices_are_slots
               : ctx->options->frontend.ubo_descriptor_indices_are_slots);
   const bool indirect_descriptors =
      ctx->options &&
      ctx->options->frontend.vulkan_descriptor_handles_are_indirect;
   struct lco_index descriptor[4];
   enum lco_status status;
   if (nir_src_is_const(intrinsic->src[0])) {
      const uint32_t value = nir_src_as_uint(intrinsic->src[0]);
      uint32_t offset = value;
      if (descriptor_slots) {
         status = storage
                     ? lco_ssbo_descriptor_offset(ctx, value, &offset, error,
                                                  error_size)
                     : lco_ubo_descriptor_offset(ctx, value, &offset, error,
                                                 error_size);
         if (status != LCO_SUCCESS)
            return status;
      } else if ((indirect_descriptors
                     ? value >
                          ((LCO_ABI_VK_DESCRIPTOR_SET_MASK
                            << LCO_ABI_VK_DESCRIPTOR_SET_SHIFT) |
                           LCO_ABI_VK_DESCRIPTOR_OFFSET_MASK)
                     : value > 0xfffff) ||
                 (value & 0xf)) {
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "buffer-size descriptor exceeds the aligned root window");
      }
      status = lco_load_buffer_descriptor(ctx, offset, descriptor, error,
                                          error_size);
   } else {
      struct lco_isel_value index;
      if (!lco_get_ssa(ctx, intrinsic->src[0].ssa, &index) ||
          index.num_components != 1 || index.bit_size != 32 ||
          !lco_is_sgpr_value(index.components[0])) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "buffer-size descriptor index must be a scalar 32-bit SGPR");
      }
      status = descriptor_slots
                  ? (storage ? lco_load_ssbo_descriptor_dynamic(
                                  ctx, index.components[0], descriptor, error,
                                  error_size)
                             : lco_load_ubo_descriptor_dynamic(
                                  ctx, index.components[0], descriptor, error,
                                  error_size))
                  : lco_load_buffer_descriptor_dynamic(
                       ctx, index.components[0], descriptor, error,
                       error_size);
   }
   if (status != LCO_SUCCESS)
      return status;

   const struct lco_isel_value result = {
      .num_components = 1,
      .bit_size = 32,
      /* Buffer Descriptor.Byte Size is the complete third dword. */
      .components = {descriptor[2]},
   };
   if (!lco_set_ssa(ctx, &intrinsic->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid buffer-size SSA definition");
   if (storage)
      ctx->program->uses_ssbo = true;
   else
      ctx->program->uses_ubo = true;
   return LCO_SUCCESS;
}


/* Each destination lane selects one of the four quad lanes. */
static unsigned
lco_quad_perm(unsigned a, unsigned b, unsigned c, unsigned d)
{
   return a | (b << 2) | (c << 4) | (d << 6);
}

bool
lco_derivative_swizzles(nir_intrinsic_op op, unsigned *lower_lanes, unsigned *upper_lanes)
{
   const bool horizontal = op == nir_intrinsic_ddx ||
                           op == nir_intrinsic_ddx_coarse ||
                           op == nir_intrinsic_ddx_fine;
   const bool vertical = op == nir_intrinsic_ddy ||
                         op == nir_intrinsic_ddy_coarse ||
                         op == nir_intrinsic_ddy_fine;
   if (!horizontal && !vertical)
      return false;
   const bool fine = op == nir_intrinsic_ddx_fine ||
                     op == nir_intrinsic_ddy_fine;
   *lower_lanes = lco_quad_perm(0, 0, 0, 0);
   *upper_lanes = horizontal ? lco_quad_perm(1, 1, 1, 1) : lco_quad_perm(2, 2, 2, 2);
   if (fine) {
      *lower_lanes = horizontal ? lco_quad_perm(0, 0, 2, 2) : lco_quad_perm(0, 1, 0, 1);
      *upper_lanes = horizontal ? lco_quad_perm(1, 1, 3, 3) : lco_quad_perm(2, 3, 2, 3);
   }
   return true;
}

enum lco_status
lco_select_derivative(struct lco_isel_context *ctx,
                      nir_intrinsic_instr *intrinsic, char *error,
                      size_t error_size)
{
   unsigned lower_lanes = 0, upper_lanes = 0;
   bool swizzle = intrinsic->intrinsic == nir_intrinsic_quad_swizzle_amd;
   struct lco_isel_value source;
   if (!nir_shader_supports_implicit_lod(ctx->nir) ||
       (!swizzle && !lco_derivative_swizzles(intrinsic->intrinsic, &lower_lanes, &upper_lanes)) ||
       intrinsic->def.bit_size != 32 ||
       !intrinsic->def.num_components ||
       intrinsic->def.num_components > LCO_ISEL_MAX_COMPONENTS ||
       !lco_get_ssa(ctx, intrinsic->src[0].ssa, &source) ||
       source.num_components != intrinsic->def.num_components ||
       source.bit_size != 32) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "derivative requires a 32-bit value in a derivative group");
   }
   if (ctx->has_terminate) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "derivatives after terminate require separate exact and helper masks");
   }

   /* Fragment outputs normally follow the quad operations. Once an export
    * restores exact coverage, its helper lanes no longer produce operands. */
   if (ctx->program->wqm_restored)
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "fragment derivative requires whole quads before exact export");

   struct lco_isel_value value = {
      .num_components = source.num_components,
      .bit_size = 32,
      .contiguity = source.num_components == 1 ? LCO_ISEL_CONTIGUITY_LINEAR : LCO_ISEL_CONTIGUITY_SCATTERED,
   };
   for (unsigned i = 0; i < source.num_components; ++i) {
      const struct lco_index component = source.components[i];
      /* Broadcasts of the same finite FP32 literal subtract to +0.
       * Keep infinities and NaNs on the ordinary subtraction path. */
      if (!swizzle && component.kind == LCO_INDEX_CONSTANT &&
          (component.value & 0x7f800000u) != 0x7f800000u) {
         value.components[i] = lco_constant(0);
         continue;
      }
      /* Quad permutations only accept VGPR sources. */
      struct lco_index src;
      enum lco_status status = lco_materialize_vgpr(
         ctx, component, &src, error, error_size);
      if (status != LCO_SUCCESS)
         return status;

      if (swizzle) {
         value.components[i] = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_p_quad_perm(&ctx->builder, value.components[i], src,
                                    lco_constant(nir_intrinsic_swizzle_mask(intrinsic))))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to build quad swizzle");
         continue;
      }

      const struct lco_index lower =
         lco_temp(ctx->program, LCO_REG_VGPR);
      value.components[i] = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_p_quad_perm(&ctx->builder, lower, src,
                                 lco_constant(lower_lanes)))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to broadcast the lower derivative lane");

      bool built;
      if (ctx->program->stage == MESA_SHADER_FRAGMENT) {
         built = lco_build_p_quad_sub(&ctx->builder, value.components[i],
                                      src, lower, lco_constant(upper_lanes));
      } else {
         const struct lco_index upper = lco_temp(ctx->program, LCO_REG_VGPR);
         built = lco_build_p_quad_perm(&ctx->builder, upper, src,
                                       lco_constant(upper_lanes)) &&
                 lco_build_v_sub_f32(&ctx->builder, value.components[i], upper, lower);
      }
      if (!built) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to build quad derivative");
      }
   }

   if (!lco_set_ssa(ctx, &intrinsic->def, value)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid derivative SSA definition");
   }
   return LCO_SUCCESS;
}



enum lco_status
lco_build_robust_fetch_mask(struct lco_isel_context *ctx,
                            const struct lco_index *coord,
                            const struct lco_index *limits,
                            unsigned dims, const struct lco_index *lod,
                            const struct lco_index *last_level,
                            struct lco_index *result,
                            char *error, size_t error_size)
{
   /* Convert the per-dimension compare masks to per-lane values, AND them
    * together and regenerate a single predicate the v_select arms can
    * consume (the same two-step pattern the GLSL conditional-select
    * lowering uses). */
   struct lco_index value = lco_temp(ctx->program, LCO_REG_VGPR);
   struct lco_index mask = lco_temp(ctx->program, LCO_REG_LANE_MASK);
   if (!lco_build_v_cmp_lt_u32(&ctx->builder, mask, coord[0], limits[0]) ||
       !lco_build_v_select_b32(&ctx->builder, value,
                               lco_constant(0xffffffff),
                               lco_constant(0), mask))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to build a robust image mask");
   for (unsigned i = 1; i < dims; ++i) {
      struct lco_index next = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index m = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      if (!lco_build_v_cmp_lt_u32(&ctx->builder, m, coord[i], limits[i]) ||
          !lco_build_v_select_b32(&ctx->builder, next,
                                  lco_constant(0xffffffff),
                                  lco_constant(0), m))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to build a robust image mask");
      struct lco_index combined = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_and_b32(&ctx->builder, combined, value, next))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to combine a robust image mask");
      value = combined;
   }
   if (lod && last_level) {
       /* texelFetch levels past the view's last mip are out of bounds
        * (robustness2: OOB fetches return the missing-channel value; the raw
        * LOD-OOB fetch returns (0,0,0,1), which only matches formats without
        * alpha). */
      struct lco_index m = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      struct lco_index next = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_cmp_le_u32(&ctx->builder, m, *lod, *last_level) ||
          !lco_build_v_select_b32(&ctx->builder, next,
                                  lco_constant(0xffffffff),
                                  lco_constant(0), m))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to build a robust image lod mask");
      struct lco_index combined = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_and_b32(&ctx->builder, combined, value, next))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to combine a robust image lod mask");
      value = combined;
   }
   struct lco_index final_mask = lco_temp(ctx->program, LCO_REG_LANE_MASK);
   if (!lco_build_v_cmp_lg_i32(&ctx->builder, final_mask, value,
                               lco_constant(0)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to normalize a robust image mask");
   *result = final_mask;
   return LCO_SUCCESS;
}
