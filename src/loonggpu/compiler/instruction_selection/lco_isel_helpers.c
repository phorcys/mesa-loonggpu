/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_instruction_selection.h"

enum lco_status
lco_remap_vulkan_sample(struct lco_isel_context *ctx, struct lco_index index,
                        bool from_slot, struct lco_index *result,
                        char *error, size_t error_size)
{
   unsigned table = 0;
   for (unsigned sample = 0; sample < 4; ++sample) {
      const unsigned slot = lco_vulkan_sample_slot(sample);
      table |= from_slot ? sample << (2 * slot) : slot << (2 * sample);
   }
   struct lco_index packed;
   const enum lco_status status =
      lco_prepare_vop_source(ctx, lco_constant(table), &packed, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   const struct lco_index shift = lco_temp(ctx->program, LCO_REG_VGPR);
   const struct lco_index mapped = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_sll_b32(&ctx->builder, shift, index, lco_constant(1)) ||
       !lco_build_v_bfe_u32(&ctx->builder, mapped, packed, shift, lco_constant(2)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to look up the Vulkan sample index");
   /* A fragment sample ID is defined only for a covered sample slot.
    * A texture fetch still needs its original out-of-range index. */
   if (from_slot) {
      *result = mapped;
      return LCO_SUCCESS;
   }
   const struct lco_index valid = lco_temp(ctx->program, LCO_REG_LANE_MASK);
   *result = lco_temp(ctx->program, LCO_REG_VGPR);
   /* Keep the original value outside the four defined slots. */
   if (!lco_build_v_cmp_lt_u32(&ctx->builder, valid, index, lco_constant(4)) ||
       !lco_build_v_select_b32(&ctx->builder, *result, mapped, index, valid))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to remap the Vulkan sample index");
   return LCO_SUCCESS;
}


enum lco_status
lco_isel_error(char *error, size_t error_size, enum lco_status status,
               const char *message)
{
   if (error && error_size)
      snprintf(error, error_size, "%s", message);
   return status;
}


/* Map a builder's own state onto the compiler's status.  The builder has four
 * states and the compiler three statuses that matter here, so the mapping lives
 * in one place instead of being open-coded at each of the ~300 selector sites:
 *
 *   SUCCESS / INVALID_IR -> INVALID_IR   (SUCCESS means the caller failed for a
 *                                         reason the builder did not record, and
 *                                         a failure with no reason is still a
 *                                         malformed-build report)
 *   UNENCODABLE          -> UNENCODABLE  (an operand or modifier this format
 *                                         has no field for; permanent)
 *   OUT_OF_MEMORY        -> OUT_OF_MEMORY
 *
 * The two failure statuses used to collapse into one (WP-08 / ISEL-008), which
 * made the driver answer VK_ERROR_OUT_OF_HOST_MEMORY for a shader the compiler
 * simply cannot encode.  The UNENCODABLE split is WP-08b. */
enum lco_status
lco_builder_status(const struct lco_builder *builder)
{
   if (!builder)
      return LCO_ERROR_INVALID_IR;
   switch (builder->error) {
   case LCO_BUILDER_UNENCODABLE:
      return LCO_ERROR_UNENCODABLE;
   case LCO_BUILDER_OUT_OF_MEMORY:
      return LCO_ERROR_OUT_OF_MEMORY;
   case LCO_BUILDER_SUCCESS:
   case LCO_BUILDER_INVALID_IR:
      break;
   }
   return LCO_ERROR_INVALID_IR;
}


enum lco_status
lco_builder_failure(const struct lco_isel_context *ctx)
{
   return lco_builder_status(ctx ? &ctx->builder : NULL);
}


enum lco_status
lco_isel_errorf(char *error, size_t error_size, enum lco_status status,
                const char *format, ...)
{
   if (error && error_size) {
      va_list args;
      va_start(args, format);
      vsnprintf(error, error_size, format, args);
      va_end(args);
   }
   return status;
}


/* The instruction that defines every slot of this value, looked for in a
 * bounded window that ends at the current position: a selected value is
 * produced moments earlier, but a value assembled from much older slots (a
 * vec4 of old scalars) has no single definer. */
static const struct lco_instr *
lco_find_defining_instr(const struct lco_isel_context *ctx,
                        const struct lco_isel_value *value)
{
   const struct lco_block *block = ctx->builder.block;
   if (!block)
      return NULL;
   const unsigned slots =
      value->num_components * (value->bit_size == 64 ? 2u : 1u);
   if (slots == 0)
      return NULL;
   const size_t window =
      block->instruction_count > 16 ? 16 : block->instruction_count;
   for (size_t n = 0; n < window; ++n) {
      const struct lco_instr *instr =
         block->instructions[block->instruction_count - 1 - n];
      unsigned covered = 0;
      for (unsigned i = 0; i < slots; ++i) {
         bool found = false;
         for (unsigned d = 0; d < instr->num_defs && !found; ++d)
            found = instr->defs[d].kind == LCO_INDEX_TEMP &&
                    instr->defs[d].value == (uint32_t)value->components[i].value;
         covered += found;
      }
      if (covered == slots)
         return instr;
   }
   return NULL;
}

static uint32_t
lco_record_value(struct lco_isel_context *ctx,
                 const struct lco_isel_value *value)
{
   struct lco_value row = {
      .bits = value->bit_size,
      .components = value->num_components,
   };
   /* Only values that live entirely in temporaries get a row: a fixed register
    * or a constant is not an SSA value the selector produced, so there is no
    * definition or use to link.  Consumers fall back to the selector's own flag
    * for those (lco_isel_value_is_linear).
    *
    * components[] is indexed by 32-bit slot, so a 64-bit value fills two
    * entries per component while struct lco_value keeps only the first slot of
    * each component; lco_value_slot() rebuilds the second. */
   const unsigned per_component = value->bit_size == 64 ? 2 : 1;
   for (unsigned c = 0; c < value->num_components; ++c) {
      const struct lco_index component = value->components[c * per_component];
      if (component.kind != LCO_INDEX_TEMP)
         return 0;
      row.temp[c] = component.value;
      if (c == 0)
         row.file = (uint8_t)component.reg_class;
   }
   /* Whether the slots have to stay together.  A producer that knows says so.
    * A value it did not classify (UNSET) is answered by the defining
    * instruction's opcode contract: a definition group of exactly this many
    * slots groups them (load_s_buff_w4 writes four, a parallel copy its own
    * width) and its group alignment is the alignment the instruction needs.
    * The opposite statement is always honoured - only the producer knows that
    * adjacent slots must not be fused, e.g. a pair from separate loads. */
   const struct lco_instr *definer = lco_find_defining_instr(ctx, value);
   const unsigned slots =
      value->num_components * (value->bit_size == 64 ? 2u : 1u);
   const struct lco_opcode_info *contract =
      definer ? &lco_opcode_infos[definer->opcode] : NULL;
   const bool grouped_by_opcode =
      contract && slots > 1 && contract->def_group_size == slots;
   row.linear = value->contiguity == LCO_ISEL_CONTIGUITY_LINEAR ||
                (value->contiguity == LCO_ISEL_CONTIGUITY_UNSET &&
                 grouped_by_opcode);
   if (row.linear) {
      row.align = slots >= 4 ? 4 : slots >= 2 ? 2 : 1;
      if (grouped_by_opcode && contract->def_group_alignment > row.align)
         row.align = contract->def_group_alignment;
   } else {
      row.align = 1;
   }
   return lco_program_create_value(ctx->program, &row);
}

bool
lco_isel_value_is_linear(const struct lco_isel_context *ctx,
                         const struct lco_isel_value *value)
{
   /* The table is authoritative for values the selector recorded; an
    * intermediate that never became an SSA definition keeps its own flag. */
   const struct lco_value *row =
      lco_program_value(ctx->program, value->value_id);
   return row ? row->linear : value->contiguity == LCO_ISEL_CONTIGUITY_LINEAR;
}

bool
lco_set_ssa(struct lco_isel_context *ctx, nir_def *def,
            struct lco_isel_value value)
{
   if (def->index >= ctx->impl->ssa_alloc || ctx->ssa_mapped[def->index] ||
       value.num_components != def->num_components ||
       value.bit_size != def->bit_size)
      return false;
   value.value_id = lco_record_value(ctx, &value);
   /* Stamp the slots so every operand built from this value names it.  A
    * 64-bit component is two slots and both carry the id. */
   if (value.value_id) {
      const unsigned slots =
         value.num_components * (value.bit_size == 64 ? 2u : 1u);
      for (unsigned i = 0; i < slots; ++i)
         value.components[i].value_id = value.value_id;
   }

   ctx->ssa_values[def->index] = value;
   ctx->ssa_mapped[def->index] = true;
   return true;
}


bool
lco_get_ssa(struct lco_isel_context *ctx, nir_def *def,
            struct lco_isel_value *value)
{
   if (!def || def->index >= ctx->impl->ssa_alloc ||
       !ctx->ssa_mapped[def->index])
      return false;

   *value = ctx->ssa_values[def->index];
   return true;
}


bool
lco_get_alu_src(struct lco_isel_context *ctx, const nir_alu_src *alu_src,
                unsigned num_components, struct lco_isel_value *value)
{
   struct lco_isel_value source;
   if (!num_components || num_components > LCO_ISEL_MAX_COMPONENTS ||
       !lco_get_ssa(ctx, alu_src->src.ssa, &source))
      return false;

   const unsigned slots = source.bit_size == 64 ? 2 : 1;
   if (num_components * slots > LCO_ISEL_MAX_COMPONENTS)
      return false;

   /* A swizzle is a *view* of the same value: it names the value's slots and
    * inherits its row (and therefore its recorded width and grouping), so a
    * consumer that asks "is this a contiguous pair" gets the answer the
    * producer gave, not "unknown". */
   *value = (struct lco_isel_value){
      .num_components = num_components,
      .bit_size = source.bit_size,
      .contiguity = source.contiguity,
      .value_id = source.value_id,
   };
   const unsigned first_component = alu_src->swizzle[0];
   for (unsigned i = 0; i < num_components; ++i) {
      const unsigned component = alu_src->swizzle[i];
      if (component >= source.num_components)
         return false;
      if (component != first_component + i)
         value->contiguity = LCO_ISEL_CONTIGUITY_SCATTERED;
      for (unsigned s = 0; s < slots; ++s)
         value->components[i * slots + s] =
            source.components[component * slots + s];
   }

   return true;
}


/* A short name for whatever produced \p def, for diagnostics.
 *
 * nir_def has no back pointer in this NIR, so the producer is found by scanning
 * the function; this runs only on the failure path.
 */
const char *
lco_nir_producer_name(nir_function_impl *impl, const nir_def *def)
{
   if (!impl || !def)
      return "none";
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (nir_instr_def(instr) != def)
            continue;
         switch (instr->type) {
         case nir_instr_type_alu:
            return nir_op_infos[nir_instr_as_alu(instr)->op].name;
         case nir_instr_type_intrinsic:
            return nir_intrinsic_infos[nir_instr_as_intrinsic(instr)->intrinsic]
            .name;
         case nir_instr_type_tex:
            return "tex";
         case nir_instr_type_phi:
            return "phi";
         case nir_instr_type_undef:
            return "undef";
         case nir_instr_type_load_const:
            return "load_const";
         default:
            return "other";
         }
      }
   }
   return "unknown";
}


bool
lco_is_zero_offset(nir_src src)
{
   return nir_src_is_const(src) && nir_src_as_uint(src) == 0;
}


bool
lco_is_vgpr_value(struct lco_index value)
{
   return (value.kind == LCO_INDEX_TEMP || value.kind == LCO_INDEX_FIXED) &&
          value.reg_class == LCO_REG_VGPR;
}


bool
lco_is_sgpr_value(struct lco_index value)
{
   return (value.kind == LCO_INDEX_TEMP || value.kind == LCO_INDEX_FIXED) &&
          value.reg_class == LCO_REG_SGPR;
}


bool
lco_is_vop_source(struct lco_index value)
{
   return (value.kind == LCO_INDEX_TEMP || value.kind == LCO_INDEX_FIXED) &&
          (value.reg_class == LCO_REG_SGPR ||
           value.reg_class == LCO_REG_VGPR ||
           value.reg_class == LCO_REG_LANE_MASK ||
           value.reg_class == LCO_REG_SCC);
}


enum lco_status
lco_materialize_vgpr(struct lco_isel_context *ctx, struct lco_index value,
                     struct lco_index *result, char *error, size_t error_size)
{
   if (lco_is_vgpr_value(value)) {
      *result = value;
      return LCO_SUCCESS;
   }
   *result = lco_temp(ctx->program, LCO_REG_VGPR);
   if (lco_is_vop_source(value)) {
      if (!lco_build_v_mov_b32(&ctx->builder, *result, value)) {
         return lco_isel_error(error, error_size,
                               lco_builder_failure(ctx),
                               "failed to copy a scalar value to a VGPR");
      }
      return LCO_SUCCESS;
   }
   if (value.kind != LCO_INDEX_CONSTANT) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "value cannot be materialized in a VGPR");
   }

   /* Non-zero constants go through the raw-literal move: an inline selector
    * holding a non-zero float in a vop2/vop3 slot wedges the ring, while the
    * v_mov_imm_b32 literal path completes. */
   const bool zero_constant = value.value == 0;
   if (!(zero_constant
            ? lco_build_v_mov_b32(&ctx->builder, *result, value)
            : lco_build_v_mov_imm_b32(&ctx->builder, *result, value))) {
      const enum lco_status status =
         lco_builder_failure(ctx);
      return lco_isel_error(error, error_size, status,
                            "failed to materialize a 32-bit constant");
   }
   return LCO_SUCCESS;
}


/* Produce a stable VGPR boolean for the complete byte range.  LG200 compare
 * results are transient lane masks, so each condition is materialized before
 * the next vector instruction can overwrite it. */
enum lco_status
lco_build_robust_buffer_access_valid(
   struct lco_isel_context *ctx, struct lco_index address,
   uint32_t imm_offset, unsigned access_size,
   const struct lco_index descriptor[4], struct lco_index *valid_out,
   char *error, size_t error_size)
{
   if (!access_size || imm_offset > UINT32_MAX - (access_size - 1)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "robust buffer access range overflows its immediate");
   }

   const uint32_t tail = imm_offset + access_size - 1;
   struct lco_index first = address;
   struct lco_index limit = descriptor[2];
   if (address.kind == LCO_INDEX_CONSTANT) {
      if (address.value > UINT32_MAX - tail) {
         *valid_out = lco_constant(0);
         return LCO_SUCCESS;
      }
      enum lco_status status = lco_materialize_vgpr(
         ctx, lco_constant(address.value + tail), &first, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
   } else if (tail) {
      /* address + tail < size is equivalent to address < max(size, tail) - tail
       * in unsigned arithmetic with no end-address wrap. The limit is uniform
       * and becomes zero when the descriptor is too short. */
      const struct lco_index size = lco_temp(ctx->program, LCO_REG_SGPR);
      limit = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_max_imm_u32(&ctx->builder, size, descriptor[2],
                                   lco_constant(tail)) ||
          !lco_build_s_sub_imm_u32(&ctx->builder, limit, size, lco_constant(tail))) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to compute the robust buffer address limit");
      }
   }

   const struct lco_index within =
      lco_temp(ctx->program, LCO_REG_LANE_MASK);
   const struct lco_index within_value =
      lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_cmp_lt_u32(&ctx->builder, within, first, limit) ||
       !lco_build_v_select_b32(&ctx->builder, within_value,
                               lco_constant(1), lco_constant(0), within)) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to compare the robust buffer byte range");
   }

   *valid_out = within_value;
   return LCO_SUCCESS;
}


enum lco_status
lco_build_buffer_byte_load(struct lco_isel_context *ctx, struct lco_index address,
                           struct lco_index descriptor, struct lco_index result,
                           char *error, size_t error_size)
{
   const struct lco_index aligned = lco_temp(ctx->program, LCO_REG_VGPR);
   const struct lco_index byte = lco_temp(ctx->program, LCO_REG_VGPR);
   const struct lco_index shift = lco_temp(ctx->program, LCO_REG_VGPR);
   const struct lco_index word = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_and_imm_b32(&ctx->builder, aligned, address, lco_constant(~3u)) ||
       !lco_build_load_v_buff_b32(&ctx->builder, word, aligned, descriptor, lco_constant(0)) ||
       !lco_build_v_and_b32(&ctx->builder, byte, address, lco_constant(3)) ||
       !lco_build_v_sll_b32(&ctx->builder, shift, byte, lco_constant(3)) ||
       !lco_build_v_bfe_u32(&ctx->builder, result, word, shift, lco_constant(8)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to extract an addressed buffer byte");
   return LCO_SUCCESS;
}

enum lco_status
lco_build_robust_buffer_load(struct lco_isel_context *ctx,
                             struct lco_index address, uint32_t imm_offset,
                             unsigned access_size,
                             const struct lco_index descriptor[4],
                             struct lco_index *result, char *error,
                             size_t error_size)
{
   if (access_size != 1 && access_size != 2 && access_size != 4) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "robust buffer load has an invalid access size");
   }

   struct lco_index valid_value;
   enum lco_status status = lco_build_robust_buffer_access_valid(
      ctx, address, imm_offset, access_size, descriptor, &valid_value, error,
      error_size);
   if (status != LCO_SUCCESS)
      return status;

   if (valid_value.kind == LCO_INDEX_CONSTANT) {
      *result = valid_value;
      return LCO_SUCCESS;
   }

   /* Clamp the complete byte offset in software. Keep UO12 zero so an
    * invalid lane addresses the descriptor base after the VQ select. */
   struct lco_index effective_address = address;
   if (address.kind == LCO_INDEX_CONSTANT) {
      status = lco_materialize_vgpr(ctx, lco_constant(address.value + imm_offset),
                                    &effective_address, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
   } else if (imm_offset) {
      effective_address = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_add_imm_u32(&ctx->builder, effective_address, address,
                                   lco_constant(imm_offset))) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to fold a robust buffer load offset");
      }
   }

   /* LG200 faults - and can hang the memory pipe - when a vector load is
    * issued with an unmapped or wrapped address.  Clamp invalid lanes to
    * offset zero (always the mapped descriptor base) before emitting the
    * load, then replace the result with zero for those lanes.  The raw
    * unclamped read is not harmless on this carrier. */
   const struct lco_index valid =
      lco_temp(ctx->program, LCO_REG_LANE_MASK);
   if (!lco_build_v_cmp_lg_i32(&ctx->builder, valid, valid_value,
                               lco_constant(0))) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to build a robust buffer load mask");
   }
   struct lco_index safe_address = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_select_b32(&ctx->builder, safe_address, effective_address,
                               lco_constant(0), valid)) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to clamp a robust buffer load address");
   }

   const struct lco_index raw = lco_temp(ctx->program, LCO_REG_VGPR);
   if (access_size == 1) {
      status = lco_build_buffer_byte_load(ctx, safe_address, descriptor[0], raw,
                                          error, error_size);
      if (status != LCO_SUCCESS)
         return status;
   } else {
      struct lco_instr *load =
         access_size == 2
            ? lco_build_load_v_buff_u16(&ctx->builder, raw, safe_address,
                                        descriptor[0], lco_constant(0))
            : lco_build_load_v_buff_b32(&ctx->builder, raw, safe_address,
                                        descriptor[0], lco_constant(0));
      if (!load) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to build a robust buffer load");
      }
   }

   /* Buffer loads may clear the predicate file on compute carriers.  The
    * validity value is an ordinary VGPR and survives the load, so rebuild the
    * lane mask immediately before the result select instead of reusing the
    * pre-load predicate. */
   const struct lco_index result_valid =
      lco_temp(ctx->program, LCO_REG_LANE_MASK);
   if (!lco_build_v_cmp_lg_i32(&ctx->builder, result_valid, valid_value,
                               lco_constant(0))) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to rebuild a robust buffer load mask");
   }
   *result = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_select_b32(&ctx->builder, *result, raw, lco_constant(0),
                               result_valid)) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to zero an out-of-range buffer load");
   }
   return LCO_SUCCESS;
}


enum lco_status
lco_prepare_vop_source(struct lco_isel_context *ctx, struct lco_index value,
                       struct lco_index *result, char *error,
                       size_t error_size)
{
   /* Any constant the base selector can encode stays inline: 0, 1..64,
    * -1..-16 and the float specials (lco_vop_constant_selector).  Everything
    * else still takes the raw-literal move.  Keeping them inline removes one
    * materialisation instruction per constant operand - the packer encodes the
    * operand through the same selector (lco_pack_common.c). */
   if (lco_is_vop_source(value) ||
       (value.kind == LCO_INDEX_CONSTANT &&
        lco_vop_constant_selector(value.value, NULL))) {
      *result = value;
      return LCO_SUCCESS;
   }
   return lco_materialize_vgpr(ctx, value, result, error, error_size);
}


enum lco_status
lco_prepare_vop_immediate_source(struct lco_isel_context *ctx,
                                 struct lco_index value,
                                 struct lco_index *result, char *error,
                                 size_t error_size)
{
   if (lco_is_vgpr_value(value) && !value.modifiers) {
      *result = value;
      return LCO_SUCCESS;
   }
   if (value.kind == LCO_INDEX_CONSTANT && !value.modifiers)
      return lco_materialize_vgpr(ctx, value, result, error, error_size);
   if (!lco_is_vop_source(value)) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "immediate ALU source is not a register");
   }

   *result = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_mov_b32(&ctx->builder, *result, value)) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to materialize an immediate ALU source");
   }
   return LCO_SUCCESS;
}


bool
lco_is_uniform_value(struct lco_index value)
{
   return lco_is_sgpr_value(value) || value.kind == LCO_INDEX_CONSTANT;
}


enum lco_status
lco_materialize_wide_vgpr_pair(struct lco_isel_context *ctx,
                               const struct lco_isel_value *value,
                               unsigned first, struct lco_index pair[2],
                               char *error, size_t error_size)
{
   const struct lco_index lo = value->components[first];
   const struct lco_index hi = value->components[first + 1];
   if (lco_isel_value_is_linear(ctx, value) && lco_is_vgpr_value(lo) &&
       lco_is_vgpr_value(hi)) {
      pair[0] = lo;
      pair[1] = hi;
      return LCO_SUCCESS;
   }
   /* An equal inline constant replicates across the pair; any other shape is
    * copied into a fresh aligned group. */
   if (lo.kind == LCO_INDEX_CONSTANT && hi.kind == LCO_INDEX_CONSTANT &&
       lo.value == hi.value && !lo.modifiers && !hi.modifiers &&
       lco_vop_constant_selector(lo.value, NULL)) {
      pair[0] = lo;
      pair[1] = hi;
      return LCO_SUCCESS;
   }
   pair[0] = lco_temp(ctx->program, LCO_REG_VGPR);
   pair[1] = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_p_parallelcopy2(&ctx->builder, pair[0], pair[1], lo, hi)) {
      const enum lco_status status =
         lco_builder_failure(ctx);
      return lco_isel_error(error, error_size, status,
                            "failed to materialize a 64-bit VGPR pair");
   }
   return LCO_SUCCESS;
}


enum lco_status
lco_prepare_sop_source(struct lco_isel_context *ctx, struct lco_index value,
                       struct lco_index *result, char *error,
                       size_t error_size)
{
   if (lco_is_sgpr_value(value)) {
      *result = value;
      return LCO_SUCCESS;
   }
   if (value.reg_class == LCO_REG_SCC) {
      /* The SCC register is an explicit condition operand of SOP forms. */
      *result = value;
      return LCO_SUCCESS;
   }
   if (value.kind == LCO_INDEX_CONSTANT && !value.modifiers &&
       lco_vop_constant_selector(value.value, NULL)) {
      *result = value;
      return LCO_SUCCESS;
   }
   if (value.kind != LCO_INDEX_CONSTANT || value.modifiers) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "value cannot be materialized in an SGPR");
   }

   *result = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_s_mov_imm_b32(&ctx->builder, *result, value)) {
      const enum lco_status status =
         lco_builder_failure(ctx);
      return lco_isel_error(error, error_size, status,
                            "failed to materialize a scalar constant");
   }
   return LCO_SUCCESS;
}


bool
lco_is_plain_constant(struct lco_index value)
{
   return value.kind == LCO_INDEX_CONSTANT && !value.modifiers;
}
