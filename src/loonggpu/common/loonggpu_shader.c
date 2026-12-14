/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "compiler/nir/nir_xfb_info.h"
#include "compiler/spirv/nir_spirv.h"
#include "compiler/spirv/spirv.h"
#include "lco_abi.h"
#include "lco_alloc.h"
#include "lco_compile.h"
#include "lco_debug.h"
#include "instruction_selection/lco_gs_plan.h"
#include "util/os_time.h"

#include "loonggpu_cs_kernarg.h"
#include "loonggpu_cs_limits.h"
#include "loonggpu_format.h"
#include "loonggpu_shader.h"
#include "util/blend.h"
#include "util/u_dynarray.h"
#include "vulkan/util/vk_format.h"

static void
loonggpu_keep_workgroup_loops(struct exec_list *body)
{
	foreach_list_typed(nir_cf_node, node, node, body) {
		if (node->type == nir_cf_node_loop) {
			nir_loop *loop = nir_cf_node_as_loop(node);
			loop->control = nir_loop_control_dont_unroll;
			loonggpu_keep_workgroup_loops(&loop->body);
		} else if (node->type == nir_cf_node_if) {
			nir_if *nif = nir_cf_node_as_if(node);
			loonggpu_keep_workgroup_loops(&nif->then_list);
			loonggpu_keep_workgroup_loops(&nif->else_list);
		}
	}
}

static void
loonggpu_shared_var_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
	assert(glsl_type_is_vector_or_scalar(type));
	*align = glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
	*size = *align * glsl_get_vector_elements(type);
}

static nir_shader *
loonggpu_spirv_to_nir(mesa_shader_stage stage, const uint32_t *spirv,
		      size_t word_count, const char *entrypoint,
		      struct nir_spirv_specialization *specialization)
{
	const struct spirv_to_nir_options spirv_options = {
		.environment = NIR_SPIRV_VULKAN,
		.workarounds.lower_denorm_flush_mask =
			FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16 |
			FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32 |
			FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP64,
		.skip_os_break_in_debug_build = true,
		.prefer_packed_4x8_dot = true,
		.ubo_addr_format = nir_address_format_32bit_index_offset,
		.ssbo_addr_format = nir_address_format_32bit_index_offset,
		.phys_ssbo_addr_format = nir_address_format_64bit_global,
		.shared_addr_format = nir_address_format_32bit_offset,
		.min_ubo_alignment = 16,
		.min_ssbo_alignment = 16,
	};
	nir_shader *nir = spirv_to_nir(spirv, word_count, specialization, stage,
				       entrypoint, &spirv_options, lco_get_nir_options(stage));
	if (!nir)
		return NULL;

	lco_lower_fp16_rounding(nir);

	/* Resolve image and sampler parameters to the caller's descriptor
	 * variables before walking derefs or gathering entrypoint IO. */
	NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
	NIR_PASS(_, nir, nir_lower_returns);
	NIR_PASS(_, nir, nir_inline_functions);
	nir_remove_non_entrypoints(nir);
	NIR_PASS(_, nir, nir_lower_memory_model);
	NIR_PASS(_, nir, nir_opt_deref);
	/* The remaining private initializers run once per shader invocation. */
	NIR_PASS(_, nir, nir_lower_variable_initializers, ~0);
	return nir;
}

static uint64_t
loonggpu_compute_sampled_slots(nir_shader *nir)
{
	uint64_t mask = 0;
	STATIC_ASSERT((LCO_ABI_VK_DESCRIPTOR_SET_MASK + 1) * LOONGGPU_TRACKED_SLOTS_PER_SET == 64);
	nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
		nir_foreach_instr(instr, block) {
			if (instr->type != nir_instr_type_tex)
				continue;
			nir_tex_instr *tex = nir_instr_as_tex(instr);
			if (!nir_tex_instr_need_sampler(tex) || tex->op == nir_texop_sampler_descriptor_amd)
				continue;
			nir_def *handle = nir_get_tex_src(tex, nir_tex_src_texture_handle);
			if (!handle || !nir_def_is_const(handle))
				return UINT64_MAX;
			uint32_t address = nir_src_as_uint(nir_src_for_ssa(handle));
			unsigned set = address >> LCO_ABI_VK_DESCRIPTOR_SET_SHIFT;
			unsigned slot = (address & LCO_ABI_VK_DESCRIPTOR_OFFSET_MASK) /
				LCO_ABI_VK_DESCRIPTOR_SLOT_SIZE;
			if (set > LCO_ABI_VK_DESCRIPTOR_SET_MASK)
				return UINT64_MAX;
			if (slot < LOONGGPU_TRACKED_SLOTS_PER_SET)
				mask |= BITFIELD64_BIT(set * LOONGGPU_TRACKED_SLOTS_PER_SET + slot);
		}
	}
	return mask;
}

struct loonggpu_compile_result
loonggpu_shader_compile(mesa_shader_stage stage, const uint32_t *spirv,
			size_t word_count, const char *entrypoint,
			struct nir_spirv_specialization *specialization,
			bool robust_buffer_access,
			bool robust_image_access,
			const struct loonggpu_shader_layout *layout,
			struct loonggpu_shader_binary *out)
{
	*out = (struct loonggpu_shader_binary){0};
	struct loonggpu_compile_result invalid = {
		.status = LCO_ERROR_INVALID_IR, .reason = LCO_FAILURE_INVALID_IR,
		.completed_stage = LCO_COMPILE_STAGE_PREPARE_NIR, .shader_stage = stage,
	};
	/* Validation is unconditional, and it is a decision rather than a default:
	 * every pass boundary checks the IR it was handed.  Measured on the shader
	 * corpus it costs about 14% of a compile (dominance 5%, the rest 9%), and
	 * nothing here has run on hardware yet, so a wrong transform is caught at
	 * the boundary that made it instead of at the first wrong pixel.  The
	 * trade is deliberately revisited only when there is an execution oracle
	 * to put in its place - NOT by turning this off. */
	struct lco_compile_options options = {
		.target = LCO_LG200_TARGET_INIT,
		.validate_ir = true,
		/* One knob for every stage: the compute path used to ignore
		 * LCO_DUMP_IR, so only graphics shaders could be dumped. */
		.dump_ir = lco_debug_enabled(LCO_DEBUG_IR),
		.pipeline = {
			.robust_ubo_access = robust_buffer_access,
			.robust_ssbo_access = robust_buffer_access,
		},
		.frontend = {
			.ssbo_descriptor_indices_are_slots = false,
			.vulkan_descriptor_handles_are_indirect = true,
			/* Vulkan's sample index is not the hardware slot order. */
			.ms_sample_slots_are_vulkan_order = true,
			/* Attribute locations index the vertex input table. */
			.vertex_input_ordinal_is_location = true,
		},
	};
	nir_shader *nir;
	struct loonggpu_compile_result compiled = invalid;
	bool retry_with_scratch = false;
	bool try_private_unroll = stage == MESA_SHADER_COMPUTE;
	uint32_t api_workgroup_invocations = 0;

	if (stage == MESA_SHADER_COMPUTE) {
		options.abi.cs_lds_limit = LCO_ABI_VK_CS_LDS_BYTES;
		options.abi.cs_implicit_arg_staged = true;
		/* vkCmdDispatchBase: workgroup_id must include the base group.  The
		 * block fields stay zero for ordinary dispatches, so enabling the
		 * addition globally only changes dispatches that set it. */
		options.abi.cs_global_offset_staged = true;
		options.abi.cs_implicit_arg_offset = LOONGGPU_CS_IMPLICIT_ARG_OFFSET;
		options.abi.cs_push_constant_staged = true;
		options.abi.cs_push_constant_offset = LOONGGPU_CS_PUSH_CONSTANT_OFFSET;
	}

compile:
	nir = loonggpu_spirv_to_nir(stage, spirv, word_count, entrypoint, specialization);
	if (!nir)
		return compiled;

	nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
	if (!loonggpu_shader_lower_descriptors(nir, layout)) {
		ralloc_free(nir);
		return invalid;
	}

	if (robust_image_access)
		loonggpu_shader_lower_robust_images(nir);

	/* The backend expects preprocessed NIR: the GLSL frontend path runs this
	 * too, and without it the deref/IO lowering a SPIR-V shader needs never
	 * happens. */
	if (stage == MESA_SHADER_COMPUTE) {
		/* Assign LDS offsets and the launch allocation before lowering derefs. */
		NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
			 loonggpu_shared_var_info);
		const uint32_t local_size[3] = {
			nir->info.workgroup_size[0],
			nir->info.workgroup_size[1],
			nir->info.workgroup_size[2],
		};
		/* Check the API shape before flattening it for CPIPE. */
		if (nir->info.workgroup_size_variable ||
		    !loonggpu_compute_launch_valid(local_size, nir->info.shared_size,
						 layout ? LOONGGPU_MAX_LOGICAL_INVOCATIONS :
						 LOONGGPU_MAX_COMPUTE_WORKGROUP_INVOCATIONS_512)) {
			ralloc_free(nir);
			return invalid;
		}
		if (nir->info.zero_initialize_shared_memory && nir->info.shared_size) {
			/* The shared-memory clear uses aligned 16-byte stores and
			 * synchronizes the workgroup before the first shader access. */
			nir->info.shared_size = ALIGN_POT(nir->info.shared_size, 16);
			NIR_PASS(_, nir, nir_zero_initialize_shared_memory,
				 nir->info.shared_size, 16);
		}
		NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
			 nir_address_format_32bit_offset);
		const uint32_t invocations = local_size[0] * local_size[1] * local_size[2];
		api_workgroup_invocations = invocations;
		const unsigned limit = layout && layout->lower_wide_workgroups ?
			LOONGGPU_MAX_COMPUTE_WORKGROUP_INVOCATIONS :
			LOONGGPU_MAX_COMPUTE_WORKGROUP_INVOCATIONS_512;
		if (invocations > limit) {
			NIR_PASS(_, nir, nir_lower_system_values);
			if (nir->info.derivative_group == DERIVATIVE_GROUP_QUADS) {
				/* Lay out derivative quads in the original workgroup. */
				const nir_lower_compute_system_values_options quad = {
					.shuffle_local_ids_for_quad_derivatives = true,
					.lower_local_invocation_index = true,
				};
				NIR_PASS(_, nir, nir_lower_compute_system_values, &quad);
			}
			NIR_PASS(_, nir, nir_lower_vars_to_ssa);
			const uint32_t passes = DIV_ROUND_UP(invocations, limit);
			const uint32_t physical_size =
				ALIGN_POT(DIV_ROUND_UP(invocations, passes), LCO_ABI_WAVE_SIZE);
			NIR_PASS(_, nir, nir_lower_workgroup_size, physical_size);
			loonggpu_keep_workgroup_loops(&nir_shader_get_entrypoint(nir)->body);
			NIR_PASS(_, nir, nir_lower_vars_to_ssa);
		}
	}

	bool attempted_private_unroll;
	if (!lco_preprocess_vulkan_nir_with_scratch(nir, layout && layout->sampler_minmax,
						    retry_with_scratch,
						    try_private_unroll ? &attempted_private_unroll : NULL)) {
		ralloc_free(nir);
		return invalid;
	}

	compiled = loonggpu_compile_nir(nir, &options, out);
	if (compiled.status == LCO_SUCCESS && stage == MESA_SHADER_COMPUTE)
		out->sampled_slots = loonggpu_compute_sampled_slots(nir);
	ralloc_free(nir);
	if (compiled.status == LCO_SUCCESS) {
		out->api_workgroup_invocations = api_workgroup_invocations;
		return compiled;
	}
	/* Unrolling can increase register pressure or code size. Recompile
	 * from SPIR-V before trying the existing scratch fallback. */
	if (try_private_unroll && attempted_private_unroll) {
		try_private_unroll = false;
		goto compile;
	}
	/* Expanding indirect private arrays into branches can keep all of
	 * their elements live at once. Retry with dynamic scratch accesses. */
	if (stage == MESA_SHADER_COMPUTE && !retry_with_scratch &&
	    (compiled.reason == LCO_FAILURE_VGPR_EXHAUSTED ||
	     compiled.reason == LCO_FAILURE_SPILL_LDS_CAPACITY)) {
		retry_with_scratch = true;
		try_private_unroll = false;
		goto compile;
	}
	return compiled;
}

struct loonggpu_compile_result
loonggpu_compute_shader_compile(const uint32_t *spirv, size_t word_count,
                                const char *entrypoint,
                                struct nir_spirv_specialization *specialization,
                                bool robust_buffer_access,
                                bool robust_image_access,
                                const struct loonggpu_shader_layout *layout,
				struct loonggpu_compute_shader *shader)
{
	struct loonggpu_shader_binary binary;

	*shader = (struct loonggpu_compute_shader){0};
	struct loonggpu_compile_result result = loonggpu_shader_compile(
		MESA_SHADER_COMPUTE, spirv, word_count, entrypoint, specialization,
		robust_buffer_access, robust_image_access, layout, &binary);
	if (result.status != LCO_SUCCESS)
		return result;

	shader->target = binary.info.target;
	shader->code = binary.code;
	shader->code_size = binary.code_size;
	shader->num_sgprs = binary.num_sgprs;
	shader->num_vgprs = binary.num_vgprs;
	shader->shared_size = binary.shared_size;
	shader->scratch_size = binary.info.scratch_size;
	shader->api_workgroup_invocations = binary.api_workgroup_invocations;
	shader->sampled_slots = binary.sampled_slots;
	shader->local_size[0] = binary.local_size[0];
	shader->local_size[1] = binary.local_size[1];
	shader->local_size[2] = binary.local_size[2];

	return result;
}

struct loonggpu_ubo_check {
   nir_def *term;
   uint32_t handle;
   uint32_t offset;
   uint32_t bias;
   uint32_t limit;
   uint32_t compare_control;
   uint32_t abs_control;
   uint32_t add_control;
   bool has_bias;
};

static bool
loonggpu_match_ubo_check(nir_scalar term, struct loonggpu_ubo_check *check)
{
   if (!nir_scalar_as_alu(term) || nir_scalar_alu_op(term) != nir_op_flt)
      return false;

   nir_scalar value = nir_scalar_chase_alu_src(term, 0);
   nir_scalar bound = nir_scalar_chase_alu_src(term, 1);
   if (!nir_scalar_is_const(bound) || bound.def->bit_size != 32 ||
       !nir_scalar_as_alu(value) || nir_scalar_alu_op(value) != nir_op_fabs)
      return false;
   check->compare_control = nir_scalar_as_alu(term)->fp_math_ctrl;
   check->abs_control = nir_scalar_as_alu(value)->fp_math_ctrl;
   check->limit = nir_scalar_as_uint(bound);
   nir_scalar input = nir_scalar_chase_movs(nir_scalar_chase_alu_src(value, 0));
   if (nir_scalar_as_alu(input) && nir_scalar_alu_op(input) == nir_op_fadd) {
      check->has_bias = true;
      check->add_control = nir_scalar_as_alu(input)->fp_math_ctrl;
      nir_scalar bias = nir_scalar_chase_movs(nir_scalar_chase_alu_src(input, 1));
      input = nir_scalar_chase_movs(nir_scalar_chase_alu_src(input, 0));
      if (!nir_scalar_is_const(bias)) {
         nir_scalar swap = input;
         input = bias;
         bias = swap;
      }
      if (!nir_scalar_is_const(bias) || bias.def->bit_size != 32)
         return false;
      check->bias = nir_scalar_as_uint(bias);
   }

   const nir_intrinsic_instr *load = nir_scalar_as_intrinsic(input);
   if (!load || load->intrinsic != nir_intrinsic_load_ubo ||
       input.def->bit_size != 32 || nir_intrinsic_access(load) ||
       !nir_src_is_const(load->src[0]) || !nir_src_is_const(load->src[1]))
      return false;

   const uint64_t byte = nir_src_as_uint(load->src[1]) + 4u * input.comp;
   if (byte > UINT32_MAX - 4 || byte % 4)
      return false;
   check->handle = nir_src_as_uint(load->src[0]);
   check->offset = byte;
   return true;
}

static int
loonggpu_compare_ubo_checks(const void *left, const void *right)
{
   const struct loonggpu_ubo_check *a = left, *b = right;
   if (a->handle != b->handle)
      return a->handle < b->handle ? -1 : 1;
   if (a->limit != b->limit)
      return a->limit < b->limit ? -1 : 1;
   if (a->compare_control != b->compare_control)
      return a->compare_control < b->compare_control ? -1 : 1;
   if (a->abs_control != b->abs_control)
      return a->abs_control < b->abs_control ? -1 : 1;
   if (a->has_bias != b->has_bias)
      return a->has_bias ? 1 : -1;
   if (a->add_control != b->add_control)
      return a->add_control < b->add_control ? -1 : 1;
   return 0;
}

/* Replace a long conjunction of uniform-buffer range checks with bounded
 * loops over immutable offset/bias pairs. Keep the comparison and FP
 * operations in their original order for each value. */
static bool
loonggpu_compact_ubo_checks(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl || !exec_list_is_singular(&impl->body) || nir->constant_data_size)
      return false;

   nir_block *block = nir_start_block(impl);
   nir_alu_instr *root = NULL;
   nir_foreach_instr_reverse(instr, block) {
      if (instr->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_iand && alu->def.bit_size == 1 &&
          alu->def.num_components == 1) {
         root = alu;
         break;
      }
   }
   if (!root)
      return false;

   /* Keep UBO reads on the original side of memory writes and barriers. */
   nir_foreach_instr(instr, block) {
      if (instr == &root->instr)
         break;
      if (instr->type == nir_instr_type_call)
         return false;
      if (instr->type == nir_instr_type_intrinsic) {
         const nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if (op != nir_intrinsic_store_output &&
             !(nir_intrinsic_infos[op].flags & NIR_INTRINSIC_CAN_ELIMINATE))
            return false;
      }
   }

   struct util_dynarray pending, checks;
   util_dynarray_init(&pending, NULL);
   util_dynarray_init(&checks, NULL);
   util_dynarray_append(&pending, nir_get_scalar(&root->def, 0));
   while (pending.size) {
      nir_scalar term = util_dynarray_pop(&pending, nir_scalar);
      if (term.def != &root->def && !list_is_singular(&term.def->uses))
         continue;
      if (nir_scalar_as_alu(term) && nir_scalar_alu_op(term) == nir_op_iand &&
          term.def->bit_size == 1 && term.def->num_components == 1) {
         util_dynarray_append(&pending, nir_scalar_chase_alu_src(term, 0));
         util_dynarray_append(&pending, nir_scalar_chase_alu_src(term, 1));
         continue;
      }
      struct loonggpu_ubo_check check = { .term = term.def };
      if (!term.comp && term.def->num_components == 1 &&
          loonggpu_match_ubo_check(term, &check))
         util_dynarray_append(&checks, check);
   }

   const unsigned count = util_dynarray_num_elements(&checks, struct loonggpu_ubo_check);
   bool progress = false;
   if (count < 128 || count > UINT32_MAX / 8)
      goto out;

   qsort(checks.data, count, sizeof(struct loonggpu_ubo_check), loonggpu_compare_ubo_checks);
   struct loonggpu_ubo_check *entries = checks.data;
   uint32_t *data = NULL;
   nir_def *true_value = NULL;
   nir_builder b = nir_builder_at(nir_after_instr(&root->instr));
   nir_def *result = NULL;
   unsigned written = 0;
   for (unsigned start = 0; start < count;) {
      unsigned end = start + 1;
      while (end < count && !loonggpu_compare_ubo_checks(&entries[start], &entries[end]))
         end++;
      if (end - start < 64) {
         start = end;
         continue;
      }
      if (!data) {
         data = ralloc_array(nir, uint32_t, count * 2);
         if (!data)
            goto out;
         nir_builder entry = nir_builder_at(nir_before_block(block));
         true_value = nir_imm_true(&entry);
         result = true_value;
      }

      const unsigned first = written;
      uint32_t low = UINT32_MAX, high = 0;
      for (unsigned i = start; i < end; i++) {
         data[written++] = entries[i].offset;
         data[written++] = entries[i].bias;
         low = MIN2(low, entries[i].offset);
         high = MAX2(high, entries[i].offset + 4);
         nir_def_replace(entries[i].term, true_value);
      }

      nir_variable *idx = nir_local_variable_create(impl, glsl_uint_type(), "check_index");
      nir_variable *all = nir_local_variable_create(impl, glsl_bool_type(), "checks_pass");
      nir_store_var(&b, idx, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, all, result, 1);
      nir_loop *loop = nir_push_loop(&b);
      loop->control = nir_loop_control_dont_unroll;
      nir_def *index = nir_load_var(&b, idx);
      nir_push_if(&b, nir_uge_imm(&b, index, end - start));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *params = nir_load_constant(&b, 2, 32, nir_imul_imm(&b, index, 8),
         .base = first * 4, .range = (end - start) * 8, .align_mul = 8);
      nir_def *value = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, entries[start].handle),
                                   nir_channel(&b, params, 0), .align_mul = 4,
                                   .range_base = low, .range = high - low);
      if (entries[start].has_bias) {
         b.fp_math_ctrl = entries[start].add_control;
         value = nir_fadd(&b, value, nir_channel(&b, params, 1));
      }
      b.fp_math_ctrl = entries[start].abs_control;
      nir_def *error = nir_fabs(&b, value);
      b.fp_math_ctrl = entries[start].compare_control;
      nir_def *matches = nir_flt(&b, error, nir_imm_int(&b, entries[start].limit));
      b.fp_math_ctrl = 0;
      nir_store_var(&b, all, nir_iand(&b, nir_load_var(&b, all), matches), 1);
      nir_store_var(&b, idx, nir_iadd_imm(&b, index, 1), 1);
      nir_pop_loop(&b, loop);
      result = nir_load_var(&b, all);
      start = end;
   }
   if (written) {
      nir->constant_data = data;
      nir->constant_data_size = written * sizeof(*data);
      nir_def *combined = nir_iand(&b, &root->def, result);
      nir_foreach_use_safe(use, &root->def) {
         if (nir_src_is_if(use) || nir_src_use_instr(use) != nir_def_instr(combined))
            nir_src_rewrite(use, combined);
      }
      nir_metadata_invalidate(nir);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_opt_algebraic);
      NIR_PASS(_, nir, nir_opt_dce);
      progress = true;
   }

out:
   util_dynarray_fini(&checks);
   util_dynarray_fini(&pending);
   return progress;
}

struct loonggpu_compile_result
loonggpu_compile_nir(nir_shader *input, const struct lco_compile_options *options,
		     struct loonggpu_shader_binary *out)
{
	*out = (struct loonggpu_shader_binary){0};
	struct lco_binary binary = { 0 };
	struct lco_work_budget work = {.options = options};
	const bool graphics = input->info.stage != MESA_SHADER_COMPUTE;
	/* The backend mutates NIR. Keep the input of the compact-UBO recovery
	 * independent of every transform performed by the failed attempt. */
	nir_shader *nir = graphics ? nir_shader_clone(NULL, input) : input;
	if (!nir)
		return (struct loonggpu_compile_result){
			.status = LCO_ERROR_OUT_OF_MEMORY, .reason = LCO_FAILURE_OUT_OF_MEMORY,
			.shader_stage = input->info.stage,
		};
	enum lco_status status = lco_compile_shader_nir_with_budget(nir, &work, &binary);
	if (graphics && binary.failure == LCO_FAILURE_SHADER_CODE_SIZE) {
		ralloc_free(nir);
		nir = nir_shader_clone(NULL, input);
		if (!nir) {
			lco_binary_finish(&binary);
			return (struct loonggpu_compile_result){
				.status = LCO_ERROR_OUT_OF_MEMORY, .reason = LCO_FAILURE_OUT_OF_MEMORY,
				.shader_stage = input->info.stage,
			};
		}
		if (loonggpu_compact_ubo_checks(nir)) {
			lco_binary_finish(&binary);
			status = lco_compile_shader_nir_with_budget(nir, &work, &binary);
		}
	}
	struct loonggpu_compile_result result = {
		.status = status, .reason = binary.failure, .completed_stage = binary.completed_stage,
		.shader_stage = nir->info.stage,
	};
	if (status == LCO_SUCCESS && !lco_target_is_lg200(binary.info.target)) {
		result.status = LCO_ERROR_UNSUPPORTED;
		result.reason = LCO_FAILURE_UNSUPPORTED;
	}
	if (result.status != LCO_SUCCESS) {
		if (getenv("LOONGGPU_DEBUG"))
			fprintf(stderr, "loonggpu: lco compile failed: pid=%u status=%d stage=%d reason=%s: %s\n",
				(unsigned)getpid(), (int)status, (int)nir->info.stage, lco_failure_reason_name(binary.failure),
				binary.error[0] ? binary.error : "(no diagnostic)");
		if (getenv("LCO_DUMP_NIR_FAIL"))
			nir_print_shader(nir, stderr);
		goto done;
	}

	size_t alloc_size;
	if (__builtin_add_overflow(binary.code_size, nir->constant_data_size, &alloc_size)) {
		result.status = LCO_ERROR_UNSUPPORTED;
		result.reason = LCO_FAILURE_SHADER_CODE_SIZE;
		goto done;
	}
	out->code = lco_malloc_external(alloc_size);
	if (!out->code) {
		result.status = LCO_ERROR_OUT_OF_MEMORY;
		result.reason = LCO_FAILURE_OUT_OF_MEMORY;
		goto done;
	}
	memcpy(out->code, binary.code, binary.code_size);
	out->code_size = binary.code_size;
	out->constant_size = nir->constant_data_size;
	if (out->constant_size)
		memcpy((uint8_t *)out->code + out->code_size,
		       nir->constant_data, out->constant_size);
	out->num_sgprs = binary.info.num_sgprs;
	out->num_vgprs = binary.info.num_vgprs;
	out->shared_size = binary.info.shared_size;
	out->info = binary.info;
	if (nir->info.stage == MESA_SHADER_COMPUTE)
		for (unsigned dim = 0; dim < 3; ++dim)
			out->local_size[dim] = nir->info.workgroup_size[dim];

done:
	if (graphics)
		ralloc_free(nir);
	lco_binary_finish(&binary);
	return result;
}

/* The Vulkan device exposes one viewport. Fragment invocations can only
 * originate from viewport zero, including when the producer omits it. */
static bool
loonggpu_lower_viewport_input(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
	if (intr->intrinsic != nir_intrinsic_load_deref)
		return false;
	nir_variable *var = nir_intrinsic_get_var(intr, 0);
	if (!var || var->data.mode != nir_var_shader_in ||
	    var->data.location != VARYING_SLOT_VIEWPORT)
		return false;
	b->cursor = nir_before_instr(&intr->instr);
	nir_def_replace(&intr->def, nir_imm_int(b, 0));
	return true;
}

/* A split point draw restarts the hardware instance counter. The draw root
 * carries its effective first instance separately from the API BaseInstance. */
static bool
loonggpu_lower_split_instance_index(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
	if (intr->intrinsic != nir_intrinsic_load_deref)
		return false;
	nir_variable *var = nir_intrinsic_get_var(intr, 0);
	if (!var || var->data.mode != nir_var_system_value ||
	    var->data.location != SYSTEM_VALUE_INSTANCE_INDEX)
		return false;
	b->cursor = nir_before_instr(&intr->instr);
	nir_def *first = nir_load_push_constant(b, 1, 32, nir_imm_int(b, 0),
		.base = LCO_ABI_INSTANCE_ID_OFFSET - LCO_ABI_PUSH_CONSTANT_OFFSET, .range = 0);
	nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
	nir_def_replace(&intr->def, nir_iadd(b, first, nir_load_instance_id(b)));
	nir_deref_instr_remove_if_unused(deref);
	return true;
}

/* A declared XFB output reserves stream capacity even when its value is
 * undefined at every emission. Keep its layout through interface gathering. */
static bool
loonggpu_can_remove_io(nir_variable *var, void *data)
{
   return var->data.mode != nir_var_shader_out || !var->data.explicit_xfb_buffer ||
          (!var->data.explicit_offset && !var->interface_type);
}

static nir_shader *
loonggpu_spirv_to_nir_stage(const struct loonggpu_graphics_stage *shader,
			    mesa_shader_stage stage, const struct loonggpu_shader_layout *layout,
			    const nir_shader *producer)
{
	nir_shader *nir = loonggpu_spirv_to_nir(stage, shader->spirv, shader->word_count,
					       shader->entrypoint, shader->specialization);
	if (!nir) {
		/* Nothing downstream can name this: the pipeline just reports
		 * VK_ERROR_UNKNOWN.  Say which stage stopped and where. */
		if (getenv("LOONGGPU_DEBUG"))
			fprintf(stderr, "loonggpu: stage %d SPIR-V to NIR failed (%zu words)\n",
				(int)stage, shader->word_count);
		return NULL;
	}

	/* Preserve the built-in locations of gl_PerVertex members before IO
	 * lowering assigns channels. Remove unused distance members before
	 * counting the planes, as the Vulkan runtime does. */
	NIR_PASS(_, nir, nir_split_var_copies);
	NIR_PASS(_, nir, nir_split_per_member_structs);
	if (stage == MESA_SHADER_FRAGMENT) {
		NIR_PASS(_, nir, nir_shader_intrinsics_pass, loonggpu_lower_viewport_input,
			 nir_metadata_control_flow, NULL);
		const nir_lower_sysvals_to_varyings_options varyings = { .point_coord = true };
		NIR_PASS(_, nir, nir_lower_sysvals_to_varyings, &varyings);
	}
	const nir_remove_dead_variables_options dead_io = {.can_remove_var = loonggpu_can_remove_io};
	NIR_PASS(_, nir, nir_remove_dead_variables,
		 nir_var_shader_in | nir_var_shader_out | nir_var_system_value,
		 nir->info.has_transform_feedback_varyings ? &dead_io : NULL);
	nir_gather_clip_cull_distance_sizes_from_vars(nir);
	nir_variable *cull_input =
		nir_find_variable_with_location(nir, nir_var_shader_in, VARYING_SLOT_CULL_DIST0);
	NIR_PASS(_, nir, nir_merge_clip_cull_distance_vars);
	/* Inputs address the producer's packed clip/cull array. The consumer
	 * can omit ClipDistance or declare a shorter array. */
	if (cull_input && producer && producer->info.cull_distance_array_size) {
		const unsigned clip_count = producer->info.clip_distance_array_size;
		cull_input->data.location = VARYING_SLOT_CLIP_DIST0 + clip_count / 4;
		cull_input->data.location_frac = clip_count % 4;
	}
	nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

	if (!loonggpu_shader_lower_descriptors(nir, layout)) {
		if (getenv("LOONGGPU_DEBUG"))
			fprintf(stderr, "loonggpu: stage %d descriptor lowering failed\n",
				(int)stage);
		ralloc_free(nir);
		return NULL;
	}

	return nir;
}

/* For a point the sign of each distance at its single vertex decides the
 * whole primitive. LG200 can rasterize a programmable point even when a
 * user plane is negative. Keep the distance outputs for fragment inputs. */
static void
loonggpu_clip_point_center(nir_builder *b, nir_variable *position, bool depth_clip,
                           bool negative_one_to_one)
{
	nir_def *pos = nir_load_var(b, position);
	nir_def *w = nir_channel(b, pos, 3);
	nir_def *outside = nir_fge(b, nir_imm_float(b, 0), w);
	for (unsigned c = 0; c < 2; c++)
		outside = nir_ior(b, outside, nir_flt(b, w, nir_fabs(b, nir_channel(b, pos, c))));
	if (depth_clip) {
		nir_def *z = nir_channel(b, pos, 2);
		nir_def *near = negative_one_to_one ? nir_fneg(b, w) : nir_imm_float(b, 0);
		outside = nir_ior(b, outside, nir_flt(b, z, near));
		outside = nir_ior(b, outside, nir_flt(b, w, z));
	}
	nir_foreach_shader_out_variable(var, b->shader) {
		/* Vulkan packs both distance arrays into the clip-distance slots. */
		if (var->data.location != VARYING_SLOT_CLIP_DIST0 &&
		    var->data.location != VARYING_SLOT_CLIP_DIST1)
			continue;
		nir_deref_instr *array = nir_build_deref_var(b, var);
		for (unsigned i = 0; i < glsl_get_length(var->type); i++) {
			nir_def *distance = nir_load_deref(b, nir_build_deref_array_imm(b, array, i));
			outside = nir_ior(b, outside, nir_flt_imm(b, distance, 0));
		}
	}
	nir_store_var(b, position, nir_bcsel(b, outside, nir_imm_vec4(b, 1e30f, 1e30f, 0, 1), pos), 0xf);
}

/* LG200 needs a position record at each GS emit even when the application
 * leaves Position undefined. Keep those emits visible to primitive queries
 * and provide the record layout required by transform feedback. */
static bool
loonggpu_store_undefined_gs_position(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
	if (intr->intrinsic != nir_intrinsic_emit_vertex)
		return false;
	b->cursor = nir_before_instr(&intr->instr);
	nir_store_output(b, nir_imm_vec4(b, 0, 0, 0, 1), nir_imm_int(b, 0),
	                 .write_mask = 15, .src_type = nir_type_float32,
	                 .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
	return true;
}

static bool
loonggpu_clip_points(nir_shader *producer, bool depth_clip, bool negative_one_to_one)
{
	nir_variable *position = nir_find_variable_with_location(producer, nir_var_shader_out, VARYING_SLOT_POS);
	if (!position)
		return false;

	nir_function_impl *impl = nir_shader_get_entrypoint(producer);
	nir_builder b = nir_builder_at(nir_after_impl(impl));
	if (producer->info.stage == MESA_SHADER_GEOMETRY) {
		nir_foreach_block(block, impl) {
			nir_foreach_instr_safe(instr, block) {
				if (instr->type != nir_instr_type_intrinsic ||
				    nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_emit_vertex)
					continue;
				b.cursor = nir_before_instr(instr);
				loonggpu_clip_point_center(&b, position, depth_clip, negative_one_to_one);
			}
		}
	} else {
		loonggpu_clip_point_center(&b, position, depth_clip, negative_one_to_one);
	}
	/* Resolve component writes and branches at VS exit or at each GS emit. */
	nir_lower_io_vars_to_temporaries(producer, impl, nir_var_shader_out);
	return true;
}

static struct lco_compile_options
loonggpu_graphics_options(void)
{
	/* See the compute path above: unconditional validation, decided rather
	 * than defaulted, about 14% of a compile. */
	return (struct lco_compile_options) {
		.target = LCO_LG200_TARGET_INIT,
		.validate_ir = true,
		.dump_ir = lco_debug_enabled(LCO_DEBUG_IR),
		.abi.draw_params_offset = LCO_ABI_DRAW_PARAMS_OFFSET,
		.frontend = {
			.ssbo_descriptor_indices_are_slots = false,
			.vulkan_descriptor_handles_are_indirect = true,
			.ms_sample_slots_are_vulkan_order = true,
			.export_raw_fragment_depth = true,
			.vertex_input_ordinal_is_location = true,
			.native_instance_id = true,
		},
	};
}


struct loonggpu_compile_result
loonggpu_compile_depth_only_fs(unsigned samples, uint32_t mask, struct loonggpu_shader_binary *out)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
      lco_get_nir_options(MESA_SHADER_FRAGMENT), "unrestricted early depth");
   /* The rasterizer consumes a coverage record even with no color targets.
    * Use the same null export as an application depth-only pipeline. */
   nir_store_output(&b, nir_imm_int(&b, mask & BITFIELD_MASK(samples)), nir_imm_int(&b, 0),
                    .write_mask = 1, .src_type = nir_type_int32,
                    .io_semantics = {.location = FRAG_RESULT_SAMPLE_MASK, .num_slots = 1});
   b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK);
   struct lco_compile_options options = loonggpu_graphics_options();
   options.pipeline.null_fragment_export = true;
   options.pipeline.multisample = samples == 4;
   options.pipeline.sample_mask = 0xf;
   options.pipeline.single_sample_mask_empty = samples == 1 && !(mask & 1);
   struct loonggpu_compile_result result = loonggpu_compile_nir(b.shader, &options, out);
   ralloc_free(b.shader);
   return result;
}

/* LG200's fixed point size is one pixel. Select it only if every
 * PointSize export clamps to one under Vulkan's pointSizeRange. */
static bool
loonggpu_has_unit_raster_point_size(nir_shader *vs)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(vs)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (!nir_intrinsic_has_io_semantics(intr) ||
             nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_PSIZ)
            continue;
         if (intr->intrinsic != nir_intrinsic_store_output ||
             nir_intrinsic_component(intr) || !(nir_intrinsic_write_mask(intr) & 1))
            return false;
         nir_scalar size = nir_scalar_chase_movs(nir_get_scalar(intr->src[0].ssa, 0));
         if (!nir_scalar_is_const(size) || size.def->bit_size != 32)
            return false;
         const float value = nir_scalar_as_float(size);
         if (!(value > 0.0f && value <= 1.0f))
            return false;
      }
   }
   return true;
}

/* The gl_PerVertex block arrives as one variable; lowering its writes to
 * temporaries copies the WHOLE block back, so the vertex stage exports the
 * block's unwritten members too.  For a built-in block those members come back
 * with consecutive locations (observed as COL0/COL1/FOGC stores of undef
 * values), and every one of them consumes a varying window.  Drop every
 * store_output whose location the shader never declares as written: the
 * application wrote neither the value nor the slot. */
static void
loonggpu_drop_unwritten_outputs(nir_shader *shader)
{
	nir_foreach_function_impl(impl, shader) {
		nir_foreach_block(block, impl) {
			nir_foreach_instr_safe(instr, block) {
				if (instr->type != nir_instr_type_intrinsic)
					continue;
				nir_intrinsic_instr *intrinsic =
					nir_instr_as_intrinsic(instr);
				if (intrinsic->intrinsic !=
				    nir_intrinsic_store_output)
					continue;
				const unsigned location =
					nir_intrinsic_io_semantics(intrinsic).location;
				if (location >= 64 ||
				    (shader->info.outputs_written &
				     BITFIELD64_BIT(location)))
					continue;
				if (getenv("LOONGVK_TRACE_ABI"))
					fprintf(stderr,
						"export-order: dropping unwritten store slot=%u\n",
						location);
				nir_instr_remove(instr);
			}
		}
	}
}

/* The LG200 vertex stage exports its windows in the order the NIR stores them,
 * and the fragment stage's attribute map indexes those windows from the first
 * varying window on: a vertex shader that stores a varying before gl_Position
 * exports the varying window first and the fragment stage reads the position
 * window for its first input.  SPIR-V keeps the application's order, so the
 * driver moves every non-position store to the end of its block, after the
 * position store and after the values it reads are defined. */
static void
loonggpu_vertex_export_order(nir_shader *vs)
{
	if (!vs || vs->info.stage != MESA_SHADER_VERTEX)
		return;
	nir_foreach_function_impl(impl, vs) {
		nir_foreach_block(block, impl) {
			nir_instr *moved[16];
			unsigned moved_count = 0;

			nir_foreach_instr_safe(instr, block) {
				if (instr->type != nir_instr_type_intrinsic)
					continue;
				nir_intrinsic_instr *intrinsic =
					nir_instr_as_intrinsic(instr);
				if (intrinsic->intrinsic != nir_intrinsic_store_output)
					continue;
				const unsigned location =
					nir_intrinsic_io_semantics(intrinsic).location;
				if (location == VARYING_SLOT_POS ||
					location == VARYING_SLOT_PSIZ)
					continue;
				if (moved_count >= ARRAY_SIZE(moved))
					continue;
				moved[moved_count++] = instr;
			}
			if (!moved_count)
				continue;
			/* Remove first, then append each one at the block end (before the
			 * terminator).  A previous version kept a "last" pointer that could
			 * itself be one of the moved stores, which corrupted the list. */
			for (unsigned i = 0; i < moved_count; i++)
				nir_instr_remove(moved[i]);
			for (unsigned i = 0; i < moved_count; i++)
				nir_instr_insert_after_block(block, moved[i]);
		}
	}
}

struct loonggpu_color_outputs {
	const VkFormat *formats;
	uint32_t count;
	bool defer_first_alpha;
	bool alpha_to_one;
	uint8_t logic_float_targets;
};

static bool
loonggpu_drop_unbound_color_outputs(nir_builder *b, nir_intrinsic_instr *store,
                                    void *data)
{
   if (store->intrinsic != nir_intrinsic_store_output)
      return false;

   const uint64_t unused = *(const uint64_t *)data;
   if (!(unused & BITFIELD64_BIT(nir_intrinsic_io_semantics(store).location)))
      return false;

   nir_instr_remove(&store->instr);
   return true;
}

/* The source-only blend used on float MRTs flushes binary32 subnormals.
 * Flipping exponent bit 7 puts subnormals and NaNs in the normal range on
 * an auxiliary MRT with identical sample coverage and component masks. */
static bool
loonggpu_export_logic_float(nir_builder *b, nir_intrinsic_instr *store, void *data)
{
   if (store->intrinsic != nir_intrinsic_store_output)
      return false;
   struct loonggpu_color_outputs *outputs = data;
   nir_io_semantics sem = nir_intrinsic_io_semantics(store);
   unsigned rt = sem.location - FRAG_RESULT_DATA0;
   if (rt >= outputs->count || !(outputs->logic_float_targets & BITFIELD_BIT(rt)))
      return false;

   unsigned aux = outputs->count + util_bitcount(outputs->logic_float_targets & BITFIELD_MASK(rt));
   b->cursor = nir_after_instr(&store->instr);
   nir_def *color = store->src[0].ssa;
   unsigned component = nir_intrinsic_component(store);
   if (rt == 0 && outputs->alpha_to_one && component + color->num_components == 4)
      color = nir_vector_insert_imm(b, color, nir_imm_float(b, 1.0f), 3 - component);
   sem.location = FRAG_RESULT_DATA0 + aux;
   nir_store_output(b, nir_ixor(b, color, nir_imm_int(b, 0x40000000)), store->src[1].ssa,
                    .component = component, .write_mask = nir_intrinsic_write_mask(store),
                    .src_type = nir_type_float32, .io_semantics = sem);
   b->shader->info.outputs_written |= BITFIELD64_BIT(sem.location);
   return true;
}

static nir_def *
loonggpu_a2_factor(nir_builder *b, enum pipe_blendfactor factor, nir_def *alpha)
{
   nir_def *value;
   switch (util_blendfactor_without_invert(factor)) {
   case PIPE_BLENDFACTOR_ONE:
      return nir_imm_float(b, factor == PIPE_BLENDFACTOR_ONE ? 1.0f : 0.0f);
   case PIPE_BLENDFACTOR_SRC_ALPHA:
      value = alpha;
      break;
   case PIPE_BLENDFACTOR_CONST_ALPHA:
      value = nir_fsat(b, nir_load_push_constant(b, 1, 32, nir_imm_int(b, 0),
         .base = LCO_ABI_BLEND_CONSTANT_ALPHA_OFFSET - LCO_ABI_PUSH_CONSTANT_OFFSET, .range = 0));
      break;
   default:
      UNREACHABLE("unsupported alpha blend factor");
   }
   return util_blendfactor_is_inverted(factor) ? nir_fsub(b, nir_imm_float(b, 1.0f), value) : value;
}

static nir_def *
loonggpu_a2_dynamic_factor(nir_builder *b, nir_def *factor, nir_def *alpha, nir_def *constant)
{
   nir_def *base = nir_iand_imm(b, factor, ~PIPE_BLENDFACTOR_INVERT_BIT);
   nir_def *value = nir_bcsel(b, nir_ieq_imm(b, base, PIPE_BLENDFACTOR_SRC_ALPHA), alpha,
      nir_bcsel(b, nir_ieq_imm(b, base, PIPE_BLENDFACTOR_CONST_ALPHA), constant, nir_imm_float(b, 1)));
   return nir_bcsel(b, nir_test_mask(b, factor, PIPE_BLENDFACTOR_INVERT_BIT),
                    nir_fsub(b, nir_imm_float(b, 1), value), value);
}

/* LG200 selects A2 from the high bits of the blended UNORM value. Feed it
 * (3 * (S * Fs +/- D * Fd) + 0.5) / 4 so truncation rounds to the nearest
 * A2 code. The blend unit still reads the ordered per-sample destination.
 * The second export carries original S for RGB factors and 3 * Fd / 4. */
static bool
loonggpu_round_blend_alpha(nir_builder *b, nir_intrinsic_instr *store, void *data)
{
   if (store->intrinsic != nir_intrinsic_store_output)
      return false;
   nir_io_semantics io = nir_intrinsic_io_semantics(store);
   /* With only attachment zero, writes to location one have no framebuffer
    * consumer. Slot one now holds the private secondary blend source. */
   if (io.location == FRAG_RESULT_DATA1 ||
       (io.location == FRAG_RESULT_DATA0 && io.dual_source_blend_index)) {
      nir_instr_remove(&store->instr);
      return true;
   }

   if (io.location != FRAG_RESULT_DATA0)
      return false;
   const unsigned component = nir_intrinsic_component(store);
   if (!((nir_intrinsic_write_mask(store) << component) & BITFIELD_BIT(3)))
      return false;
   const struct loonggpu_graphics_stage *stage = data;
   b->cursor = nir_before_instr(&store->instr);
   nir_def *color = store->src[0].ssa;
   nir_def *alpha = nir_fsat(b, nir_channel(b, color, 3 - component));
   nir_def *src, *dst;
   if (stage->dynamic_a2_factors) {
      nir_def *factors = nir_load_push_constant(b, 1, 32, nir_imm_int(b, 0),
         .base = LCO_ABI_A2_BLEND_FACTORS_OFFSET - LCO_ABI_PUSH_CONSTANT_OFFSET, .range = 0);
      nir_def *constant = loonggpu_a2_factor(b, PIPE_BLENDFACTOR_CONST_ALPHA, alpha);
      src = loonggpu_a2_dynamic_factor(b, nir_iand_imm(b, factors, 0xff), alpha, constant);
      dst = loonggpu_a2_dynamic_factor(b, nir_ushr_imm(b, factors, 8), alpha, constant);
   } else {
      src = loonggpu_a2_factor(b, stage->a2_src_factor, alpha);
      dst = loonggpu_a2_factor(b, stage->a2_dst_factor, alpha);
   }
   nir_def *biased = nir_fadd_imm(b, nir_fmul_imm(b, nir_fmul(b, alpha, src), 0.75f), 0.125f);
   nir_src_rewrite(&store->src[0], color->num_components == 1 ? biased :
                   nir_vector_insert_imm(b, color, biased, 3 - component));
   io.dual_source_blend_index = 1;
   nir_store_output(b, nir_vec4(b, alpha, alpha, alpha, nir_fmul_imm(b, dst, 0.75f)),
                    store->src[1].ssa, .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics = io);
   return true;
}

static bool
loonggpu_quantize_expanded_color(nir_builder *b, nir_intrinsic_instr *store,
				void *data)
{
	if (store->intrinsic != nir_intrinsic_store_output)
		return false;

	const struct loonggpu_color_outputs *outputs = data;
	const nir_io_semantics semantics = nir_intrinsic_io_semantics(store);
	if (semantics.location < FRAG_RESULT_DATA0 ||
	    semantics.location - FRAG_RESULT_DATA0 >= outputs->count)
		return false;

	const VkFormat format = outputs->formats[semantics.location - FRAG_RESULT_DATA0];
	if (!loonggpu_format_uses_expanded_color(format))
		return false;

	const unsigned first = nir_intrinsic_component(store);
	nir_def *color = store->src[0].ssa;
	nir_def *components[4];
	if (color->bit_size != 32 || first + color->num_components > ARRAY_SIZE(components))
		return false;

	b->cursor = nir_before_instr(&store->instr);
	for (unsigned i = 0; i < color->num_components; i++) {
		const unsigned channel = first + i;
		if (outputs->defer_first_alpha && semantics.location == FRAG_RESULT_DATA0 &&
		    !semantics.dual_source_blend_index && channel == 3) {
			components[i] = nir_channel(b, color, i);
			continue;
		}
		const float max_channel = 15.0f;
		nir_def *value = nir_fsat(b, nir_channel(b, color, i));
		value = nir_fround_even(b, nir_fmul_imm(b, value, max_channel));
		/* Round to the same RGBA8 representation as an image upload. */
		value = nir_fround_even(b, nir_fmul_imm(b, value, 255.0f / max_channel));
		components[i] = nir_fmul_imm(b, value, 1.0f / 255.0f);
	}
	nir_src_rewrite(&store->src[0], nir_vec(b, components, color->num_components));
	return true;
}

static bool
loonggpu_fragment_writes_alpha(const nir_shader *shader)
{
	nir_foreach_block(block, nir_shader_get_entrypoint(shader)) {
		nir_foreach_instr(instr, block) {
			if (instr->type != nir_instr_type_intrinsic)
				continue;
			const nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
			if (store->intrinsic != nir_intrinsic_store_output)
				continue;
			const nir_io_semantics io = nir_intrinsic_io_semantics(store);
			const unsigned mask = nir_intrinsic_write_mask(store)
					      << nir_intrinsic_component(store);
			if (io.location == FRAG_RESULT_DATA0 && !io.dual_source_blend_index &&
			    (mask & BITFIELD_BIT(3)) &&
			    nir_alu_type_get_base_type(nir_intrinsic_src_type(store)) == nir_type_float)
				return true;
		}
	}
	return false;
}

static bool
loonggpu_replace_constant_frag_coord_w(nir_builder *b, nir_intrinsic_instr *load,
				       void *data)
{
	if (load->intrinsic != nir_intrinsic_load_frag_coord ||
	    nir_def_components_read(&load->def) != BITFIELD_BIT(3))
		return false;

	const float *reciprocal_w = data;
	b->cursor = nir_before_instr(&load->instr);
	nir_def *unused = nir_undef(b, 1, 32);
	nir_def *coord = nir_vec4(b, unused, unused, unused,
				 nir_imm_float(b, *reciprocal_w));
	nir_def_replace(&load->def, coord);
	return true;
}

static float
loonggpu_constant_clip_w(nir_shader *vs)
{
	/* A constant clip W survives clipping and determines the reciprocal W
	 * at every fragment position. This avoids enabling the native W input,
	 * which intermittently loses four-sample coverage on LG200. */
	float clip_w = 0.0f;
	nir_foreach_block(block, nir_shader_get_entrypoint(vs)) {
		nir_foreach_instr(instr, block) {
			if (instr->type != nir_instr_type_intrinsic)
				continue;
			nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
			if (store->intrinsic != nir_intrinsic_store_output ||
			    nir_intrinsic_io_semantics(store).location != VARYING_SLOT_POS)
				continue;

			const unsigned component = nir_intrinsic_component(store);
			if (component > 3)
				continue;
			const unsigned channel = 3 - component;
			if (!(nir_intrinsic_write_mask(store) & BITFIELD_BIT(channel)))
				continue;
			nir_scalar w = nir_scalar_resolved(store->src[0].ssa, channel);
			if (w.def->bit_size != 32 || !nir_scalar_is_const(w))
				return 0.0f;
			const float value = nir_scalar_as_float(w);
			if (!isnormal(value) || value <= 0.0f || (clip_w && clip_w != value))
				return 0.0f;
			clip_w = value;
		}
	}
	return clip_w;
}

static void
loonggpu_fold_msaa_frag_coord_w(nir_shader *vs, nir_shader *fs)
{
	const float clip_w = loonggpu_constant_clip_w(vs);
	if (!clip_w)
		return;

	float reciprocal_w = 1.0f / clip_w;
	if (isnormal(reciprocal_w))
		nir_shader_intrinsics_pass(fs, loonggpu_replace_constant_frag_coord_w,
					   nir_metadata_control_flow, &reciprocal_w);
}

static nir_intrinsic_instr *
loonggpu_find_clip_position(nir_function_impl *vertex)
{
	nir_intrinsic_instr *position = NULL;
	nir_foreach_block(block, vertex) {
		nir_foreach_instr(instr, block) {
			if (instr->type != nir_instr_type_intrinsic)
				continue;
			nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
			if (store->intrinsic != nir_intrinsic_store_output ||
			    nir_intrinsic_io_semantics(store).location != VARYING_SLOT_POS)
				continue;
			if (position || nir_intrinsic_component(store) ||
			    nir_intrinsic_write_mask(store) != 0xf ||
			    store->src[0].ssa->num_components != 4 ||
			    store->src[0].ssa->bit_size != 32)
				return NULL;
			position = store;
		}
	}
	return position;
}

static bool
loonggpu_lower_msaa_frag_coord_w(nir_shader *vs, nir_shader *fs,
				gl_varying_slot slot)
{
	/* The derivative sequence requires the ordinary fragment mask. */
	if (fs->info.fs.uses_discard)
		return false;

	nir_function_impl *fragment = nir_shader_get_entrypoint(fs);
	const unsigned xyz = BITFIELD_MASK(3);
	const unsigned w = BITFIELD_BIT(3);
	bool reads_w = false;
	bool reads_xyz = false;
	nir_foreach_block(block, fragment) {
		nir_foreach_instr(instr, block) {
			if (instr->type != nir_instr_type_intrinsic)
				continue;
			nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
			switch (load->intrinsic) {
			case nir_intrinsic_load_barycentric_centroid:
			case nir_intrinsic_load_barycentric_sample:
			case nir_intrinsic_load_barycentric_at_sample:
			case nir_intrinsic_load_barycentric_at_offset:
			case nir_intrinsic_load_sample_mask_in:
			case nir_intrinsic_load_sample_id:
			case nir_intrinsic_load_sample_pos:
			case nir_intrinsic_load_front_face:
			case nir_intrinsic_load_primitive_id:
			case nir_intrinsic_load_helper_invocation:
				return false;
			case nir_intrinsic_load_frag_coord: {
				const unsigned components = nir_def_components_read(&load->def);
				reads_xyz |= (components & xyz) != 0;
				reads_w |= (components & w) != 0;
				break;
			}
			default:
				break;
			}
		}
	}
	if (!reads_w)
		return false;

	nir_function_impl *vertex = nir_shader_get_entrypoint(vs);
	nir_intrinsic_instr *position = loonggpu_find_clip_position(vertex);
	if (!position)
		return false;

	const nir_io_semantics varying = {.location = slot, .num_slots = 1};
	nir_builder vb = nir_builder_at(nir_after_instr(&position->instr));
	nir_def *clip_w = nir_channel(&vb, position->src[0].ssa, 3);
	nir_store_output(&vb, clip_w, nir_imm_int(&vb, 0), .write_mask = 1,
			 .src_type = nir_type_float32, .io_semantics = varying);
	vs->info.outputs_written |= BITFIELD64_BIT(slot);
	nir_progress(true, vertex, nir_metadata_control_flow);

	/* Smooth interpolation of clip W divides a constant numerator by the
	 * reciprocal-W plane. Clipping interpolates this varying alongside clip
	 * W, so no vertex has to compute a reciprocal of zero. The barycentric
	 * window samples the pixel corner. Shift its affine reciprocal-W plane
	 * to the center using the quad derivatives. */
	nir_builder fb = nir_builder_at(nir_before_impl(fragment));
	nir_def *barycentric = nir_load_barycentric_pixel(&fb, 32,
							 .interp_mode = INTERP_MODE_SMOOTH);
	nir_def *interpolated = nir_load_interpolated_input(&fb, 1, 32, barycentric,
							     nir_imm_int(&fb, 0),
							     .dest_type = nir_type_float32,
							     .io_semantics = varying);
	/* The interpolated W of a covered fragment is positive. Squaring
	 * its reciprocal square root avoids the intermittent wrong quad
	 * values observed when broadcasting a hardware reciprocal at 4x. */
	nir_def *reciprocal_root = nir_frsq(&fb, interpolated);
	nir_def *corner = nir_fmul(&fb, reciprocal_root, reciprocal_root);
	nir_def *slope = nir_fadd(&fb, nir_ddx(&fb, corner), nir_ddy(&fb, corner));
	nir_def *center = nir_fadd(&fb, corner, nir_fmul_imm(&fb, slope, 0.5f));
	nir_def *unused = nir_undef(&fb, 1, 32);
	nir_def *coord = nir_vec4(&fb, unused, unused, unused, center);
	nir_foreach_block(block, fragment) {
		nir_foreach_instr_safe(instr, block) {
			if (instr->type != nir_instr_type_intrinsic)
				continue;
			nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
			if (load->intrinsic != nir_intrinsic_load_frag_coord)
				continue;
			const unsigned components = nir_def_components_read(&load->def);
			if (!(components & w))
				continue;
			if (!(components & xyz)) {
				nir_def_replace(&load->def, coord);
				continue;
			}
			fb.cursor = nir_after_instr(instr);
			nir_def *mixed = nir_vec4(&fb, nir_channel(&fb, &load->def, 0),
						 nir_channel(&fb, &load->def, 1),
						 nir_channel(&fb, &load->def, 2), center);
			nir_def_rewrite_uses_after(&load->def, mixed);
		}
	}
	fs->info.inputs_read |= BITFIELD64_BIT(slot);
	if (!reads_xyz)
		BITSET_CLEAR(fs->info.system_values_read, SYSTEM_VALUE_FRAG_COORD);
	nir_progress(true, fragment, nir_metadata_control_flow);
	return true;
}

struct loonggpu_fragment_mask {
   unsigned samples;
   uint32_t static_mask;
   nir_def *draw_mask;
};

static bool
loonggpu_lower_fragment_mask(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct loonggpu_fragment_mask *mask = data;
   if (intr->intrinsic == nir_intrinsic_store_output && mask->draw_mask &&
       nir_intrinsic_io_semantics(intr).location == FRAG_RESULT_SAMPLE_MASK) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_src_rewrite(&intr->src[0], nir_iand(b, intr->src[0].ssa, mask->draw_mask));
      return true;
   }
   if (intr->intrinsic != nir_intrinsic_load_sample_mask_in)
      return false;

   b->cursor = nir_after_instr(&intr->instr);
   nir_def *coverage = nir_imm_int(b, 0);
   for (unsigned sample = 0; sample < mask->samples; sample++) {
      if (!(mask->static_mask & BITFIELD_BIT(sample)))
         continue;
      unsigned index = mask->samples == 1 ? 0 : lco_vulkan_sample_slot(sample);
      nir_def *slot = nir_ushr_imm(b, &intr->def, index);
      nir_def *bit = nir_iand_imm(b, slot, 1);
      coverage = nir_ior(b, coverage, nir_ishl_imm(b, bit, sample));
   }
   if (mask->draw_mask)
      coverage = nir_iand(b, coverage, mask->draw_mask);
   nir_def_rewrite_uses_after(&intr->def, coverage);
   return true;
}

/* At pixel rate the sample index and position come from the pass bit.
 * Pixel XY is reconstructed from the pixel origin by lower_sample_position.
 * Sample-qualified varyings use the linked interpolation planes. */
static bool
loonggpu_sample_pass_inputs(nir_shader *fs)
{
   if ((fs->info.inputs_read & ~BITFIELD64_RANGE(VARYING_SLOT_VAR0, MAX_VARYING)) ||
       fs->info.uses_wide_subgroup_intrinsics ||
       fs->info.fs.needs_coarse_quad_helper_invocations || fs->info.fs.needs_full_quad_helper_invocations)
      return false;

   unsigned value;
   BITSET_FOREACH_SET(value, fs->info.system_values_read, SYSTEM_VALUE_MAX) {
      if (value != SYSTEM_VALUE_SAMPLE_ID && value != SYSTEM_VALUE_SAMPLE_POS &&
          value != SYSTEM_VALUE_SAMPLE_MASK_IN && value != SYSTEM_VALUE_FRAG_COORD &&
          value != SYSTEM_VALUE_BARYCENTRIC_PERSP_SAMPLE && value != SYSTEM_VALUE_BARYCENTRIC_LINEAR_SAMPLE &&
          value != SYSTEM_VALUE_BARYCENTRIC_PERSP_CENTROID && value != SYSTEM_VALUE_BARYCENTRIC_LINEAR_CENTROID)
         return false;
   }
   nir_foreach_block(block, nir_shader_get_entrypoint(fs)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_tex) {
            const nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (nir_tex_instr_has_implicit_derivative(tex) ||
                tex->sampler_dim == GLSL_SAMPLER_DIM_BUF)
               return false;
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
            if (load->intrinsic == nir_intrinsic_load_interpolated_input) {
               nir_intrinsic_instr *bary = nir_src_as_intrinsic(load->src[0]);
               if (!bary || (bary->intrinsic != nir_intrinsic_load_barycentric_sample &&
                             bary->intrinsic != nir_intrinsic_load_barycentric_centroid))
                  return false;
            }
         }
      }
   }
   return true;
}

static nir_def *
loonggpu_sample_position(nir_builder *b, nir_def *sample)
{
	/* Native LG200 positions in Vulkan sample-index order, measured from
	 * coverage against separate horizontal and vertical edges. */
	static const float positions[4][2] = {
		{0.125f, 0.375f}, {0.375f, 0.875f}, {0.625f, 0.125f}, {0.875f, 0.625f},
	};
	nir_def *position = nir_imm_vec2(b, positions[0][0], positions[0][1]);
	for (unsigned i = 1; i < ARRAY_SIZE(positions); i++) {
		nir_def *coord = nir_imm_vec2(b, positions[i][0], positions[i][1]);
		position = nir_bcsel(b, nir_ieq_imm(b, sample, i), coord, position);
	}
	return position;
}

struct loonggpu_interpolation_plane {
   nir_def *origin, *dx, *dy;
};

static struct loonggpu_interpolation_plane
loonggpu_interpolation_plane(nir_builder *b, nir_def *origin)
{
   return (struct loonggpu_interpolation_plane) {
      .origin = origin,
      .dx = nir_ddx_coarse(b, origin),
      .dy = nir_ddy_coarse(b, origin),
   };
}

static nir_def *
loonggpu_eval_interpolation_plane(nir_builder *b, struct loonggpu_interpolation_plane plane,
                                 nir_def *offset)
{
   nir_def *dx = nir_fmul(b, plane.dx, nir_channel(b, offset, 0));
   nir_def *dy = nir_fmul(b, plane.dy, nir_channel(b, offset, 1));
   return nir_fadd(b, nir_fadd(b, plane.origin, dx), dy);
}

static void
loonggpu_prepare_fragment_mask(nir_shader *fs, const VkPipelineMultisampleStateCreateInfo *ms,
                               bool reads_sample_mask)
{
   if (!ms)
      return;

   nir_function_impl *impl = nir_shader_get_entrypoint(fs);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   struct loonggpu_fragment_mask mask = {
      .samples = ms->rasterizationSamples,
      .static_mask = ms->pSampleMask ? *ms->pSampleMask : UINT32_MAX,
   };
   if (reads_sample_mask)
      mask.draw_mask = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
         .base = LCO_ABI_FS_SAMPLE_MASK_OFFSET - LCO_ABI_PUSH_CONSTANT_OFFSET, .range = 0);

   /* Coverage export happens after shading. Suppress stores on lanes for
    * which the pipeline mask excludes every covered sample. */
   const unsigned full_mask = BITFIELD_MASK(mask.samples);
   if (fs->info.writes_memory && (reads_sample_mask || (mask.static_mask & full_mask) != full_mask)) {
      nir_demote_if(&b, nir_ieq_imm(&b, nir_load_sample_mask_in(&b), 0));
      nir_progress(true, impl, nir_metadata_control_flow);
   }
   nir_shader_intrinsics_pass(fs, loonggpu_lower_fragment_mask, nir_metadata_control_flow, &mask);
   if (reads_sample_mask && !(fs->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK))) {
      b.cursor = nir_after_impl(impl);
      nir_store_output(&b, mask.draw_mask, nir_imm_int(&b, 0), .write_mask = 1, .src_type = nir_type_int32,
                       .io_semantics = {.location = FRAG_RESULT_SAMPLE_MASK, .num_slots = 1});
      fs->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK);
      nir_progress(true, impl, nir_metadata_control_flow);
   }
}

/* Both binaries see the same coverage lowering and pipeline options. */
static struct loonggpu_compile_result
loonggpu_compile_fragment_variant(nir_shader *fs, nir_shader *counted_fs,
                                  const struct lco_compile_options *options,
                                  struct loonggpu_shader_binary *out,
                                  struct loonggpu_shader_binary *counted_outputs,
                                  enum loonggpu_fragment_variant variant)
{
   struct loonggpu_compile_result result = loonggpu_compile_nir(fs, options, out);
   if (result.status == LCO_SUCCESS && counted_fs) {
      result = loonggpu_compile_nir(counted_fs, options, &counted_outputs[variant]);
      if (result.status != LCO_SUCCESS) {
         free(out->code);
         *out = (struct loonggpu_shader_binary){0};
      }
   }
   return result;
}

/* Each native pixel-rate pass contributes only this sample to depth,
 * color and any open occlusion query. */
static void
loonggpu_lower_sample_pass(nir_shader *fs, bool sample_shading)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(fs);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *mask = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
      .base = LCO_ABI_SAMPLE_PASS_MASK_OFFSET - LCO_ABI_PUSH_CONSTANT_OFFSET, .range = 0);
   nir_def *slot_mask = NULL;
   nir_def *sample_coord = NULL;
   if (sample_shading) {
      slot_mask = nir_imm_int(&b, 0);
      for (unsigned i = 0; i < 4; i++)
         slot_mask = nir_bcsel(&b, nir_ieq_imm(&b, mask, BITFIELD_BIT(i)),
                               nir_imm_int(&b, BITFIELD_BIT(lco_vulkan_sample_slot(i))), slot_mask);
   }
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (sample_shading && intr->intrinsic == nir_intrinsic_load_frag_coord &&
             (nir_def_components_read(&intr->def) & 0xc)) {
            if (!sample_coord) {
               /* Pixel-rate depth and reciprocal W are affine in screen space.
                * Read their gradients at entry, before discard or divergence. */
               nir_builder entry = nir_builder_at(nir_after_def(slot_mask));
               nir_def *raw = nir_load_frag_coord(&entry);
               struct loonggpu_interpolation_plane plane =
                  loonggpu_interpolation_plane(&entry, nir_channels(&entry, raw, 0xc));
               nir_def *pos = loonggpu_sample_position(&entry, nir_find_lsb(&entry, mask));
               nir_def *zw = loonggpu_eval_interpolation_plane(&entry, plane, nir_fadd_imm(&entry, pos, -0.5f));
               sample_coord = nir_vec4(&entry, nir_channel(&entry, raw, 0), nir_channel(&entry, raw, 1),
                                       nir_channel(&entry, zw, 0), nir_channel(&entry, zw, 1));
            }
            nir_def_replace(&intr->def, sample_coord);
         } else if (intr->intrinsic == nir_intrinsic_store_output &&
                    nir_intrinsic_io_semantics(intr).location == FRAG_RESULT_SAMPLE_MASK) {
            b.cursor = nir_before_instr(instr);
            nir_src_rewrite(&intr->src[0], nir_iand(&b, intr->src[0].ssa, mask));
         } else if (sample_shading && intr->intrinsic == nir_intrinsic_load_sample_id) {
            b.cursor = nir_before_instr(instr);
            nir_def_replace(&intr->def, nir_find_lsb(&b, mask));
         } else if (sample_shading && intr->intrinsic == nir_intrinsic_load_sample_mask_in) {
            /* The existing input lowering converts this raw mask to API
             * order. Filter it in hardware slot order before that conversion. */
            b.cursor = nir_after_instr(instr);
            nir_def_rewrite_uses_after(&intr->def, nir_iand(&b, &intr->def, slot_mask));
         }
      }
   }
   if (sample_shading && fs->info.writes_memory) {
      /* Pixel shading launches a lane for any covered sample. An SSBO
       * side effect belongs only to the primitive's covered pass bits,
       * including samples that will subsequently fail a late test. */
      b.cursor = nir_after_def(sample_coord ? sample_coord : slot_mask);
      nir_def *covered = nir_iand(&b, nir_load_sample_mask_in(&b), slot_mask);
      nir_demote_if(&b, nir_ieq_imm(&b, covered, 0));
   }
   if (!(fs->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK))) {
      b.cursor = nir_after_impl(impl);
      nir_store_output(&b, mask, nir_imm_int(&b, 0), .write_mask = 1, .src_type = nir_type_int32,
                       .io_semantics = {.location = FRAG_RESULT_SAMPLE_MASK, .num_slots = 1});
      fs->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK);
   }
   nir_progress(true, impl, nir_metadata_control_flow);
}

static bool
loonggpu_barycentric_needs_offset(nir_intrinsic_op op)
{
   return op == nir_intrinsic_load_barycentric_sample ||
          op == nir_intrinsic_load_barycentric_at_sample ||
          op == nir_intrinsic_load_barycentric_at_offset;
}

/* Early fragment tests have already performed the depth write when the
 * shader runs. Keep the instructions that compute the value and their side
 * effects, but omit the export that would program late depth replacement. */
static bool
loonggpu_drop_early_depth_export(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output ||
       nir_intrinsic_io_semantics(intr).location != FRAG_RESULT_DEPTH)
      return false;

   nir_instr_remove(&intr->instr);
   return true;
}

/* Early stencil selects one outline fragment at a time. Its shader's
 * color exports still honor discard and SampleMask. Include the final
 * depth as two exactly representable normal floats. Zero in the high
 * channel marks an unwritten sample, even for an exported negative zero. */
static void
loonggpu_export_outline_depth(nir_shader *fs, unsigned rt)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(fs);
   nir_variable *depth = nir_local_variable_create(impl, glsl_uint_type(), "outline depth");
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_store_var(&b, depth, nir_imm_int(&b, 0), 1);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_output ||
             nir_intrinsic_io_semantics(intr).location != FRAG_RESULT_DEPTH)
            continue;
         b.cursor = nir_before_instr(instr);
         nir_store_var(&b, depth, nir_channel(&b, intr->src[0].ssa, 0), 1);
         nir_instr_remove(instr);
      }
   }
   b.cursor = nir_after_impl(impl);
   nir_def *bits = nir_load_var(&b, depth);
   nir_def *low = nir_u2f32(&b, nir_iand_imm(&b, bits, 0xffff));
   nir_def *high = nir_u2f32(&b, nir_iadd_imm(&b, nir_ushr_imm(&b, bits, 16), 1));
   /* The source-only blend used during a logic operation exchanges G/B. */
   nir_store_output(&b, nir_vec3(&b, low, high, high),
                    nir_imm_int(&b, 0), .write_mask = 7, .src_type = nir_type_float32,
                    .io_semantics = {.location = FRAG_RESULT_DATA0 + rt, .num_slots = 1});
   fs->info.outputs_written &= ~BITFIELD64_BIT(FRAG_RESULT_DEPTH);
   fs->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0 + rt);
   nir_progress(true, impl, nir_metadata_control_flow);
   NIR_PASS(_, fs, nir_lower_vars_to_ssa);
}

/* Dual-source blending consumes both color exports. Write the late-test
 * result through a private descriptor while the native blend unit consumes
 * both application colors. Discard suppresses the store like any FS store. */
static void
loonggpu_store_outline_depth(nir_shader *fs, const VkPipelineMultisampleStateCreateInfo *ms,
                             bool alpha_to_coverage)
{
   const unsigned samples = ms->rasterizationSamples;
   nir_function_impl *impl = nir_shader_get_entrypoint(fs);
   nir_variable *depth = nir_local_variable_create(impl, glsl_uint_type(), "outline depth");
   nir_variable *mask = nir_local_variable_create(impl, glsl_uint_type(), "outline output mask");
   nir_variable *alpha = nir_local_variable_create(impl, glsl_float_type(), "outline coverage alpha");
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_store_var(&b, depth, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, mask, nir_imm_int(&b, ~0u), 1);
   nir_store_var(&b, alpha, nir_imm_float(&b, 0), 1);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
         if (store->intrinsic != nir_intrinsic_store_output)
            continue;
         const nir_io_semantics io = nir_intrinsic_io_semantics(store);
         b.cursor = nir_before_instr(instr);
         if (io.location == FRAG_RESULT_DEPTH) {
            nir_store_var(&b, depth, nir_channel(&b, store->src[0].ssa, 0), 1);
            nir_instr_remove(instr);
         } else if (io.location == FRAG_RESULT_SAMPLE_MASK) {
            nir_store_var(&b, mask, nir_channel(&b, store->src[0].ssa, 0), 1);
         } else if (alpha_to_coverage && io.location == FRAG_RESULT_DATA0 && !io.dual_source_blend_index) {
            unsigned component = 3 - nir_intrinsic_component(store);
            if (nir_intrinsic_write_mask(store) & BITFIELD_BIT(component))
               nir_store_var(&b, alpha, nir_f2f32(&b, nir_channel(&b, store->src[0].ssa, component)), 1);
         }
      }
   }
   b.cursor = nir_after_impl(impl);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *width = nir_load_push_constant(&b, 1, 32, zero,
      .base = LCO_ABI_OUTLINE_WIDTH_OFFSET - LCO_ABI_PUSH_CONSTANT_OFFSET, .range = 0);
   nir_def *xy = nir_f2u32(&b, nir_channels(&b, nir_load_frag_coord(&b), 3));
   nir_def *pixel = nir_iadd(&b, nir_imul(&b, nir_channel(&b, xy, 1), width), nir_channel(&b, xy, 0));
   nir_def *slot = samples == 1 ? zero : nir_find_lsb(&b, nir_load_sample_mask_in(&b));
   nir_def *id = samples == 1 ? zero : nir_load_sample_id(&b);
   nir_def *sample = nir_iadd(&b, nir_imul_imm(&b, pixel, samples), slot);
   nir_def *enabled = nir_iand_imm(&b, nir_load_var(&b, mask), ms->pSampleMask ? ms->pSampleMask[0] : ~0u);
   nir_def *covered = nir_iand_imm(&b, nir_ushr(&b, enabled, id), 1);
   nir_def *coverage_alpha = alpha_to_coverage ? nir_load_var(&b, alpha) : nir_imm_float(&b, 1.0f);
   coverage_alpha = nir_bcsel(&b, nir_ine_imm(&b, covered, 0), coverage_alpha, zero);
   nir_store_ssbo(&b, nir_vec2(&b, nir_load_var(&b, depth), coverage_alpha),
                  nir_imm_int(&b, LCO_ABI_OUTLINE_DEPTH_HANDLE),
                  nir_imul_imm(&b, sample, sizeof(struct lco_outline_depth_record)),
                  .write_mask = 3, .align_mul = 8);
   fs->info.outputs_written &= ~BITFIELD64_BIT(FRAG_RESULT_DEPTH);
   fs->info.writes_memory = true;
   nir_progress(true, impl, nir_metadata_control_flow);
   NIR_PASS(_, fs, nir_lower_vars_to_ssa);
}

static bool
loonggpu_lower_sample_position(nir_builder *b, nir_intrinsic_instr *load, void *data)
{
	const bool frag_coord = load->intrinsic == nir_intrinsic_load_frag_coord;
	if (load->intrinsic != nir_intrinsic_load_sample_pos &&
	    (!frag_coord || !(nir_def_components_read(&load->def) & BITFIELD_MASK(2))))
		return false;

	b->cursor = nir_after_instr(&load->instr);
	nir_def *position = loonggpu_sample_position(b, nir_load_sample_id(b));
	if (frag_coord) {
		nir_def *raw = &load->def;
		nir_def *xy = nir_fadd(b, nir_ffloor(b, nir_trim_vector(b, raw, 2)), position);
		nir_def *coord = nir_vec4(b, nir_channel(b, xy, 0), nir_channel(b, xy, 1),
					    nir_channel(b, raw, 2), nir_channel(b, raw, 3));
		nir_def_rewrite_uses_after(raw, coord);
	} else {
		nir_def_replace(&load->def, position);
	}
	return true;
}

struct loonggpu_projected_output {
   nir_variable *value;
   uint8_t components;
};

static void
loonggpu_emit_projected_outputs(nir_builder *b, nir_variable *w_var,
                                nir_io_semantics w_semantics, uint64_t projected,
                                const struct loonggpu_projected_output *outputs)
{
   nir_def *w = nir_load_var(b, w_var);
   nir_store_output(b, w, nir_imm_int(b, 0), .write_mask = 1,
                    .src_type = nir_type_float32, .io_semantics = w_semantics);
   u_foreach_bit64(slot, projected) {
      const struct loonggpu_projected_output *out = &outputs[slot];
      unsigned n = util_last_bit(out->components);
      nir_def *value = nir_trim_vector(b, nir_load_var(b, out->value), n);
      nir_store_output(b, nir_fmul(b, value, w), nir_imm_int(b, 0),
                       .write_mask = out->components, .src_type = nir_type_float32,
                       .io_semantics = {.location = slot, .num_slots = 1});
   }
}

/* Clipping interpolates the producer's outputs in homogeneous space.
 * Smooth interpolation of A*W and W at the same fragment position gives
 * an affine A after division, including at newly generated vertices. */
static bool
loonggpu_project_vertex_outputs(nir_shader *producer, nir_io_semantics w_semantics,
                                uint64_t projected, struct loonggpu_projected_output *outputs)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(producer);
   nir_variable *w_var = nir_local_variable_create(impl, glsl_float_type(), "clip_w");
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         b.cursor = nir_before_instr(instr);
         if (intr->intrinsic == nir_intrinsic_emit_vertex) {
            loonggpu_emit_projected_outputs(&b, w_var, w_semantics, projected, outputs);
            continue;
         }
         if (intr->intrinsic != nir_intrinsic_store_output)
            continue;
         unsigned first = nir_intrinsic_component(intr);
         unsigned mask = nir_intrinsic_write_mask(intr);
         unsigned slot = nir_intrinsic_io_semantics(intr).location;
         if (slot == VARYING_SLOT_POS) {
            if ((mask << first) & 8)
               nir_store_var(&b, w_var, nir_channel(&b, intr->src[0].ssa, 3 - first), 1);
            continue;
         }
         if (slot < VARYING_SLOT_VAR0 || !projected)
            continue;
         if (!nir_src_is_const(intr->src[1]))
            return false;
         slot += nir_src_as_uint(intr->src[1]);
         if (slot >= 64 || !(projected & BITFIELD64_BIT(slot)))
            continue;
         struct loonggpu_projected_output *out = &outputs[slot];
         unsigned linear = mask & (out->components >> first);
         if (!linear)
            continue;
         if (intr->src[0].ssa->bit_size != 32)
            return false;
         nir_def *v = nir_undef(&b, 4, 32);
         u_foreach_bit(c, linear)
            v = nir_vector_insert_imm(&b, v, nir_channel(&b, intr->src[0].ssa, c), first + c);
         nir_store_var(&b, out->value, v, linear << first);
         if (mask == linear)
            nir_instr_remove(instr);
         else
            nir_intrinsic_set_write_mask(intr, mask & ~linear);
      }
   }
   if (producer->info.stage == MESA_SHADER_VERTEX) {
      b.cursor = nir_after_impl(impl);
      loonggpu_emit_projected_outputs(&b, w_var, w_semantics, projected, outputs);
   }
   nir_progress(true, impl, nir_metadata_control_flow);
   NIR_PASS(_, producer, nir_lower_vars_to_ssa);
   return true;
}

static bool
loonggpu_lower_sample_inputs(nir_shader *producer, nir_shader *fs,
                             struct lco_compile_options *options,
                             bool four_samples, bool clip_linear)
{
   nir_function_impl *fragment = nir_shader_get_entrypoint(fs);
   const uint64_t smooth_slots = options->frontend.varying_masks.smooth &
      options->frontend.consumer_varying_slots;
   /* A four-stamp draw also needs a single interpolation stream for
    * coverage when both smooth and linear inputs are present. */
   const bool project = (four_samples && smooth_slots) ||
      (clip_linear && options->frontend.varying_masks.noperspective &&
       !loonggpu_constant_clip_w(producer));
   uint64_t projected_slots = 0;
   struct loonggpu_projected_output outputs[64] = {0};
   bool needs_clip_w = false, has_offset = false;
   nir_foreach_block(block, fragment) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
         if (project && load->intrinsic == nir_intrinsic_load_interpolated_input &&
             nir_intrinsic_interp_mode(nir_src_as_intrinsic(load->src[0])) == INTERP_MODE_NOPERSPECTIVE) {
            if (!nir_src_is_const(load->src[1]) || load->def.bit_size != 32)
               return false;
            unsigned slot = nir_intrinsic_io_semantics(load).location + nir_src_as_uint(load->src[1]);
            if (slot >= VARYING_SLOT_VAR0 && slot < 64) {
               projected_slots |= BITFIELD64_BIT(slot);
               outputs[slot].components |= BITFIELD_MASK(load->def.num_components) << nir_intrinsic_component(load);
            }
         }
         if (!loonggpu_barycentric_needs_offset(load->intrinsic))
            continue;
         has_offset = true;
         needs_clip_w |= nir_intrinsic_interp_mode(load) != INTERP_MODE_NOPERSPECTIVE;
      }
   }

   /* Transform feedback consumes the application value at the original
    * location. Keep captured locations on their existing export path. */
   const nir_xfb_info *xfb = producer->xfb_info;
   for (unsigned i = 0; xfb && i < xfb->output_count; i++)
      projected_slots &= ~BITFIELD64_BIT(xfb->outputs[i].location);

   if (!has_offset && !projected_slots)
      return true;

   struct loonggpu_interpolation_plane reciprocal_w = { 0 };
   nir_io_semantics clip_w_semantics = { 0 };
   nir_builder entry = nir_builder_at(nir_before_impl(fragment));
   /* Four stamps evaluate the coefficients at the integer pixel origin.
    * Pixel-rate draws evaluate them at the center. */
   nir_def *center_offset;
   if (four_samples) {
      center_offset = nir_load_push_constant(&entry, 1, 32, nir_imm_int(&entry, 0),
                             .base = LCO_ABI_INTERPOLATION_CENTER_OFFSET - LCO_ABI_PUSH_CONSTANT_OFFSET,
                             .range = 0);
   } else {
      center_offset = nir_imm_float(&entry, 0.0f);
   }
   if (needs_clip_w || projected_slots) {
      const uint64_t used = producer->info.outputs_written | fs->info.inputs_read |
         options->frontend.varying_masks.smooth | options->frontend.varying_masks.flat |
         options->frontend.varying_masks.noperspective;
      /* Vulkan user IO starts at VAR0. Legacy texture slots are available
       * to this private link when the generic locations are occupied. */
      const uint64_t available = (BITFIELD64_RANGE(VARYING_SLOT_VAR0, MAX_VARYING) |
                                  BITFIELD64_RANGE(VARYING_SLOT_TEX0, 8)) & ~used;
      if (!available)
         return false;
      const gl_varying_slot slot = util_last_bit64(available) - 1;
      nir_function_impl *vertex = nir_shader_get_entrypoint(producer);
      const nir_io_semantics varying = {.location = slot, .num_slots = 1};
      clip_w_semantics = varying;
      u_foreach_bit64(s, projected_slots)
         outputs[s].value = nir_local_variable_create(vertex, glsl_vec4_type(), "linear_output");
      if (!loonggpu_project_vertex_outputs(producer, varying, projected_slots, outputs))
         return false;
      producer->info.outputs_written |= BITFIELD64_BIT(slot);
      fs->info.inputs_read |= BITFIELD64_BIT(slot);
      options->frontend.use_linked_varying_masks = false;
      options->frontend.producer_varying_slots |= BITFIELD64_BIT(slot);
      options->frontend.consumer_varying_slots |= BITFIELD64_BIT(slot);
      options->frontend.varying_masks.smooth |= BITFIELD64_BIT(slot);
      if (projected_slots) {
         options->frontend.varying_masks.noperspective &= ~projected_slots;
         options->frontend.varying_masks.smooth |= projected_slots;
         nir_foreach_shader_in_variable(var, fs) {
            if (var->data.interpolation == INTERP_MODE_NOPERSPECTIVE &&
                (unsigned)var->data.location < 64 && (projected_slots & BITFIELD64_BIT(var->data.location)))
               var->data.interpolation = INTERP_MODE_SMOOTH;
         }
      }

      nir_def *bary = nir_load_barycentric_pixel(&entry, 32, .interp_mode = INTERP_MODE_SMOOTH);
      nir_def *w = nir_load_interpolated_input(&entry, 1, 32, bary, nir_imm_int(&entry, 0),
                                                .dest_type = nir_type_float32, .io_semantics = varying);
      nir_def *root = nir_frsq(&entry, w);
      reciprocal_w = loonggpu_interpolation_plane(&entry, nir_fmul(&entry, root, root));
   }

   nir_foreach_block(block, fragment) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
         if (load->intrinsic != nir_intrinsic_load_interpolated_input)
            continue;
         nir_intrinsic_instr *bary = nir_src_as_intrinsic(load->src[0]);
         if (!bary)
            continue;
         const unsigned location = nir_intrinsic_io_semantics(load).location +
            (nir_src_is_const(load->src[1]) ? nir_src_as_uint(load->src[1]) : 0);
         const bool projected = location < 64 && (projected_slots & BITFIELD64_BIT(location)) &&
                                nir_intrinsic_interp_mode(bary) == INTERP_MODE_NOPERSPECTIVE;
         const bool needs_offset = loonggpu_barycentric_needs_offset(bary->intrinsic);
         if (!needs_offset && !projected)
            continue;
         if (load->def.bit_size != 32 || !nir_src_is_const(load->src[1]))
            return false;

         if (projected) {
            nir_builder b = nir_builder_at(nir_before_instr(instr));
            bary = nir_instr_as_intrinsic(nir_instr_clone(fs, &bary->instr));
            nir_intrinsic_set_interp_mode(bary, INTERP_MODE_SMOOTH);
            nir_builder_instr_insert(&b, &bary->instr);
            nir_src_rewrite(&load->src[0], &bary->def);
         }
         const enum glsl_interp_mode mode = nir_intrinsic_interp_mode(bary);
         if (!needs_offset) {
            nir_builder b = nir_builder_at(nir_after_instr(&load->instr));
            nir_def *w = nir_load_interpolated_input(&b, 1, 32, &bary->def, nir_imm_int(&b, 0),
                                      .dest_type = nir_type_float32, .io_semantics = clip_w_semantics);
            nir_def *linear = nir_fdiv(&b, &load->def, w);
            nir_def_rewrite_uses_after(&load->def, linear);
            continue;
         }

         /* Take derivatives before entering any divergent control flow.
          * Perspective values use affine numerator and reciprocal-W planes. */
         nir_def *origin_bary = nir_load_barycentric_pixel(&entry, 32, .interp_mode = mode);
         nir_def *value = nir_load_interpolated_input(&entry, load->def.num_components, 32,
                              origin_bary, nir_imm_int(&entry, nir_src_as_uint(load->src[1])),
                              .base = nir_intrinsic_base(load),
                              .component = nir_intrinsic_component(load),
                              .dest_type = nir_intrinsic_dest_type(load),
                              .io_semantics = nir_intrinsic_io_semantics(load));
         const bool smooth = !projected && mode != INTERP_MODE_NOPERSPECTIVE;
         if (smooth || projected)
            value = nir_fmul(&entry, value, reciprocal_w.origin);
         const struct loonggpu_interpolation_plane plane =
            loonggpu_interpolation_plane(&entry, value);

         nir_builder b = nir_builder_at(nir_before_instr(&load->instr));
         nir_def *offset;
         if (bary->intrinsic == nir_intrinsic_load_barycentric_sample ||
             bary->intrinsic == nir_intrinsic_load_barycentric_at_sample) {
            nir_def *sample = bary->intrinsic == nir_intrinsic_load_barycentric_sample ?
                              nir_load_sample_id(&b) : bary->src[0].ssa;
            nir_def *position = loonggpu_sample_position(&b, sample);
            offset = nir_fadd(&b, nir_fadd_imm(&b, position, -0.5f), center_offset);
         } else {
            offset = nir_fadd(&b, bary->src[0].ssa, center_offset);
         }
         value = loonggpu_eval_interpolation_plane(&b, plane, offset);
         if (smooth)
            value = nir_fdiv(&b, value, loonggpu_eval_interpolation_plane(&b, reciprocal_w, offset));
         nir_def_replace(&load->def, value);
      }
   }
   nir_opt_dce(fs);
   nir_progress(true, fragment, nir_metadata_control_flow);
   return true;
}

static void
loonggpu_link_varyings(nir_shader *vs, nir_shader *fs,
			struct lco_compile_options *options, struct lco_varying_masks *fs_masks)
{
	/*
	 * The linked set is the union of what the producer writes and what the
	 * consumer reads.  Both stages are compiled with the same table, so a
	 * varying that only one side names still gets a consistent slot.
	 */
	struct lco_varying_masks vs_masks = { 0 };

	lco_varying_io_mask(vs, &vs_masks);
	lco_varying_io_mask(fs, fs_masks);

	/* Vulkan interpolation qualifiers are controlled by the fragment input. */
	struct lco_varying_masks masks;
	const uint64_t fragment_slots = fs_masks->smooth | fs_masks->flat | fs_masks->noperspective;
	masks.smooth = (vs_masks.smooth & ~fragment_slots) | fs_masks->smooth;
	masks.flat = (vs_masks.flat & ~fragment_slots) | fs_masks->flat;
	masks.noperspective = (vs_masks.noperspective & ~fragment_slots) | fs_masks->noperspective;

	options->frontend.varying_masks = masks;
	/* Linked mode is only needed for the empty-interface case: it tells the
	 * compiler "the consumer reads no varyings", which per-stage discovery
	 * cannot distinguish from "nobody looked".  Turning it on for a non-empty
	 * pair makes the compiler number the producer's varying windows first, and
	 * the position window then lands on index 1 while the fragment stage reads
	 * index 1 as its first input (observed as uniform texel (0,1)). */
	options->frontend.use_linked_varying_masks =
		(vs_masks.smooth | vs_masks.flat | vs_masks.noperspective |
		 fs_masks->smooth | fs_masks->flat | fs_masks->noperspective) == 0;
	options->frontend.producer_varying_slots =
		vs_masks.smooth | vs_masks.flat | vs_masks.noperspective;
	options->frontend.consumer_varying_slots = fragment_slots;
	options->frontend.consumer_varying_slots_valid = true;
}

static bool
loonggpu_is_layer_store(const nir_intrinsic_instr *intr)
{
	return intr->intrinsic == nir_intrinsic_store_output &&
	       nir_intrinsic_io_semantics(intr).location == VARYING_SLOT_LAYER;
}

static void
loonggpu_remove_layer_stores(nir_shader *producer)
{
	nir_function_impl *impl = nir_shader_get_entrypoint(producer);
	nir_foreach_block(block, impl) {
		nir_foreach_instr_safe(instr, block) {
			if (instr->type == nir_instr_type_intrinsic &&
			    loonggpu_is_layer_store(nir_instr_as_intrinsic(instr)))
				nir_instr_remove(instr);
		}
	}
	producer->info.outputs_written &= ~BITFIELD64_BIT(VARYING_SLOT_LAYER);
	nir_progress(true, impl, nir_metadata_control_flow);
}

/* A constant Layer is implemented by rebasing the framebuffer attachments.
 * It does not need a separate output in the producer record. */
static bool
loonggpu_lower_constant_layer(nir_shader *producer, uint32_t *layer)
{
	if (!(producer->info.outputs_written & BITFIELD64_BIT(VARYING_SLOT_LAYER)))
		return false;

	nir_function_impl *impl = nir_shader_get_entrypoint(producer);
	bool found = false;
	nir_foreach_block(block, impl) {
		nir_foreach_instr(instr, block) {
			if (instr->type != nir_instr_type_intrinsic)
				continue;
			nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
			if (!loonggpu_is_layer_store(intr))
				continue;
			if (!nir_src_is_const(intr->src[0]))
				return false;
			uint32_t value = nir_src_comp_as_uint(intr->src[0], 0);
			if (found && *layer != value)
				return false;
			*layer = value;
			found = true;
		}
	}
	if (!found)
		return false;

	loonggpu_remove_layer_stores(producer);
	return true;
}

static void
loonggpu_route_vertex_layer(nir_shader *vs, nir_shader *interface)
{
	/* COL0 is private to this VS-to-GS link. SPIR-V user locations
	 * start at VAR0. Keep the layer out of the position export. */
	nir_variable *var = nir_find_variable_with_location(interface, nir_var_shader_out,
	                                                    VARYING_SLOT_LAYER);
	var->data.location = VARYING_SLOT_COL0;
	nir_foreach_block(block, nir_shader_get_entrypoint(vs)) {
		nir_foreach_instr(instr, block) {
			if (instr->type != nir_instr_type_intrinsic)
				continue;
			nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
			if (!loonggpu_is_layer_store(intr))
				continue;
			nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
			sem.location = VARYING_SLOT_COL0;
			nir_intrinsic_set_io_semantics(intr, sem);
		}
	}
	vs->info.outputs_written &= ~VARYING_BIT_LAYER;
	vs->info.outputs_written |= VARYING_BIT_COL0;
}

/* In polygon point mode LG200's Flat Shade bit broadcasts the entire
 * varying record. Broadcast just the Flat FS components in the
 * geometry stage, leaving the rasterizer free to fetch each point's other attributes.
 */
struct loonggpu_point_polygon_inputs {
   uint8_t flat[VARYING_SLOT_MAX], linear[VARYING_SLOT_MAX];
   unsigned provoking;
};

static bool
loonggpu_point_polygon_inputs(nir_shader *fs, struct loonggpu_point_polygon_inputs *inputs)
{
   bool flat = false, interpolated = false;
   nir_foreach_block(block, nir_shader_get_entrypoint(fs)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
         if (load->intrinsic == nir_intrinsic_load_primitive_id) {
            inputs->flat[VARYING_SLOT_PRIMITIVE_ID] = 1;
            flat = true;
            continue;
         }
         const bool interp = load->intrinsic == nir_intrinsic_load_interpolated_input;
         if (interp) {
            interpolated = true;
            nir_intrinsic_instr *bary = nir_def_as_intrinsic(load->src[0].ssa);
            if (nir_intrinsic_interp_mode(bary) != INTERP_MODE_NOPERSPECTIVE)
               continue;
         } else if (load->intrinsic != nir_intrinsic_load_input) {
            continue;
         }
         const unsigned slot = nir_intrinsic_io_semantics(load).location;
         if (slot < VARYING_SLOT_VAR0)
            continue;
         /* Indirect fragment inputs have been expanded into constant slots. */
         nir_src offset = load->src[interp ? 1 : 0];
         if (!nir_src_is_const(offset))
            return false;
         uint64_t base = slot + (uint64_t)nir_src_as_uint(offset);
         unsigned words = MAX2(1, load->def.bit_size / 32);
         u_foreach_bit(c, nir_def_components_read(&load->def)) {
            for (unsigned i = 0; i < words; i++) {
               unsigned component = nir_intrinsic_component(load) + c * words + i;
               if (base + component / 4 < ARRAY_SIZE(inputs->flat)) {
                  uint8_t *mask = interp ? inputs->linear : inputs->flat;
                  mask[base + component / 4] |= BITFIELD_BIT(component % 4);
                  flat |= !interp;
               }
            }
         }
      }
   }
   return flat && interpolated;
}

static unsigned
loonggpu_flat_component_mask(const struct loonggpu_point_polygon_inputs *inputs,
                             uint64_t slot, unsigned first, const nir_def *value)
{
   unsigned mask = 0;
   for (unsigned i = 0; i < value->num_components; i++) {
      unsigned component = first + i * MAX2(1, value->bit_size / 32);
      if (slot + component / 4 < ARRAY_SIZE(inputs->flat) &&
          (inputs->flat[slot + component / 4] & BITFIELD_BIT(component % 4)))
         mask |= BITFIELD_BIT(i);
   }
   return mask;
}

static bool
loonggpu_broadcast_flat_input(nir_builder *b, nir_intrinsic_instr *load, void *data)
{
   if (load->intrinsic != nir_intrinsic_load_per_vertex_input)
      return false;
   const struct loonggpu_point_polygon_inputs *inputs = data;
   uint64_t slot = nir_intrinsic_io_semantics(load).location + (uint64_t)nir_src_as_uint(load->src[1]);
   unsigned mask = loonggpu_flat_component_mask(inputs, slot, nir_intrinsic_component(load), &load->def);
   if (!mask || nir_src_as_uint(load->src[0]) == inputs->provoking)
      return false;
   b->cursor = nir_before_instr(&load->instr);
   nir_def *index = nir_imm_int(b, inputs->provoking);
   if (mask == BITFIELD_MASK(load->def.num_components)) {
      nir_src_rewrite(&load->src[0], index);
   } else {
      nir_intrinsic_instr *pv = nir_instr_as_intrinsic(nir_instr_clone(b->shader, &load->instr));
      nir_builder_instr_insert(b, &pv->instr);
      nir_src_rewrite(&pv->src[0], index);
      b->cursor = nir_after_instr(&load->instr);
      nir_def *value = &load->def;
      u_foreach_bit(c, mask)
         value = nir_vector_insert_imm(b, value, nir_channel(b, &pv->def, c), c);
      nir_def_rewrite_uses_after(&load->def, value);
   }
   return true;
}

/* Keep the SSA payload of the last three EmitVertex sites. Reissue only
 * their stage output stores. SSBO writes, atomics and the computations
 * producing the values stay at their original sites and execute once.
 */
static void
loonggpu_replay_point_stores(nir_builder *b, struct util_dynarray *stores,
                             const struct loonggpu_point_polygon_inputs *inputs, bool flat)
{
   util_dynarray_foreach(stores, nir_intrinsic_instr *, entry) {
      nir_intrinsic_instr *store = *entry;
      uint64_t slot = nir_intrinsic_io_semantics(store).location + (uint64_t)nir_src_as_uint(store->src[1]);
      unsigned mask = loonggpu_flat_component_mask(inputs, slot, nir_intrinsic_component(store), store->src[0].ssa);
      mask = nir_intrinsic_write_mask(store) & (flat ? mask : ~mask);
      if (mask) {
         nir_intrinsic_instr *copy = nir_instr_as_intrinsic(nir_instr_clone(b->shader, &store->instr));
         nir_intrinsic_set_write_mask(copy, mask);
         nir_builder_instr_insert(b, &copy->instr);
      }
   }
}

static uint64_t
loonggpu_strip_store_slot(const nir_intrinsic_instr *store)
{
   return nir_intrinsic_io_semantics(store).location + (uint64_t)nir_src_as_uint(store->src[1]);
}

/* With the same flat payload on every vertex the native strip can fetch
 * all attributes per point. Outputs become undefined after EmitVertex,
 * so require a fresh store in the emitting block for every FS component.
 */
static bool
loonggpu_strip_has_invariant_flat_outputs(nir_shader *gs,
                                         const struct loonggpu_point_polygon_inputs *inputs)
{
   nir_scalar sources[VARYING_SLOT_MAX][4] = {0};
   nir_foreach_block(block, nir_shader_get_entrypoint(gs)) {
      uint8_t written[VARYING_SLOT_MAX] = {0};
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_emit_vertex) {
            if (memcmp(written, inputs->flat, sizeof(written)))
               return false;
            memset(written, 0, sizeof(written));
            continue;
         }
         if (intr->intrinsic == nir_intrinsic_emit_vertex_with_counter)
            return false;
         if (intr->intrinsic != nir_intrinsic_store_output)
            continue;
         if (!nir_src_is_const(intr->src[1]))
            return false;
         uint64_t slot = loonggpu_strip_store_slot(intr);
         nir_def *def = intr->src[0].ssa;
         unsigned first = nir_intrinsic_component(intr);
         if (slot >= VARYING_SLOT_MAX || def->bit_size != 32 ||
             first + util_last_bit(nir_intrinsic_write_mask(intr)) > 4)
            return false;
         u_foreach_bit(c, nir_intrinsic_write_mask(intr) & (inputs->flat[slot] >> first)) {
            nir_scalar value = nir_scalar_resolved(def, c);
            if (!nir_scalar_is_const(value)) {
               /* One static definition in a loop can produce a different
                * value on each trip, including a loop-carried phi. */
               nir_block *origin = nir_def_block(value.def);
               for (nir_cf_node *n = origin->cf_node.parent; n; n = n->parent) {
                  if (n->type == nir_cf_node_loop)
                     return false;
               }
            }
            nir_scalar *known = &sources[slot][first + c];
            if (known->def && !nir_scalar_equal(*known, value) &&
                !(nir_scalar_is_const(*known) && nir_scalar_is_const(value) &&
                  nir_scalar_as_uint(*known) == nir_scalar_as_uint(value)))
               return false;
            *known = value;
            written[slot] |= BITFIELD_BIT(first + c);
         }
      }
   }
   return true;
}

/* Execute the original loop header and tail only for invocations that
 * have not taken its exit. The last header evaluation matters for
 * observable stores and values used after the loop. */
static bool
loonggpu_uniformize_strip_loop(nir_loop *loop)
{
   nir_function_impl *impl = nir_cf_node_get_function(&loop->cf_node);
   if (nir_loop_has_continue_construct(loop))
      nir_lower_continue_constructs(impl->function->shader);

   /* Values crossing the back edge or the exit need a definition on the
    * inactive path. Preserve them in registers until the CFG is complete. */
   nir_rematerialize_derefs_in_use_blocks_impl(impl);
   nir_convert_loop_to_lcssa(loop);
   nir_foreach_block_in_cf_node(block, &loop->cf_node)
      nir_lower_phis_to_regs_block(block, true);
   nir_lower_phis_to_regs_block(nir_loop_successor_block(loop), true);

   nir_builder b = nir_builder_at(nir_before_cf_node(&loop->cf_node));
   nir_variable *active = nir_local_variable_create(impl, glsl_bool_type(), "strip_loop_active");
   nir_store_var(&b, active, nir_imm_true(&b), 1);

   /* A break retires the lane; both kinds of jump skip the rest of
    * this iteration. Inner loops own their own jumps. */
   nir_loop_add_continue_construct(loop);
   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      if (!nir_block_ends_in_break(block))
         continue;
      nir_cf_node *parent = block->cf_node.parent;
      while (parent->type != nir_cf_node_loop)
         parent = parent->parent;
      if (parent != &loop->cf_node)
         continue;
      b.cursor = nir_instr_remove(nir_block_last_instr(block));
      nir_store_var(&b, active, nir_imm_false(&b), 1);
      nir_jump(&b, nir_jump_continue);
   }

   nir_block *latch = nir_loop_last_block(loop);
   if (nir_block_ends_in_jump(latch) &&
       nir_instr_as_jump(nir_block_last_instr(latch))->type == nir_jump_continue)
      nir_instr_remove(nir_block_last_instr(latch));
   nir_simplify_loop(loop, nir_jump_continue);
   nir_loop_remove_continue_construct(loop);

   nir_cf_list body;
   nir_cf_list_extract(&body, &loop->body);
   b.cursor = nir_before_cf_list(&loop->body);
   nir_def *live = nir_load_var(&b, active);
   nir_def *lanes = nir_ballot(&b, 1, LCO_ABI_WAVE_SIZE, live);
   nir_push_if(&b, nir_ieq_imm(&b, lanes, 0));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_if *guard = nir_push_if(&b, live);
   nir_cf_reinsert(&body, nir_before_cf_list(&guard->then_list));
   nir_pop_if(&b, guard);

   nir_progress(true, impl, nir_metadata_none);
   nir_repair_ssa_impl(impl);
   nir_lower_reg_intrinsics_to_ssa_impl(impl);
   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   nir_metadata_require(impl, nir_metadata_divergence);
   return !nir_loop_is_divergent(loop);
}

static unsigned
loonggpu_point_strip_vertices(nir_shader *gs, unsigned varyings, bool *conditional, nir_loop **divergent)
{
   if (gs->xfb_info || gs->info.has_transform_feedback_varyings || (gs->info.gs.active_stream_mask & ~1u))
      return 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(gs);
   unsigned run = 0, vertices = 0;
   bool simple_slots = true, looped_emit = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         bool nested = block->cf_node.parent != &impl->cf_node;
         switch (intr->intrinsic) {
         case nir_intrinsic_store_output:
            if (!nir_src_is_const(intr->src[1]))
               return 0;
            simple_slots &= intr->src[0].ssa->bit_size == 32 &&
                            nir_intrinsic_component(intr) + util_last_bit(nir_intrinsic_write_mask(intr)) <= 4 &&
                            loonggpu_strip_store_slot(intr) < VARYING_SLOT_MAX;
            break;
         case nir_intrinsic_emit_vertex:
            if (++run >= 3)
               vertices += 3;
            break;
         case nir_intrinsic_end_primitive:
            /* An optional cut cannot reduce the upper bound. */
            if (!nested)
               run = 0;
            break;
         case nir_intrinsic_emit_vertex_with_counter:
         case nir_intrinsic_end_primitive_with_counter:
         case nir_intrinsic_load_output:
            return 0;
         default:
            continue;
         }
         if (nested) {
            for (nir_cf_node *n = block->cf_node.parent; n != &impl->cf_node; n = n->parent) {
               if (n->type == nir_cf_node_loop) {
                  nir_metadata_require(impl, nir_metadata_divergence);
                  if (nir_loop_is_divergent(nir_cf_node_as_loop(n)))
                     *divergent = nir_cf_node_as_loop(n);
                  looped_emit |= intr->intrinsic == nir_intrinsic_emit_vertex;
               }
            }
            *conditional = true;
         }
      }
   }
   if (*conditional && !simple_slots)
      return 0;
   unsigned max_vertices = 3 * (MAX2(gs->info.gs.vertices_out, 2) - 2);
   vertices = looped_emit ? max_vertices : MIN2(vertices, max_vertices);
   if (!vertices || vertices > LCO_GS_DYNAMIC_MAX_VERTICES)
      return 0;

   if (vertices > gs->info.gs.vertices_out) {
      /* An expanded declaration can cross a record-layout boundary. Layer
       * and viewport also have special records and stage-specific priming. */
      if (gs->info.outputs_written & (VARYING_BIT_LAYER | VARYING_BIT_VIEWPORT))
         return 0;
      bool distances = gs->info.clip_distance_array_size || gs->info.cull_distance_array_size;
      unsigned pos_quads = distances ? 4 : (gs->info.outputs_written & VARYING_BIT_PSIZ ? 2 : 1);
      struct lco_gs_record record;
      lco_gs_record_decide(varyings, vertices, false, pos_quads, false, &record);
      if (record.channum > 0xfff)
         return 0;
   }

   return vertices;
}

struct loonggpu_strip_output {
   nir_variable *vertex[3]; /* oldest, middle, current */
   nir_intrinsic_instr *store;
   unsigned mask;
};

/* For an odd triangle swap the pair opposite the provoking vertex. Keep
 * ordinary components with their vertex and take flat components from pv. */
static void
loonggpu_store_strip_vertex(nir_builder *b, const struct loonggpu_strip_output *out,
                            unsigned flat, unsigned v, bool last, nir_def *odd)
{
   static const unsigned odd_order[2][3] = {{0, 2, 1}, {1, 0, 2}};
   unsigned other = odd_order[last][v];
   nir_def *value = nir_load_var(b, out->vertex[v]);
   if (v != other)
      value = nir_bcsel(b, odd, nir_load_var(b, out->vertex[other]), value);
   if (flat & out->mask) {
      nir_def *pv = nir_load_var(b, out->vertex[last ? 2 : 0]);
      u_foreach_bit(c, flat & out->mask)
         value = nir_vector_insert_imm(b, value, nir_channel(b, pv, c), c);
   }
   nir_intrinsic_instr *copy = nir_instr_as_intrinsic(nir_instr_clone(b->shader, &out->store->instr));
   copy->num_components = util_last_bit(out->mask);
   copy->src[0] = nir_src_for_ssa(nir_trim_vector(b, value, copy->num_components));
   copy->src[1] = nir_src_for_ssa(nir_imm_int(b, nir_src_as_uint(out->store->src[1])));
   nir_intrinsic_set_component(copy, 0);
   nir_intrinsic_set_write_mask(copy, out->mask);
   nir_builder_instr_insert(b, &copy->instr);
}

static void
loonggpu_expand_conditional_strip(nir_shader *gs, const struct loonggpu_point_polygon_inputs *inputs,
                                  bool last)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(gs);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_variable *length = nir_local_variable_create(impl, glsl_uint_type(), "strip_length");
   nir_store_var(&b, length, nir_imm_int(&b, 0), 1);
   struct loonggpu_strip_output outputs[VARYING_SLOT_MAX] = {0};
   struct util_dynarray sites = {0};

   /* Collect the original sites before inserting control flow around an emit. */
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_output) {
            unsigned slot = loonggpu_strip_store_slot(intr);
            struct loonggpu_strip_output *out = &outputs[slot];
            if (!out->store) {
               out->store = intr;
               for (unsigned i = 0; i < 3; i++)
                  out->vertex[i] = nir_local_variable_create(impl, glsl_uvec4_type(), "strip_output");
            }
            out->mask |= nir_intrinsic_write_mask(intr) << nir_intrinsic_component(intr);
         } else if (intr->intrinsic != nir_intrinsic_emit_vertex && intr->intrinsic != nir_intrinsic_end_primitive) {
            continue;
         }
         util_dynarray_append(&sites, intr);
      }
   }

   util_dynarray_foreach(&sites, nir_intrinsic_instr *, site) {
      nir_intrinsic_instr *intr = *site;
      b.cursor = nir_before_instr(&intr->instr);
      if (intr->intrinsic == nir_intrinsic_store_output) {
         unsigned slot = loonggpu_strip_store_slot(intr);
         unsigned first = nir_intrinsic_component(intr);
         nir_def *value = nir_undef(&b, 4, 32);
         u_foreach_bit(c, nir_intrinsic_write_mask(intr))
            value = nir_vector_insert_imm(&b, value, nir_channel(&b, intr->src[0].ssa, c), first + c);
         nir_store_var(&b, outputs[slot].vertex[2], value, nir_intrinsic_write_mask(intr) << first);
      } else if (intr->intrinsic == nir_intrinsic_end_primitive) {
         nir_store_var(&b, length, nir_imm_int(&b, 0), 1);
      } else {
         nir_def *n = nir_load_var(&b, length);
         nir_push_if(&b, nir_uge_imm(&b, n, 2));
         nir_def *odd = nir_ine_imm(&b, nir_iand_imm(&b, n, 1), 0);
         for (unsigned v = 0; v < 3; v++) {
            for (unsigned slot = 0; slot < ARRAY_SIZE(outputs); slot++) {
               struct loonggpu_strip_output *out = &outputs[slot];
               if (!out->store)
                  continue;
               loonggpu_store_strip_vertex(&b, out, inputs->flat[slot], v, last, odd);
            }
            nir_emit_vertex(&b, 0);
         }
         nir_end_primitive(&b, 0);
         nir_pop_if(&b, NULL);
         for (unsigned slot = 0; slot < ARRAY_SIZE(outputs); slot++) {
            struct loonggpu_strip_output *out = &outputs[slot];
            if (!out->store)
               continue;
            nir_store_var(&b, out->vertex[0], nir_load_var(&b, out->vertex[1]), out->mask);
            nir_store_var(&b, out->vertex[1], nir_load_var(&b, out->vertex[2]), out->mask);
         }
         nir_store_var(&b, length, nir_iadd_imm(&b, n, 1), 1);
      }
      nir_instr_remove(&intr->instr);
   }
   util_dynarray_fini(&sites);
   nir_progress(true, impl, nir_metadata_none);
   NIR_PASS(_, gs, nir_lower_vars_to_ssa);
}

static void
loonggpu_expand_point_strip(nir_shader *gs, const struct loonggpu_point_polygon_inputs *inputs,
                            bool last, unsigned vertices, bool conditional)
{
   gs->info.gs.vertices_out = MAX2(vertices, gs->info.gs.vertices_out);
   if (conditional) {
      loonggpu_expand_conditional_strip(gs, inputs, last);
      return;
   }
   nir_function_impl *impl = nir_shader_get_entrypoint(gs);
   struct util_dynarray saved[3] = {0};
   unsigned current = 0, run = 0;
   nir_builder b = nir_builder_create(impl);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_output) {
            util_dynarray_append(&saved[current], intr);
         } else if (intr->intrinsic == nir_intrinsic_end_primitive) {
            run = 0;
         } else if (intr->intrinsic == nir_intrinsic_emit_vertex) {
            if (++run >= 3) {
               b.cursor = nir_before_instr(instr);
               unsigned oldest = (current + 1) % 3, middle = (current + 2) % 3;
               unsigned order[3] = {oldest, middle, current};
               if (!(run & 1)) {
                  /* Reverse the odd triangle while keeping its provoking
                   * vertex in the first or last position, respectively. */
                  if (last)
                     SWAP(order[0], order[1]);
                  else
                     SWAP(order[1], order[2]);
               }
               for (unsigned i = 0; i < 3; i++) {
                  loonggpu_replay_point_stores(&b, &saved[order[i]], inputs, false);
                  loonggpu_replay_point_stores(&b, &saved[last ? current : oldest], inputs, true);
                  nir_emit_vertex(&b, 0);
               }
               nir_end_primitive(&b, 0);
            }
            current = (current + 1) % 3;
            util_dynarray_clear(&saved[current]);
         } else {
            continue;
         }
         nir_instr_remove(instr);
      }
   }
   for (unsigned i = 0; i < 3; i++)
      util_dynarray_fini(&saved[i]);
   nir_progress(true, impl, nir_metadata_control_flow);
}

static void
loonggpu_route_primitive_layer(nir_shader *gs, enum mesa_prim topology)
{
	nir_variable *in = nir_find_variable_with_location(gs, nir_var_shader_in, VARYING_SLOT_COL0);
	nir_variable *out = nir_find_variable_with_location(gs, nir_var_shader_out, VARYING_SLOT_COL0);
	out->data.location = VARYING_SLOT_LAYER;
	/* Use one layer for the whole primitive, including adjacency
	 * topologies whose first central line vertex is input 1. */
	unsigned first = topology == MESA_PRIM_LINES_ADJACENCY ||
	                 topology == MESA_PRIM_LINE_STRIP_ADJACENCY;
	nir_function_impl *impl = nir_shader_get_entrypoint(gs);
	nir_builder builder = nir_builder_at(nir_before_impl(impl));
	nir_def *primitive_layer = nir_load_array_var_imm(&builder, in, first);
	nir_foreach_block(block, impl) {
		nir_foreach_instr(instr, block) {
			if (instr->type != nir_instr_type_intrinsic)
				continue;
			nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
			if (intr->intrinsic == nir_intrinsic_store_deref &&
			    nir_intrinsic_get_var(intr, 0) == out)
				nir_src_rewrite(&intr->src[1], primitive_layer);
		}
	}
	nir_shader_gather_info(gs, impl);
}

static nir_def *
loonggpu_layer_record_params(nir_builder *b)
{
	return nir_load_push_constant(b, 4, 32, nir_imm_int(b, 0),
		.base = LCO_ABI_LAYER_RECORD_PARAMS_OFFSET - LCO_ABI_PUSH_CONSTANT_OFFSET,
		.range = 0);
}

/* The first word of every vertex is its one-based ordinal within the
 * strip. Zero-filled records represent vertices the invocation never
 * emitted. Each output slot occupies words through its last live component. */
struct loonggpu_strip_slot {
   nir_io_semantics semantics;
   nir_alu_type type;
   unsigned mask, offset;
};

static unsigned
loonggpu_strip_layout(nir_shader *gs, struct loonggpu_strip_slot *slots)
{
   unsigned stride = 4;
   if (gs->info.gs.active_stream_mask & ~1u)
      return 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(gs)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_output ||
             intr->intrinsic == nir_intrinsic_emit_vertex_with_counter ||
             intr->intrinsic == nir_intrinsic_end_primitive_with_counter)
            return 0;
         if (intr->intrinsic != nir_intrinsic_store_output)
            continue;
         if (!nir_src_is_const(intr->src[1]) || intr->src[0].ssa->bit_size != 32)
            return 0;
         unsigned first = nir_intrinsic_component(intr);
         uint64_t slot = loonggpu_strip_store_slot(intr);
         if (slot >= VARYING_SLOT_MAX || first + util_last_bit(nir_intrinsic_write_mask(intr)) > 4)
            return 0;
         if (!slots[slot].mask) {
            slots[slot].type = nir_intrinsic_src_type(intr);
            slots[slot].semantics = nir_intrinsic_io_semantics(intr);
            slots[slot].semantics.location = slot;
            slots[slot].semantics.num_slots = 1;
         }
         slots[slot].mask |= nir_intrinsic_write_mask(intr) << first;
      }
   }
   for (unsigned s = 0; s < VARYING_SLOT_MAX; s++) {
      slots[s].offset = stride;
      stride += 4 * util_last_bit(slots[s].mask);
   }
   return stride;
}

static bool
loonggpu_strip_xfb_layout(const nir_xfb_info *xfb, const struct loonggpu_strip_slot *slots,
                          struct loonggpu_xfb_layout *layout)
{
   layout->buffers_written = xfb->buffers_written;
   for (unsigned b = 0; b < ARRAY_SIZE(layout->stride); b++)
      layout->stride[b] = xfb->buffers[b].stride;
   for (unsigned i = 0; i < xfb->output_count; i++) {
      const nir_xfb_output_info *out = &xfb->outputs[i];
      if (out->data_is_16bit || out->location >= VARYING_SLOT_MAX ||
          xfb->buffer_to_stream[out->buffer])
         return false;
      const struct loonggpu_strip_slot *slot = &slots[out->location];
      u_foreach_bit(c, out->component_mask & slot->mask) {
         unsigned offset = out->offset + 4 * (c - out->component_offset);
         if (layout->count == ARRAY_SIZE(layout->components) ||
             offset + 4 > layout->stride[out->buffer])
            return false;
         unsigned n = layout->count++;
         layout->components[n].source_word = slot->offset / 4 + c;
         layout->components[n].buffer = out->buffer;
         layout->components[n].offset = offset;
      }
   }
   return true;
}

static void
loonggpu_capture_strip(nir_shader *gs, const struct loonggpu_strip_slot *slots,
                             unsigned stride)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(gs);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *handle = nir_imm_int(&b, LCO_ABI_LAYER_RECORD_HANDLE);
   nir_def *last_primitive = nir_channel(&b, loonggpu_layer_record_params(&b), 0);
   nir_def *primitive = nir_umin(&b, nir_load_primitive_id(&b), last_primitive);
   nir_def *block_id = primitive;
   if (gs->info.gs.invocations > 1)
      block_id = nir_iadd(&b, nir_imul_imm(&b, primitive, gs->info.gs.invocations), nir_load_invocation_id(&b));
   nir_variable *cursor = nir_local_variable_create(impl, glsl_uint_type(), "strip_cursor");
   nir_variable *length = nir_local_variable_create(impl, glsl_uint_type(), "strip_length");
   nir_def *base = nir_imul_imm(&b, block_id, stride * gs->info.gs.vertices_out);
   nir_def *last = nir_iadd_imm(&b, base, stride * (gs->info.gs.vertices_out - 1));
   nir_store_var(&b, cursor, base, 1);
   nir_store_var(&b, length, nir_imm_int(&b, 0), 1);
   nir_variable *values[VARYING_SLOT_MAX] = {0};
   for (unsigned s = 0; s < VARYING_SLOT_MAX; s++)
      if (slots[s].mask)
         values[s] = nir_local_variable_create(impl, glsl_uvec4_type(), "strip_vertex");

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         b.cursor = nir_before_instr(instr);
         if (intr->intrinsic == nir_intrinsic_store_output) {
            unsigned slot = loonggpu_strip_store_slot(intr);
            unsigned first = nir_intrinsic_component(intr);
            nir_def *value = nir_undef(&b, 4, 32);
            u_foreach_bit(c, nir_intrinsic_write_mask(intr))
               value = nir_vector_insert_imm(&b, value, nir_channel(&b, intr->src[0].ssa, c), first + c);
            nir_store_var(&b, values[slot], value, nir_intrinsic_write_mask(intr) << first);
         } else if (intr->intrinsic == nir_intrinsic_emit_vertex) {
            nir_def *addr = nir_umin(&b, nir_load_var(&b, cursor), last);
            nir_def *run = nir_iadd_imm(&b, nir_load_var(&b, length), 1);
            nir_store_ssbo(&b, run, handle, addr, .align_mul = 4);
            for (unsigned s = 0; s < VARYING_SLOT_MAX; s++)
               if (values[s])
                  nir_store_ssbo(&b, nir_load_var(&b, values[s]), handle,
                                 nir_iadd_imm(&b, addr, slots[s].offset), .write_mask = slots[s].mask, .align_mul = 4);
            nir_store_var(&b, length, run, 1);
            nir_store_var(&b, cursor, nir_iadd_imm(&b, addr, stride), 1);
         } else if (intr->intrinsic == nir_intrinsic_end_primitive) {
            nir_store_var(&b, length, nir_imm_int(&b, 0), 1);
         } else {
            continue;
         }
         nir_instr_remove(instr);
      }
   }
   /* One vertex of a triangle strip leaves no completed primitive. */
   b.cursor = nir_after_impl(impl);
   nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), nir_imm_int(&b, 0), .write_mask = 15,
                    .src_type = nir_type_float32, .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   nir_emit_vertex(&b, 0);
   gs->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   gs->info.gs.vertices_out = 1;
   gs->info.clip_distance_array_size = gs->info.cull_distance_array_size = 0;
   nir_progress(true, impl, nir_metadata_none);
   NIR_PASS(_, gs, nir_lower_vars_to_ssa);
   nir_shader_gather_info(gs, impl);
}

static void
loonggpu_replay_strip(nir_shader *gs, const struct loonggpu_strip_slot *slots,
                            const struct loonggpu_point_polygon_inputs *inputs,
                            unsigned stride, bool last, unsigned list_width, bool outline, bool centered)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(gs);
   nir_cf_list old;
   nir_cf_list_extract(&old, &impl->body);
   nir_cf_delete(&old);
   nir_builder b = nir_builder_at(nir_after_impl(impl));
   nir_def *handle = nir_imm_int(&b, LCO_ABI_LAYER_RECORD_HANDLE);
   nir_def *start = nir_channel(&b, loonggpu_layer_record_params(&b), 0);
   nir_def *index = nir_iadd(&b, start, nir_load_primitive_id(&b));
   nir_def *addr = nir_imul_imm(&b, index, MAX2(list_width, 1) * stride);
   nir_def *run = nir_load_ssbo(&b, 1, 32, handle, addr, .align_mul = 4);
   nir_push_if(&b, nir_uge_imm(&b, run, list_width ? 1 : 3));
   nir_def *odd = nir_ieq_imm(&b, nir_iand_imm(&b, run, 1), 0);
   /* In outline records the two nibbles name the physical depth channels.
    * The fragment interface continues to expose both application values. */
   nir_def *near_channel = outline ? nir_iand_imm(&b, run, 15) : NULL;
   nir_def *far_channel = outline ? nir_iand_imm(&b, nir_ushr_imm(&b, run, 4), 15) : NULL;
   const unsigned width = list_width ? list_width : 3;
   nir_def *vertices[3];
   for (unsigned i = 0; i < width; i++)
      vertices[i] = nir_iadd_imm(&b, addr, ((int)i - (list_width ? 0 : 2)) * (int)stride);
   for (unsigned i = 0; i < width; i++) {
      static const unsigned odd_order[2][3] = {{0, 2, 1}, {1, 0, 2}};
      unsigned other = odd_order[last][i];
      nir_def *point = list_width || i == other ? vertices[i] : nir_bcsel(&b, odd, vertices[other], vertices[i]);
      nir_def *near = NULL, *far = NULL;
      if (outline) {
         nir_def *pos = nir_load_ssbo(&b, 4, 32, handle,
            nir_iadd_imm(&b, point, slots[VARYING_SLOT_POS].offset), .align_mul = 4);
         near = nir_channel(&b, pos, 2);
         far = nir_fmul_imm(&b, nir_fsub(&b, nir_channel(&b, pos, 3), near),
                            uif(LCO_ABI_DEPTH_DISTANCE_SCALE_BITS));
         if (centered)
            near = nir_fadd(&b, near, nir_channel(&b, pos, 3));
         near = nir_fmul_imm(&b, near, uif(LCO_ABI_DEPTH_DISTANCE_SCALE_BITS));
      }
      for (unsigned s = 0; s < VARYING_SLOT_MAX; s++) {
         if (!slots[s].mask)
            continue;
         unsigned flat = inputs ? inputs->flat[s] & slots[s].mask : 0;
         nir_def *base = flat == slots[s].mask ? vertices[last ? 2 : 0] : point;
         unsigned n = util_last_bit(slots[s].mask);
         nir_def *value = nir_load_ssbo(&b, n, 32, handle, nir_iadd_imm(&b, base, slots[s].offset), .align_mul = 4);
         if (flat && flat != slots[s].mask) {
            nir_def *pv = nir_load_ssbo(&b, n, 32, handle,
               nir_iadd_imm(&b, vertices[last ? 2 : 0], slots[s].offset), .align_mul = 4);
            u_foreach_bit(c, flat)
               value = nir_vector_insert_imm(&b, value, nir_channel(&b, pv, c), c);
         }
         nir_io_semantics semantics = slots[s].semantics;
         if (outline && (s == VARYING_SLOT_CLIP_DIST0 || s == VARYING_SLOT_CLIP_DIST1)) {
            nir_def *channels[4];
            for (unsigned c = 0; c < 4; c++) {
               unsigned id = 1 + 4 * (s - VARYING_SLOT_CLIP_DIST0) + c;
               nir_def *user = c < n ? nir_channel(&b, value, c) : nir_imm_float(&b, 0);
               nir_def *distance = nir_bcsel(&b, nir_ieq_imm(&b, far_channel, id), far, user);
               channels[c] = nir_bcsel(&b, nir_ieq_imm(&b, near_channel, id), near, distance);
            }
            nir_io_semantics physical = semantics;
            physical.no_varying = true;
            physical.no_sysval_output = false;
            nir_store_output(&b, nir_vec(&b, channels, 4), nir_imm_int(&b, 0),
                             .write_mask = 15, .io_semantics = physical, .src_type = slots[s].type);
            semantics.no_sysval_output = true;
            semantics.no_varying = false;
         }
         nir_store_output(&b, value, nir_imm_int(&b, 0), .write_mask = slots[s].mask,
                          .io_semantics = semantics, .src_type = slots[s].type);
      }
      nir_emit_vertex(&b, 0);
   }
   nir_end_primitive(&b, 0);
   nir_pop_if(&b, NULL);
   gs->info.gs.input_primitive = MESA_PRIM_POINTS;
   gs->info.gs.vertices_in = gs->info.gs.invocations = 1;
   gs->info.gs.vertices_out = width;
   nir_progress(true, impl, nir_metadata_none);
   nir_shader_gather_info(gs, impl);
}

/* Only the first submission executes the application VS. The instance
 * ordinal stays live on every pass to address that instance's GS records. */
static void
loonggpu_guard_layer_vertex_shader(nir_shader *vs)
{
	nir_function_impl *impl = nir_shader_get_entrypoint(vs);
	nir_cf_list body;
	nir_cf_list_extract(&body, &impl->body);
	nir_builder b = nir_builder_at(nir_after_impl(impl));
	nir_def *params = loonggpu_layer_record_params(&b);
	nir_if *capture = nir_push_if(&b, nir_ieq_imm(&b, nir_channel(&b, params, 3), 0));
	b.cursor = nir_cf_reinsert(&body, b.cursor);
	nir_push_else(&b, capture);
	nir_variable *pos = nir_find_variable_with_location(vs, nir_var_shader_out, VARYING_SLOT_POS);
	if (pos)
		nir_store_var(&b, pos, nir_imm_vec4(&b, 0, 0, 0, 1), 15);
	nir_pop_if(&b, capture);
	nir_variable *instance = nir_create_variable_with_location(
		vs, nir_var_shader_out, VARYING_SLOT_BFC0, glsl_uint_type());
	nir_store_var(&b, instance, nir_load_instance_id(&b), 1);
	nir_shader_gather_info(vs, impl);
	nir_progress(true, impl, nir_metadata_none);
}

/* Capture the inputs actually read by the generated passthrough GS. Using
 * assembled primitive ordinals preserves repeated and sparse vertex indices
 * without sizing a buffer from an application-supplied index value. */
static uint32_t
loonggpu_cache_layer_inputs(nir_shader *gs)
{
	nir_function_impl *impl = nir_shader_get_entrypoint(gs);
	struct util_dynarray loads = UTIL_DYNARRAY_INIT;
	uint32_t stride = 0;
	nir_foreach_block(block, impl) {
		nir_foreach_instr(instr, block) {
			if (instr->type != nir_instr_type_intrinsic)
				continue;
			nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
			if (load->intrinsic != nir_intrinsic_load_per_vertex_input &&
			    load->intrinsic != nir_intrinsic_load_input)
				continue;
			util_dynarray_append(&loads, load);
			stride += ALIGN_POT(load->def.num_components * load->def.bit_size / 8, 16);
		}
	}
	nir_builder b = nir_builder_at(nir_before_impl(impl));
	nir_def *params = loonggpu_layer_record_params(&b);
	nir_def *instance = nir_load_per_vertex_input(&b, 1, 32, nir_imm_int(&b, 0),
		nir_imm_int(&b, 0), .dest_type = nir_type_uint32,
		.io_semantics = {.location = VARYING_SLOT_BFC0, .num_slots = 1});
	nir_def *count = nir_channel(&b, params, 2);
	nir_def *primitive = nir_load_primitive_id(&b);
	/* Constrain both hardware IDs to the retained BO. */
	instance = nir_umin(&b, instance, nir_iadd_imm(&b, nir_channel(&b, params, 1), -1));
	primitive = nir_umin(&b, primitive, nir_iadd_imm(&b, count, -1));
	nir_def *ordinal = nir_iadd(&b, nir_imul(&b, instance, count), primitive);
	nir_def *handle = nir_imm_int(&b, LCO_ABI_LAYER_RECORD_HANDLE);
	nir_def *address = nir_imul_imm(&b, nir_iadd(&b, ordinal, nir_channel(&b, params, 0)), stride);
	nir_def *capture = nir_ieq_imm(&b, nir_channel(&b, params, 3), 0);
	uint32_t offset = 0;
	util_dynarray_foreach(&loads, nir_intrinsic_instr *, entry) {
		nir_intrinsic_instr *load = *entry;
		b.cursor = nir_before_instr(&load->instr);
		nir_def *slot = nir_iadd_imm(&b, address, offset);
		nir_if *branch = nir_push_if(&b, capture);
		nir_instr *input = nir_instr_clone(gs, &load->instr);
		nir_builder_instr_insert(&b, input);
		nir_store_ssbo(&b, nir_instr_def(input), handle, slot, .align_mul = 16);
		nir_push_else(&b, branch);
		nir_def *saved = nir_load_ssbo(&b, load->def.num_components, load->def.bit_size,
		                                 handle, slot, .align_mul = 16);
		nir_pop_if(&b, branch);
		nir_def *value = nir_if_phi(&b, nir_instr_def(input), saved);
		nir_def_replace(&load->def, value);
		offset += ALIGN_POT(load->def.num_components * load->def.bit_size / 8, 16);
	}
	util_dynarray_fini(&loads);
	nir_progress(true, impl, nir_metadata_none);
	return stride;
}

/* Every final-stage invocation reserves its own block. A VS writes one
 * keyed vertex at exit, a GS writes its strip stream at EmitVertex. */
static void
loonggpu_capture_clip_vertices(nir_shader *shader)
{
	nir_function_impl *impl = nir_shader_get_entrypoint(shader);
	nir_builder b = nir_builder_at(nir_before_impl(impl));
	const unsigned planes = shader->info.clip_distance_array_size + shader->info.cull_distance_array_size;
	const bool gs = shader->info.stage == MESA_SHADER_GEOMETRY;
	const unsigned stride = ((gs ? 5 : 6) + planes) * 4;
	const unsigned vertices = gs ? shader->info.gs.vertices_out : 1;
	nir_def *handle = nir_imm_int(&b, LCO_ABI_CLIP_RECORD_HANDLE);
	nir_def *block = nir_buffer_atomic_loonggpu(&b, 32, handle, nir_imm_int(&b, 0),
		nir_imm_int(&b, 1), .atomic_op = nir_atomic_op_iadd);
	nir_def *last = nir_load_ssbo(&b, 1, 32, handle, nir_imm_int(&b, 4), .align_mul = 4);
	block = nir_umin(&b, block, last);
	nir_def *base = nir_iadd_imm(&b, nir_imul_imm(&b, block, vertices * stride), 8);
	nir_variable *cursor = NULL, *marker = NULL;
	if (gs) {
		cursor = nir_local_variable_create(impl, glsl_uint_type(), "clip_cursor");
		marker = nir_local_variable_create(impl, glsl_uint_type(), "clip_strip");
		nir_store_var(&b, cursor, base, 1);
		nir_store_var(&b, marker, nir_imm_int(&b, 2), 1);
	}
	nir_variable *values[12];
	for (unsigned i = 0; i < 4 + planes; i++)
		values[i] = nir_local_variable_create(impl, glsl_float_type(), "clip_component");

	nir_foreach_block(bb, impl) {
		nir_foreach_instr_safe(instr, bb) {
			if (instr->type != nir_instr_type_intrinsic)
				continue;
			nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
			b.cursor = nir_before_instr(instr);
			switch (intr->intrinsic) {
			case nir_intrinsic_store_output: {
				const unsigned loc = nir_intrinsic_io_semantics(intr).location;
				if (loc != VARYING_SLOT_POS && loc != VARYING_SLOT_CLIP_DIST0 &&
				    loc != VARYING_SLOT_CLIP_DIST1)
					break;
				const unsigned component = nir_intrinsic_component(intr);
				const unsigned first = loc == VARYING_SLOT_POS ? 0 : 4 + 4 * (loc - VARYING_SLOT_CLIP_DIST0);
				nir_src offset = intr->src[1];
				u_foreach_bit(c, nir_intrinsic_write_mask(intr)) {
					nir_def *v = nir_channel(&b, intr->src[0].ssa, c);
					for (unsigned j = first + component + c; j < (loc == VARYING_SLOT_POS ? 4 : 4 + planes); j += 4) {
						const unsigned slot = (j - first - component - c) / 4;
						if (nir_src_is_const(offset)) {
							if (nir_src_as_uint(offset) != slot)
								continue;
							nir_store_var(&b, values[j], v, 1);
						} else {
							nir_def *match = nir_ieq_imm(&b, offset.ssa, slot);
							nir_store_var(&b, values[j], nir_bcsel(&b, match, v, nir_load_var(&b, values[j])), 1);
						}
					}
				}
				break;
			}
			case nir_intrinsic_emit_vertex:
			case nir_intrinsic_emit_vertex_with_counter: {
				nir_def *address = nir_load_var(&b, cursor);
				nir_store_ssbo(&b, nir_load_var(&b, marker), handle, address, .align_mul = 4);
				for (unsigned j = 0; j < 4 + planes; j++)
					nir_store_ssbo(&b, nir_load_var(&b, values[j]), handle,
						nir_iadd_imm(&b, address, 4 * (1 + j)), .align_mul = 4);
				nir_store_var(&b, marker, nir_imm_int(&b, 1), 1);
				nir_store_var(&b, cursor, nir_iadd_imm(&b, address, stride), 1);
				break;
			}
			case nir_intrinsic_end_primitive:
			case nir_intrinsic_end_primitive_with_counter:
				nir_store_var(&b, marker, nir_imm_int(&b, 2), 1);
				break;
			default:
				break;
			}
		}
	}
	if (!gs) {
		b.cursor = nir_after_impl(impl);
		nir_store_ssbo(&b, nir_load_instance_id(&b), handle, base, .align_mul = 4);
		nir_store_ssbo(&b, nir_load_vertex_id(&b), handle, nir_iadd_imm(&b, base, 4), .align_mul = 4);
		for (unsigned j = 0; j < 4 + planes; j++)
			nir_store_ssbo(&b, nir_load_var(&b, values[j]), handle,
			               nir_iadd_imm(&b, base, 4 * (2 + j)), .align_mul = 4);
	}
	nir_progress(true, impl, nir_metadata_control_flow);
	NIR_PASS(_, shader, nir_lower_vars_to_ssa);
	nir_shader_gather_info(shader, impl);
}

/* Shared link work belongs to the pipeline. Attribute each backend pass
 * and its variants only to the application stage that supplies its NIR. */
static int64_t
stage_compile_start(const struct loonggpu_graphics_stage *stage)
{
	return stage && stage->compile_duration ? os_time_get_nano() : 0;
}

static void
stage_compile_finish(const struct loonggpu_graphics_stage *stage, int64_t start)
{
	if (stage && stage->compile_duration)
		*stage->compile_duration += os_time_get_nano() - start;
}

struct loonggpu_compile_result
loonggpu_shader_link_compile(const struct loonggpu_graphics_stage *vertex,
                             const struct loonggpu_graphics_stage *fragment,
                             const struct loonggpu_graphics_stage *geometry,
			     const VkFormat *color_formats,
			     uint32_t color_count,
                             const VkPipelineMultisampleStateCreateInfo *multisample,
			     bool rasterizer_discard,
			     bool depth_clip_enable,
			     bool force_depth_coverage,
			     bool reads_sample_mask,
			     enum loonggpu_depth_query_mode depth_query,
                             enum mesa_prim topology,
                             bool robust_buffer_access,
                             bool robust_image_access,
                             const struct loonggpu_shader_layout *layout,
                             const uint32_t *vertex_divisors, unsigned vertex_attribute_count,
                             uint32_t vertex_zero_stride_mask,
			     struct loonggpu_shader_binary *vs_out,
			     struct loonggpu_shader_binary *fs_out,
			     struct loonggpu_shader_binary *gs_out,
			     struct loonggpu_shader_binary *query_fs_out,
                             struct loonggpu_shader_binary *sample_fs_out,
                             struct loonggpu_shader_binary *query_vs_out,
                             struct loonggpu_shader_binary *counted_fs_out,
                             struct loonggpu_shader_binary *clip_out,
                             struct loonggpu_shader_binary *strip_stages,
                             struct loonggpu_shader_binary *outline_fs_out,
                             struct loonggpu_xfb_layout *xfb_out)
{
	const bool point_list = topology == MESA_PRIM_POINTS;
	nir_shader *vs, *fs = NULL, *gs = NULL, *point_capture = NULL;
	uint32_t layer = 0;
	bool constant_layer = false;
	unsigned point_capture_vertices = 0, strip_stride = 0, strip_vertices = 0;
	nir_shader *strip_capture = NULL;
	uint16_t api_gs_invocations = 0;
	struct lco_compile_options options = loonggpu_graphics_options();
	options.frontend.vertex_packed_formats = vertex->vertex_packed_formats;
	options.frontend.vertex_instance_divisors = vertex_divisors;
	options.frontend.vertex_attribute_count = vertex_attribute_count;
	options.frontend.vertex_fetch_zero_mask = vertex_zero_stride_mask;
	options.frontend.dynamic_vertex_stride = vertex->dynamic_vertex_stride;
	options.pipeline.depth_plane_clip = depth_clip_enable && !rasterizer_discard;
	options.pipeline.negative_one_to_one = vertex->negative_one_to_one;
	options.pipeline.geometry_pipeline = geometry != NULL;
	options.pipeline.robust_ubo_access = robust_buffer_access;
	options.pipeline.robust_ssbo_access = robust_buffer_access;
	options.pipeline.robust_vertex_access = robust_buffer_access;
	*vs_out = *fs_out = (struct loonggpu_shader_binary){0};
	if (gs_out)
		*gs_out = (struct loonggpu_shader_binary){0};
	if (clip_out)
		*clip_out = (struct loonggpu_shader_binary){0};
	if (xfb_out)
		*xfb_out = (struct loonggpu_xfb_layout){0};
	if (strip_stages)
		memset(strip_stages, 0, 2 * sizeof(*strip_stages));
	if (counted_fs_out)
		memset(counted_fs_out, 0, LOONGGPU_FS_VARIANT_COUNT * sizeof(*counted_fs_out));
	if (sample_fs_out)
		*sample_fs_out = (struct loonggpu_shader_binary){0};
	if (query_vs_out)
		*query_vs_out = (struct loonggpu_shader_binary){0};
	if (query_fs_out)
		*query_fs_out = (struct loonggpu_shader_binary){0};
	struct loonggpu_compile_result result = {
		.status = LCO_ERROR_INVALID_IR, .reason = LCO_FAILURE_INVALID_IR,
		.completed_stage = LCO_COMPILE_STAGE_PREPARE_NIR, .shader_stage = MESA_SHADER_VERTEX,
	};

	vs = loonggpu_spirv_to_nir_stage(vertex, MESA_SHADER_VERTEX, layout, NULL);
	if (!vs)
		goto out;
	if (geometry) {
		result.shader_stage = MESA_SHADER_GEOMETRY;
		gs = loonggpu_spirv_to_nir_stage(geometry, MESA_SHADER_GEOMETRY, layout, vs);
		if (!gs)
			goto out;
		api_gs_invocations = gs->info.gs.invocations;
	}
	result.shader_stage = MESA_SHADER_FRAGMENT;
	if (fragment && fragment->spirv) {
		fs = loonggpu_spirv_to_nir_stage(fragment, MESA_SHADER_FRAGMENT, layout, gs ? gs : vs);
	} else {
		nir_builder builder = nir_builder_init_simple_shader(
			MESA_SHADER_FRAGMENT, lco_get_nir_options(MESA_SHADER_FRAGMENT),
			"LoongGPU empty fragment stage");
		fs = builder.shader;
	}
	if (!fs)
		goto out;
	if (robust_image_access) {
		loonggpu_shader_lower_robust_images(vs);
		loonggpu_shader_lower_robust_images(fs);
		if (gs)
			loonggpu_shader_lower_robust_images(gs);
	}
	const bool implicit_id = !gs && gs_out && !rasterizer_discard &&
		nir_find_variable_with_location(fs, nir_var_system_value, SYSTEM_VALUE_PRIMITIVE_ID);
	const bool vertex_layer = !gs && gs_out && !rasterizer_discard &&
		(vs->info.outputs_written & VARYING_BIT_LAYER);
	/* Determine flat inputs from the consumer's lowered IO before choosing
	 * the producer. Arrays and matrices can span several locations. */
	result.shader_stage = MESA_SHADER_FRAGMENT;
	if (!lco_preprocess_vulkan_nir(fs, layout && layout->sampler_minmax))
		goto out;
	if (nir_lower_io_indirect_loads(fs, nir_var_shader_in, false)) {
		NIR_PASS(_, fs, nir_lower_indirect_derefs_to_if_else_trees,
			 nir_var_function_temp, UINT32_MAX);
		NIR_PASS(_, fs, nir_lower_vars_to_ssa);
		NIR_PASS(_, fs, nir_opt_dce);
	}
	struct loonggpu_point_polygon_inputs point_inputs = {0};
	const bool triangle = topology == MESA_PRIM_TRIANGLES || topology == MESA_PRIM_TRIANGLE_STRIP ||
	                      topology == MESA_PRIM_TRIANGLE_FAN || topology == MESA_PRIM_TRIANGLES_ADJACENCY ||
	                      topology == MESA_PRIM_TRIANGLE_STRIP_ADJACENCY;
	const bool output_triangles = gs ? gs->info.gs.output_primitive == MESA_PRIM_TRIANGLE_STRIP : triangle;
	const bool mixed_points = gs_out && output_triangles &&
	                          !rasterizer_discard && fragment &&
	                       fragment->point_polygons && loonggpu_point_polygon_inputs(fs, &point_inputs);
	bool broadcast = !gs && mixed_points;
	nir_shader *last_stage = gs ? gs : vs;
	if (last_stage->info.has_transform_feedback_varyings) {
		nir_shader_gather_xfb_info(last_stage);
		if (last_stage->xfb_info && !last_stage->xfb_info->output_count) {
			ralloc_free(last_stage->xfb_info);
			last_stage->xfb_info = NULL;
		}
	}
	const nir_xfb_info *xfb = last_stage->xfb_info;
	const bool capture_xfb = xfb_out && strip_stages && gs_out && xfb && xfb->output_count;
	const bool line = gs ? gs->info.gs.output_primitive == MESA_PRIM_LINE_STRIP :
	   topology == MESA_PRIM_LINES || topology == MESA_PRIM_LINE_STRIP ||
	   topology == MESA_PRIM_LINES_ADJACENCY || topology == MESA_PRIM_LINE_STRIP_ADJACENCY;
	const unsigned distance_count = last_stage->info.clip_distance_array_size +
	                                last_stage->info.cull_distance_array_size;
	const bool capture_supported = strip_stages && gs_out && fragment && !rasterizer_discard &&
	   distance_count <= 8 &&
	   !last_stage->xfb_info && !last_stage->info.has_transform_feedback_varyings;
	const bool point_replay = capture_supported && output_triangles && fragment->point_polygons;
	bool full_clip = capture_supported && depth_clip_enable && (line || output_triangles) && distance_count >= 7;
	/* With no position output the GS can still have side effects, but
	 * there is no defined polygon depth to adjust. */
	const bool need_bias = output_triangles && fragment && fragment->primitive_depth_bias &&
	                       (last_stage->info.outputs_written & VARYING_BIT_POS);
	const bool bias_replay = capture_supported && need_bias;
	/* A strip can contribute several depths at one sample. Save the
	 * producer's stream once, then test each assembled primitive in order. */
	const bool signed_replay = capture_supported && fragment->signed_depth &&
	   (last_stage->info.outputs_written & VARYING_BIT_POS);
	const bool replay = point_replay || bias_replay || signed_replay || capture_xfb;
	if (point_list || replay || full_clip)
		NIR_PASS(_, vs, nir_shader_intrinsics_pass, loonggpu_lower_split_instance_index,
		         nir_metadata_control_flow, NULL);
	/* The passthrough builder consumes the VS interface before IO lowering. */
	nir_shader *interface = implicit_id || vertex_layer || broadcast || ((replay || full_clip) && !gs) ? nir_shader_clone(vs, vs) : NULL;
	bool point_center_clip = false;
	if (!gs && !implicit_id && point_list && !rasterizer_discard && !capture_xfb)
		point_center_clip = loonggpu_clip_points(vs, depth_clip_enable, vertex->negative_one_to_one);
	result.shader_stage = MESA_SHADER_VERTEX;
	if (!lco_preprocess_vulkan_nir(vs, layout && layout->sampler_minmax))
		goto out;
	if (vertex_layer && !vs->info.has_transform_feedback_varyings)
		constant_layer = loonggpu_lower_constant_layer(vs, &layer);
	const bool dynamic_layer = vertex_layer && !constant_layer;
	if (dynamic_layer)
		loonggpu_route_vertex_layer(vs, interface);
	if (full_clip && !gs)
		full_clip = util_bitcount(lco_reusable_depth_planes(nir_shader_get_entrypoint(vs), distance_count)) < distance_count - 6;
	if (implicit_id || dynamic_layer || broadcast || ((replay || full_clip) && !gs)) {
		gs = nir_create_passthrough_gs(lco_get_nir_options(MESA_SHADER_GEOMETRY),
		                              interface, topology, topology, false, false, implicit_id);
		if (implicit_id) {
			nir_variable *id = nir_find_variable_with_location(gs, nir_var_shader_in,
			                                                  VARYING_SLOT_PRIMITIVE_ID);
			id->data.mode = nir_var_system_value;
			id->data.location = SYSTEM_VALUE_PRIMITIVE_ID;
			nir_fixup_deref_modes(gs);
		}
		if (dynamic_layer)
			loonggpu_route_primitive_layer(gs, topology);
		gs->info.clip_distance_array_size = vs->info.clip_distance_array_size;
		gs->info.cull_distance_array_size = vs->info.cull_distance_array_size;
		options.pipeline.geometry_pipeline = true;
	}
	if (gs) {
		if (gs->info.gs.output_primitive == MESA_PRIM_POINTS && !rasterizer_discard && !capture_xfb)
			point_center_clip = loonggpu_clip_points(gs, depth_clip_enable, vertex->negative_one_to_one);
		result.shader_stage = MESA_SHADER_GEOMETRY;
		if (!lco_preprocess_vulkan_nir(gs, layout && layout->sampler_minmax))
			goto out;
		if (!(gs->info.outputs_written & VARYING_BIT_POS) &&
		    nir_shader_intrinsics_pass(gs, loonggpu_store_undefined_gs_position, nir_metadata_control_flow, NULL))
			gs->info.outputs_written |= VARYING_BIT_POS;
		if (broadcast) {
			point_inputs.provoking = fragment->provoking_vertex_last ?
			   (gs->info.gs.vertices_in == 6 ? 4 : 2) : 0;
			nir_shader_intrinsics_pass(gs, loonggpu_broadcast_flat_input, nir_metadata_control_flow, &point_inputs);
			NIR_PASS(_, gs, nir_opt_cse);
			NIR_PASS(_, gs, nir_opt_dce);
		}
		if (geometry && rasterizer_discard && (gs->info.outputs_written & VARYING_BIT_LAYER))
			loonggpu_remove_layer_stores(gs);
		else if (geometry)
			constant_layer = loonggpu_lower_constant_layer(gs, &layer);
		else if (constant_layer) {
			loonggpu_remove_layer_stores(gs);
			NIR_PASS(_, gs, nir_opt_dce);
		}
	}

	/*
	 * The fragment export format belongs to the attachment, not to the shader,
	 * and the shader is compiled before any attachment is known - so it is
	 * passed in here.  Without it a 32-bit float target received half-float
	 * exports and held the RGBA16F bit pattern, and a one-channel target was
	 * written as four channels.
	 */
	VkFormat fallback_color = VK_FORMAT_UNDEFINED;
	for (uint32_t i = 0; i < color_count; i++) {
		if (color_formats[i] != VK_FORMAT_UNDEFINED) {
			fallback_color = color_formats[i];
			break;
		}
	}
	for (uint32_t i = 0; i < color_count && i < LCO_FRAGMENT_OUTPUTS; i++) {
		uint8_t export_format = 0, channels = 0;
		const bool unused = color_formats[i] == VK_FORMAT_UNDEFINED;
		const VkFormat format = unused ? fallback_color : color_formats[i];

		if (format == VK_FORMAT_UNDEFINED ||
		    !loonggpu_format_fragment_export(format, &export_format, &channels))
			continue;
		options.pipeline.fragment_export_formats[i] = export_format;
		options.pipeline.fragment_export_channels[i] = channels;
		/* Retain source alpha for blending, including targets without an
		 * alpha channel. RG32F and R11G11B10F blend G and B in reverse order. */
		if (fragment && (fragment->blend_float_targets & BITFIELD_BIT(i))) {
			options.pipeline.fragment_export_channels[i] = 4;
			if (format == VK_FORMAT_R32G32_SFLOAT ||
			    format == VK_FORMAT_B10G11R11_UFLOAT_PACK32)
				options.pipeline.fragment_export_swap_green_blue |= BITFIELD_BIT(i);
		}
		if (fragment && (fragment->logic_float_targets & BITFIELD_BIT(i))) {
			unsigned aux = color_count + util_bitcount(fragment->logic_float_targets & BITFIELD_MASK(i));
			options.pipeline.fragment_export_formats[aux] = export_format;
			options.pipeline.fragment_export_channels[aux] = channels;
			if (loonggpu_format_swaps_export_green_blue(format))
				options.pipeline.fragment_export_swap_green_blue |= BITFIELD_BIT(aux);
		}
		/* The sink reserves a slot for each masked fallback surface. */
		if (unused)
			options.pipeline.fragment_export_untyped |= BITFIELD_BIT(i);
		if (loonggpu_format_swaps_export_green_blue(format))
			options.pipeline.fragment_export_swap_green_blue |= BITFIELD_BIT(i);
	}

	result.shader_stage = MESA_SHADER_FRAGMENT;
	/* The SIO stream must match the framebuffer. Preserve location zero for
	 * coverage even when there are no color attachments. Private blend
	 * exports are added below. */
	const uint32_t color_slots = MAX2(color_count, 1);
	uint64_t unused_colors = BITFIELD64_RANGE(FRAG_RESULT_DATA0 + color_slots,
						  MAX_DRAW_BUFFERS - color_slots);
	if (nir_shader_intrinsics_pass(fs, loonggpu_drop_unbound_color_outputs,
				       nir_metadata_control_flow, &unused_colors))
		fs->info.outputs_written &= ~unused_colors;
	if (fs->info.fs.early_fragment_tests &&
	    nir_shader_intrinsics_pass(fs, loonggpu_drop_early_depth_export,
	                              nir_metadata_control_flow, NULL))
		fs->info.outputs_written &= ~BITFIELD64_BIT(FRAG_RESULT_DEPTH);
	const bool four_samples = multisample &&
		multisample->rasterizationSamples == VK_SAMPLE_COUNT_4_BIT;
	const bool sample_shading = four_samples &&
		(fs->info.fs.uses_sample_shading ||
		 (multisample->sampleShadingEnable && multisample->minSampleShading > 0.0f));
	const bool replay_sample_inputs = sample_shading && sample_fs_out && loonggpu_sample_pass_inputs(fs);
	if (!four_samples) {
		const nir_lower_single_sampled_options single_sampled = { 0 };
		NIR_PASS(_, fs, nir_lower_single_sampled, &single_sampled);
	}
	/* Lowering expands matrix columns and array accesses into slots, and
	 * can pad unwritten struct members with stores. Remove that padding
	 * before the linker assigns physical slots to the remaining IO.
	 */
	loonggpu_drop_unwritten_outputs(vs);
	struct lco_varying_masks fs_masks;
	loonggpu_link_varyings(gs ? gs : vs, fs, &options, &fs_masks);
	struct loonggpu_clip_layout clip_layout = {0};
	if (full_clip)
		full_clip = util_bitcount(lco_reusable_depth_planes(nir_shader_get_entrypoint(gs), distance_count)) < distance_count - 6;
	if (replay || full_clip) {
		struct loonggpu_strip_slot slots[VARYING_SLOT_MAX] = {0};
		strip_stride = loonggpu_strip_layout(gs, slots);
		const unsigned first_mask = BITFIELD_MASK(MIN2(distance_count, 4));
		const unsigned second_mask = BITFIELD_MASK(distance_count > 4 ? distance_count - 4 : 0);
		if (strip_stride && distance_count <= 8 && ((capture_xfb && rasterizer_discard) || slots[VARYING_SLOT_POS].mask == 15) &&
		    (slots[VARYING_SLOT_CLIP_DIST0].mask & first_mask) == first_mask &&
		    (slots[VARYING_SLOT_CLIP_DIST1].mask & second_mask) == second_mask) {
			if (capture_xfb && !loonggpu_strip_xfb_layout(xfb, slots, xfb_out))
				goto out;
			clip_layout.outline_depth = full_clip && output_triangles && fragment && !fragment->fill_triangles;
			clip_layout.clip_count = gs->info.clip_distance_array_size;
			clip_layout.vertices = mesa_vertices_per_prim(gs->info.gs.output_primitive);
			clip_layout.position = slots[VARYING_SLOT_POS].mask ? slots[VARYING_SLOT_POS].offset / 4 : 0;
			for (unsigned i = 0; i < distance_count; i++)
				clip_layout.distances[i] = slots[VARYING_SLOT_CLIP_DIST0 + i / 4].offset / 4 + i % 4;
			struct loonggpu_point_polygon_inputs inputs = {0};
			loonggpu_point_polygon_inputs(fs, &inputs);
			for (unsigned s = 0; s < VARYING_SLOT_MAX; s++) {
				clip_layout.offsets[s] = slots[s].offset / 4;
				clip_layout.flat[s] = inputs.flat[s];
				clip_layout.linear[s] = inputs.linear[s];
			}
			/* Layer is primitive metadata. Keep it in the capture for the
			 * queue to select the attachment slice of each clipped fan. */
			clip_layout.flat[VARYING_SLOT_LAYER] = slots[VARYING_SLOT_LAYER].mask;
			strip_vertices = gs->info.gs.vertices_out;
			strip_capture = nir_shader_clone(gs, gs);
			if (!strip_capture) {
				result.status = LCO_ERROR_OUT_OF_MEMORY;
				goto out;
			}
			loonggpu_capture_strip(strip_capture, slots, strip_stride);
			slots[VARYING_SLOT_LAYER].mask = 0;
			/* The host emits independent primitives with flat components
			 * already copied from the original provoking vertex. */
			loonggpu_replay_strip(gs, slots, NULL, strip_stride, false, clip_layout.vertices,
			                     clip_layout.outline_depth, vertex->negative_one_to_one);
			broadcast |= fragment->point_polygons;
		} else {
			if (capture_xfb)
				goto out;
			strip_stride = 0;
		}
	}
	/* A triangle with a non-native bias needs its window-depth plane. */
	if (need_bias && !clip_layout.position) {
		result.shader_stage = MESA_SHADER_GEOMETRY;
		result.status = LCO_ERROR_UNSUPPORTED;
		result.reason = LCO_FAILURE_UNSUPPORTED;
		goto out;
	}
	if (geometry && mixed_points && !clip_layout.position) {
		unsigned varyings = util_bitcount64(options.frontend.producer_varying_slots |
		                                    options.frontend.consumer_varying_slots);
		bool conditional = false;
		unsigned vertices;
		for (;;) {
			nir_loop *divergent = NULL;
			vertices = loonggpu_point_strip_vertices(gs, varyings, &conditional, &divergent);
			if (!vertices || !divergent)
				break;
			if (!loonggpu_uniformize_strip_loop(divergent)) {
				vertices = 0;
				break;
			}
		}
		if (vertices) {
			/* Capture each original vertex once, including cuts and incomplete
			 * runs. Rasterize the expanded triangles in both variants. */
			if (clip_out) {
				point_capture = nir_shader_clone(gs, gs);
				if (!point_capture) {
					result.status = LCO_ERROR_OUT_OF_MEMORY;
					goto out;
				}
				point_capture_vertices = gs->info.gs.vertices_out;
				loonggpu_capture_clip_vertices(point_capture);
				loonggpu_expand_point_strip(point_capture, &point_inputs, fragment->provoking_vertex_last, vertices, conditional);
			}
			loonggpu_expand_point_strip(gs, &point_inputs, fragment->provoking_vertex_last, vertices, conditional);
			broadcast = true;
		} else {
			struct loonggpu_strip_slot slots[VARYING_SLOT_MAX] = {0};
			if (strip_stages && gs->info.gs.vertices_out >= 3)
				strip_stride = loonggpu_strip_layout(gs, slots);
			if (strip_stride) {
				strip_vertices = gs->info.gs.vertices_out;
				strip_capture = nir_shader_clone(gs, gs);
				if (!strip_capture) {
					result.status = LCO_ERROR_OUT_OF_MEMORY;
					goto out;
				}
				loonggpu_capture_strip(strip_capture, slots, strip_stride);
				loonggpu_replay_strip(gs, slots, &point_inputs, strip_stride, fragment->provoking_vertex_last, 0, false, false);
				broadcast = true;
			} else {
				broadcast = loonggpu_strip_has_invariant_flat_outputs(gs, &point_inputs);
			}
		}
	}
	const bool capture_vertices = dynamic_layer && vs->info.writes_memory && !strip_capture;
	uint32_t record_bytes = 0;
	if (capture_vertices) {
		nir_shader *guarded = nir_shader_clone(NULL, interface);
		ralloc_free(vs);
		vs = guarded;
		loonggpu_guard_layer_vertex_shader(vs);
		if (!lco_preprocess_vulkan_nir(vs, layout && layout->sampler_minmax))
			goto out;
		record_bytes = loonggpu_cache_layer_inputs(gs);
	}

	const bool clip_linear = (line || output_triangles) && !rasterizer_discard;
	if (!loonggpu_lower_sample_inputs(gs ? gs : vs, fs, &options, four_samples, clip_linear))
		goto out;
	if (sample_shading)
		nir_shader_intrinsics_pass(fs, loonggpu_lower_sample_position,
					   nir_metadata_control_flow, NULL);
	const bool point_output =
		gs ? gs->info.gs.output_primitive == MESA_PRIM_POINTS : point_list;
	if (point_center_clip)
		options.pipeline.depth_plane_clip = false;
	if (point_output && !rasterizer_discard) {
		options.pipeline.point_size_min = 1.0f;
		options.pipeline.point_size_max = LOONGGPU_MAX_POINT_SIZE;
	}
	if (!gs && point_list && !rasterizer_discard) {
		if (loonggpu_has_unit_raster_point_size(vs))
			lco_drop_unobservable_vertex_point_size(vs);
	} else if (!gs) {
		/* Vulkan permits unit-size rasterization of polygon-mode points. */
		lco_drop_unobservable_vertex_point_size(vs);
	}

	/* The single-sample depth ALWAYS path can write uncovered pixels at
	 * a primitive edge. An explicit full mask makes it use FS coverage.
	 * Preserve a shader-supplied mask and let LCO apply pipeline masks. */
	if (force_depth_coverage &&
	    !(fs->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK))) {
		nir_function_impl *impl = nir_shader_get_entrypoint(fs);
		nir_builder b = nir_builder_at(nir_after_impl(impl));
		nir_store_output(&b, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
				 .write_mask = 1, .src_type = nir_type_int32,
				 .io_semantics = {.location = FRAG_RESULT_SAMPLE_MASK,
						  .num_slots = 1});
		fs->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK);
		nir_progress(true, impl, nir_metadata_control_flow);
	}
	/* Size the SIO1 stream for the bound color targets. With depth or
	 * stencil alone, unbound color outputs only supply alpha-to-coverage. */
	options.pipeline.null_fragment_export = !fs->info.outputs_written || fallback_color == VK_FORMAT_UNDEFINED;
	const bool alpha_to_coverage = multisample && multisample->alphaToCoverageEnable &&
				       loonggpu_fragment_writes_alpha(fs);
	enum lco_fragment_alpha_format alpha_format = LCO_FRAGMENT_ALPHA_UNCHANGED;
	if (alpha_to_coverage && color_count) {
		switch (color_formats[0]) {
		case VK_FORMAT_R4G4B4A4_UNORM_PACK16:
		case VK_FORMAT_B4G4R4A4_UNORM_PACK16:
		case VK_FORMAT_A4R4G4B4_UNORM_PACK16:
		case VK_FORMAT_A4B4G4R4_UNORM_PACK16:
			alpha_format = LCO_FRAGMENT_ALPHA_UNORM4;
			break;
		default:
			break;
		}
	}
	struct loonggpu_color_outputs outputs = {
		.formats = color_formats,
		.count = color_count,
		.defer_first_alpha = alpha_format != LCO_FRAGMENT_ALPHA_UNCHANGED,
		.alpha_to_one = multisample && multisample->alphaToOneEnable,
		.logic_float_targets = fragment ? fragment->logic_float_targets : 0,
	};
	const bool round_blend_alpha = fragment && (fragment->a2_src_factor || fragment->dynamic_a2_factors) &&
	                               loonggpu_fragment_writes_alpha(fs);
	if (round_blend_alpha) {
		nir_shader_intrinsics_pass(fs, loonggpu_round_blend_alpha, nir_metadata_control_flow, (void *)fragment);
		fs->info.fs.color_is_dual_source = true;
	}
	if (outputs.logic_float_targets)
		nir_shader_intrinsics_pass(fs, loonggpu_export_logic_float, nir_metadata_control_flow, &outputs);
	nir_shader_intrinsics_pass(fs, loonggpu_quantize_expanded_color,
				   nir_metadata_control_flow, &outputs);

	if (!gs && multisample && multisample->rasterizationSamples == VK_SAMPLE_COUNT_4_BIT &&
	    !rasterizer_discard) {
		loonggpu_fold_msaa_frag_coord_w(vs, fs);
		const uint64_t generic_slots = BITFIELD64_RANGE(VARYING_SLOT_VAR0, MAX_VARYING);
		const uint64_t used = vs->info.outputs_written | fs->info.inputs_read |
				      options.frontend.varying_masks.smooth |
				      options.frontend.varying_masks.flat |
				      options.frontend.varying_masks.noperspective;
		const uint64_t available = generic_slots & ~used;
		/* Combining the linear and perspective windows can lose a
		 * whole sample at 4x. Keep the existing input route there. */
		if (!multisample->sampleShadingEnable && !fs_masks.noperspective &&
		    available && !(used & ~(generic_slots | VARYING_BIT_POS))) {
			/* Append the new window when the interface already has
			 * varyings, preserving their order where possible. */
			const gl_varying_slot slot = used & generic_slots ?
				util_last_bit64(available) - 1 : VARYING_SLOT_VAR0;
			if (loonggpu_lower_msaa_frag_coord_w(vs, fs, slot)) {
				const uint64_t w = BITFIELD64_BIT(slot);
				options.frontend.use_linked_varying_masks = false;
				options.frontend.varying_masks.smooth |= w;
				options.frontend.producer_varying_slots |= w;
				options.frontend.consumer_varying_slots |= w;
				options.pipeline.reconstructed_frag_coord_w = true;
			}
		}
	}
	if (!(vs->info.outputs_written & VARYING_BIT_POS)) {
		/* A geometry shader can generate positions without reading the VS
		 * position. Feed its input assembler a valid vertex in that case. */
		nir_function_impl *entry = nir_shader_get_entrypoint(vs);
		nir_builder b = nir_builder_at(nir_before_impl(entry));
		nir_store_output(&b, nir_imm_vec4(&b, gs ? 0 : 2, 0, 0, 1), nir_imm_int(&b, 0),
		                 .write_mask = 0xf, .src_type = nir_type_float32,
		                 .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
		vs->info.outputs_written |= VARYING_BIT_POS;
		nir_progress(true, entry, nir_metadata_control_flow);
	}
	loonggpu_vertex_export_order(vs);

	int64_t stage_start = stage_compile_start(vertex);
	struct lco_compile_options vertex_options = options;
	if (gs) {
		struct lco_varying_masks vertex_masks = {0};
		lco_varying_io_mask(vs, &vertex_masks);
		vertex_options.frontend.varying_masks = vertex_masks;
		vertex_options.frontend.producer_varying_slots =
			vertex_masks.smooth | vertex_masks.flat | vertex_masks.noperspective;
		vertex_options.frontend.consumer_varying_slots_valid = false;
		vertex_options.frontend.use_linked_varying_masks = false;
	}
	result = loonggpu_compile_nir(vs, &vertex_options, vs_out);
	if (result.status != LCO_SUCCESS)
		goto out;
	if (query_vs_out) {
		vertex_options.pipeline.count_vertex_invocations = true;
		result = loonggpu_compile_nir(vs, &vertex_options, query_vs_out);
		if (result.status != LCO_SUCCESS)
			goto out;
	}
	stage_compile_finish(vertex, stage_start);
	struct lco_compile_options geometry_options = options;
	if (gs) {
		stage_start = stage_compile_start(geometry);
		geometry_options.frontend.gs_layer_replay =
			!rasterizer_discard && (gs->info.outputs_written & VARYING_BIT_LAYER);
		/* Every replay runs the pre-rasterization stages again. */
		if (geometry_options.frontend.gs_layer_replay &&
		    !strip_capture && !capture_vertices && (vs->info.writes_memory || gs->info.writes_memory)) {
			result = (struct loonggpu_compile_result) {
				.status = LCO_ERROR_UNSUPPORTED,
				.reason = LCO_FAILURE_UNSUPPORTED,
				.completed_stage = LCO_COMPILE_STAGE_PREPARE_NIR,
				.shader_stage = MESA_SHADER_GEOMETRY,
			};
			if (getenv("LOONGGPU_DEBUG"))
				fprintf(stderr, "loonggpu: layer replay would repeat pre-rasterization memory writes\n");
			goto out;
		}
		geometry_options.frontend.producer_varying_slots = vs_out->info.varying_outputs.slots;
		geometry_options.abi.producer_clip_count = vs->info.clip_distance_array_size;
		geometry_options.abi.producer_distance_payload =
			vs->info.clip_distance_array_size + vs->info.cull_distance_array_size;
		geometry_options.abi.producer_distance_valid = true;
		geometry_options.abi.producer_writes_point_size = vs_out->info.writes_point_size;
		geometry_options.abi.producer_writes_position_misc =
			vs_out->info.writes_point_size || vs_out->info.writes_edge_flag;
		if (strip_capture) {
			struct lco_compile_options save_options = geometry_options;
			save_options.frontend.gs_layer_replay = false;
			save_options.frontend.gs_disjoint_capture_stores = !geometry;
			save_options.frontend.consumer_varying_slots = 0;
			/* Capture reads the original VS ring even when the GS only
			 * consumes a subset of its distance and generic outputs. */
			save_options.frontend.varying_masks = vertex_options.frontend.varying_masks;
			result = loonggpu_compile_nir(strip_capture, &save_options, &strip_stages[0]);
			if (result.status != LCO_SUCCESS)
				goto out;
			nir_builder replay_vs = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
				lco_get_nir_options(MESA_SHADER_VERTEX), "strip replay");
			nir_store_output(&replay_vs, nir_imm_vec4(&replay_vs, 0, 0, 0, 1), nir_imm_int(&replay_vs, 0),
			                 .write_mask = 15, .src_type = nir_type_float32,
			                 .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
			nir_shader_gather_info(replay_vs.shader, nir_shader_get_entrypoint(replay_vs.shader));
			struct lco_compile_options replay_options = loonggpu_graphics_options();
			replay_options.pipeline.geometry_pipeline = true;
			result = loonggpu_compile_nir(replay_vs.shader, &replay_options, &strip_stages[1]);
			ralloc_free(replay_vs.shader);
			if (result.status != LCO_SUCCESS)
				goto out;
			geometry_options.frontend.producer_varying_slots = 0;
			geometry_options.abi.producer_clip_count = geometry_options.abi.producer_distance_payload = 0;
			geometry_options.abi.producer_writes_point_size = geometry_options.abi.producer_writes_position_misc = false;
		}
		if (clip_layout.position && full_clip)
			geometry_options.pipeline.depth_plane_clip = false;
		geometry_options.pipeline.separate_clip_distances = clip_layout.outline_depth;
		result = loonggpu_compile_nir(gs, &geometry_options, gs_out);
		if (result.status != LCO_SUCCESS)
			goto out;
		gs_out->info.point_center_clip = point_center_clip;
		gs_out->info.layer_record_bytes = record_bytes;
		gs_out->api_gs_invocations = api_gs_invocations;
		gs_out->strip_stride = strip_stride;
		gs_out->strip_vertices = strip_vertices;
		gs_out->clip_layout = clip_layout;
		gs_out->broadcast_flat_outputs = broadcast;
		stage_compile_finish(geometry, stage_start);
	}
	if (clip_out && !rasterizer_discard && !clip_layout.position) {
		stage_start = stage_compile_start(gs ? geometry : vertex);
		nir_shader *producer = gs ? gs : vs;
		unsigned record_vertices = point_capture ? point_capture_vertices :
		                           (gs ? gs->info.gs.vertices_out : 1);
		nir_shader *capture = point_capture ? point_capture : nir_shader_clone(producer, producer);
		if (!capture) {
			result.status = LCO_ERROR_OUT_OF_MEMORY;
			goto out;
		}
		vertex_options.pipeline.count_vertex_invocations = false;
		if (!point_capture)
			loonggpu_capture_clip_vertices(capture);
		result = loonggpu_compile_nir(capture, gs ? &geometry_options : &vertex_options, clip_out);
		if (result.status != LCO_SUCCESS)
			goto out;
		clip_out->info.layer_record_bytes = record_bytes;
		clip_out->info.clip_record_vertices = record_vertices;
		clip_out->info.clip_record_planes = producer->info.clip_distance_array_size;
		clip_out->info.clip_record_cull_planes = producer->info.cull_distance_array_size;
		stage_compile_finish(gs ? geometry : vertex, stage_start);
	}
	if (constant_layer) {
		struct lco_shader_info *producer = gs ? &gs_out->info : &vs_out->info;
		producer->layer_is_constant = true;
		producer->layer_constant = layer;
		/* The command buffer rebases the attachments before rasterization. */
		if (gs) {
			producer->writes_layer = true;
			if (clip_out && clip_out->code) {
				clip_out->info.layer_is_constant = true;
				clip_out->info.layer_constant = layer;
				clip_out->info.writes_layer = true;
			}
		}
	}
	if (multisample && multisample->alphaToOneEnable && color_count &&
	    color_formats[0] != VK_FORMAT_UNDEFINED && !vk_format_is_int(color_formats[0]))
		options.pipeline.alpha_to_one_mask = BITFIELD_BIT(0);
	options.pipeline.alpha_to_coverage = alpha_to_coverage;
	options.pipeline.fragment_alpha_format = alpha_format;
	const bool dual_source_color = fs->info.fs.color_is_dual_source &&
		color_count == 1 && color_formats[0] != VK_FORMAT_UNDEFINED;
	if (dual_source_color) {
		options.pipeline.fragment_export_formats[1] = options.pipeline.fragment_export_formats[0];
		options.pipeline.fragment_export_channels[1] = options.pipeline.fragment_export_channels[0];
		if (options.pipeline.fragment_export_swap_green_blue & BITFIELD_BIT(0))
			options.pipeline.fragment_export_swap_green_blue |= BITFIELD_BIT(1);
	}
	stage_start = stage_compile_start(fragment);
	nir_shader *counted_fs = NULL;
	if (counted_fs_out && fragment && !rasterizer_discard) {
		counted_fs = nir_shader_clone(fs, fs);
		if (!counted_fs) {
			result.status = LCO_ERROR_OUT_OF_MEMORY;
			goto out;
		}
		nir_function_impl *impl = nir_shader_get_entrypoint(counted_fs);
		nir_builder b = nir_builder_at(nir_before_impl(impl));
		/* Descriptor lowering has already run. The counter lives behind a
		 * private buffer descriptor in the fragment constant root. */
		nir_buffer_atomic_loonggpu(&b, 64, nir_imm_int(&b, LCO_ABI_FS_INVOCATIONS_HANDLE),
				nir_imm_int(&b, 0), nir_imm_int64(&b, 1), .atomic_op = nir_atomic_op_iadd);
		counted_fs->info.writes_memory = true;
		nir_progress(true, impl, nir_metadata_control_flow);
		loonggpu_prepare_fragment_mask(counted_fs, multisample, reads_sample_mask);
	}
	loonggpu_prepare_fragment_mask(fs, multisample, reads_sample_mask);
	if (multisample && multisample->rasterizationSamples == VK_SAMPLE_COUNT_4_BIT) {
		uint32_t mask = multisample->pSampleMask ? multisample->pSampleMask[0] : 0xf;
		options.pipeline.multisample = true;
		for (unsigned i = 0; i < 4; i++)
			options.pipeline.sample_mask |= ((mask >> i) & 1) << lco_vulkan_sample_slot(i);
	} else if (multisample && multisample->rasterizationSamples == VK_SAMPLE_COUNT_1_BIT &&
	           multisample->pSampleMask) {
		options.pipeline.single_sample_mask_empty = !(multisample->pSampleMask[0] & 1);
	}
	result = loonggpu_compile_fragment_variant(fs, counted_fs, &options, fs_out,
						       counted_fs_out, LOONGGPU_FS_NORMAL);
	if (result.status != LCO_SUCCESS) {
		free(vs_out->code);
		memset(vs_out, 0, sizeof(*vs_out));
		goto out;
	}
	const bool dual_points = dual_source_color && point_replay && !four_samples;
	const bool late_outputs = fs_out->info.writes_depth || fs_out->info.uses_discard || fs_out->info.exports_coverage;
	const bool outline = output_triangles && fragment && !fragment->fill_triangles &&
	   (fs_out->info.uses_ssbo || fs_out->info.uses_texture) && (four_samples || late_outputs);
	if (outline_fs_out && multisample && (signed_replay || dual_points) && !fs->info.fs.early_fragment_tests &&
	    (outline || (four_samples && late_outputs))) {
		nir_shader *outline_fs = nir_shader_clone(fs, fs);
		nir_shader *counted_outline = counted_fs ? nir_shader_clone(counted_fs, counted_fs) : NULL;
		if (!outline_fs || (counted_fs && !counted_outline)) {
			result.status = LCO_ERROR_OUT_OF_MEMORY;
			goto out;
		}
		struct lco_compile_options capture = options;
		unsigned rt = MAX2(1, color_count) + util_bitcount(fragment->logic_float_targets);
		fs_out->storage_depth_export = dual_source_color || rt >= LCO_FRAGMENT_OUTPUTS;
		if (fs_out->storage_depth_export) {
			loonggpu_store_outline_depth(outline_fs, multisample, alpha_to_coverage);
			if (counted_outline)
				loonggpu_store_outline_depth(counted_outline, multisample, alpha_to_coverage);
		} else {
			loonggpu_export_outline_depth(outline_fs, rt);
			if (counted_outline)
				loonggpu_export_outline_depth(counted_outline, rt);
			capture.pipeline.null_fragment_export = false;
			capture.pipeline.fragment_export_formats[rt] = LCO_FRAGMENT_EXPORT_FLOAT32;
			capture.pipeline.fragment_export_channels[rt] = 4;
		}
		result = loonggpu_compile_fragment_variant(outline_fs, counted_outline, &capture, outline_fs_out,
		                                           counted_fs_out, LOONGGPU_FS_OUTLINE);
		if (result.status != LCO_SUCCESS)
			goto out;
	}
	/* With captured VS outputs the native sample counter can stay at zero
	 * across visible layer passes. Count each surviving sample in its FS. */
	const bool query_layer = capture_vertices && !four_samples;
	const bool query_msaa = four_samples && !fs_out->info.early_fragment_tests &&
		!fs_out->info.writes_depth &&
		(fs_out->info.uses_discard || fs_out->info.exports_coverage ||
		 (depth_query && !sample_shading && loonggpu_fs_has_pixel_inputs(&fs_out->info)));
	if (query_fs_out && !rasterizer_discard && (query_layer || query_msaa)) {
		options.pipeline.count_fragment_samples = true;
		result = loonggpu_compile_fragment_variant(fs, counted_fs, &options, query_fs_out,
						       counted_fs_out, LOONGGPU_FS_OCCLUSION);
		if (result.status != LCO_SUCCESS) {
			free(vs_out->code);
			free(fs_out->code);
			memset(vs_out, 0, sizeof(*vs_out));
			memset(fs_out, 0, sizeof(*fs_out));
			goto out;
		}
	}
	/* Vertex side effects would repeat for each sample. Per-sample fragment
	 * stores use the primitive coverage mask. At submit time, check that
	 * textured early-test variants cannot access the attachments. */
	const bool depth_export = fs_out->info.writes_depth;
	const bool textured_early = fs_out->info.early_fragment_tests && fs_out->info.uses_texture;
	const bool replay_pixel = !sample_shading && loonggpu_fs_has_pixel_inputs(&fs_out->info) &&
	                          (depth_query == LOONGGPU_DEPTH_QUERY_SPLIT || depth_export);
	if (!gs && sample_fs_out && four_samples && !rasterizer_discard &&
	    (!fs_out->info.early_fragment_tests || replay_sample_inputs) &&
	    (replay_sample_inputs || replay_pixel) &&
	    (depth_export || fs_out->info.uses_discard || fs_out->info.exports_coverage ||
	     fs_out->info.uses_ssbo || textured_early) &&
	    (!fs_out->info.uses_texture || textured_early) &&
	    (sample_shading || !fs_out->info.uses_ssbo) &&
	    !vs_out->info.uses_ssbo && !vs_out->info.uses_texture && !vs_out->info.uses_xfb &&
	    !vs->info.writes_memory && (sample_shading || !fs->info.writes_memory)) {
		const struct loonggpu_compile_result native = result;
		loonggpu_lower_sample_pass(fs, sample_shading);
		if (counted_fs)
			loonggpu_lower_sample_pass(counted_fs, sample_shading);
		options.pipeline.count_fragment_samples = false;
		result = loonggpu_compile_fragment_variant(fs, counted_fs, &options, sample_fs_out,
						       counted_fs_out, LOONGGPU_FS_SAMPLE_PASS);
		if (result.status == LCO_SUCCESS && fs_out->info.early_fragment_tests && query_fs_out) {
			options.pipeline.count_fragment_samples = true;
			result = loonggpu_compile_fragment_variant(fs, counted_fs, &options, query_fs_out,
						       counted_fs_out, LOONGGPU_FS_OCCLUSION);
		}
		if (result.status != LCO_SUCCESS) {
			free(sample_fs_out->code);
			memset(sample_fs_out, 0, sizeof(*sample_fs_out));
			if (query_fs_out) {
				free(query_fs_out->code);
				memset(query_fs_out, 0, sizeof(*query_fs_out));
			}
			if (textured_early && (result.status == LCO_ERROR_UNSUPPORTED ||
			                       result.status == LCO_ERROR_UNENCODABLE)) {
				result = native;
			} else {
				free(vs_out->code);
				free(fs_out->code);
				memset(vs_out, 0, sizeof(*vs_out));
				memset(fs_out, 0, sizeof(*fs_out));
				goto out;
			}
		}
	}
	fs_out->dual_source_color = dual_source_color;
	fs_out->rounded_blend_alpha = round_blend_alpha;
	fs_out->sample_shading = sample_shading;
	stage_compile_finish(fragment, stage_start);

	if (getenv("LOONGVK_DUMP_SHADER_INFO")) {
		const struct loonggpu_shader_binary *stages[2] = { vs_out, fs_out };
		for (unsigned s = 0; s < 2; s++) {
			uint32_t hash = 2166136261u;
			for (size_t i = 0; i < stages[s]->code_size / 4; i++) {
				const uint32_t w = stages[s]->code[i];
				for (unsigned b = 0; b < 4; b++)
					hash = (hash ^ ((w >> (8 * b)) & 0xff)) * 16777619u;
			}
			fprintf(stderr,
				"ICD shader stage=%u bytes=%zu hash=%08x "
				"export_channels=%u vary_slots=%llx var0_base=%u "
				"ps_input_ena=0x%x\n",
				s ? (unsigned)MESA_SHADER_FRAGMENT
				  : (unsigned)MESA_SHADER_VERTEX,
				stages[s]->code_size, hash,
				stages[s]->info.export_channels,
				(unsigned long long)stages[s]->info.varying_outputs.slots,
				(unsigned)stages[s]->info.varying_outputs
					.bases[VARYING_SLOT_VAR0],
				stages[s]->info.ps_input_ena);
		}
	}

	if (getenv("LOONGVK_DUMP_SHADER_DIR")) {
		const char *dir = getenv("LOONGVK_DUMP_SHADER_DIR");
		char path[512];
		const struct loonggpu_shader_binary *stages[] = { vs_out, fs_out, query_fs_out, sample_fs_out };
		const char *names[] = { "icd-vs.bin", "icd-fs.bin", "icd-query-fs.bin", "icd-query-sample-fs.bin" };
		for (unsigned s = 0; s < ARRAY_SIZE(stages); s++) {
			if (!stages[s] || !stages[s]->code_size)
				continue;
			snprintf(path, sizeof(path), "%s/%s", dir, names[s]);
			FILE *fp = fopen(path, "wb");
			if (fp) {
				fwrite(stages[s]->code, 1, stages[s]->code_size, fp);
				fclose(fp);
			}
		}
	}


out:
	if (result.status != LCO_SUCCESS && strip_stages) {
		free(strip_stages[0].code);
		free(strip_stages[1].code);
		memset(strip_stages, 0, 2 * sizeof(*strip_stages));
	}
	if (result.status != LCO_SUCCESS && clip_out) {
		free(clip_out->code);
		*clip_out = (struct loonggpu_shader_binary){0};
	}
	if (counted_fs_out) {
		for (unsigned i = 0; i < LOONGGPU_FS_VARIANT_COUNT; i++) {
			if (result.status != LCO_SUCCESS ||
			    (i == LOONGGPU_FS_SAMPLE_PASS && !(sample_fs_out && sample_fs_out->code)) ||
			    (i == LOONGGPU_FS_OCCLUSION && !(query_fs_out && query_fs_out->code))) {
				free(counted_fs_out[i].code);
				counted_fs_out[i] = (struct loonggpu_shader_binary){0};
			}
		}
	}
	if (result.status != LCO_SUCCESS && query_vs_out) {
		free(query_vs_out->code);
		*query_vs_out = (struct loonggpu_shader_binary){0};
	}
	if (result.status != LCO_SUCCESS && gs_out) {
		free(gs_out->code);
		*gs_out = (struct loonggpu_shader_binary){0};
	}
	if (result.status != LCO_SUCCESS && vs_out->code) {
		free(vs_out->code);
		*vs_out = (struct loonggpu_shader_binary){0};
	}
	ralloc_free(vs);
	ralloc_free(fs);
	ralloc_free(gs);
	return result;
}
