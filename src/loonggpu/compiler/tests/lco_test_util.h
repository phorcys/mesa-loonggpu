/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_TEST_UTIL_H
#define LCO_TEST_UTIL_H

#include <stdbool.h>
#include <stddef.h>

/* The shared test harness.  Every LCO test binary used to carry its own copy of
 * "expect" and the current-test name, which is what kept the suite in one
 * 18k-line file; the split needs one definition they can all link
 * (F-CLN-11).  LCO_TEST_CONTINUE=1 turns a failure into a report-only run. */

extern const char *lco_test_current_name;

void lco_test_expect(bool condition, const char *message);

#define expect(condition, message) lco_test_expect((condition), (message))

/* Capture the process environment before the first test and put it back after
 * every test, so a test that sets a compiler knob through the environment
 * cannot change the ones that follow (see lco_test_util.c). */
/* Which register allocator the compiler will use *right now*.  Several tests
 * assert allocator-specific expectations (a register budget, the presence of a
 * copy); they must key off this rather than off one environment variable, now
 * that the convex allocator is the default and the walk is the opt-in. */
bool lco_test_convex_is_operative(void);

void lco_test_env_snapshot(void);
void lco_test_env_restore(void);

#define RUN_TEST(fn)                                                              do {                                                                              lco_test_current_name = #fn;                                                   fn;                                                                            lco_test_env_restore();                                                     } while (0)


/* Subsystem groups moved out of test_lco.c (F-CLN-11). */
void test_gs_five_varying_descriptor_stride(void);
void test_gs_ring_window_covers_reads(void);
void test_gs_three_varying_four_emit_template(void);
void test_gs_dynamic_route_selects(void);
void test_gs_dynamic_wide_varying_base(void);
void test_gs_dynamic_counter_recipe(void);
void test_gs_dynamic_stats_publish(void);
void test_gs_dynamic_three_emit_fallback(void);
void test_gs_dynamic_three_template_cut(void);
void test_gs_dynamic_route_static_equivalence(void);
void test_gs_emit_boundary(void);
void test_gs_layer_declaration_window(void);
void test_gs_record_decision(void);
void test_gs_window_preserves_constant_root(void);
void test_gs_emit_preheader_phi_edges(void);
void test_gs_compact_indirect_input(void);
void test_convex_preserves_latch_value_at_entry(void);
void test_ra_forward_live_in(void);
void test_ra_live_out_after_last_use(void);
void test_gs_linked_zero_distance_payload(void);
void test_gs_point_header_boundary(void);
void test_gs_plan_preserves_shader_shape(void);
void test_gs_plan_planes_stay_inside_the_record(void);
void test_gs_plan_adjacent_channels(void);
void test_gs_emit_primitives(void);
void test_gs_output_vertices_gate(void);
void test_gs_point_stream_ga_argument(void);
void test_gs_run_shape_loop_keeps_emit(void);
void test_gs_nested_loop_position_reaches_the_record(void);

void test_ssbo_descriptor_modes(void);
void test_ssbo_atomic_cmpswap_only_sets_uses_ssbo(void);
void test_ssbo_atomic_isel(void);
void test_ssbo_flat_atomic_isel(void);
void test_ssbo_scope_gates(void);
void test_ssbo_dynamic_addressing(void);

void test_f64_alu_isel(void);
void test_f64_compare_select_isel(void);
void test_f64_compile(void);
void test_f64_unary_isel(void);
void test_f64_ordered_isel(void);
void test_f64_unary_compile(void);

void test_wide_f64_pack(void);
void test_wide_f64_unary_pack(void);
void test_wide_shift_pack(void);
void test_wide_shift_isel(void);

void test_uniform_narrowing_gate(void);
void test_uniform_scalar_unary_isel(void);
void test_uniform_scalar_binary_isel(void);
void test_uniform_scalar_compare_select_isel(void);

void test_bool_invert_isel(void);
void test_bool_mask_binary_isel(void);
void test_bool_identity_isel(void);

void test_fragment_compare_select_export(void);
void test_fragment_coordinate_input(void);
void test_fragment_depth_export(void);
void test_fragment_derivative_contract(void);
void test_fragment_extended_compare_export(void);
void test_fragment_f16_compare_export(void);
void test_fragment_f16_immediate_compare_export(void);
void test_fragment_flat_color_interpolation(void);
void test_fragment_interpolation_and_color_export(void);
void test_fragment_interpolation_constant_alu_export(void);
void test_fragment_mrt_output(void);
void test_fragment_point_coordinate_input(void);
void test_fragment_sample_mask_input(void);
void test_exec_mask_facts(void);
void test_wqm_setup_pair_adjacent(void);
void test_wqm_saved_exec_defined_once(void);
void test_wqm_setup_must_be_in_entry(void);
void test_wqm_setup_must_lead_entry(void);
void test_entry_mask_capture_leads_mask_writes(void);
void test_entry_mask_capture_defined_once(void);
void test_fragment_terminate_contract(void);
void test_fragment_terminate_inside_divergent_if_restores_exact(void);
void test_ra_and_unlowered_pseudo(void);
void test_ra_fixed_register_overflow(void);
void test_ra_hardware_register_bounds(void);
void test_ra_liveness_and_fixed_resources(void);
void test_lane_spill_pass_twice(void);
void test_lane_spill_p1_probe(void);
void test_ra_preassign_simple_values(void);
void test_ra_sequential_redefinition(void);
void test_ra_branch_local_redefinition(void);
void test_ra_loop_redefinition(void);
void test_ra_loop_carried_redefinition(void);
void test_ra_exclusive_arms_share_the_register_file(void);
void test_ra_copy_and_ordinary_definition(void);
void test_ra_three_definitions(void);
void test_ra_phi_web_both_arms(void);
void test_ra_redefinition_merge_use(void);
void test_ra_many_dead_carry_masks(void);
void test_ra_reserves_const_root_for_ssbo_only(void);
void test_s5_16bit_compare_isel(void);
void test_s5_16bit_immediate_compare_isel(void);
void test_s5_immediate_alu_isel(void);
void test_s5_immediate_compare_isel(void);
void test_s5_native_nir_preprocess(void);
void test_s5_scalar_compare_compile(void);
void test_s5_scalar_immediate_compare_compile(void);
void test_s5_scalar_immediate_compare_isel(void);
void test_s5_scalar_immediate_compile(void);
void test_s5_ssbo_lowering(void);
void test_vertex_clip_distance_export(void);
void test_vertex_edge_flag_export(void);
void test_vertex_id_contract(void);
void test_vertex_input_and_position_export(void);
void test_vertex_input_location_and_zero_index(void);

void test_compute_subgroup_system_values(void);
void test_compute_shared_64x4_selects_lds(void);
void test_shared_access_is_checked(void);

void test_coopmat_per_element_op_store_mask(void);
void test_coopmat_ssbo_narrow_load_width(void);
void test_coopmat_ssbo_runtime_stride_reaches_the_address(void);
void test_coopmat_muladd_operand_hoisting(void);
void test_coopmat_ssbo_runtime_stride_reaches_the_address(void);
void test_coopmat_description_bounds(void);

void test_narrow_integer_conversion_isel(void);

void test_ssa_dead_code_elimination(void);
void test_ssa_copy_propagation(void);
void test_ssa_copy_propagation_dominance(void);
void test_ssa_register_class_mismatch(void);

void test_ubo_descriptor_modes(void);
void test_ubo_scalar_offset_beyond_16_bits(void);

void test_control_flow_branch_contract(void);

void test_two_address_forms(void);
void test_addc_carry_gate(void);
void test_two_address_ra(void);
void test_two_address_kill_source(void);
void test_two_address_isel(void);

void test_int64_alu_lowering_compile(void);
void test_int64_add_carry_gate(void);
void test_int64_sub_carry_shape(void);
void test_int64_vector_shuffle_compiles(void);
void test_compiler_concurrent_compiles(void);
void test_int64_indirect_temp_lowering_compile(void);

void test_buffer_atomic_forms(void);
void test_buffer_size_descriptor_loads(void);

void test_dp4a_encoding(void);
void test_dp4a_isel(void);

void test_scc_register_allocation(void);
void test_16bit_storage_memory_lowering(void);
void test_8bit_storage_memory_lowering(void);
void test_algebraic_nir_cleanup(void);
void test_aliased_vertex_varying_gate(void);
void test_barrier_encoding(void);
void test_base_instance_contract(void);
void test_bitfield_full_width_lowering(void);
void test_bitfield_nir_lowering(void);
void test_bool_to_f64_isel(void);
void test_check_encoding(void);
void test_wait_repair_widens_unknown_domain(void);
void test_class_predicate_isel(void);
void test_codegen_flag_fingerprint(void);
void test_compare_select_isel(void);
void test_compile_nir_rescalarization(void);
void test_compute_dispatch_base_adds_global_offset(void);
void test_compute_implicit_block_offset_contract(void);
void test_compute_last_invocation_lowering(void);
void test_compute_scratch_carriers(void);
void test_compute_shared_access_emits_check(void);
void test_compute_shared_atomic_emits_check(void);
void test_compute_shared_atomic_selects_atomic_sm(void);
void test_compute_shared_cmpswap_operand_order(void);
void test_compute_shared_memory_selects_lds(void);
void test_compute_ssbo_size_uses_kernarg_root(void);
void test_compute_workgroup_barrier_selects_barrier(void);
void test_compute_workgroup_barrier_with_device_memory_scope(void);
void test_constant_control_flow_cleanup(void);
void test_constant_nir_isel(void);
void test_control_flow_dominance(void);
void test_cfg_mask_depth(void);
void test_cfg_loop_depth(void);
void test_cfg_conditional_depth(void);
void test_cfg_block_kinds(void);
void test_control_flow_loop_dominance(void);
void test_loop_carried_summary_matches_per_use_query(void);
void test_unsupported_stage_is_rejected_by_name(void);
void test_sink_alu_below_reads_moves_the_chain(void);
void test_sink_skips_read_heavy_block(void);
void test_coopmat_non_entry_lowering(void);
void test_coopmat_non_cmat_deref_is_refused(void);
void test_core_binary_alu_isel(void);
void test_clamp_median_isel(void);
void test_cross_class_copy_diagnostic(void);
void test_definition_flow_loop_header(void);
void test_definition_flow_undefined_predecessor(void);
void test_select_oom_cleanup_phi(void);
void test_divergent_mirror_break_loop(void);
void test_divergent_while_break_merge(void);
void test_empty_nir_jit(void);
void test_explicit_interp_input_is_rejected(void);
void test_explicit_lod_zero_sampler_route(void);
void test_extended_standard_nir_lowering(void);
void test_fneg_source_modifier(void);
void test_frexp_and_fquantize2f16_lowering(void);
void test_global_atomic_isel(void);
void test_global_memory_isel(void);
void test_grouped_ra_and_parallelcopy_lowering(void);
void test_gs_run_shape_loop_repairs_loop_carried_value(void);
void test_half_pack_and_fma_relaxed_lowering(void);
void test_half_to_int32_isel(void);
void test_hazard_wait_guard(void);
void test_hazard_scalar_wait_guard(void);
void test_immediate_compare_bool_lifetime_isel(void);
void test_instance_id_contract(void);
void test_instruction_builder(void);
void test_lane_mask_hazard_across_blocks(void);
void test_lane_mask_hazard_opcode_model(void);
void test_legacy_texture_varying_pair(void);
void test_linked_point_coordinate_varying_pair(void);
void test_linked_varying_pair(void);
void test_multiple_varying_pair(void);
void test_multisample_texture_and_export_contract(void);
void test_narrow_division_and_f2i_lowering(void);
void test_narrow_int_minmax_widening(void);
void test_opcode_model(void);
void test_output_merge_many_writes(void);
void test_partial_output_export(void);
void test_point_size_contract(void);
void test_preprocessed_constant_expression(void);
void test_preprocessed_function_temp_gate(void);
void test_program_compile(void);
void test_push_constant_contract(void);
void test_ra_local_definition_does_not_pin(void);
void test_ra_loop_carried_pin_interval(void);
void test_raw_2x16_pack_isel(void);
void test_read_first_invocation_isel(void);
void test_bit_test_elision(void);
void test_integer_add_carry_reuse(void);
void test_register_class_redefinition_rejected(void);
void test_rematerialize_loop_constant(void);
void test_robust_ssbo_load_lowering(void);
void test_robust_ssbo_store_lowering(void);
void test_lds_store_load_keeps_a_wait(void);
void test_lds_store_in_both_arms_waits(void);
void test_pressure_300_values(void);
void test_ir_spill_rescues_300_values(void);
void test_vertex_scratch_spill_rewrite(void);
void test_vertex_pressure_compiles_with_scratch(void);
void test_vertex_alu_pressure_compiles_with_scratch(void);
void test_scalar_nir_contract(void);
void test_scalar_ubo_load_isel(void);
void test_sgpr_exhaustion_rescues(void);
void test_narrow_refusal_names_the_producer(void);
void test_validate_rejects_structural_breaks(void);
void test_switch_fallthrough_shape(void);
void test_value_table_records_widths(void);
void test_value_table_def_use(void);
void test_value_numbering_folds_identical_expressions(void);
void test_value_numbering_folds_into_the_dominator(void);
void test_value_numbering_respects_dominance(void);
void test_value_numbering_folds_commutative_pairs(void);
void test_live_ranges_block_demand(void);
void test_live_ranges_cache(void);
void test_phi_coalesce_folds_alias_phis(void);
void test_phi_coalesce_needs_a_dominating_source(void);
void test_lower_phis_rewrites_a_join(void);
void test_lower_phis_breaks_swaps(void);
void test_optimize_rejects_a_leaked_phi(void);
void test_dominance_needs_a_reaching_definition(void);
void test_boolean_round_trip_cost(void);
void test_lane_mask_round_trip_folds(void);
void test_mask_emit_names_the_execution_domain(void);
void test_memory_effect_agrees_with_the_wait_classifier(void);
void test_wait_moves_down_to_the_reader(void);
void test_wait_moves_past_a_different_band(void);
void test_memory_ordering_keeps_the_store_wait(void);
void test_resource_root_loads_fold(void);
void test_vn_does_not_fold_a_load_across_a_store(void);
void test_cse_does_not_fold_a_texture_fetch(void);
void test_cse_does_not_fold_across_a_store(void);
void test_cse_does_not_fold_across_a_fixed_definition(void);
void test_gs_plan_record_shape(void);
void test_gs_plan_two_varying_record_shape(void);
void test_gs_seventeen_varyings_is_refused(void);
void test_gs_seventeen_varyings_is_refused_on_the_dynamic_route(void);
void test_gs_plan_shared_position_quad(void);
void test_gs_plan_position_block_is_the_callers(void);
void test_spill_picks_the_value_worth_parking(void);
void test_eval_models_the_lane_mask_file(void);
void test_eval_models_divergent_control_flow(void);
void test_eval_handles_nested_masks_at_scale(void);
void test_allocation_variants_compute_the_same_values(void);
void test_spilling_computes_the_same_values(void);
void test_optimisations_compute_the_same_values(void);
void test_value_numbering_computes_the_same_values(void);
void test_branches_compute_the_same_values(void);
void test_phi_merges_compute_the_same_values(void);
void test_load_fold_stops_at_a_store(void);
void test_branch_targets_stay_inside_the_block_table(void);
void test_operands_carry_value_ids(void);
void test_scc_temporary_aliasing(void);
void test_failure_reason_contract(void);
void test_binary_error_reason_text(void);
void test_convex_preserves_source_modifiers(void);
void test_def_use_summary(void);
void test_reaching_definitions(void);
void test_parallel_copy_cycles(void);
void test_unterminated_block_falls_through(void);
void test_program_insert_block(void);
void test_block_split_allocation_balance(void);
void test_convex_reserves_fixed_descriptor_tails(void);
void test_ra_fixed_scalar_mask_alias(void);
void test_scratch_spill_primitive(void);
void test_scratch_spill_retry(void);
void test_scratch_spill_budget(void);
void test_scratch_bytes_budget(void);
void test_scratch_spill_pre_ra(void);
void test_scratch_spill_pre_ra_branched(void);
void test_shader_draw_parameters_contract(void);
void test_shader_info_contract(void);
void test_cf_canon_continue_from_if(void);
void test_mask_analysis_if(void);
void test_mask_emit_if(void);
void test_mask_emit_pj2_must_match_the_allocation(void);
void test_mask_emit_mid_block(void);
void test_mask_emit_spills_fifth_value(void);
void test_mask_emit_installs_into_any_register(void);
void test_mask_emit_rejects_two_mask_writes(void);
void test_mask_emit_whole_quad(void);
void test_mask_emit_merge_init_covers_copy_destinations(void);
void test_mask_emit_without_regions(void);
void test_mask_emit_loop_break(void);
void test_mask_emit_gates_value_copies(void);
void test_mask_emit_keeps_region_local_copies(void);
void test_mask_analysis_loop_break(void);
void test_mask_analysis_nested_if(void);
void test_mask_analysis_rejects_partial_break(void);
void test_mask_analysis_uniform_branch(void);
void test_mask_verify_detects_mutation(void);
void test_cf_canon_diamond(void);
void test_cf_canon_double_break(void);
void test_cf_canon_nested_if(void);
void test_cf_canon_tail_break(void);
void test_cf_canon_while_terminator(void);
void test_pj2_encoding_flat(void);
void test_pj2_encoding_smem(void);
void test_pj2_encoding_vop(void);
void test_pj2_encoding_vop_imm(void);
void test_pj2_selector_refusals(void);
void test_shared_atomic_encoding(void);
void test_shared_memory_encoding(void);
void test_shared_memory_width_family(void);
void test_sink_pure_alu_shortens_range(void);
void test_sio_rotate_selector_width(void);
void test_spill_slot_reuse_across_block_edges(void);
void test_spilled_multidef_lane_mask_releases_per_definition(void);
void test_split_wide_ubo_keeps_access(void);
void test_standard_nir_normalization(void);
void test_streamout_compile(void);
void test_streamout_oom_cleanup(void);
void test_streamout_oom_convex(void);
void test_convex_pipeline_compiles_divergent(void);
void test_subgroup_permute_isel(void);
void test_trig_nir_normalization(void);
void test_ubo_merge_access_union(void);
void test_ubo_merge_partial_window(void);
void test_unary_conversion_isel(void);
void test_uniform_branch_polarity_targets_else(void);
void test_use_before_definition(void);
void test_validation(void);
void test_value_remapping_isel(void);
void test_vgpr_pressure_without_a_spiller(void);
void test_view_index_contract(void);
void test_vop_selector_model(void);
void test_vulkan_indirect_descriptor_handles(void);
void test_zero_lod_contract(void);

void test_native_specialized_nir_preprocess(void);
void test_native_gather_isel(void);
void test_native_gather_fail_closed(void);
void test_loop_live_lane_masks_grow_spill_slots(void);
void test_spill_slot_reuse_blind_spot(void);
void test_spill_slot_reuse_exact_never_shrinks(void);
void test_spill_slot_reuse_reachability_bounds(void);
void test_loop_phi_copy_contract(void);
void test_loop_load_hoist_contract(void);
void test_integer_texel_fetch_targets(void);
void test_integer_immediate_source(void);
void test_integer_fragment_exports(void);
void test_integer_division_lowering(void);
void test_texture_descriptor_tuple_liveness(void);
void test_texture_gradient_normalization(void);
void test_texture_access_contract(void);
void test_array_layer_clamp(void);


#endif /* LCO_TEST_UTIL_H */
