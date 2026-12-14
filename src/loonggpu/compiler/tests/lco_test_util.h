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
 * (F-CLN-11).  LCO_TEST_CONTINUE=1 collects further failures before returning status 1. */

extern const char *lco_test_current_name;

bool lco_test_run_failed(void);
void lco_test_expect(bool condition, const char *message);

#define expect(condition, message) lco_test_expect((condition), (message))

/* Capture the process environment before the first test and put it back after
 * every test, so a test that sets a compiler knob through the environment
 * cannot change the ones that follow (see lco_test_util.c). */
void lco_test_env_snapshot(void);
void lco_test_env_restore(void);

/* Subsystem groups moved out of test_lco.c (F-CLN-11). */
void test_gs_large_input_reductions(void);
void test_gs_distance_input_read_dedup(void);
void test_gs_large_static_emit_indices(void);
void test_gs_position_only_route_capacity(void);
void test_gs_dynamic_three_emit_fallback(void);
void test_gs_emit_boundary(void);
void test_gs_invocation_input(void);
void test_cross_block_scc_writer(void);
void test_adjacent_condition_branch(void);
void test_partial_write_at_join(void);
void test_mask_install_snapshot(void);
void test_mask_refill_join(void);
void test_mask_residency_boundary(void);
void test_linear_tuple_subviews(void);
void test_tuple_copy_affinity(void);
void test_flat_cmpswap_tuple(void);
void test_nested_loop_pins(void);
void test_scalar_tuple_capacity(void);
void test_gs_window_preserves_constant_root(void);
void test_gs_compatibility_outputs(void);
void test_convex_preserves_latch_value_at_entry(void);
void test_ra_forward_live_in(void);
void test_ra_live_out_after_last_use(void);
void test_ra_verify_accepts_an_allocated_program(void);
void test_ra_verify_reaching_words(void);
void test_ra_verify_mask_and_scc(void);
void test_ra_verify_tied_mask(void);
void test_ra_verify_rejects_a_leftover_temporary(void);
void test_ra_verify_rejects_an_uncodable_selector_and_group(void);
void test_ra_verify_rejects_a_split_definition_group(void);
void test_ra_verify_interference_reports_a_shared_register(void);
void test_gs_emit_primitives(void);
void test_gs_output_vertices_gate(void);

void test_ssbo_descriptor_modes(void);
void test_ssbo_atomic_cmpswap_only_sets_uses_ssbo(void);
void test_ssbo_atomic_isel(void);
void test_ssbo_flat_atomic_isel(void);
void test_ssbo_scope_gates(void);
void test_ssbo_dynamic_addressing(void);

void test_f64_compile(void);
void test_f64_unary_compile(void);

void test_f64_pair_refusals(void);
void test_scalar_parallel_copy_cycle(void);
void test_parallel_copy_file_end(void);
void test_parallel_copy_sio_descriptor(void);
void test_parallel_copy_full_file(void);
void test_parallel_copy_source_matrix(void);

void test_uniform_narrowing_gate(void);
void test_uniform_reaching_reload(void);
void test_masked_lds_spill_reload(void);

void test_bool_invert_isel(void);
void test_lco_fold_redundant_flush(void);
void test_bool_lane_results(void);
void test_bool_round_trip_reaching_mask(void);

void test_fragment_point_coordinate_input(void);
void test_fragment_terminate_contract(void);
void test_fragment_terminate_lane_stores(void);
void test_gate_pressure_admission(void);
void test_mask_gate_dominating_definition(void);
void test_fragment_uniform_loop_restores_exact_mask(void);
void test_fragment_wqm_loop_parents(void);
void test_fragment_divergent_loop_derivative(void);
void test_fragment_read_first_in_divergent_loop(void);
void test_fragment_divergent_loop_terminate(void);
void test_ra_and_unlowered_pseudo(void);
void test_ra_fixed_register_overflow(void);
void test_ra_hardware_register_bounds(void);
void test_stage_scalar_windows(void);
void test_ra_liveness_and_fixed_resources(void);
void test_ra_loop_redefinition(void);
void test_ra_scattered_source_group(void);
void test_ra_copy_and_ordinary_definition(void);
void test_post_ra_scalar_mask_uses(void);
void test_ra_reserves_const_root_for_ssbo_only(void);
void test_grouped_ra_and_parallelcopy_lowering(void);
void test_constant_control_flow_cleanup(void);
void test_bitfield_nir_lowering(void);
void test_bitfield_full_width_lowering(void);
void test_quad_broadcast_write_mask(void);
void test_post_ra_quad_partial_write(void);
void test_fragment_derivative_contract(void);
void test_fragment_derivative_export_order(void);
void test_phi_conditional_edges(void);
void test_phi_conditional_backedge(void);
void test_compare_results(void);
void test_s5_native_nir_preprocess(void);
void test_ssbo_copy_and_partial_store(void);
void test_vertex_clip_distance_export(void);
void test_vertex_edge_flag_export(void);
void test_vertex_attribute_table_bounds(void);


void test_coopmat_elementwise_results(void);
void test_coopmat_ssbo_byte_access(void);
void test_coopmat_8816_wrapping_accumulator(void);
void test_coopmat_323216_native(void);


void test_ssa_register_class_mismatch(void);
void test_ssa_phi_swap_is_per_edge(void);
void test_copy_loop_carried_value(void);
void test_loop_phi_rotation(void);

void test_ubo_dynamic_address_contract(void);
void test_ubo_select_table(void);
void test_ubo_uniform_dynamic_row(void);
void test_ubo_window_read_values(void);
void test_ubo_scalar_offset_beyond_16_bits(void);
void test_robust_ubo_constant_end_address(void);


void test_split_two_address_refused(void);
void test_rd8_scalar_word(void);

void test_int64_alu_lowering_compile(void);
void test_geometry_int64_divmod_size(void);
void test_int64_add_rd8_carry(void);
void test_int64_subtract(void);
void test_int64_vector_shuffle_compiles(void);
void test_compiler_concurrent_compiles(void);
void test_int64_indirect_temp_lowering_compile(void);

void test_buffer_atomic_operand_refusals(void);

void test_dp4a_isel(void);
void test_park_ir_spill_parks_pressure(void);
void test_park_unparkable_shape_fails_structured(void);
void test_park_disabled_carriers(void);

void test_aliased_vertex_varying_gate(void);
void test_base_instance_contract(void);
void test_wait_repair_widens_unknown_domain(void);
void test_compute_implicit_block_offset_contract(void);
void test_compute_shared_exchange(void);
void test_compute_shared_partial_store(void);
void test_compute_shared_vector_load(void);
void test_compute_workgroup_private_array(void);
void test_compute_subgroup_gather(void);
void test_compute_invocation_endpoints(void);
void test_compute_shuffle_branches(void);
void test_compute_barrier_execution_scope(void);
void test_compute_boolean_phi(void);
void test_live_predicate_full_scalar_file(void);
void test_memory_predicate_effects(void);
void test_control_flow_dominance(void);
void test_cfg_repeated_dominance(void);
void test_loop_carried_summary_matches_per_use_query(void);
void test_coopmat_non_cmat_deref_is_refused(void);
void test_cross_class_copy_diagnostic(void);
void test_definition_flow_loop_header(void);
void test_definition_flow_undefined_predecessor(void);
void test_select_oom_cleanup_phi(void);
void test_compile_target(void);
void test_explicit_interp_input_is_rejected(void);
void test_atomic_wait_consumers(void);
void test_wait_before_workgroup_barrier(void);
void test_acquire_between_loads(void);
void test_physical_loop_store_wait(void);
void test_hazard_wait_guard(void);
void test_divergent_if_role_owners(void);
void test_loop_dispatch_edges(void);
void test_dag_gate_contract(void);
void test_dag_permutation_contract(void);
void test_hazard_verifier_across_blocks(void);
void test_hazard_scalar_wait_guard(void);
void test_instance_id_contract(void);
void test_ir_spill_parks_a_loop_carried_value(void);
void test_legacy_texture_varying_pair(void);
void test_linked_point_coordinate_varying_pair(void);
void test_linked_varying_pair(void);
void test_multiple_varying_pair(void);
void test_pack_operand_refusals(void);
void test_partial_output_export(void);
void test_preprocessed_constant_expression(void);
void test_preprocessed_function_temp_gate(void);
void test_push_constant_contract(void);
void test_register_class_redefinition_rejected(void);
void test_completed_merge_load(void);
void test_pressure_300_values(void);
void test_vertex_pressure_compiles_with_scratch(void);
void test_vertex_alu_pressure_compiles_with_scratch(void);
void test_validate_rejects_structural_breaks(void);
void test_switch_fallthrough_shape(void);
void test_switch_series_and_late_width(void);
void test_optimize_rejects_a_leaked_phi(void);
void test_dominance_needs_a_reaching_definition(void);
void test_boolean_branch_stores(void);
void test_gs_varying_window_limit(void);
void test_gs_varying_limit_in_loop(void);
void test_eval_models_the_lane_mask_file(void);
void test_eval_models_divergent_control_flow(void);
void test_eval_handles_nested_masks_at_scale(void);
void test_nested_if_parent_writes(void);
void test_allocation_variants_compute_the_same_values(void);
void test_branches_compute_the_same_values(void);
void test_phi_merges_compute_the_same_values(void);
void test_load_fold_stops_at_a_store(void);
void test_vn_conditional_operand(void);
void test_vn_changed_gate(void);
void test_vn_predicate_home(void);
void test_optimizer_rounds(void);
void test_optimizer_round_limit(void);
void test_root_fetch_reads_current_address(void);
void test_dead_private_records(void);
void test_load_cse_failure_reason(void);
void test_branch_targets_stay_inside_the_block_table(void);
void test_scc_temporary_aliasing(void);
void test_scc_conflict_placement(void);
void test_scalar_park_across_lane_change(void);
void test_scalar_park_vector_capacity(void);
void test_scalar_park_allocation_failure(void);
void test_convex_preserves_source_modifiers(void);
void test_reaching_definitions(void);
void test_unterminated_block_falls_through(void);
void test_block_split_allocation_balance(void);
void test_ra_fixed_descriptor_footprint(void);
void test_ra_fixed_scalar_mask_alias(void);
void test_scratch_spill_retry(void);
void test_compute_scratch_spill_requires_staged_push_constants(void);
void test_compute_spill_launch_limit(void);
void test_scratch_spill_budget(void);
void test_scratch_bytes_budget(void);
void test_scratch_spill_pre_ra(void);
void test_scratch_spill_pre_ra_branched(void);
void test_shader_draw_parameters_contract(void);
void test_mask_emit_pj2_must_match_the_allocation(void);
void test_mask_emit_explicit_exec_read(void);
void test_mask_emit_edge_arguments(void);
void test_mask_emit_preserves_sio_mask_at_join(void);
void test_mask_emit_rejects_two_mask_writes(void);
void test_mask_emit_parallel_swap(void);
void test_mask_emit_copies_tied_merge_input(void);
void test_mask_emit_places_merge_initializers(void);
void test_six_word_sampler_transfer(void);
void test_masked_rd8(void);
void test_mask_emit_retry(void);
void test_pj2_selector_refusals(void);
void test_sio_rotate_selector_width(void);
void test_streamout_compile(void);
void test_streamout_oom_cleanup(void);
void test_divergent_break_values(void);
void test_loop_header_exit_values(void);
void test_break_after_inner_loop(void);
void test_early_exit_phi_sources(void);
void test_two_exit_loop(void);
void test_use_before_definition(void);
void test_validation(void);
void test_vgpr_pressure_without_a_spiller(void);
void test_view_index_contract(void);

void test_native_specialized_nir_preprocess(void);
void test_native_gather_isel(void);
void test_native_gather_fail_closed(void);
void test_spill_slot_reuse_blind_spot(void);
void test_mirrored_loop_stores(void);
void test_integer_texel_fetch_targets(void);
void test_integer_fragment_exports(void);
void test_narrow_integer_shifts(void);
void test_integer_alu_selection(void);
void test_narrow_boolean_to_integer(void);
void test_repeated_integer_additions(void);
void test_texture_descriptor_tuple_liveness(void);
void test_texture_size_results(void);
void test_volume_filter_format_branch(void);
void test_anisotropic_query_lod(void);
void test_cube_filter_branches(void);
void test_texture_access_contract(void);
void test_shadow_gradient_offset_tuple(void);
void test_sampler_lod_table_bounds(void);
void test_geometry_cube_sampling_loops(void);


#endif /* LCO_TEST_UTIL_H */
void test_selected_and_allocated_arm_gates(void);
void test_loop_gate_arguments(void);
void test_lane_coverage(void);
void test_scalar_value_effects(void);
