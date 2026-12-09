# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT

lco_opcodes_h = custom_target(
  'lco_opcodes.h',
  input : ['lco_opcodes_h.py'],
  output : 'lco_opcodes.h',
  command : [prog_python, '@INPUT@'],
  capture : true,
  depend_files : files(
    'lco_opcodes.py',
    'lg200-compute-costs.tsv',
  ),
)

lco_opcodes_c = custom_target(
  'lco_opcodes.c',
  input : ['lco_opcodes_c.py'],
  output : 'lco_opcodes.c',
  command : [prog_python, '@INPUT@'],
  capture : true,
  depend_files : files(
    'lco_opcodes.py',
    'lg200-compute-costs.tsv',
    'lco_pack_overrides.py',
    'lg200-pack-overrides.tsv',
    '../isa/lg200.xml',
    '../isa/gen_lg200_isa.py',
  ),
)

lco_builder_h = custom_target(
  'lco_builder.h',
  input : ['lco_builder.h.py'],
  output : 'lco_builder.h',
  command : [prog_python, '@INPUT@'],
  capture : true,
  depend_files : files(
    'lco_opcodes.py',
    'lg200-compute-costs.tsv',
  ),
)

lco_disasm_table = custom_target(
  'lco_disasm_table.h',
  input : ['gen_disasm.py', '../isa/lg200.xml'],
  output : 'lco_disasm_table.h',
  depend_files : files('../isa/gen_lg200_isa.py'),
  command : [prog_python, '@INPUT@'],
  capture : true,
)

liblco_compiler = static_library(
  'lco_compiler',
  files(
    'lco_alloc.c',
    'lco_builder.c',
    'lco_cfg.c',
    'lco_compile.c',
    'lco_shader_info.c',
    'lco_streamout.c',
    'lco_copy_prop.c',
    'lco_bool_roundtrip.c',
    'lco_mem_cse.c',
    'lco_addr_fold.c',
    'lco_dominance.c',
    'lco_lower_phis.c',
    'lco_stats.c',
    'lco_phi.c',
    'lco_vn.c',
    'lco_dag.c',
    'lco_debug.c',
    'lco_lower_cooperative_matrix.c',
    'lco_dce.c',
    'lco_flags.c',
    'lco_disasm.c',
    'lco_error.c',
    'lco_effects.c',
    'lco_ir.c',
    'lco_layout.c',
    'lco_liveness.c',
    'lco_resource_ssa.c',
    'lco_exec_lower.c',
    'lco_exec_plan.c',
    'lco_exec_verify.c',
    'lco_lane_coverage.c',
    'lco_lower.c',
    'lco_ra_predicates.c',
    'lco_mask_emit.c',
    'lco_nir_canonicalize_cf.c',
    'lco_nir_lower.c',
    'lco_nir_lower_cube.c',
    'lco_nir_preprocess.c',
    'lco_nir_fp64.c',
    'lco_optimize.c',
    'lco_post_ra.c',
    'lco_post_ra_liveness.c',
    'lco_ra_intervals.c',
    'lco_ra_place.c',
    'lco_ra_scc.c',
    'lco_ra_verify.c',
    'lco_register_allocation.c',
    'lco_schedule.c',
    'lco_entry.c',
    'lco_spill.c',
    'lco_spill_masks.c',
    'lco_rematerialize.c',
    'lco_spill_slots.c',
    'lco_spill_scalar.c',
    'lco_ssa_elimination.c',
    'lco_wait_model.c',
    'lco_waitcnt.c',
    'lco_verify_hazards.c',
    'lco_pass_contract.c',
    'lco_schedule_post_ra.c',
    'instruction_selection/lco_isel_cfg.c',
    'instruction_selection/lco_isel_helpers.c',
    'instruction_selection/lco_isel_setup.c',
    'instruction_selection/lco_gs_plan.c',
    'instruction_selection/lco_gs_input_schedule.c',
    'instruction_selection/lco_select_gs.c',
    'instruction_selection/lco_select_gs_input.c',
    'instruction_selection/lco_select_gs_setup.c',
    'instruction_selection/lco_select_nir.c',
    'instruction_selection/lco_select_nir_alu.c',
    'instruction_selection/lco_select_nir_compute.c',
    'instruction_selection/lco_select_nir_intrinsics.c',
    'instruction_selection/lco_select_nir_tex.c',
    'instruction_selection/lco_select_nir_tex_coords.c',
    'instruction_selection/lco_select_nir_tex_state.c',
    'lco_branch.c',
    'lco_pack.c',
    'lco_pack_common.c',
    'lco_pack_control.c',
    'lco_pack_interp.c',
    'lco_pack_scalar.c',
    'lco_pack_sio.c',
    'lco_pack_memory.c',
    'lco_pack_sampler.c',
    'lco_pack_lane_alu.c',
    'lco_print.c',
    'lco_quirk.c',
    'lco_validate.c',
  ) + [lco_opcodes_c],
  sources : [lco_opcodes_h, lco_builder_h, lco_disasm_table],
  include_directories : include_directories('.'),
  dependencies : [idep_nir, idep_mesautil, idep_lg200_isa],
  gnu_symbol_visibility : 'hidden',
)

idep_lco_compiler = declare_dependency(
  include_directories : include_directories('.'),
  link_with : liblco_compiler,
  sources : [lco_opcodes_h, lco_builder_h],
  dependencies : [idep_nir, idep_mesautil, idep_lg200_isa],
)

if with_tests
  test(
    'lco_tests',
    executable(
      'lco_tests',
      files('tests/lco_eval.c', 'tests/test_lco.c', 'tests/test_lco_gs.c',
            'tests/test_lco_ssbo.c', 'tests/test_lco_f64.c',
            'tests/test_lco_wide.c', 'tests/test_lco_uniform.c',
            'tests/test_lco_bool.c', 'tests/test_lco_fragment.c',
            'tests/test_lco_s5.c', 'tests/test_lco_ra.c',
            'tests/test_lco_vertex.c', 'tests/test_lco_compute.c',
            'tests/test_lco_coopmat.c',
            'tests/test_lco_ssa.c', 'tests/test_lco_ubo.c',
            'tests/test_lco_control.c', 'tests/test_lco_two.c',
            'tests/test_lco_int64.c', 'tests/test_lco_concurrency.c', 'tests/test_lco_buffer.c',
            'tests/test_lco_dp4a.c',
            'tests/test_lco_park.c',
            'tests/test_lco_native.c', 'tests/test_lco_loop.c',
            'tests/test_lco_pj2.c',
            'tests/test_lco_mask.c', 'tests/test_lco_mask_emit.c',
            'tests/test_lco_integer.c', 'tests/test_lco_texture.c',
            'tests/test_lco_isel.c', 'tests/test_lco_memory.c',
            'tests/test_lco_nir.c', 'tests/test_lco_io.c',
            'tests/lco_test_util.c'),
      dependencies : [idep_lco_compiler, idep_lg200_cmd_pack],
    ),
    suite : ['loonggpu'],
  )
  control_shapes = executable(
    'lco_control_shapes',
    files('tests/test_control_shapes.c', 'tests/lco_eval.c'),
    dependencies : idep_lco_compiler,
  )
  test('lco_control_shape_paths', control_shapes, args : ['--paths'], suite : ['loonggpu'])
  test(
    'lco_control_shapes', prog_python,
    args : [files('tests/control_shape_diff.py'), control_shapes],
    suite : ['loonggpu'], timeout : 180,
  )
  phi_selection = executable(
    'lco_phi_selection',
    files('tests/test_phi_selection.c', 'tests/lco_eval.c', 'tests/lco_test_util.c'),
    dependencies : idep_lco_compiler,
  )
  test('lco_phi_selection', phi_selection, suite : ['loonggpu'])
  # WP-26c: the encoding stage on its own.  It asks the opcode table whether a
  # word can hold its operands (class, register file, immediate width, tuple
  # alignment) without running the pipeline, so the refusals and the bounds are
  # pinned independently of the corpus.
  test(
    'lco_encoding_check',
    executable(
      'lco_encoding_check',
      files('tests/test_lco_encoding_check.c'),
      dependencies : idep_lco_compiler,
    ),
    suite : ['loonggpu'],
  )
  # Per-pass harness: runs single passes against
  # hand-built IR through the same runner the full pipeline uses.
  lco_pipeline_tests_exe = executable(
    'lco_pipeline_tests',
    files('tests/test_passes.c'),
    dependencies : idep_lco_compiler,
  )
  test(
    'lco_pipeline_tests',
    lco_pipeline_tests_exe,
    suite : ['loonggpu'],
    # The spill fuzzes compile and rewrite several hundred-value programs per
    # seed, which puts this suite around 15 s; the default 30 s timeout left no
    # margin on a loaded machine.
    timeout : 180,
  )
  # Plan 2.10 exit condition 2: every pass boundary validates.  The assertion
  # build validates the contract points by itself; this arm turns the flag on
  # for *every* boundary, which is where a pass that leaves half-built IR shows
  # up (the hand-built fixtures are complete instructions precisely so this arm
  # can run them).
  # Validating every boundary re-runs the corpus with the checks enabled; the
  # sanitizer build takes about 191 s on an idle machine, so the old 180 s
  # limit reported a timeout on a test that had not failed.
  test(
    'lco_validate_every_pass',
    lco_pipeline_tests_exe,
    env : ['LCO_VALIDATE_PASSES=1'],
    suite : ['loonggpu'],
    timeout : 600,
  )
  test(
    'lco_opcode_tests',
    prog_python,
    args : files('tests/test_opcodes.py'),
    suite : ['loonggpu'],
  )
  # Deterministic pack/round-trip fuzz over every packable opcode (F-ROB-12).
  test(
    'lco_pack_fuzz',
    executable(
      'lco_pack_fuzz',
      files('tests/test_lco_pack_fuzz.c'),
      dependencies : idep_lco_compiler,
    ),
    suite : ['loonggpu'],
  )
  # Deterministic pipeline fuzz (plan section 2.10 item 3, robustness axis): random
  # programs through the whole pass table in order, with the contract checks on.
  test(
    'lco_pipeline_fuzz',
    executable(
      'lco_pipeline_fuzz',
      files('tests/test_lco_pipeline_fuzz.c', 'tests/lco_test_util.c'),
      dependencies : [idep_lco_compiler, idep_nir],
    ),
    suite : ['loonggpu'],
    timeout : 300,
  )
  test(
    'lco_disasm_tests',
    executable(
      'lco_disasm_tests',
      files('tests/test_lco_disasm.c'),
      dependencies : [idep_lco_compiler, idep_lg200_isa],
    ),
    suite : ['loonggpu'],
  )
  # Contract regressions for the passes the default pipeline runs (plan T0.1).
  # Each case is a counterexample the review found and states what the pass must
  # preserve; the ones in LCO_KNOWN_BUG are the defects still open (N5, N6, N7,
  # N8, N10).  The list is only allowed to shrink: a listed case that starts
  # passing reports XPASS and fails the run until its entry is removed.
  test(
    'lco_pass_contract_tests',
    executable(
      'lco_pass_contract_tests',
      files('tests/test_lco_pass_contract.c'),
      dependencies : idep_lco_compiler,
    ),
    suite : ['loonggpu'],
    env : [
      'LCO_KNOWN_BUG=',
    ],
  )
  # Numerical contracts: fquantize2f16's flush rule (N9), the three non-nearest
  # f16 rounding modes (N3) and the clamp fusion's reversed-bound shape (N2),
  # all compared against a CPU oracle rather than against emitted opcodes.
  test(
    'lco_fp_semantics_tests',
    executable(
      'lco_fp_semantics_tests',
      files('tests/test_lco_fp_semantics.c', 'tests/lco_eval.c'),
      dependencies : idep_lco_compiler,
    ),
    suite : ['loonggpu'],
    env : [
      'LCO_KNOWN_BUG=',
    ],
  )
  lco_glsl_compile = executable(
    'lco_glsl_compile',
    files('lco_glsl_compile.c', 'tests/lco_eval.c'),
    include_directories : [include_directories('..'), inc_mesa, inc_gallium, inc_gallium_aux],
    link_with : [liblco_compiler, libglsl_standalone],
    dependencies : [idep_nir, idep_mesautil, idep_lg200_isa, dep_thread,
                    dep_clock],
    c_args : [no_override_init_args],
  )
  # Offline replay of a dumped compile input: reads the serialized NIR that
  # LOONGVK_DUMP_NIR_BIN writes and recompiles it here, so a driver-only shader
  # (llama.cpp's matmul, say) can be studied without the device.
  lco_nir_compile = executable(
    'lco_nir_compile',
    files('tests/lco_nir_compile.c'),
    include_directories : [include_directories('..'), inc_mesa, inc_gallium, inc_gallium_aux],
    link_with : [liblco_compiler],
    dependencies : [idep_nir, idep_mesautil, idep_lg200_isa, dep_thread,
                    dep_clock],
    c_args : [no_override_init_args],
  )
  test(
    'lco_reference_shapes', prog_python,
    args : [files('tests/m0_reference_shapes.py'), lco_glsl_compile],
    suite : ['loonggpu'],
  )
  test(
    'lco_m0_mixed_shapes', prog_python,
    args : [files('tests/m0_diff.py'), '--mixed', lco_glsl_compile],
    suite : ['loonggpu'], timeout : 180,
  )
  test(
    'lco_m0_branch_stores', prog_python,
    args : [files('tests/m0_branch_stores.py'), lco_glsl_compile],
    suite : ['loonggpu'], timeout : 180,
  )
  test(
    'lco_m0_corpus', prog_python,
    args : [files('tests/m0_corpus.py'), lco_glsl_compile, '--check-split-budget'],
    suite : ['loonggpu'], timeout : 180,
  )
  test(
    'lco_glsl_link_results',
    prog_python,
    args : [files('tests/glsl_link_check.py'), lco_glsl_compile,
            files('tests/corpus/cts-concurrent-payload.comp')],
    suite : ['loonggpu'],
  )
  # The dump -> replay round trip: LOONGVK_DUMP_NIR_BIN / LCO_DUMP_NIR_BIN
  # write the compiler's input, lco_nir_compile recompiles it, and the two
  # results have to agree.  The driver-only shaders (llama.cpp's matmul) are
  # analysed through this path, so a format or replay regression would silently
  # invalidate every such analysis.
  test(
    'lco_nir_replay',
    prog_python,
    args : [
      files('tests/nir_replay_check.py'),
      lco_glsl_compile,
      lco_nir_compile,
      files('tests/corpus/basic.comp'),
      files('tests/corpus/basic.vert'),
      files('tests/corpus/basic.frag'),
      files('tests/corpus/shared.comp'),
      files('tests/corpus/mask_depth100.comp'),
      files('tests/corpus/pressure_spill.comp'),
    ],
    suite : ['loonggpu'],
    timeout : 120,
  )
  # Each supported source is a required input. The harness validates the
  # individual stages and the linked graphics programs with their vertex stage.
  test(
    'lco_pass_validation',
    prog_python,
    args : [files('tests/test_pass_validation.py'), lco_glsl_compile, files(
      'tests/corpus/basic.comp',
      'tests/corpus/basic.frag',
      'tests/corpus/basic.vert',
      'tests/corpus/batch.comp',
      'tests/corpus/cts-concurrent-payload.comp',
      'tests/corpus/cts-negate-data.comp',
      'tests/corpus/vkcube.frag',
      'tests/corpus/break_in_loop.frag',
      'tests/corpus/discard_arms.frag',
      'tests/corpus/divergent_loop.frag',
      'tests/corpus/divergent_loop_long.vert',
      'tests/corpus/find_lsb.comp',
      'tests/corpus/gs_layer.geom',
      'tests/corpus/gs_layer.vert',
      'tests/corpus/gs_static.geom',
      'tests/corpus/gs_static.vert',
      'tests/corpus/hailstone_xfb.vert',
      'tests/corpus/local2d_spill.comp',
      'tests/corpus/mask_clobber.comp',
      'tests/corpus/mask_depth.comp',
      'tests/corpus/mask_depth100.comp',
      'tests/corpus/mask_depth200.comp',
      'tests/corpus/mask_depth40.comp',
      'tests/corpus/mask_merge_in_loop.comp',
      'tests/corpus/nested_masks.comp',
      'tests/corpus/phi_swap.comp',
      'tests/corpus/pressure_block.comp',
      'tests/corpus/pressure_spill.comp',
      'tests/corpus/run_shape.geom',
      'tests/corpus/run_shape.vert',
      'tests/corpus/sgpr_pressure.comp',
      'tests/corpus/shared.comp',
      'tests/corpus/simple_loop_body.vert',
      'tests/corpus/ssbo.vert',
      'tests/corpus/texture_fetch.frag',
      'tests/corpus/texture_grad.frag',
      'tests/corpus/texture_if_else.frag',
      'tests/corpus/texture_offset.frag',
      'tests/corpus/two_breaks.frag',
      'tests/corpus/wide_copy_loop.comp',
      'tests/corpus/wqm_arms.frag',
      'tests/shapes/discard_loop.frag',
      'tests/shapes/early_exit.comp',
      'tests/shapes/early_exit_ref.comp',
      'tests/shapes/fallthrough_merge.comp',
      'tests/shapes/if_else.comp',
      'tests/shapes/if_else_ref.comp',
      'tests/shapes/join_with_stores.comp',
      'tests/shapes/nested_if.comp',
      'tests/shapes/nested_if_ref.comp',
      'tests/shapes/nested_merge.comp',
      'tests/shapes/never_break.comp',
      'tests/shapes/never_break_ref.comp',
      'tests/shapes/per_lane_break.comp',
      'tests/shapes/per_lane_break.frag',
      'tests/shapes/per_lane_break_flag.frag',
      'tests/shapes/per_lane_break_ref.comp',
      'tests/shapes/self_loop_continue.comp',
      'tests/shapes/tail_break.comp',
      'tests/shapes/tail_break_ref.comp',
      'tests/shapes/two_breaks.comp',
      'tests/shapes/two_breaks_ref.comp',
      'tests/shapes/uniform_break.comp',
      'tests/shapes/uniform_break.frag',
      'tests/shapes/uniform_break_flag.frag',
      'tests/shapes/uniform_break_ref.comp',
    )],
    suite : ['loonggpu'],
    timeout : 300,
  )
  test(
    'lco_flag_matrix',
    prog_python,
    args : [
      files('tests/test_flag_matrix.py'),
      lco_glsl_compile,
      meson.current_source_dir() + '/tests/corpus',
    ],
    suite : ['loonggpu'],
    timeout : 120,
  )
endif
