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
  ),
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
    'lco_dominance.c',
    'lco_lower_phis.c',
    'lco_carry_gate.c',
    'lco_phi.c',
    'lco_vn.c',
    'lco_dag.c',
    'lco_debug.c',
    'lco_lower_cooperative_matrix.c',
    'lco_dce.c',
    'lco_flags.c',
    'lco_disasm.c',
    'lco_error.c',
    'lco_ir.c',
    'lco_layout.c',
    'lco_liveness.c',
    'lco_lower.c',
    'lco_mask_alloc.c',
    'lco_mask_analysis.c',
    'lco_mask_emit.c',
    'lco_nir_canonicalize_cf.c',
    'lco_nir_lower.c',
    'lco_nir_lower_cube.c',
    'lco_nir_preprocess.c',
    'lco_optimize.c',
    'lco_post_ra.c',
    'lco_post_ra_liveness.c',
    'lco_ra_intervals.c',
    'lco_ra_convex.c',
    'lco_register_allocation.c',
    'lco_schedule.c',
    'lco_exec_mask.c',
    'lco_spill.c',
    'lco_ssa_elimination.c',
    'lco_wait_model.c',
    'lco_waitcnt.c',
    'lco_pass_contract.c',
    'lco_schedule_post_ra.c',
    'instruction_selection/lco_isel_cfg.c',
    'instruction_selection/lco_isel_helpers.c',
    'instruction_selection/lco_isel_setup.c',
    'instruction_selection/lco_gs_plan.c',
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
  sources : [lco_opcodes_h, lco_builder_h],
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
            'tests/test_lco_coopmat.c', 'tests/test_lco_narrow.c',
            'tests/test_lco_ssa.c', 'tests/test_lco_ubo.c',
            'tests/test_lco_control.c', 'tests/test_lco_two.c',
            'tests/test_lco_int64.c', 'tests/test_lco_concurrency.c', 'tests/test_lco_buffer.c',
            'tests/test_lco_dp4a.c', 'tests/test_lco_scc.c',
            'tests/test_lco_native.c', 'tests/test_lco_loop.c',
            'tests/test_lco_pj2.c', 'tests/test_lco_cf_canon.c',
            'tests/test_lco_mask.c', 'tests/test_lco_mask_emit.c',
            'tests/test_lco_integer.c', 'tests/test_lco_texture.c',
            'tests/test_lco_isel.c', 'tests/test_lco_memory.c',
            'tests/test_lco_nir.c', 'tests/test_lco_io.c',
            'tests/lco_test_util.c'),
      dependencies : idep_lco_compiler,
    ),
    suite : ['loonggpu'],
  )
  # Per-pass harness: pins the pipeline table and runs single passes against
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
  test(
    'lco_validate_every_pass',
    lco_pipeline_tests_exe,
    env : ['LCO_VALIDATE_PASSES=1'],
    suite : ['loonggpu'],
    timeout : 180,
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
  # Cleanliness axis of plan section 2.10 item 3: the largest function may not
  # grow past its recorded size, and no new copy of twelve lines may appear.
  test(
    'lco_cleanliness',
    prog_python,
    args : [
      files('tests/cleanliness.py'),
      '--compare',
      files('tests/cleanliness-baseline.tsv'),
    ],
    suite : ['loonggpu'],
    timeout : 120,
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
    files('lco_glsl_compile.c'),
    include_directories : [include_directories('..'), inc_mesa, inc_gallium, inc_gallium_aux],
    link_with : [liblco_compiler, libglsl_standalone],
    dependencies : [idep_nir, idep_mesautil, idep_lg200_isa, dep_thread,
                    dep_clock],
    c_args : [no_override_init_args],
  )
  # Offline GLSL -> NIR -> LCO corpus: the tool exits nonzero when any stage of
  # any shader fails to compile, so this is a regression gate over real front
  # end output rather than hand-built NIR.  Add a shader here whenever a
  # lowering bug is found through the driver.
  test(
    'lco_glsl_corpus',
    lco_glsl_compile,
    args : files(
      'tests/corpus/basic.vert',
      'tests/corpus/basic.frag',
    ),
    suite : ['loonggpu'],
  )
  # Each shader is its own program: a compute shader cannot be linked with
  # the graphics stages (or with another compute shader).
  test(
    'lco_glsl_corpus_compute',
    lco_glsl_compile,
    args : files('tests/corpus/shared.comp'),
    suite : ['loonggpu'],
  )
  # The hailstone vertex shader of piglit ext_transform_feedback/order: a
  # per-lane loop exit in a vertex shader that writes transform-feedback
  # varyings, with a uniform inner loop.  This is the only shape the driver's
  # divergent-loop rewrite is gated on, and on 2026-10-25 it was rewritten
  # again and again (a stale analysis snapshot plus a trip counter declared
  # divergent) until it segfaulted in cleanup_cf_node(); the driver-side run is
  # now 6/6 pass.  LCO_XFB_VARYINGS marks the shader the way
  # loong_create_shader_state() does - without it the rewrite is not reached
  # and the case proves nothing.
  test(
    'lco_glsl_corpus_hailstone_xfb',
    lco_glsl_compile,
    args : files('tests/corpus/hailstone_xfb.vert'),
    env : ['LCO_XFB_VARYINGS=1'],
    suite : ['loonggpu'],
  )
  # The SSBO write shape used to abort the tool inside nir_lower_explicit_io,
  # because the GLSL front end keeps the storage block as a variable while the
  # Vulkan front end hands the compiler explicit load_ssbo/store_ssbo
  # intrinsics; the tool now runs the GL state tracker's
  # nir_lower_vars_to_ssa + gl_nir_lower_buffers before preprocessing.
  test(
    'lco_glsl_corpus_ssbo',
    lco_glsl_compile,
    args : files('tests/corpus/basic.comp'),
    suite : ['loonggpu'],
  )
  # The same buffer interface in a graphics stage.  The standalone context used
  # to advertise no block limits for the vertex/geometry/fragment stages, so the
  # linker rejected this shader ("Too many combined shader storage blocks
  # (1/0)") and gl_nir_lower_buffers() then aborted on the missing block name.
  test(
    'lco_glsl_corpus_ssbo_vert',
    lco_glsl_compile,
    args : files('tests/corpus/ssbo.vert'),
    suite : ['loonggpu'],
  )
  # The run shape - loop { H; if (c) break; RUN } - reached through a real
  # GLSL geometry shader: the old rewrite left the loop body ending in the
  # terminator's if and the tool aborted (R1-NIR-1), and the body's
  # loop-carried update exercises the latch hoist.
  test(
    'lco_glsl_corpus_run_shape',
    lco_glsl_compile,
    args : files(
      'tests/corpus/run_shape.vert',
      'tests/corpus/run_shape.geom',
    ),
    suite : ['loonggpu'],
  )
  # Pairwise matrix over the codegen-experiment switches: every combination
  # must compile with LCO_VALIDATE_PASSES, the liveness DCE must stay
  # byte-identical to the default, and the deferral switch must still change
  # something.  AGENTS.md section 5: the stage after deterministic cases is a
  # single-variable/pairwise matrix.
  # M7: the spill policy is measured on a shader that cannot fit the
  # register file; the victim it parks decides both the code size and the
  # cost of the reloads.' + chr(10) + '
  # Every pass has to leave legal IR, and MALLOC_PERTURB_ makes an
  # uninitialised field visible instead of harmlessly zero.' + chr(10) + '
  test(
    'lco_pass_validation',
    prog_python,
    args : [
      files('tests/test_pass_validation.py'),
      lco_glsl_compile,
    ],
    suite : ['loonggpu'],
    timeout : 300,
  )
  test(
    'lco_spill_budget',
    prog_python,
    args : [
      files('tests/test_spill_budget.py'),
      lco_glsl_compile,
    ],
    suite : ['loonggpu'],
    timeout : 300,
  )
  # M4 acceptance: an if/else merge, a loop-carried value, break, continue and
  # discard each show a phi in the selected IR.  The phi is lowered by the
  # first pass, so the check reads the pre-pipeline "--- select ---" dump.
  test(
    'lco_phi_shapes',
    prog_python,
    args : [
      files('tests/test_phi_shapes.py'),
      lco_glsl_compile,
    ],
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
  )
endif
