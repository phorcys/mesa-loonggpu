# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT

libloong_common = static_library(
  'loong_common',
  files(
    'loong_cmd.c',
    'loong_descriptor.c',
    'loong_drm_winsys.c',
    'loong_pipeline_abi.c',
    'loong_shader_abi.c',
    'loong_shader_upload.c',
    'loong_xdma.c',
  ),
  include_directories : [inc_src, inc_include],
  dependencies : [
    dep_libdrm, dep_libdrm_loonggpu, idep_lco_compiler,
    idep_lg200_cmd_pack, idep_mesautil,
  ],
  gnu_symbol_visibility : 'hidden',
)

idep_loong_common = declare_dependency(
  include_directories : include_directories('.'),
  link_with : libloong_common,
  dependencies : [
    dep_libdrm, dep_libdrm_loonggpu, idep_lco_compiler,
    idep_lg200_cmd_pack, idep_mesautil,
  ],
)

if with_tests
  test(
    'loong_drm_sync_tests',
    executable(
      'loong_drm_sync_tests',
      files('tests/test_loong_drm_sync.c'),
      sources : [lco_opcodes_h, lco_builder_h, lg200_isa_h],
      include_directories : [inc_src, inc_include,
                             include_directories('../compiler', '../isa')],
      dependencies : [dep_libdrm, dep_libdrm_loonggpu,
                      idep_nir_headers, idep_lg200_cmd_pack, idep_mesautil],
      link_args : ['-Wl,--export-dynamic'],
      # The whole test body is assert()-based, and a release build defines
      # NDEBUG, which compiles every assertion away: what is left runs against
      # structs the assertions were supposed to fill in and segfaults in main
      # (measured: "killed by signal 11 SIGSEGV" from meson test, no output).
      c_args : ['-UNDEBUG'],
    ),
    suite : ['loonggpu-offline'],
  )

  test(
    'loong_pipeline_abi_tests',
    executable(
      'loong_pipeline_abi_tests',
      files('tests/test_loong_pipeline_abi.c'),
      include_directories : [inc_src, inc_include],
      dependencies : idep_loong_common,
    ),
    suite : ['loonggpu'],
  )

  # T24: the reclaim authorisation rule, walked over its whole truth table.  Pure
  # header logic, so it runs in the offline suite and needs no device.
  test(
    'loong_result_auth_tests',
    executable(
      'loong_result_auth_tests',
      files('tests/test_loong_result_auth.c'),
      include_directories : [inc_src, inc_include],
      dependencies : idep_loong_common,
    ),
    suite : ['loonggpu-offline'],
  )

  # Separate process on purpose: the ABI environment latch is one-shot, so the
  # test that exercises it must own the first ABI build in its process.
  test(
    'loong_abi_env_latch_tests',
    executable(
      'loong_abi_env_latch_tests',
      files('tests/test_loong_abi_env_latch.c'),
      include_directories : [inc_src, inc_include],
      dependencies : idep_loong_common,
    ),
    suite : ['loonggpu'],
  )
endif
