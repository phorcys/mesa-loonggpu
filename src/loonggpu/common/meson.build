# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT

dep_loonggpu_v2 = dependency('libdrm_loonggpu', required : false)
loonggpu_ioctl_deps = []
loonggpu_ioctl_args = []
if dep_loonggpu_v2.found() and cc.has_function(
  'loonggpu_v2_vm_bind2', prefix : '#include <loonggpu_v2.h>',
  dependencies : dep_loonggpu_v2,
)
  loonggpu_ioctl_deps += dep_loonggpu_v2
  loonggpu_ioctl_args += '-DHAVE_LIBDRM_LOONGGPU_V2'
endif

libloong_common = static_library(
  'loong_common',
  files(
    'loong_cmd.c',
    'loong_bo_trace.c',
    'loonggpu_ioctl.c',
    'loonggpu_cs_kernarg.c',
    'loonggpu_cs_limits.c',
    'loonggpu_format.c',
    'loonggpu_kd.c',
    'loonggpu_mcs.c',
    'loonggpu_shader.c',
    'loonggpu_shader_texture.c',
    'loonggpu_sync.c',
    'loonggpu_xdma.c',
    'loonggpu_dmabuf.c',
    'loonggpu_submit.c',
    'loonggpu_winsys.c',
    'loong_descriptor.c',
    'loong_pipeline_abi.c',
    'loong_shader_abi.c',
    'loong_shader_upload.c',
    'loong_bpipe.c',
    'loong_xdma.c',
  ),
  include_directories : [inc_src, inc_include],
  dependencies : [
    dep_libdrm, idep_lco_compiler, idep_nir, idep_vtn,
    idep_lg200_cmd_pack, idep_mesautil,
  ] + loonggpu_ioctl_deps,
  c_args : loonggpu_ioctl_args,
  gnu_symbol_visibility : 'hidden',
)

idep_loong_common = declare_dependency(
  include_directories : include_directories('.'),
  link_with : libloong_common,
  dependencies : [
    dep_libdrm, idep_lco_compiler, idep_nir, idep_vtn,
    idep_lg200_cmd_pack, idep_mesautil,
  ] + loonggpu_ioctl_deps,
)

if with_tests
  test(
    'loonggpu_query_tests',
    executable(
      'loonggpu_query_tests',
      files('tests/test_loonggpu_query.c'),
      include_directories : [inc_src, inc_include],
      dependencies : [dep_libdrm],
      c_args : ['-UNDEBUG'],
    ),
    suite : ['loonggpu-offline'],
  )

  test(
    'loonggpu_submit_policy_tests',
    executable(
      'loonggpu_submit_policy_tests',
      files('tests/test_loonggpu_submit_policy.c'),
      sources : [lco_opcodes_h, lco_builder_h, lg200_isa_h],
      include_directories : [inc_src, inc_include,
                             include_directories('../compiler', '../isa')],
      dependencies : [dep_libdrm, idep_nir_headers, idep_lg200_cmd_pack,
                      idep_mesautil],
      c_args : ['-UNDEBUG'],
    ),
    suite : ['loonggpu-offline'],
  )

  test(
    'loonggpu_idle_retirement_tests',
    executable(
      'loonggpu_idle_retirement_tests',
      files('tests/test_loonggpu_idle_retirement.c'),
      sources : [lco_opcodes_h, lco_builder_h, lg200_isa_h],
      include_directories : [inc_src, inc_include,
                             include_directories('../compiler', '../isa')],
      dependencies : [dep_libdrm, idep_nir_headers, idep_lg200_cmd_pack,
                      idep_mesautil],
      c_args : ['-UNDEBUG'],
    ),
    suite : ['loonggpu-offline'],
  )

  test(
    'loonggpu_job_loss_tests',
    executable(
      'loonggpu_job_loss_tests',
      files('tests/test_loonggpu_job_loss.c'),
      sources : [lco_opcodes_h, lco_builder_h, lg200_isa_h],
      include_directories : [inc_src, inc_include,
                             include_directories('../compiler', '../isa')],
      dependencies : [dep_libdrm, idep_nir_headers, idep_lg200_cmd_pack,
                      idep_mesautil],
      c_args : ['-UNDEBUG'],
    ),
    suite : ['loonggpu-offline'],
  )

  test(
    'loonggpu_bo_mapping_tests',
    executable(
      'loonggpu_bo_mapping_tests',
      files('tests/test_loonggpu_bo_mapping.c'),
      sources : [lco_opcodes_h, lco_builder_h, lg200_isa_h],
      include_directories : [inc_src, inc_include,
                             include_directories('../compiler', '../isa')],
      dependencies : [dep_libdrm, idep_nir_headers, idep_lg200_cmd_pack,
                      idep_mesautil],
      c_args : ['-UNDEBUG'],
    ),
    suite : ['loonggpu-offline'],
  )

  test(
    'loonggpu_hazard_lifetime_tests',
    executable(
      'loonggpu_hazard_lifetime_tests',
      files('tests/test_loonggpu_hazard_lifetime.c'),
      sources : [lco_opcodes_h, lco_builder_h, lg200_isa_h],
      include_directories : [inc_src, inc_include,
                             include_directories('../compiler', '../isa')],
      dependencies : [dep_libdrm, idep_nir_headers, idep_lg200_cmd_pack,
                      idep_mesautil],
      c_args : ['-UNDEBUG'],
    ),
    suite : ['loonggpu-offline'],
  )

  test(
    'loonggpu_input_capacity_tests',
    executable(
      'loonggpu_input_capacity_tests',
      files('tests/test_loonggpu_input_capacity.c'),
      sources : [lco_opcodes_h, lco_builder_h, lg200_isa_h],
      include_directories : [inc_src, inc_include,
                             include_directories('../compiler', '../isa')],
      dependencies : [dep_libdrm, idep_nir_headers, idep_lg200_cmd_pack,
                      idep_mesautil],
      c_args : ['-UNDEBUG'],
    ),
    suite : ['loonggpu-offline'],
  )

  test(
    'loonggpu_dmabuf_tests',
    executable(
      'loonggpu_dmabuf_tests',
      files('tests/test_loonggpu_dmabuf.c'),
      sources : [lco_opcodes_h, lco_builder_h, lg200_isa_h],
      include_directories : [inc_src, inc_include,
                             include_directories('../compiler', '../isa')],
      dependencies : [dep_libdrm, idep_nir_headers, idep_lg200_cmd_pack,
                      idep_mesautil],
      c_args : ['-UNDEBUG'],
    ),
    suite : ['loonggpu-offline'],
  )

  test(
    'loonggpu_submit_tests',
    executable(
      'loonggpu_submit_tests',
      files('tests/test_loonggpu_submit.c'),
      sources : [lco_opcodes_h, lco_builder_h, lg200_isa_h],
      include_directories : [inc_src, inc_include,
                             include_directories('../compiler', '../isa')],
      dependencies : [dep_libdrm, idep_nir_headers, idep_lg200_cmd_pack,
                      idep_mesautil],
      c_args : ['-UNDEBUG'],
    ),
    suite : ['loonggpu-offline'],
  )

  test(
    'loonggpu_native_sync_tests',
    executable(
      'loonggpu_native_sync_tests',
      files('tests/test_loonggpu_native_sync.c'),
      include_directories : [inc_src, inc_include],
      dependencies : dep_libdrm,
      c_args : ['-UNDEBUG'],
    ),
    suite : ['loonggpu-offline'],
  )

  test(
    'loonggpu_sync_status_tests',
    executable(
      'loonggpu_sync_status_tests',
      files('tests/test_loonggpu_sync_status.c'),
      include_directories : [inc_src, inc_include],
      dependencies : dep_libdrm,
      c_args : ['-UNDEBUG'],
    ),
    suite : ['loonggpu-offline'],
  )

  test(
    'loonggpu_sync_tests',
    executable(
      'loonggpu_sync_tests',
      files('tests/test_loonggpu_sync.c'),
      include_directories : [inc_src, inc_include],
      dependencies : [dep_libdrm],
      c_args : ['-UNDEBUG'],
    ),
    suite : ['loonggpu-offline'],
  )

  test(
    'loonggpu_winsys_lifetime_tests',
    executable(
      'loonggpu_winsys_lifetime_tests',
      files('tests/test_loonggpu_winsys_lifetime.c'),
      sources : [lco_opcodes_h, lco_builder_h, lg200_isa_h],
      include_directories : [inc_src, inc_include,
                             include_directories('../compiler', '../isa')],
      dependencies : [dep_libdrm, idep_nir_headers, idep_lg200_cmd_pack,
                      idep_mesautil],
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
