# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT

libloongwinsys = static_library(
  'loongwinsys',
  files('loong_drm_screen.c', 'loong_drm_winsys.c'),
  include_directories : [
    inc_src, inc_include, inc_gallium, inc_gallium_aux,
    inc_gallium_drivers, inc_gallium_winsys,
  ],
  dependencies : [idep_loong_common],
)

if with_tests
  test(
    'loong_gallium_adapter_tests',
    executable(
      'loong_gallium_adapter_tests',
      files('../../../../loonggpu/common/tests/test_loong_gallium_adapter.c'),
      c_args : ['-UNDEBUG'],
      include_directories : [inc_src, inc_include],
      dependencies : [idep_loong_common],
    ),
    suite : ['loonggpu-offline'],
    timeout : 45,
  )
endif

if with_tests
  executable(
    'loong_drm_lifecycle',
    files('tests/loong_drm_lifecycle.c'),
    include_directories : [inc_src, inc_include],
    link_with : libloongwinsys,
    dependencies : [idep_loong_common],
  )
endif
