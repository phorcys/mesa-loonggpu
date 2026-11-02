# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT

# struct loong_debug_flags keeps the A/B control-path knobs (clear_async,
# tiling_mode, ...) behind #ifndef NDEBUG, and both the driver and its tests read
# them: production gates a fast path on clear_async and the tests pin that path
# by assigning the field.  Building them with different NDEBUG settings produced
# a suite that links but cannot observe the knob (and, before that, a tree-wide
# build failure because the field did not exist for the tests at all), so the
# driver and its tests share one setting here.
loong_knob_c_args = ['-UNDEBUG']

libloong = static_library(
  'loong',
  files(
    'loong_batch.c',
    'loong_batch_texture.c',
    'loong_blit.c',
    'loong_border.c',
    'loong_clear.c',
    'loong_context.c',
    'loong_context_error.c',
    'loong_debug.c',
    'loong_draw.c',
    'loong_draw_state.c',
    'loong_fence.c',
    'loong_framebuffer.c',
    'loong_program.c',
    'loong_query.c',
    'loong_resource.c',
    'loong_resource_format.c',
    'loong_screen.c',
    'loong_shader_cache.c',
    'loong_state.c',
    'loong_transfer.c',
    'loong_xfb.c',
    'loong_state_abi.c',
  ),
  include_directories : [
    inc_src, inc_include, inc_gallium, inc_gallium_aux,
  ],
  c_args : loong_knob_c_args,
  dependencies : [
    idep_lco_compiler, idep_lg200_cmd_pack, idep_loong_common,
    idep_mesautil, idep_nir,
  ],
)

driver_loong = declare_dependency(
  compile_args : '-DGALLIUM_LOONG',
  link_with : [libloong, libloongwinsys],
  dependencies : [
    dep_libdrm_loonggpu, idep_lco_compiler, idep_lg200_cmd_pack,
    idep_loong_common,
    idep_mesautil, idep_nir,
  ],
)

if with_tests
  # The A/B control-path knobs in struct loong_debug_flags (clear_async,
  # tiling_mode, ...) sit behind #ifndef NDEBUG in loong_debug.h, and the tests
  # pin those paths by assigning the fields directly.  A release build defines
  # NDEBUG, drops the fields and the tests stop compiling - the tree-wide
  # "meson compile" has been failing on exactly that.  Build the test binaries
  # with the knobs present; production objects keep the release definition.
  loong_test_c_args = loong_knob_c_args
  test(
    'loong_gallium_tests',
    executable(
      'loong_gallium_tests',
      files(
        'tests/test_loong_gallium.c',
        'tests/test_loong_flush_status.c',
        'tests/loong_test_mock.c',
        'tests/loong_test_nir.c',
      ),
      include_directories : [
        inc_src, inc_include, inc_gallium, inc_gallium_aux,
      ],
      c_args : loong_test_c_args,
      link_with : libgallium,
      dependencies : driver_loong,
    ),
    suite : ['loonggpu'],
  )
  test(
    'loong_cmdpack_tests',
    executable(
      'loong_cmdpack_tests',
      files(
        'tests/test_loong_cmdpack.c',
        'tests/loong_test_mock.c',
      ),
      include_directories : [
        inc_src, inc_include, inc_gallium, inc_gallium_aux,
      ],
      link_with : libgallium,
      dependencies : driver_loong,
    ),
    suite : ['loonggpu'],
  )

  test(
    'loong_argabi_tests',
    executable(
      'loong_argabi_tests',
      files(
        'tests/test_loong_argabi.c',
        'tests/loong_test_mock.c',
      ),
      include_directories : [
        inc_src, inc_include, inc_gallium, inc_gallium_aux,
      ],
      link_with : libgallium,
      dependencies : driver_loong,
    ),
    suite : ['loonggpu'],
  )

  test(
    'loong_shadercache_tests',
    executable(
      'loong_shadercache_tests',
      files(
        'tests/test_loong_shadercache.c',
        'tests/loong_test_mock.c',
        'tests/loong_test_nir.c',
      ),
      include_directories : [
        inc_src, inc_include, inc_gallium, inc_gallium_aux,
      ],
      link_with : libgallium,
      dependencies : driver_loong,
    ),
    suite : ['loonggpu'],
  )

  test(
    'loong_transfer_tests',
    executable(
      'loong_transfer_tests',
      files(
        'tests/test_loong_transfer.c',
        'tests/loong_test_mock.c',
      ),
      include_directories : [
        inc_src, inc_include, inc_gallium, inc_gallium_aux,
      ],
      link_with : libgallium,
      dependencies : driver_loong,
    ),
    suite : ['loonggpu'],
  )

  test(
    'loong_query_tests',
    executable(
      'loong_query_tests',
      files(
        'tests/test_loong_query.c',
        'tests/loong_test_mock.c',
      ),
      include_directories : [
        inc_src, inc_include, inc_gallium, inc_gallium_aux,
      ],
      link_with : libgallium,
      dependencies : driver_loong,
    ),
    suite : ['loonggpu'],
  )

  test(
    'loong_clear_tests',
    executable(
      'loong_clear_tests',
      files(
        'tests/test_loong_clear.c',
        'tests/loong_test_mock.c',
      ),
      include_directories : [
        inc_src, inc_include, inc_gallium, inc_gallium_aux,
      ],
      c_args : loong_test_c_args,
      link_with : libgallium,
      dependencies : driver_loong,
    ),
    suite : ['loonggpu'],
  )

  test(
    'loong_border_tests',
    executable(
      'loong_border_tests',
      files(
        'tests/test_loong_border.c',
        'tests/loong_test_mock.c',
      ),
      include_directories : [
        inc_src, inc_include, inc_gallium, inc_gallium_aux,
      ],
      link_with : libgallium,
      dependencies : driver_loong,
    ),
    suite : ['loonggpu'],
  )

  test(
    'loong_screen_tests',
    executable(
      'loong_screen_tests',
      files(
        'tests/test_loong_screen.c',
        'tests/loong_test_mock.c',
      ),
      include_directories : [
        inc_src, inc_include, inc_gallium, inc_gallium_aux,
      ],
      link_with : libgallium,
      dependencies : driver_loong,
    ),
    suite : ['loonggpu'],
  )

  test(
    'loong_drm_smoke',
    executable(
      'loong_drm_smoke',
      files('tests/test_loong_drm.c'),
      include_directories : [
        inc_src, inc_include, inc_gallium, inc_gallium_aux,
        inc_gallium_drivers,
        inc_gallium_winsys,
      ],
      link_with : libgallium,
      dependencies : driver_loong,
    ),
    suite : ['loonggpu'],
  )
  executable(
    'loong_draw_runner',
    files('tests/test_loong_draw.c'),
    include_directories : [
      inc_src, inc_include, inc_gallium, inc_gallium_aux,
      inc_gallium_drivers,
      inc_gallium_winsys,
    ],
    link_with : libgallium,
    dependencies : driver_loong,
  )
endif
