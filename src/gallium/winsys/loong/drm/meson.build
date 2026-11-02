# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT

libloongwinsys = static_library(
  'loongwinsys',
  files('loong_drm_screen.c'),
  include_directories : [
    inc_src, inc_include, inc_gallium, inc_gallium_aux,
    inc_gallium_drivers, inc_gallium_winsys,
  ],
  dependencies : [idep_loong_common],
)
