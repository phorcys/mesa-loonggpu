# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT

libloonggpu_vkcore = static_library(
  'loonggpu_vkcore',
  files(
    'loonggpu_vk_bo.c',
    'loonggpu_vk_device.c',
    'loonggpu_vk_pipeline.c',
    'loonggpu_vk_submit.c',
  ),
  include_directories : [inc_include, inc_src],
  dependencies : [dep_libdrm, idep_loong_common],
  gnu_symbol_visibility : 'hidden',
)

idep_loonggpu_vkcore = declare_dependency(
  include_directories : include_directories('.'),
  link_with : libloonggpu_vkcore,
  dependencies : [dep_libdrm, idep_loong_common],
)
