# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT

lg200_cmd_pack = custom_target(
  input : ['gen_lg200_cmd.py', 'lg200.xml', 'lg200_pack_header.h'],
  output : 'lg200_cmd_pack.h',
  command : [prog_python, '@INPUT@'],
  capture : true,
)

idep_lg200_cmd_pack = declare_dependency(
  sources : [lg200_cmd_pack],
  include_directories : include_directories('.'),
)
