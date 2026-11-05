# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT

lg200_isa_h = custom_target(
  'lg200_isa.h',
  input : ['gen_lg200_isa.py', 'lg200.xml'],
  output : 'lg200_isa.h',
  command : [prog_python, '@INPUT0@', '--header', '@INPUT1@'],
  capture : true,
)

lg200_isa_c = custom_target(
  'lg200_isa.c',
  input : ['gen_lg200_isa.py', 'lg200.xml'],
  output : 'lg200_isa.c',
  command : [prog_python, '@INPUT0@', '--source', '@INPUT1@'],
  capture : true,
)

liblg200_isa = static_library(
  'lg200_isa',
  lg200_isa_c,
  sources : lg200_isa_h,
  include_directories : include_directories('.'),
  gnu_symbol_visibility : 'hidden',
)

idep_lg200_isa = declare_dependency(
  include_directories : include_directories('.'),
  link_with : liblg200_isa,
  sources : lg200_isa_h,
)

if with_tests
  test(
    'lg200_xml_provenance',
    prog_python,
    args : [files('tests/test_xml_provenance.py')],
    suite : ['loonggpu-offline'],
  )
  # Verify the codec view against the pinned LG200 instruction registry.
  test(
    'lg200_xml_strict',
    prog_python,
    args : [
      files('gen_lg200_xml.py'),
      '--check',
      '--strict',
      '--xml', files('lg200.xml'),
    ],
    suite : ['loonggpu'],
  )

  test(
    'lg200_isa_tests',
    executable(
      'lg200_isa_tests',
      files('tests/test_lg200_isa.c'),
      dependencies : idep_lg200_isa,
    ),
    suite : ['loonggpu'],
  )
endif
