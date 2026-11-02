# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT

loongvk_entrypoints = custom_target(
  'loongvk_entrypoints',
  input : [vk_entrypoints_gen, vk_api_xml],
  output : ['loongvk_entrypoints.h', 'loongvk_entrypoints.c'],
  command : [
    prog_python, '@INPUT0@', '--xml', '@INPUT1@', '--proto', '--weak',
    '--out-h', '@OUTPUT0@', '--out-c', '@OUTPUT1@', '--prefix', 'loongvk',
    '--beta', with_vulkan_beta.to_string(),
  ],
  depend_files : vk_entrypoints_gen_depend_files,
)

loongvk_files = files(
  'loongvk_buffer_view.c',
  'loongvk_capabilities.c',
  'loongvk_cmd_buffer.c',
  'loongvk_aql.c',
  'loongvk_compute.c',
  'loongvk_cs_order.c',
  'loongvk_cs_kernarg.c',
  'loongvk_cs_limits.c',
  'loongvk_kd.c',
  'loongvk_mcs.c',
  'loongvk_descriptor_set.c',
  'loongvk_device.c',
  'loongvk_draw.c',
  'loongvk_errors.c',
  'loongvk_event.c',
  'loongvk_format.c',
  'loongvk_bc.c',
  'loongvk_etc.c',
  'loongvk_instance.c',
  'loongvk_meta.c',
  'loongvk_image_view.c',
  'loongvk_memory.c',
  'loongvk_memory_policy.c',
  'loongvk_physical_device.c',
  'loongvk_query.c',
  'loongvk_resource.c',
  'loongvk_sampler.c',
  'loongvk_shader.c',
  'loongvk_submit.c',
  'loongvk_transfer.c',
  'loongvk_wsi.c',
)

loongvk_deps = [
  dep_libdrm,
  dep_libdrm_loonggpu,
  idep_lco_compiler,
  idep_loong_common,
  idep_mesautil,
  idep_nir,
  idep_vulkan_runtime,
  idep_vulkan_util,
  idep_vulkan_wsi,
  idep_vulkan_wsi_headers,
]

libloongvk = static_library(
  'loongvk',
  [loongvk_entrypoints, loongvk_files],
  include_directories : [inc_include, inc_src],
  dependencies : loongvk_deps,
  gnu_symbol_visibility : 'hidden',
)

loongvk_tests = executable(
  'loongvk_tests',
  files(
    'tests/test_loongvk_aql.c',
    'tests/test_loongvk_capabilities.c',
    'tests/test_loongvk_cs_order.c',
    'tests/test_loongvk_cs_kernarg.c',
    'tests/test_loongvk_errors.c',
    'tests/test_loongvk_kd.c',
    'tests/test_loongvk_mcs.c',
    'tests/test_loongvk_format.c',
    'tests/test_loongvk_shader.c',
  ),
  include_directories : [inc_include, inc_src],
  link_with : libloongvk,
  dependencies : loongvk_deps,
)

test('loongvk_tests', loongvk_tests, suite : ['loonggpu'])

libvulkan_loongvk = shared_library(
  'vulkan_loongvk',
  link_whole : [libloongvk],
  link_args : [ld_args_build_id, ld_args_bsymbolic, ld_args_gc_sections],
  gnu_symbol_visibility : 'hidden',
  install : true,
)

loongvk_icd_file_name = libname_prefix + 'vulkan_loongvk.' + libname_suffix

loongvk_icd = custom_target(
  'loongvk_icd',
  input : [vk_icd_gen, vk_api_xml],
  output : 'loongvk_icd.' + vulkan_manifest_suffix,
  command : [
    prog_python, '@INPUT0@',
    '--api-version', '1.3', '--xml', '@INPUT1@',
    '--sizeof-pointer', sizeof_pointer,
    '--icd-lib-path', vulkan_icd_lib_path,
    '--icd-filename', loongvk_icd_file_name,
    '--out', '@OUTPUT@',
  ],
  build_by_default : true,
  install_dir : with_vulkan_icd_dir,
  install_tag : 'runtime',
  install : true,
)

loongvk_dev_icd_name = 'loongvk_devenv_icd.@0@.json'.format(host_machine.cpu())
loongvk_dev_icd = custom_target(
  'loongvk_dev_icd',
  input : [vk_icd_gen, vk_api_xml],
  output : loongvk_dev_icd_name,
  command : [
    prog_python, '@INPUT0@',
    '--api-version', '1.3', '--xml', '@INPUT1@',
    '--sizeof-pointer', sizeof_pointer,
    '--icd-lib-path', meson.current_build_dir(),
    '--icd-filename', loongvk_icd_file_name,
    '--out', '@OUTPUT@',
  ],
  build_by_default : true,
)

devenv.append('VK_DRIVER_FILES', loongvk_dev_icd.full_path())