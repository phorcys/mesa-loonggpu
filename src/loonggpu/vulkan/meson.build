# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT

loonggpu_entrypoints = custom_target(
  'loonggpu_entrypoints',
  input : [vk_entrypoints_gen, vk_api_xml],
  output : ['loonggpu_entrypoints.h', 'loonggpu_entrypoints.c'],
  command : [
    prog_python, '@INPUT0@', '--xml', '@INPUT1@', '--proto', '--weak',
    '--out-h', '@OUTPUT0@', '--out-c', '@OUTPUT1@', '--prefix', 'loonggpu',
    '--beta', with_vulkan_beta.to_string(),
  ],
  depend_files : vk_entrypoints_gen_depend_files,
)

libloonggpu_icd = static_library(
  'loonggpu_icd',
  [
    loonggpu_entrypoints,
    vk_format_info[1],
    files(
      'loonggpu_buffer.c',
      'loonggpu_buffer_view.c',
      'loonggpu_cmd_buffer.c',
      'loonggpu_event.c',
      'loonggpu_etc.c',
      'loonggpu_descriptor.c',
      'loonggpu_draw.c',
      'loonggpu_clip.c',
      'loonggpu_transfer.c',
      'loonggpu_resolve.c',
      'loonggpu_depth_clear.c',
      'loonggpu_gfx_root.c',
      'loonggpu_image.c',
      'loonggpu_memory.c',
      'loonggpu_fence.c',
      'loonggpu_instance.c',
      'loonggpu_display.c',
      'loonggpu_pipeline.c',
      'loonggpu_ycbcr.c',
      'loonggpu_pipeline_cache.c',
      'loonggpu_query.c',
      'loonggpu_semaphore.c',
      'loonggpu_wsi.c',
      'loonggpu_physical_device.c',
      'loonggpu_device.c',
      'loonggpu_sparse.c',
    ),
  ],
  include_directories : [inc_include, inc_src],
  dependencies : [
    dep_libdrm,
    idep_loonggpu_vkcore,
    idep_vulkan_runtime,
    idep_vulkan_wsi,
    idep_vulkan_util,
    idep_mesautil,
  ],
  gnu_symbol_visibility : 'hidden',
)

libvulkan_loonggpu = shared_library(
  'vulkan_loonggpu',
  link_whole : [libloonggpu_icd],
  link_args : [ld_args_build_id, ld_args_bsymbolic, ld_args_gc_sections],
  gnu_symbol_visibility : 'hidden',
  install : true,
)

loonggpu_icd_file_name = libname_prefix + 'vulkan_loonggpu.' + libname_suffix

if with_tests
  test(
    'loonggpu_clip_tests',
    executable(
      'loonggpu_clip_tests', files('tests/test_loonggpu_clip.c'),
      link_with : libloonggpu_icd, c_args : ['-UNDEBUG'],
    ),
    suite : ['loonggpu-offline'],
  )
  test(
    'loonggpu_image_blit_tests',
    executable(
      'loonggpu_image_blit_tests',
      files('tests/test_loonggpu_image_blit.c'),
      sources : [loonggpu_entrypoints[0], lco_opcodes_h, lco_builder_h, lg200_isa_h],
      link_with : libloonggpu_icd,
      include_directories : [inc_src, inc_include],
      dependencies : [dep_libdrm, idep_loonggpu_vkcore, idep_vulkan_runtime,
                      idep_vulkan_util, idep_mesautil],
      c_args : ['-UNDEBUG', '-ffunction-sections', '-fdata-sections'],
      link_args : [ld_args_gc_sections],
    ),
    suite : ['loonggpu-offline'],
  )
  test(
    'loonggpu_image_runtime_tests',
    executable(
      'loonggpu_image_runtime_tests',
      files('tests/test_loonggpu_image_runtime.c'),
      sources : [loonggpu_entrypoints[0], lco_opcodes_h, lco_builder_h, lg200_isa_h],
      link_with : libloonggpu_icd,
      include_directories : [inc_src, inc_include],
      dependencies : [dep_libdrm, idep_loonggpu_vkcore, idep_vulkan_runtime,
                      idep_vulkan_util, idep_mesautil],
      c_args : ['-UNDEBUG', '-ffunction-sections', '-fdata-sections'],
      link_args : [ld_args_gc_sections],
    ),
    suite : ['loonggpu-offline'],
  )
  test(
    'loonggpu_command_sync_tests',
    executable(
      'loonggpu_command_sync_tests',
      files('tests/test_loonggpu_command_sync.c'),
      sources : [loonggpu_entrypoints[0], lco_opcodes_h, lco_builder_h, lg200_isa_h],
      link_with : libloonggpu_icd,
      include_directories : [inc_src, inc_include],
      dependencies : [dep_libdrm, idep_loonggpu_vkcore, idep_vulkan_runtime,
                      idep_vulkan_util, idep_mesautil],
      c_args : ['-UNDEBUG', '-ffunction-sections', '-fdata-sections'],
      link_args : [ld_args_gc_sections],
    ),
    suite : ['loonggpu-offline'],
  )
  test(
    'loonggpu_command_storage_tests',
    executable(
      'loonggpu_command_storage_tests',
      files('tests/test_loonggpu_command_storage.c'),
      sources : [loonggpu_entrypoints[0], lco_opcodes_h, lco_builder_h, lg200_isa_h],
      link_with : libloonggpu_icd,
      include_directories : [inc_src, inc_include],
      dependencies : [dep_libdrm, idep_loonggpu_vkcore, idep_vulkan_runtime,
                      idep_vulkan_util, idep_mesautil],
      c_args : ['-UNDEBUG', '-ffunction-sections', '-fdata-sections'],
      link_args : [ld_args_gc_sections],
    ),
    suite : ['loonggpu-offline'],
  )
  test(
    'loonggpu_dispatch_order_tests',
    executable(
      'loonggpu_dispatch_order_tests',
      files('tests/test_loonggpu_dispatch_order.c'),
      sources : [loonggpu_entrypoints[0], lco_opcodes_h, lco_builder_h, lg200_isa_h],
      link_with : libloonggpu_icd,
      include_directories : [inc_src, inc_include],
      dependencies : [dep_libdrm, idep_loonggpu_vkcore, idep_vulkan_runtime,
                      idep_vulkan_util, idep_mesautil],
      c_args : ['-UNDEBUG', '-ffunction-sections', '-fdata-sections'],
      link_args : [ld_args_gc_sections],
    ),
    suite : ['loonggpu-offline'],
  )
  test(
    'loonggpu_push_state_tests',
    executable(
      'loonggpu_push_state_tests',
      files('tests/test_loonggpu_push_state.c'),
      sources : [loonggpu_entrypoints[0], lco_opcodes_h, lco_builder_h, lg200_isa_h],
      link_with : libloonggpu_icd,
      include_directories : [inc_src, inc_include],
      dependencies : [dep_libdrm, idep_loonggpu_vkcore, idep_vulkan_runtime,
                      idep_vulkan_util, idep_mesautil],
      c_args : ['-UNDEBUG', '-ffunction-sections', '-fdata-sections'],
      link_args : [ld_args_gc_sections],
    ),
    suite : ['loonggpu-offline'],
  )
  loonggpu_graphics_retry_tests = executable(
    'loonggpu_graphics_retry_tests',
    files('tests/test_loonggpu_graphics_retry.c'),
    include_directories : [inc_src, inc_include],
    dependencies : [idep_loong_common, idep_vulkan_util],
    c_args : ['-UNDEBUG'],
  )
  # The DAG scheduler compiles the oversized fragment several times for the
  # budget, cancellation and identical-payload recovery checks.
  test('loonggpu_graphics_retry_tests', loonggpu_graphics_retry_tests,
       suite : ['loonggpu-offline'], timeout : 120)

  loonggpu_descriptor_state_tests = executable(
    'loonggpu_descriptor_state_tests',
    files('tests/test_loonggpu_descriptor_state.c'),
    sources : [loonggpu_entrypoints[0], lco_opcodes_h, lco_builder_h, lg200_isa_h],
    link_with : libloonggpu_icd,
    include_directories : [inc_src, inc_include],
    dependencies : [dep_libdrm, idep_loonggpu_vkcore, idep_vulkan_runtime,
                    idep_vulkan_util, idep_mesautil],
    c_args : ['-UNDEBUG', '-ffunction-sections', '-fdata-sections'],
    link_args : [ld_args_gc_sections, '-Wl,--wrap=lco_compile_shader_nir_with_budget'],
  )
  test('loonggpu_descriptor_state_tests', loonggpu_descriptor_state_tests, suite : ['loonggpu-offline'])
  if prog_glslang.found()
    rgb_cache_vs = custom_target(
      'loonggpu_vertex_rgb_cache_spv',
      input : 'tests/shaders/rgb-cache.vert', output : 'rgb-cache.spv',
      build_by_default : true,
      command : [prog_glslang, '-V', '@INPUT@', '-o', '@OUTPUT@'],
    )
    test(
      'loonggpu_vertex_rgb_cache', loonggpu_descriptor_state_tests,
      args : ['--rgb-cache', rgb_cache_vs], suite : ['loonggpu-offline'],
    )
    test(
      'loonggpu_vertex_scratch_pressure', prog_python,
      args : [files('tests/test_vertex_scratch_pressure.py'), prog_glslang.full_path(), loonggpu_graphics_retry_tests],
      suite : ['loonggpu-offline'], timeout : 120,
    )
    test(
      'loonggpu_graphics_retry_cache', prog_python,
      args : [files('tests/test_graphics_retry_cache.py'), prog_glslang.full_path(), loonggpu_descriptor_state_tests],
      suite : ['loonggpu-offline'], timeout : 120,
    )
  endif
  test(
    'loonggpu_binding_errors_tests',
    executable(
      'loonggpu_binding_errors_tests',
      files('tests/test_loonggpu_binding_errors.c'),
      sources : [loonggpu_entrypoints[0], lco_opcodes_h, lco_builder_h, lg200_isa_h],
      link_with : libloonggpu_icd,
      include_directories : [inc_src, inc_include],
      dependencies : [dep_libdrm, idep_loonggpu_vkcore, idep_vulkan_runtime,
                      idep_vulkan_util, idep_mesautil],
      c_args : ['-UNDEBUG', '-ffunction-sections', '-fdata-sections'],
      link_args : [ld_args_gc_sections],
    ),
    suite : ['loonggpu-offline'],
  )
  test(
    'loonggpu_bo_errors_tests',
    executable(
      'loonggpu_bo_errors_tests',
      files('tests/test_loonggpu_bo_errors.c'),
      sources : [loonggpu_entrypoints[0], lco_opcodes_h, lco_builder_h, lg200_isa_h],
      link_with : libloonggpu_icd,
      include_directories : [inc_src, inc_include],
      dependencies : [dep_libdrm, idep_loonggpu_vkcore, idep_vulkan_runtime,
                      idep_vulkan_util, idep_mesautil],
      c_args : ['-UNDEBUG', '-ffunction-sections', '-fdata-sections'],
      link_args : [ld_args_gc_sections],
    ),
    suite : ['loonggpu-offline'],
  )
  test(
    'loonggpu_core_surface_tests',
    executable(
      'loonggpu_core_surface_tests',
      files('tests/test_loonggpu_core_surface.c'),
      sources : [loonggpu_entrypoints[0], lco_opcodes_h, lco_builder_h, lg200_isa_h],
      link_with : libloonggpu_icd,
      include_directories : [inc_src, inc_include],
      dependencies : [dep_libdrm, idep_loonggpu_vkcore, idep_vulkan_runtime,
                      idep_vulkan_util, idep_mesautil],
      c_args : ['-UNDEBUG', '-ffunction-sections', '-fdata-sections'],
      link_args : [ld_args_gc_sections],
    ),
    suite : ['loonggpu-offline', 'loonggpu'],
  )
  test(
    'loonggpu_submit_errors_tests',
    executable(
      'loonggpu_submit_errors_tests',
      files('tests/test_loonggpu_submit_errors.c'),
      sources : [loonggpu_entrypoints[0], lco_opcodes_h, lco_builder_h, lg200_isa_h],
      link_with : libloonggpu_icd,
      include_directories : [inc_src, inc_include],
      dependencies : [dep_libdrm, idep_loonggpu_vkcore, idep_vulkan_runtime,
                      idep_vulkan_util, idep_mesautil],
      c_args : ['-UNDEBUG', '-ffunction-sections', '-fdata-sections'],
      link_args : [ld_args_gc_sections],
    ),
    suite : ['loonggpu-offline'],
  )
  test(
    'loonggpu_indirect_execution_tests',
    executable(
      'loonggpu_indirect_execution_tests',
      files('tests/test_loonggpu_indirect_execution.c'),
      sources : [loonggpu_entrypoints[0], lco_opcodes_h, lco_builder_h, lg200_isa_h],
      link_with : libloonggpu_icd,
      include_directories : [inc_src, inc_include],
      dependencies : [dep_libdrm, idep_loonggpu_vkcore, idep_vulkan_runtime,
                      idep_vulkan_util, idep_mesautil],
      c_args : ['-UNDEBUG', '-ffunction-sections', '-fdata-sections'],
      link_args : [ld_args_gc_sections],
    ),
    suite : ['loonggpu-offline'],
  )
  test(
    'loonggpu_mapped_memory_tests',
    executable(
      'loonggpu_mapped_memory_tests',
      files('tests/test_loonggpu_mapped_memory.c'),
      sources : [loonggpu_entrypoints[0], lco_opcodes_h, lco_builder_h, lg200_isa_h],
      link_with : libloonggpu_icd,
      include_directories : [inc_src, inc_include],
      dependencies : [dep_libdrm, idep_loonggpu_vkcore, idep_vulkan_runtime,
                      idep_vulkan_util, idep_mesautil],
      c_args : ['-UNDEBUG', '-ffunction-sections', '-fdata-sections'],
      link_args : [ld_args_gc_sections],
    ),
    suite : ['loonggpu-offline'],
  )
  test(
    'loonggpu_cpu_access_tests',
    executable(
      'loonggpu_cpu_access_tests',
      files('tests/test_loonggpu_cpu_access.c'),
      sources : [loonggpu_entrypoints[0], lco_opcodes_h, lco_builder_h, lg200_isa_h],
      link_with : libloonggpu_icd,
      include_directories : [inc_src, inc_include],
      dependencies : [dep_libdrm, idep_loonggpu_vkcore, idep_vulkan_runtime,
                      idep_vulkan_util, idep_mesautil],
      c_args : ['-UNDEBUG', '-ffunction-sections', '-fdata-sections'],
      link_args : [ld_args_gc_sections],
    ),
    suite : ['loonggpu-offline'],
  )
  test(
    'loonggpu_depth_clear_tests',
    executable(
      'loonggpu_depth_clear_tests',
      files('tests/test_loonggpu_depth_clear.c'),
      sources : [loonggpu_entrypoints[0], lco_opcodes_h, lco_builder_h, lg200_isa_h],
      link_with : libloonggpu_icd,
      include_directories : [inc_src, inc_include],
      dependencies : [dep_libdrm, idep_loonggpu_vkcore, idep_vulkan_runtime,
                      idep_vulkan_util, idep_mesautil],
      c_args : ['-UNDEBUG', '-ffunction-sections', '-fdata-sections'],
      link_args : [ld_args_gc_sections],
    ),
    suite : ['loonggpu-offline'],
  )
  test(
    'loonggpu_memory_fd_tests',
    executable(
      'loonggpu_memory_fd_tests',
      files('tests/test_loonggpu_memory_fd.c'),
      sources : [loonggpu_entrypoints[0], lco_opcodes_h, lco_builder_h, lg200_isa_h],
      link_with : libloonggpu_icd,
      include_directories : [inc_src, inc_include],
      dependencies : [dep_libdrm, idep_loonggpu_vkcore, idep_vulkan_runtime,
                      idep_vulkan_util, idep_mesautil],
      # This fixture includes the ICD and its callers in one translation unit.
      # Vulkan pNext traversal aliases typed structs through VkBaseOutStructure;
      # do not let whole-unit alias analysis discard the caller's sType stores.
      c_args : ['-UNDEBUG', '-ffunction-sections', '-fdata-sections',
                '-fno-strict-aliasing'],
      link_args : [ld_args_gc_sections],
    ),
    suite : ['loonggpu-offline'],
  )
  test(
    'loonggpu_external_sync_tests',
    executable(
      'loonggpu_external_sync_tests',
      files('tests/test_loonggpu_external_sync.c'),
      sources : [loonggpu_entrypoints[0], lco_opcodes_h, lco_builder_h, lg200_isa_h],
      link_with : libloonggpu_icd,
      include_directories : [inc_src, inc_include],
      dependencies : [dep_libdrm, idep_loonggpu_vkcore, idep_vulkan_runtime,
                      idep_vulkan_util, idep_mesautil],
      c_args : ['-UNDEBUG', '-ffunction-sections', '-fdata-sections'],
      link_args : [ld_args_gc_sections],
    ),
    suite : ['loonggpu-offline'],
  )
  test(
    'loonggpu_wait_fanin_tests',
    executable(
      'loonggpu_wait_fanin_tests',
      files('tests/test_loonggpu_wait_fanin.c'),
      sources : [loonggpu_entrypoints[0], lco_opcodes_h, lco_builder_h, lg200_isa_h],
      link_with : libloonggpu_icd,
      include_directories : [inc_src, inc_include],
      dependencies : [dep_libdrm, idep_loonggpu_vkcore, idep_vulkan_runtime,
                      idep_vulkan_util, idep_mesautil],
      c_args : ['-UNDEBUG', '-ffunction-sections', '-fdata-sections'],
      link_args : [ld_args_gc_sections],
    ),
    suite : ['loonggpu-offline'],
  )
  test(
    'loonggpu_native_queue_tests',
    executable(
      'loonggpu_native_queue_tests',
      files('tests/test_loonggpu_native_queue.c'),
      sources : [loonggpu_entrypoints[0], lco_opcodes_h, lco_builder_h, lg200_isa_h],
      link_with : libloonggpu_icd,
      include_directories : [inc_src, inc_include],
      dependencies : [dep_libdrm, idep_loonggpu_vkcore, idep_vulkan_runtime,
                      idep_vulkan_wsi, idep_vulkan_util, idep_mesautil],
      c_args : ['-UNDEBUG', '-ffunction-sections', '-fdata-sections'],
      link_args : [ld_args_gc_sections],
    ),
    suite : ['loonggpu-offline'],
  )
  test(
    'loonggpu_command_runtime_tests',
    executable(
      'loonggpu_command_runtime_tests',
      files('tests/test_loonggpu_command_runtime.c'),
      sources : [loonggpu_entrypoints[0], lco_opcodes_h, lco_builder_h, lg200_isa_h],
      link_with : libloonggpu_icd,
      include_directories : [inc_src, inc_include],
      dependencies : [dep_libdrm, idep_loonggpu_vkcore, idep_vulkan_runtime,
                      idep_vulkan_util, idep_mesautil],
      c_args : ['-UNDEBUG', '-ffunction-sections', '-fdata-sections'],
      link_args : [ld_args_gc_sections],
    ),
    suite : ['loonggpu-offline'],
  )
  test(
    'loonggpu_host_sync_tests',
    executable(
      'loonggpu_host_sync_tests',
      files('tests/test_loonggpu_host_sync.c'),
      sources : [loonggpu_entrypoints[0], lco_opcodes_h, lco_builder_h, lg200_isa_h],
      link_with : libloonggpu_icd,
      include_directories : [inc_src, inc_include],
      dependencies : [dep_libdrm, idep_loonggpu_vkcore, idep_vulkan_runtime,
                      idep_vulkan_util, idep_mesautil],
      c_args : ['-UNDEBUG', '-ffunction-sections', '-fdata-sections'],
      link_args : [ld_args_gc_sections],
    ),
    suite : ['loonggpu-offline'],
  )
  test(
    'loonggpu_async_frontend_bind_tests',
    executable(
      'loonggpu_async_frontend_bind_tests',
      files('tests/test_loonggpu_async_bind.c'),
      sources : [loonggpu_entrypoints[0], lco_opcodes_h, lco_builder_h, lg200_isa_h,
                 vk_format_info[1], files('loonggpu_etc.c')],
      link_with : libloonggpu_icd,
      include_directories : [inc_src, inc_include],
      dependencies : [dep_libdrm, idep_loonggpu_vkcore, idep_vulkan_runtime,
                      idep_vulkan_util, idep_mesautil],
      c_args : ['-UNDEBUG', '-ffunction-sections', '-fdata-sections'],
      link_args : [ld_args_gc_sections],
    ),
    suite : ['loonggpu-offline'],
  )
  test(
    'loonggpu_compute_submit_tests',
    executable(
      'loonggpu_compute_submit_tests',
      files('tests/test_loonggpu_compute_submit.c'),
      sources : [loonggpu_entrypoints[0], lco_opcodes_h, lco_builder_h, lg200_isa_h],
      link_with : libloonggpu_icd,
      include_directories : [inc_src, inc_include],
      dependencies : [dep_libdrm, idep_loonggpu_vkcore, idep_vulkan_runtime,
                      idep_vulkan_util, idep_mesautil],
      c_args : ['-UNDEBUG', '-ffunction-sections', '-fdata-sections'],
      link_args : [ld_args_gc_sections],
    ),
    suite : ['loonggpu-offline'],
  )
  test(
    'loonggpu_gpu_transfer_tests',
    executable(
      'loonggpu_gpu_transfer_tests',
      files('tests/test_loonggpu_gpu_transfer.c'),
      sources : [loonggpu_entrypoints[0], lco_opcodes_h, lco_builder_h, lg200_isa_h],
      link_with : libloonggpu_icd,
      include_directories : [inc_src, inc_include],
      dependencies : [dep_libdrm, idep_loonggpu_vkcore, idep_vulkan_runtime,
                      idep_vulkan_util, idep_mesautil],
      c_args : ['-UNDEBUG', '-ffunction-sections', '-fdata-sections'],
      link_args : [ld_args_gc_sections],
    ),
    suite : ['loonggpu-offline'],
  )
  sparse_bind_tests = executable(
    'loonggpu_sparse_bind_tests',
    files('tests/test_loonggpu_sparse_bind.c'),
    sources : [loonggpu_entrypoints[0], lco_opcodes_h, lco_builder_h, lg200_isa_h],
    link_whole : libloonggpu_icd,
    include_directories : [inc_src, inc_include],
    dependencies : [dep_libdrm, idep_loonggpu_vkcore, idep_vulkan_runtime.partial_dependency(includes : true, compile_args : true),
                    idep_vulkan_util, idep_mesautil],
    c_args : ['-UNDEBUG', '-ffunction-sections', '-fdata-sections'],
    link_args : [ld_args_gc_sections, '-Wl,--wrap=loonggpu_winsys_sparse_create'],
  )
  test('loonggpu_sparse_bind_tests', sparse_bind_tests, suite : ['loonggpu-offline'])
  test(
    'loonggpu_vulkan_core_gap',
    prog_python,
    args : [files('tests/verify_vulkan_core_gap.py')],
    suite : ['loonggpu-offline', 'loonggpu'],
  )
  test(
    'loonggpu_vuid_errors',
    prog_python,
    args : [files('tests/verify_vuid_errors.py')],
    suite : ['loonggpu-offline'],
  )
endif

loonggpu_icd = custom_target(
  'loonggpu_icd',
  input : vk_icd_gen,
  output : 'loonggpu_icd.' + vulkan_manifest_suffix,
  command : [
    prog_python, '@INPUT0@',
    '--api-version', '1.3.0',
    '--sizeof-pointer', sizeof_pointer,
    '--icd-lib-path', vulkan_icd_lib_path,
    '--icd-filename', loonggpu_icd_file_name,
    '--out', '@OUTPUT@',
  ],
  build_by_default : true,
  install_dir : with_vulkan_icd_dir,
  install_tag : 'runtime',
  install : true,
)

loonggpu_dev_icd_name = 'loonggpu_devenv_icd.@0@.json'.format(host_machine.cpu())
loonggpu_dev_icd = custom_target(
  'loonggpu_dev_icd',
  input : vk_icd_gen,
  output : loonggpu_dev_icd_name,
  command : [
    prog_python, '@INPUT0@',
    '--api-version', '1.3.0',
    '--sizeof-pointer', sizeof_pointer,
    '--icd-lib-path', meson.current_build_dir(),
    '--icd-filename', loonggpu_icd_file_name,
    '--out', '@OUTPUT@',
  ],
  build_by_default : true,
)

devenv.append('VK_DRIVER_FILES', loonggpu_dev_icd.full_path())

if with_tests
  # LG200_SPARSE_TESTS=1 meson test -C build-vk --suite loonggpu-sparse
  sparse_env = {
    'MESA_SHADER_CACHE_DISABLE' : 'true',
    'VK_DRIVER_FILES' : loonggpu_dev_icd.full_path(),
    'VK_ICD_FILENAMES' : loonggpu_dev_icd.full_path(),
  }
  sparse_runner = files('tests/run_sparse.py')
  foreach mode : ['xdma', 'opaque-image', 'tiled']
    test(
      'loonggpu_sparse_' + mode, prog_python,
      args : [sparse_runner, sparse_bind_tests, '--lg200-' + mode],
      depends : [loonggpu_dev_icd, libvulkan_loonggpu],
      suite : 'loonggpu-sparse', env : sparse_env, is_parallel : false, timeout : 45,
    )
  endforeach

  sparse_loader = dependency('vulkan', required : false)
  if prog_glslang.found() and sparse_loader.found()
    sparse_feedback_spv = custom_target(
      'loonggpu_sparse_feedback_spv',
      input : 'tests/shaders/sparse_feedback.comp',
      output : 'sparse_feedback.spv',
      command : [prog_glslang, '-V', '@INPUT@', '-o', '@OUTPUT@'],
      build_by_default : true,
    )
    sparse_feedback = executable(
      'loonggpu_sparse_feedback', 'tests/test_sparse_feedback.c',
      dependencies : sparse_loader, c_args : ['-UNDEBUG'],
    )
    test(
      'loonggpu_sparse_feedback', prog_python,
      args : [sparse_runner, sparse_feedback, sparse_feedback_spv],
      depends : [loonggpu_dev_icd, libvulkan_loonggpu],
      suite : 'loonggpu-sparse', env : sparse_env, is_parallel : false, timeout : 45,
    )
  endif
endif
