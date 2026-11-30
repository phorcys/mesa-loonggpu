# LG200 Vulkan hardware probes

Opt-in programs that talk to the in-tree ICD and the kernel through the real
device.  They are **not** part of any Meson suite: they need device nodes and
they submit real work, so they only run when someone asks for them.

```
tools/run-loonggpu-vk-hw.sh [-C BUILD_DIR] [-n RENDER_NODE] [-o OUT_DIR]
```

* `lg200_vk_probe.c` - device enumeration, queue family, host-visible memory,
  buffer binding, command buffer, submit, fence wait and readback.  This is the
  smallest contract the kernel has to keep for the ICD to work at all.
* `lg200_vk_dispatch.c` - the baseline SPIR-V storage-buffer dispatch and a
  subgroup dispatch built from the same source with
  `LG200_SUBGROUP_PROBE`. The subgroup shader is compiled and validated as
  Vulkan 1.0 from `shaders/subgroup_dispatch.comp`. It checks full and partial
  waves, subgroup ballot and vote, lane reads, and the 64-bit lane masks.
  Compute variants skip with exit 77 when the selected device has no compute
  queue.
  `LG200_CROSS_ENGINE_PROBE` builds the XDMA-fill → CPIPE-dispatch → XDMA-copy
  variant from `shaders/cross_engine.comp`, with Vulkan buffer barriers and
  host readback checking repeated copied values and guard words.
* `lg200_vk_triangle_probe.c` also builds as `LG200_CROSS_PIPE_PROBE`. Its
  fragment shader atomically writes an SSBO value, CPIPE transforms it, and a
  second graphics draw reads it to choose the output color. The probe checks
  both the storage value and rendered pixel across GPIPE → CPIPE → GPIPE
  barriers.
* `lg200_vk_transfer_probe.c` - the transfer paths a rendering probe never
  reaches: `vkCmdUpdateBuffer`, `vkCmdFillBuffer`, `vkCmdCopyBuffer`,
  `vkCmdClearColorImage` and a 2x nearest `vkCmdBlitImage`, each read back and
  checked byte for byte.
* `lg200_vk_triangle_probe.c` - the smallest real rendering test: a classic
  render pass, a graphics pipeline built from `shaders/triangle.vert` and
  `triangle.frag`, a three-vertex draw into a linear colour attachment, and a
  copy/readback that checks the triangle centre is green and the cleared corner
  is red.  A wrong pipeline, a faulting command stream or a lost device would
  show up as wrong pixels or a fence that never signals.
* `lg200_vk_mrt_probe.c` - multiple render targets: one fragment shader
  writes two colour attachments (location 0 red, location 1 green), both
  linear images are copied back, and both are checked.  It covers the per-RT
  fragment-export format table, the multi-attachment colour buffer state and
  per-target blend records.
* `lg200_vk_dynamic_render_probe.c` - the VK_KHR_dynamic_rendering path: a
  pipeline built with VkPipelineRenderingCreateInfo and no render pass draws
  the same triangle through vkCmdBeginRenderingKHR/vkCmdEndRenderingKHR into a
  linear colour image, with a clear and a readback.
* `lg200_vk_textured_probe.c` - the descriptor and image path: a 2x2 linear
  image uploaded with `vkCmdCopyBufferToImage`, a nearest/clamp sampler, a
  combined image sampler descriptor set, a screen-covering triangle whose
  fragment stage samples the texture, and a readback of the four texel
  quadrants.  It is also the regression test for the vertex-stage export fixes
  (unwritten gl_PerVertex members, and storing a varying before gl_Position).
* `lg200_vk_blend_depth_probe.c` - depth test and colour blending: a colour
  target with a D32_SFLOAT depth attachment, four draws (red far z=0.75, green
  near on the left half z=0.25, blue farther on the right half z=0.90, and a
  half-alpha white centre quad) and a readback.  The near green triangle and
  the depth-rejected blue (the right half stays red) prove the depth test, and
  the centre reads BGRA 128 128 255 255, i.e. half-alpha white blended over the
  red half.
* `lg200_vk_cache_probe.c` - pipeline cache create, reuse, export, import and
  merge around a real compute pipeline.  With `LOONGGPU_DEBUG=1` the driver
  prints hit/miss, so the run shows the second creation hitting the cache and the
  pipeline created from imported cache data hitting it too.
* `lg200_wsi_probe.c` - headless surface, swapchain, acquire and present.  The
  driver's only surface is `VK_EXT_headless_surface`; this checks the rest of the
  WSI contract (formats, present mode, image count, acquire/present ordering).
* `lg200_wsi_semantics_probe.c` - the acquire/present edges: acquiring with a
  fence and with a semaphore, consuming that semaphore in a submit, presenting
  with the render-finished wait, and recreating the swapchain with
  `oldSwapchain` while destroying the old one right after creation.
* `lg200_vk_display_probe.c` - enumerates the driver's `VkDisplayKHR` objects,
  prints each connector's name, extent and modes, and reports whether a surface
  can be built for them.
* `lg200_vk_display_pixel_probe.c` - the display WSI end-to-end: creates a
  display platform surface from the enumerated display, fills a SCANOUT image
  with a colour through the transfer path, presents it (atomic plane flip) and
  then reads the CRTC's current framebuffer back to compare the pixels.  It
  changes the screen until the console repaints, so it stays manual.
* `lg200_kms_probe.c` - KMS inventory (connectors, CRTCs, modes, the current
  scanout framebuffer) plus, with `--scanout`, a dumb buffer + framebuffer and a
  `DRM_MODE_ATOMIC_TEST_ONLY` plane update against the live CRTC.  The TEST_ONLY
  commit runs the same atomic check a real flip would and cannot change what the
  display shows.  With \`--flip\` the probe does the real thing instead: it puts a
  test pattern on the live CRTC for two seconds, verifies through
  drmModeGetCrtc() that the CRTC's scanout framebuffer is the new one, then
  restores the previous framebuffer and rectangles.  It is manual on purpose
  because it changes the screen for those two seconds.
