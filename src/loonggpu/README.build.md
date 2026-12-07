# LoongGPU development builds

The Vulkan-only configuration can build the offline LCO tests without a Gallium
driver or an OpenGL API. With `build-tests=true`, Meson includes the GLSL frontend,
requires Flex/Bison, and enables the internal desktop GL context helpers used by
the standalone compiler. This does not enable OpenGL rendering support.

From the Mesa source directory:

```sh
meson setup build -Dvulkan-drivers=loonggpu -Dgallium-drivers= \
  -Dopengl=false -Dgles1=disabled -Dgles2=disabled \
  -Dglx=disabled -Degl=disabled -Dbuild-tests=true
ninja -C build src/loonggpu/vulkan/libvulkan_loonggpu.so \
  src/loonggpu/compiler/lco_glsl_compile src/loonggpu/compiler/lco_nir_compile
```

LoongGPU uses generic libdrm (PRIME, syncobj and ioctl helpers), not a
`libdrm_loonggpu` library. It uses Mesa's common minimum of 2.4.109; other
enabled drivers may raise that requirement. The libdrm fallback therefore
does not request a vendor `loonggpu` Meson option.
If libdrm is installed in a separate development prefix, set `PKG_CONFIG_PATH`
to its `lib/pkgconfig` directory before configuring. A cached dependency in an
existing build directory does not establish that a fresh configuration uses
the same library.

For offline compiler regression tests, set `LOONGGPU_TEST_ICD` to the absolute
path of the current development ICD manifest, with an API version matching the
development driver:

```sh
export MESA_SHADER_CACHE_DISABLE=true
export VK_DRIVER_FILES="${LOONGGPU_TEST_ICD:?set the current development manifest}"
export VK_ICD_FILENAMES="$VK_DRIVER_FILES"
meson test -C build lco_glsl_link_results lco_nir_replay --print-errorlogs
```

The same offline frontend is available with `-Dvulkan-drivers= -Dtools=loonggpu
-Dbuild-tests=true`. A Vulkan-only build with `build-tests=false` does not add
the GLSL frontend or its parser generators for these tests. Compiler test
results establish offline compilation behavior, not GPU execution or Vulkan
version conformance.

For the combined Gallium and Vulkan configuration, use
`-Dgallium-drivers=loong -Dvulkan-drivers=loonggpu -Dbuild-tests=true` with
the same API options shown above. From the source directory run

```sh
src/loonggpu/ci/test-offline.sh build
```

This builds both drivers, selects the build's development ICD and runs the
LoongGPU suites with the default pipeline, the walk allocator and DAG
scheduling. Meson retains separate logs for each run. For the concurrency
case, configure a separate build with `-Db_sanitize=thread` and pass its
directory followed by `thread` to the same script.

The offline CI job archives the Meson logs, including individual test failures,
the concurrency run and the corpus report from the ordinary build.
`meson-logs/lco-coverage.json` contains the compiler and input hashes, aggregate
counts under `summary` and the stages behind each count.

The LG200 hardware run uses the case names in `ci/lg200-feature-cases.tsv`.
The device operator selects the development ICD for the build under review,
runs the named CTS case on its stated stage and checks its image, counter or
buffer oracle. Keep the CTS revision, ICD hash, per-case QPA and device
recovery log with the hardware run. Offline CI can run on an ordinary host.
