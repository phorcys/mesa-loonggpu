LoongGPU
========

The Gallium ``loong`` driver and the LoongGPU Vulkan ICD compile shaders for
the Loongson LG200. Both use generic libdrm to communicate with the
``loonggpu`` kernel module.

Building and testing
--------------------

From the Mesa source directory, build both drivers and run their Meson suites
with the default compiler, walk register allocator and DAG scheduler.

.. code-block:: sh

   meson setup build -Dgallium-drivers=loong -Dvulkan-drivers=loonggpu -Dbuild-tests=true
   src/loonggpu/ci/test-offline.sh build

The script selects the build's development ICD and disables the Mesa shader
cache. The compiler tests run offline. The ICD exposes a graphics queue and
exposes a compute queue when the kernel reports native CPIPE support. Set
``LOONG_RENDER_NODE`` to an LG200 render node to include the DRM smoke test.
Vulkan-only builds and the offline GLSL and NIR replay tools are described in
``src/loonggpu/README.build.md``.

Compiler and driver boundaries
------------------------------

The drivers prepare specialized NIR, describe the shader ABI and upload the
machine code, constants and launch resources returned by LCO. Gallium shader
variants live under ``src/gallium/drivers/loong``. Vulkan pipeline compilation,
device feature queries and the pipeline cache live under ``src/loonggpu/vulkan``.
The host command and descriptor layouts are in ``src/loonggpu/genxml/lg200.xml``.
Meson generates ``src/loonggpu/genxml/lg200_cmd_pack.h`` from this file.

``src/loonggpu/compiler`` contains instruction selection, phi and edge-copy
lowering, optimization, register allocation, wait placement and packing.
The shader encoding table in ``src/loonggpu/isa/lg200.xml`` generates
``src/loonggpu/isa/lg200_isa.h`` and ``src/loonggpu/isa/lg200_isa.c``.
To rebuild the host and shader tables in a configured tree, run

.. code-block:: sh

   ninja -C build src/loonggpu/genxml/lg200_cmd_pack.h src/loonggpu/isa/lg200_isa.h src/loonggpu/isa/lg200_isa.c

The instruction reference and its exact-variant scope are linked from
``src/loonggpu/isa/README.md``.

The cache identity includes the compiler build, target and shader ABI versions,
effective code generation options and driver-specific shader inputs.
``lco_flags.def`` records the type, default and cache effect of each compiler
option. The outer compiler request snapshots these options for nested
compilations and retries.

Debugging and coverage
----------------------

Use ``LCO_DUMP=nir,ir`` to inspect lowering and the packed shader,
``LCO_DUMP_PASS_IR`` to select intermediate passes, and ``LCO_DUMP=ra,spill``
to diagnose allocation. The offline tools emit JSON with ``--stats-json``
for compile outcomes, ``--stats-json-memory`` for allocation accounting and
``--coverage-json`` for selector and encoder observations. Reproduction
commands and corpus scope are in ``src/loonggpu/compiler/README.md``.

The LG200 application corpus pins three glmark2 shader pairs and two vkmark
cube pipelines. On an LG200 runner, collect cold link and pipeline-create CPU
and wall time with the following commands. Set the paths to the captured
glmark2 program directories, the pinned headless vkmark build and data, and
the development drivers. The vkmark build must use the feature and surface
settings recorded in the corpus manifest.

.. code-block:: sh

   ci=src/loonggpu/ci
   python3 "$ci/time-applications.py" --gl-capture "$GLMARK_CAPTURE" \
      --gallium-build "$GALLIUM_BUILD" --icd "$VK_DRIVER_FILES" \
      --vkmark "$VKMARK_BIN" --vkmark-plugins "$VKMARK_PLUGINS" \
      --vkmark-data "$VKMARK_DATA" --cpu "$BENCH_CPU" timings.json
   python3 "$ci/application-trend.py" baseline.json timings.json > comparison.json

Each request warms up once and then runs in a fresh process for each of 30
rounds. Shader caching is disabled. The GLES interval spans glLinkProgram
after both shader compilations. The Vulkan interval spans
vkCreateGraphicsPipelines with a null pipeline cache. Keep the raw JSON
from each build. The comparison checks the input and attachment hashes and
reports per-request P50 and nearest-rank P95 in nanoseconds. A failed, missing
or duplicate observation identifies its round and makes the comparison exit
with an error.

A GitLab schedule with ``LG200_RUNNER_TAG`` selects the tagged LG200 shell
runner for ``loonggpu-application-trend``. Set ``GLMARK_CAPTURE``,
``VKMARK_BIN``, ``VKMARK_PLUGINS``, ``VKMARK_DATA`` and ``BENCH_CPU`` to the
runner's pinned inputs and CPU. The job builds both drivers from the scheduled
revision. Download ``artifacts/loonggpu-trend/timings.json`` for each build.
Set ``LCO_TREND_BASELINE`` to a saved timings file on the runner to also
produce ``comparison.json``, including diagnostics for incomplete samples.

Applications query features on the selected physical device. The Vulkan
feature queries and limits are implemented in ``vulkan/loonggpu_physical_device.c``.
The LG200 device feature cases in ``src/loonggpu/ci/lg200-feature-cases.tsv``
identify CTS programs and the results each checks.

The ICD exposes Vulkan 1.0. Applications can enumerate the device extensions
and queue flags with Vulkan 1.0, and use the advertised
``VK_KHR_get_physical_device_properties2`` instance extension for applicable
property queries. ``VK_EXT_shader_subgroup_ballot`` and
``VK_EXT_shader_subgroup_vote`` are available for the compute and fragment
stages. Core subgroup properties are part of Vulkan 1.1.

For Mesa bug reporting instructions, see :doc:`../bugs`. Include the driver,
Mesa revision, LG200 kernel version and a reproducer. For a Vulkan report,
include the advertised queue flags and API version.
