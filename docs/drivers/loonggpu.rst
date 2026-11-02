LoongGPU
========

The LoongGPU drivers provide OpenGL and Vulkan implementations for the
Loongson LG200 GPU.

The OpenGL driver is ``loong`` (Gallium) and the Vulkan driver is ``loongvk``.
Both share the command-stream encoder, the shader ABI and the LCO shader
compiler under ``src/loonggpu``.

Hardware and kernel requirements
--------------------------------

The LG200 is driven by the ``loonggpu`` kernel module, which is not part of the
upstream kernel tree.  Userspace talks to it through ``libdrm_loonggpu``, so the
drivers need libdrm 2.4.135 or newer built with the ``loonggpu`` component.

Building
--------

.. code-block:: sh

   meson setup build -Dgallium-drivers=loong -Dvulkan-drivers=loongvk
   ninja -C build

The offline shader tools (``-Dtools=loonggpu``) build a command-line GLSL and
SPIR-V compiler for the LCO backend, which is what the compiler tests and the
shader corpus use.

Code layout
-----------

``src/loonggpu/common``
   Command-stream encoding, descriptor writing and the shader ABI shared by
   both drivers.

``src/loonggpu/isa``
   Machine-readable description of the LG200 instruction set: formats,
   encodings, operand layouts and the exact-seed table the codec is built
   from.

``src/loonggpu/genxml``
   Machine-readable description of the command stream and of the state blocks
   the hardware consumes.

``src/loonggpu/compiler``
   LCO, the NIR to LG200 compiler: instruction selection, SSA optimisation,
   register allocation, spilling, packing and the shader binary writer.

``src/loonggpu/vulkan``
   The Vulkan driver.

``src/gallium/drivers/loong``
   The OpenGL driver.

The compiler
------------

LCO consumes specialized NIR and produces the shader binary plus the resource
metadata the driver uploads with it:

.. code-block:: text

   specialized NIR
     -> instruction selection             (compiler/instruction_selection)
     -> LCO SSA IR and its optimisations  (lco_optimize, lco_vn, lco_dce, ...)
     -> register allocation and spilling  (lco_register_allocation, lco_spill)
     -> pseudo lowering and hazards       (lco_lower, lco_defer_checks)
     -> packing                           (lco_pack, lco_mask_emit)
     -> binary and lco_shader_info

Drivers own shader keys, the pipeline-dependent NIR lowering, variant caching,
BO upload and submission; they include ``lco_compile.h`` and treat the backend
IR as private.

The instruction set description in ``src/loonggpu/isa/lg200.xml`` is the single
place where encodings live.  Adding a mnemonic there makes it encodable; it does
not make it selectable from NIR, which is a separate table in
``compiler/lco_opcodes.py``.

Limitations
-----------

* Tessellation stages are not implemented in either driver.
* Geometry shaders run with a single output stream; ``gl_Layer`` is not
  exported, so layered rendering from a geometry shader is not available.
* Anisotropic filtering is not advertised.
* Multisampling is limited to 4x, without scaled resolves.
* ``VK_KHR_vulkan_memory_model`` is not implemented: the compiler emits
  execution-domain waits, not availability/visibility chains.
* ``VK_EXT_graphics_pipeline_library`` and ``VK_EXT_shader_object`` are behind
  their own environment gate and do not count as conformance.

Capability table
----------------

Every extension or feature row whose advertisement is not unconditional is
listed in ``src/loonggpu/vulkan/loongvk_capabilities.c`` with its state (whether
it is implemented, whether only a gated implementation exists, or whether
nothing implements it), the environment switch that enables it and the reason
for the state.  ``loongvk_capability_enabled()`` is the only place driver code
asks whether a row may be advertised.

``LOONGVK_CONFORMANCE=1`` turns every non-conformance row off, so a conformance
run reports what the driver can claim rather than what it can be configured to
expose.

Debugging
---------

Both drivers read their debug switches from the environment; see
``src/gallium/drivers/loong/loong_debug.h`` and
``src/loonggpu/compiler/lco_flags.h`` for the list.  They are development aids,
not a stable interface: a switch may change or disappear with the
implementation it selects.

The usual Mesa variables apply as well, in particular ``MESA_DEBUG``,
``MESA_SHADER_CACHE_DISABLE`` and the driver selection variables
``MESA_LOADER_DRIVER_OVERRIDE`` and ``VK_DRIVER_FILES``.

Testing
-------

The unit tests need no hardware:

.. code-block:: sh

   meson test -C build --suite loonggpu

They cover the codec, the compiler passes and their contracts, the packer, the
command encoder, the state and resource tracking through a mock winsys, and the
Vulkan object contracts.  ``loong_drm_smoke`` talks to a real device node and
skips when there is none.

The hardware-dependent parts (rendering, conformance, performance) are covered
by the Khronos CTS, Piglit and the shader corpus under ``src/loonggpu/perf``.
