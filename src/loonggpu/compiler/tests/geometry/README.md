# Geometry output regressions

`generate.py OUTPUT` writes a deterministic Piglit `shader_runner` matrix.
It covers static point output at record boundaries, complete vec4 varyings,
per-vertex values, and point size. Every attribute component is consumed by
the fragment shader so frontend packing cannot reduce the tested width.
Each emitted point is checked separately; point-size cases also check pixels
outside the requested point.

The checked-in shader tests cover a uniform runtime loop producing a line
strip and an eight-component positive clip-distance payload. The line test
checks the first segment, which is lost when the runtime emitter selects a
triangle stream. The distance test checks that two distance groups use the
correct offset within the position record.

Run generated files and checked-in `*.shader_test` files with Piglit's
`shader_runner FILE -auto`, using the current Gallium build and
`MESA_SHADER_CACHE_DISABLE=true`. These are hardware regressions and are not
part of the compiler's CPU-only Meson test suite. The surrounding hardware
runner must isolate processes, enforce timeouts, record kernel events and
check recovery after a fault. A fault is a failing case, not a skip.

Record the driver binary hashes and per-case results. A successful point
matrix does not establish support for arbitrary runtime emission, transform
feedback, layered rendering, or all clip/cull combinations.

`distance/*.shader_test` contains twelve clip-distance regressions: point
and triangle-strip output, static and uniform runtime emit loops, and one,
four, or eight distances. Each test checks a clipped region and a surviving
region. The fragment shader consumes the distances and a separate color
varying; point cases also write an eight-pixel size. These tests expose the
position-payload/point-size overlap that distance-free point tests cannot see.

`two-full-varyings.shader_test` consumes all components of two runtime-uniform
vec4 outputs. It catches the first attribute's lost Z component when a compact
single-varying stride is used for two quads.
`three-varying-eight-vertices.shader_test` checks an interpolated strip across
all eight emitted vertices. It catches allocating three quads per vertex while
advancing descriptors by the padded four-quad row.

`triangle-runtime-gradient.shader_test` checks smooth varying values from a
uniform runtime emit loop. A counter uniform across invocations still changes
between emitted vertices; it must not cause the fragment inputs to become
flat during inter-stage optimization.

`sampler-root-update.shader_test` changes the geometry sampler's texture unit
between two draws and checks both output regions. Both images are initialized
before drawing so texture upload meta operations do not separate the draws.
The CPU `loong_state_cache_tests` separately checks that adopted descriptor
roots and stage flags match an independent rebuild, including the full GS
argument layout and a caller-owned output block.
