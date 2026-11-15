# LCO: the LG200 shader compiler backend

LCO compiles NIR for the LG200 GPU.  This directory holds the backend end to
end: lowering, the typed IR and its passes, register allocation, execution-mask
handling, packing, and the disassembler.  The ISA inventory and its generator
live in `../isa/`.

## Pipeline

The driver resolves descriptors, linkage and attachment state into the compile
request. An all-zero target request selects the LG200 profile in `lco_abi.h`.
The compiled binary records its generation, revision, ISA schema and shader
ABI version explicitly. The schema names the machine encoding projection.
The ABI covers stage register assignments, root layouts and launch resources.
Gallium variant keys and Vulkan pipeline keys include all four fields.
The compute cache checks the serialized profile before uploading machine code.
Pipeline specialization describes state that affects the shader.
The stage ABI supplies root offsets and producer payload sizes. Frontend keys
describe the interpretation of NIR inputs, including sample numbering and
sampler state. Retry policies, cancellation and observers belong to the
request. Nested NIR and machine attempts share the sampled option values.

The execution plan is a NIR frontend component. It uses structured NIR loops,
blocks and if regions during selection. Each block can own every distinct role.
Selection publishes gates and phi edge identities in LCO IR. Machine passes
read the CFG predecessor for each bound argument index, including when both
arms of a branch reach the same join.

Lane coverage runs before edge preparation and again before allocation. Its
bounded search reports an unproven use or an exhausted search budget when it
cannot establish coverage. Optimization and scheduling retain virtual phis.
One interval engine assigns scalar, vector, predicate and SCC locations.
At a pressure refusal the allocator records the requesting value, overlapping
values and instruction position. The split plan uses that CFG and its ranges
to choose gate reloads, SCC saves, vector spills or scalar values that fit in
a vector carrier. Compute recovery can reduce the mask backing window before
applying scalar transfers. Each round either publishes verified physical
locations, returns a typed repair for the current IR, or reports a failure.
After a repair, the next round accounts for its new live ranges and transfers.
For SCC, fixed writers and mandatory restores constrain save points. The
shared live-range analysis propagates clobbers along live edges and compares
loop-weighted transfer costs at dominating save points. The independent
resource SSA replay checks the resulting condition uses.

`LCO_RA_SPILL_ROUNDS` limits vector parking rounds. The former
`LCO_RA_CONVEX_SPILL_ROUNDS` spelling is accepted when the new name is unset.
Both resolve to one effective cache option.
Physical phi transfers follow allocation.
Physical lowering, wait validation, layout and packing produce the code and
the launch footprint. Streamout builds its record loop directly in machine
IR and shares the allocator, layout and packer. Its observer reports allocator
attempts, the packed result, elapsed time and typed failures. NIR requests
also report selector input and retry events.

Late CHECK repair collects the outstanding domains at each wait. Within a
block it can drop a following CHECK once the earlier one covers all pending
work and no intervening instruction starts work in a wait domain. A store
between the two starts a new interval. A subsequent load from the same shared
address needs that store drained even when it reads a different register.
A CHECK can move across independent ALU instructions while their register
reads and writes avoid the outstanding results and operands. SIO slot
ordering and memory aliases constrain that movement. The hazard verifier
replays the final sequence, including pending work carried across CFG edges.

## The opcode model

`lco_opcodes.py` is the single table: every opcode declares its operand shape
(through its packing format), side effects, and whether it is a compiler pseudo
or a machine instruction.  `lco_opcodes_h.py` and `lco_opcodes_c.py` generate
the enum, the packers and the per-format tables from it, so the table is the
one place a new instruction is added.

## Tests

The offline suite checks selected lane values, floating-point results, register
interference, simultaneous copies, memory hazards, encode/decode and refusal of
invalid operands. The GLSL corpus compiles individual stages and linked graphics
programs. Its result records identify every requested stage and hash the packed
code. Whole-capture and indexed replay compare the NIR input, packed code and
launch resources for each shader. Read-only validators must preserve the packed
code and launch resources.

Regression cases compare shader results, launch resources, operand legality or
machine fields against their consumer or an independent reference. Instruction
counts and compiler performance measurements belong in the corpus reports.

The standalone corpus includes the Vulkan-Tools cube fragment shader, two
Vulkan CTS compute shaders and Piglit's transform-feedback order vertex shader.
The Piglit adaptation writes the loop results to position so the standalone
linker keeps them live. Its original notice accompanies the shader in
`tests/corpus/hailstone_xfb.vert.license`. The original paths, revisions,
licenses and local input hashes are in `tests/corpus/sources.tsv`. The offline tool
compiles their GLSL through Mesa's standalone frontend. The CTS command stream,
descriptor state and application rendering require separate execution coverage.

From this directory, measure resource changes with

```sh
python3 tests/lco_metrics.py --build /path/to/build --compare tests/metrics-baseline.tsv --report
```

To collect selection and encoding coverage on the same corpus, run

```sh
python3 tests/lco_coverage.py /path/to/build/src/loonggpu/compiler/lco_glsl_compile coverage.json
```

Add `--compare baseline.json --instruction-budget 1` to compare the same
linked inputs and stage on two builds. The JSON lists changes to the packed
instruction count and flags each increase above the supplied per-stage budget.
It records expected refusals separately. Losing a stage, changing the inputs
under an existing name, or changing success to a refusal returns an error.
For the quick or full CI suite, set `LCO_COVERAGE_BASELINE` to the saved report
and `LCO_INSTRUCTION_BUDGET` to the per-stage instruction allowance.

The report associates each input hash and stage with the target, ABI and packed
product. It also compiles the same linked geometry inputs with forced static
and dynamic emission. Each case records its options, any typed refusal and
the diagnostic for the refused stage. Driver feature coverage has separate
CTS cases and result oracles in `../ci/lg200-feature-cases.tsv`. For NIR ALU, intrinsic and texture instructions which reach the
per-instruction selector it records the opcode, bit sizes, vector widths, NIR
types and selection status. Each source also records whether it is constant.
Texture records include sampler dimension and source roles. Control-flow and phi
selection use separate paths. For every pinned machine row, the report lists
registered LCO opcodes and the programs which select or finally encode it.
Each packed word must match its intended row within its format. Words matching
rows in other formats retain their PC, bytes and candidate readings.

The mask checker runs by default. Set `LCO_DUMP=mask-model` to print the
number of machine CFG blocks checked for initialized gate operands. The legacy environment switch
`LCO_DUMP_MASK_MODEL=1` and full name `LCO_DEBUG=LCO_DUMP_MASK_MODEL`
enable the same diagnostic. All three share the default cache identity.

The pre-RA scheduler uses latency and throughput from the opcode table and
rejects schedules that increase the local SGPR or VGPR peak.
`LCO_DAG_SCHEDULE=0` disables latency scheduling.

The host pipeline ABI builder accepts `LOONGVK_TRACE_GSFWD=true` to print
GS distance forwarding and record layout. Use the standalone variable for
this trace. It has no effect on the shader cache identity.

The GLSL tool's `--stats-json`
stream includes a diagnostic event
with the compilation phase and reason when a shader fails.

Both offline tools accept `--coverage-json` to record individual observations.
The `phases` records associate the selected IR, each completed pass and each
optimizer round with the shader stage and machine attempt. They count phi
instructions and destination words of copy pseudos. Before allocation, once
phi inputs have been lowered onto edges, they also report the peak number of
live temporary values in each register class. A missing pressure estimate is
`null`. Tuple placement, fixed registers and ABI reservations also constrain
physical allocation. To compare optimization policies, run the same corpus
command with `LCO_OPTIMIZE_FIXPOINT=1` and compare the per-stage observations
and packed products.
An empty witness list means the corpus did not exercise that row. Execution
results and device feature support require separate driver or hardware tests.

Review increases and decreases alongside the change that produced them.
The compiler suite runs without a GPU.

## Behavior checks and CI ownership

Run `src/loonggpu/ci/test-offline.sh BUILD quick` from the Mesa checkout.
The job runs each named regression in a fresh process. The coverage report
hashes the linked input bytes, stage order, specialization policy and expected
refusals. A lost program from the metrics baseline fails coverage.

| Owner | Stage and entry | Observable result |
|---|---|---|
| LCO | CS, NIR selection through final machine IR | `test_loop_header_exit_values` compares per-lane break values under both excluded-write models. |
| LCO quick CI | CS, workgroup shared memory | `test_compute_shared_exchange` checks the packed program's final IR against each active lane's paired word and the untouched addresses under three predicate-clobber settings. |
| LCO | Physical VGPR writes before and after post-RA optimization | `test_partial_write_at_join` checks memory words in 8 and 32 lanes. Removing the incoming copy exposes stale words on the path through the join. |
| LCO | FS, compiled derivative and termination fixtures | `test_fragment_derivative_contract` checks neighboring values and `test_fragment_terminate_lane_stores` checks the touched memory. |
| LCO | VS, half conversions | `lco_fp_semantics_tests` compares stored bit patterns for all supported rounding modes. |
| Vulkan ICD | Compute and graphics pipeline cache | `loonggpu_descriptor_state_tests` injects host OOM, queries the empty cache and compares retried pipeline data. |
| Gallium | Linked stages and variant keys | The Gallium suite exercises the driver and its launch records. Tight vertex fetch at the end of a buffer needs a draw and channel readback. |
| Vulkan CTS | FS, texture-dependent discard | `dEQP-VK.glsl.discard.dynamic_loop_texture` samples a bound image inside a loop and compares the rendered image with the CTS reference. The basic and static-loop texture cases exercise the other two control flows. |
| LCO | Six-word sampler input | `test_six_word_sampler_transfer` checks data movement and packing. The evaluator reports the sampler opcode when the program requires a texture. Gradients, comparison and offset together require a device test with that exact sampling operation. |
| LG200 runner | Device visibility and matrix programs | Device execution provides the launch and memory state. Tracked Vulkan CTS cases are listed in `../ci/lg200-feature-cases.tsv`. |
| CI | MR and merge | Path-related MRs run the quick job. Merge jobs run both offline suites, the compiler coverage inventory and the independent thread job. |

## See also

* `../isa/README.md` - the XML view, its pinned input table and drift checks;
* `MIDEND-SCOPE.md` - the inputs and correctness conditions of NIR and machine
  optimization passes;
* `ACO-EVALUATION.md` - why this backend is not built on ACO today, and what
  would change that decision.

### LG200 scheduling costs

The DAG scheduler uses per-op weights derived from [the LG200 compute measurements](lg200-compute-costs.tsv).
The capture used the CPIPE firmware execution window (d38 minus d30), three
samples per size, and the median for 64 and 256 copies. The marginal cost is
the difference of those medians divided by 192. The spread columns give the
maximum minus minimum at 256 copies. The original capture is
`analysis/lco/latency_probe_full.tsv` in the LoongGPU workspace, dated
2026-10-18T16:42:16Z.

For a `dependency_chain` row the vector result feeds the next instruction.
A `window_bound` row gives a template cost where a serial data dependency
has not been established. In particular the scalar compares have similar
slopes in both windows. The `tp` columns are the separate throughput-template
measurements. For example, v_mul_f32 gives 8.91 ticks per dependent operation
and 3.18 ticks per operation in the independent stream run. Graphics stages
reuse compute priorities as estimates.

Weights round each compute slope to the nearest integer. Latency scheduling
reorders runs with measured dependency chains. Window bounds contribute
priority weights only in pressure ordering. An unknown operation contributes no
calibrated latency weight. Its dependency edges and register-pressure effects
remain active, and equal-priority choices retain their original order. Weak FMA
selection uses the chain and issue costs of the fused and separate instructions.
