# Optimization before and after LG200 instruction selection

NIR owns source-level simplification and control flow. Its optimization loop
runs before selection. Selection introduces LG200 operations, fixed ABI
registers, tuple copies, logical lane masks and implicit register effects.
Lowering a phi can introduce further copies on its incoming edges. These
definitions and uses first exist in machine IR.

| Transformation | Where its inputs exist | Correctness condition |
|---|---|---|
| NIR copy propagation, DCE and control-flow simplification | Before selection | Preserve NIR values, control flow and externally visible side effects. |
| Phi lowering and copy coalescing | LCO CFG and edge copies | Select the incoming edge and preserve simultaneous sources, including cycles and masked writes. |
| Machine copy propagation and DCE | LCO definitions, uses and instruction effects | Preserve values read through explicit operands, implicit registers and lane masks. |
| Value numbering and load reuse | LCO dominance, live ranges and memory operations | Preserve the reaching value across redefinitions, memory effects and changes in execution domain. |
| Wait placement and scheduling | LG200 dependency and wait classes | Each path drains the required classes before its consumer. |
| Allocation, spill and lowering | Stage register files, ABI and memory layout | Preserve interference, operand tuples, user memory and the launch footprint. |

The pass table in `lco_compile.c` orders the machine phases. Mutations
invalidate cached live ranges unless the pass preserves them. The allocator
and late validators can check the resulting program separately. A change to
either optimization layer should exercise a consumer, such as the words a
shader writes, the values a parallel copy delivers or an illegal operand
rejected at packing.

Phi lowering runs before the machine optimization group. It puts each
incoming value on the edge that supplies it and resolves cycles as parallel
copies. The optimizer consumes this form, including definitions written by
several edges. Its copy propagation can run on a phi-free subgraph earlier,
but moving the whole group next to allocation also moves it past uniformity,
mask placement and scheduling. Those passes then see values and effects that
early optimization would have removed. To compare phase orders on a fixed
input, use the standalone compiler's `--coverage-json` phase events and the
packed result for each stage.

The machine optimization group normally runs once. `LCO_OPTIMIZE_FIXPOINT`
enables up to 64 rounds for comparing compilation cost, spill traffic and
packed results on the same inputs. Two consecutive equal fingerprints confirm
convergence. Reaching the limit before that confirmation returns
`LCO_ERROR_INVALID_IR` with detail `LCO_FAILURE_OPTIMIZE_FIXPOINT`.
Per-program measurements are available
through `tests/lco_metrics.py` and the standalone compiler's `--stats-json`.

The option registry gives each switch a syntax, default and cache effect.
Code generation and tuning choices contribute their effective values to the
key. Debug channels that emit shader instructions also contribute. Legacy
presence switches keep their original interpretation of a set variable.

The allocator comparison retains walk for programs for which convex has no
assignment. Forced spill carriers exercise resource refusals and the backing
store the driver must bind. These overrides can be retired once the same
shapes exercise both carriers under normal policy. The early phi and
optimization-order experiments need a consumer that accepts their SSA form
and a benefit on the same input corpus before becoming defaults. Geometry
route overrides compare a fixed output record with runtime emission. Retiring
one requires checking the corresponding linked output, including the prefix
vertices and resource limits. Hardware draw results and compiler measurements
are both needed to promote an alternative scheduler or mask save policy.
