# LG200 allocation and the ACO comparison

LCO keeps its allocator and scheduler. Its interference and copy constraints
come from LG200 stage register limits, the shared scalar and predicate file,
tuple encodings, execution domains and the LDS and scratch carriers available
to the driver. The allocator must also explain refusals to the spill driver
and return a launch footprint the driver can provide.

ACO is a source of published techniques for SSA allocation, live-range
splitting, parallel copies and scheduling. Its implementation consumes AMD
instructions, register classes and execution rules. Sharing an algorithm
would require an interface that represents the LG200 constraints and a
comparison against the current placement engine.

For that comparison the standalone compiler reports the selected engine,
attempts and their parentage, failure reasons, clone bytes, spill accesses,
register use and packed code for each stage. The corpus includes linked stage
inputs and redistributable application and CTS shaders. The allocator tests
also cover conflicting physical registers, masked parallel copies, allocation
failure and memory written by spilled programs.

A candidate engine must handle the existing successful inputs, preserve
observable program results and leave resource refusals recoverable. Compile
cost and peak memory can be compared per process on identical inputs and
options. Execution performance requires running the resulting shaders on the
specified target.

Walk uses CFG live-out at block boundaries to reserve words across backedges.
In layout order a value can reach a block before its defining instruction has
been visited. Reserving its word and proving a use has a reaching definition
are separate checks. An aligned tuple also holds its trailing words. Convex
uses a hull for each assignment group, so gaps between live segments can
raise its demand. The per-class phase metric counts virtual values at one
program point. The allocation failure records physical slots, the aligned
request and the largest available run. These quantities have different units.

The program owns its cached live ranges. Changes to edges, definitions,
execution-domain operands or instruction positions invalidate them. A clone
builds its own ranges. The walk rebuilds intervals after inserting tied
copies. Its replay verifier compares physical assignments with the incoming
values across edges, including the shared scalar and predicate register file.

Mask placement colors logical gating values onto p0–p3 and gives split
values a fill at each use. The emitter realizes clobber saves and restores.
General allocation places the scalar backing values, and spill recovery can
move their contents to the stage's available carrier. A new allocation attempt
recomputes physical placement for its rewritten input. The emitted gate and
its recorded execution domain feed late validation.
