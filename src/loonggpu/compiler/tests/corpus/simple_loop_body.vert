#version 450
/* S1 NEW-01: a divergent loop whose body is simple enough to share the latch.
 *
 * The whole body sits in the loop header block, so nir_loop_last_block() has no
 * separate latch to return: the body list's tail is the terminator's if, and
 * the run/iteration updates used to be written into the node that
 * nir_cf_node_remove() then deleted.  SSA rebuild could not find the store on
 * that edge, fed the phi its own value (%38 = phi b0: %14, b4: %38) and the
 * validation build aborted with state->nr_tagged_srcs == 0; the release build
 * emitted a two-instruction program instead.  Two straight-line increments are
 * the smallest body that reproduces it, and the exit test is per lane (seeded
 * from an attribute), so the loop cannot be closed by the analyzer either.
 *
 * The divergent-loop rewrite is gated on transform-feedback varyings, which the
 * standalone linker only reports when LCO_XFB_VARYINGS=1 is set (there is no
 * transform-feedback state offline).  Without it this file still pins the
 * front-end, the lowering and the selector path for the exact shape; with it,
 * the rewrite declines (empty latch block is now a precondition) and the loop
 * keeps its real per-lane exit.  tests/test_lco_loop.c
 * (test_divergent_loop_exit_contract) is the same shape at the NIR level.
 *
 * Pre-fix: release "ok (2 instructions, 5 SGPR, 0 VGPR)", validation build
 * SIGABRT (analysis/lco_v2/fixlog/NEW-01.md). */
layout(location = 0) in uint seed;
layout(location = 0) out uint outc;
void main() {
   uint x = seed, c = 0u;
   while (x != 5u) { x += 1u; c += 1u; }
   outc = c;
   gl_Position = vec4(float(c), float(x), 0.0, 1.0);
}
