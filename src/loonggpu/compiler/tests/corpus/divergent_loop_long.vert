#version 450
/* S1 FE-001: a per-lane loop exit whose trip count exceeds the rewrite budget.
 *
 * The loop runs until x reaches 1000, seeded from an attribute, so every lane
 * has the same trip count here only by construction - the exit test is still
 * per lane and the bound is above the 512-iteration budget the divergent-loop
 * rewrite used to clamp at.  Before the fix the rewrite replaced the loop's own
 * exit with a wave-uniform "if (iter >= 512) break", so a lane that needed more
 * iterations left the loop early and the shader produced wrong results with no
 * diagnostic at all.
 *
 * The fix keeps the rewrite only for loops whose trip count nir_loop_analyze()
 * can prove bounded (then it emits the loop's own bound, not the budget) and
 * declines everything else without touching the IR, so this shape keeps its
 * real per-lane compare and is handled by the selector's divergent-break plan.
 * The gate is the transform-feedback flag, which the offline linker only
 * reports under LCO_XFB_VARYINGS=1; with it the compiler must still emit the
 * per-lane exit, without it the file pins the selector path.  The NIR-level
 * assertion is tests/test_lco_loop.c (test_divergent_loop_exit_contract, the
 * "1000-iteration per-lane loop" case).
 *
 * Pre-fix: the exit compare was s_cmp_imm_ge_u32 %iter, 0x200 (one wave-wide
 * test, budget 512) and the per-lane compare was gone. */
layout(location = 0) in uint seed;
layout(location = 0) out uint outc;
void main() {
   uint x = seed, c = 0u;
   while (x != 1000u) { x += 1u; c += 1u; }
   outc = c;
   gl_Position = vec4(float(c), float(x), 0.0, 1.0);
}
