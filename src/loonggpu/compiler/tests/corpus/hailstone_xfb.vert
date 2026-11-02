#version 130
/* piglit ext_transform_feedback/order's vertex shader (tests/spec/
 * ext_transform_feedback/order.c), the hailstone sequence.  It is the shape
 * the driver's divergent-loop rewrite exists for and the one that crashed the
 * compiler on 2026-10-25: a per-lane loop exit in a vertex shader that writes
 * transform-feedback varyings.
 *
 * Three linked properties make it the interesting case, and all three are
 * needed: the exit test is per lane ("while (x != 1u)", seeded from an
 * attribute), the program writes transform-feedback varyings (the rewrite is
 * gated on that), and the body carries a second, uniform loop, so the rewrite
 * has to leave the inner loop alone.
 *
 * The results go out through gl_Position rather than through the varyings: the
 * standalone link in the offline tool has no transform-feedback state, so a
 * varying-only store is dead code there and the whole loop is eliminated
 * (10 instructions, no loop).  LCO_XFB_VARYINGS=1 supplies the gating flag the
 * way loong_create_shader_state() does for a stream-out program; without it
 * the rewrite is not reached and the case proves nothing.
 */
in uint starting_x;
flat out uint starting_x_copy;
flat out uint iteration_count;
flat out uint shift_reg_final;
uniform uint shift_count;

void main()
{
   uint x = starting_x;
   if (x == 0u)
      x = 1u;
   uint count = 0u;
   uint shift_reg = 1u;
   starting_x_copy = starting_x;
   while (x != 1u) {
      ++count;
      if (x % 2u == 0u)
         x /= 2u;
      else
         x = 3u * x + 1u;
      uint i;
      for (i = 0u; i < shift_count; ++i)
         shift_reg = (shift_reg * 2u) % 0x7fffffffu;
   }
   iteration_count = count;
   shift_reg_final = shift_reg;
   /* Keep the loop live without transform-feedback state. */
   gl_Position = vec4(float(count), float(shift_reg), 0.0, 1.0);
}
