#version 450
/* A vertex stage whose buffer read addresses one of two words by a divergent
 * compare: the compare produces a lane mask, the read has to run after it, and
 * a masked select consumes the read.
 *
 * Two regressions are covered here.  The offline GLSL tool used to install no
 * per-stage block limits for the graphics stages, so this shader was rejected
 * by the linker ("Too many combined shader storage blocks (1/0)") and then
 * aborted in gl_nir_lower_buffers() on the block name it could not find.  The
 * shape is also the A6 hazard probe: the earlier attribute-read probes put the
 * memory op before the compare, so they could not test whether a vector memory
 * op between a compare and its use clears the lane mask. */
layout(location = 0) in vec4 attr;
layout(location = 0) flat out vec4 vcolor;
layout(binding = 0) buffer B { vec4 data[32]; } b;
void main() {
   bool c = (attr.x < 0.0);
   vec4 t = b.data[c ? 1 : 0];
   vcolor = c ? t : vec4(0.0, 0.0, 0.0, 1.0);
   gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
}
