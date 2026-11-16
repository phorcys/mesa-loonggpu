#version 450
// M4 acceptance shape: a discard reached from inside a data-dependent loop, so
// the loop cannot be unrolled and the discard arm cannot be flattened into a
// select.  The loop carries a value and the merge in the body carries another,
// so the selector has to build phis; the discard must not remove them.
//
// The loop bound is data dependent on purpose: a constant-trip-count loop is
// unrolled by the NIR optimiser before selection and then has no phi at all.
layout(location = 0) in vec4 i;
layout(location = 0) out vec4 o;
void main() {
   float r = 0.0;
   int n = int(i.x * 8.0) + 1;
   for (int k = 0; k < n; ++k) {
      if (i.z > 0.25) {
         if (i.w < 0.125) discard;
         r += i.y;
      } else {
         r -= i.z;
      }
   }
   o = vec4(r, i.x, i.y, 1.0);
}
