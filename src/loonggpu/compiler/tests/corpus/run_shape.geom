#version 450
layout(points) in;
layout(points, max_vertices = 128) out;
layout(location = 0) out vec4 v_color;
void main() {
   /* The run shape (R1-NIR-1): while(true) with the exit test at the top of
    * the body, so the body follows the terminator's if.  The bound is
    * per-primitive, which keeps the condition divergent and the loop alive,
    * and the body updates a loop-carried value that the uniformizer has to
    * recompute in the latch, outside the guard. */
   const int n = 2 + (int(gl_PrimitiveIDIn) & 3);
   int i = 0;
   while (true) {
      if (i >= n)
         break;
      gl_Position = vec4(float(i), 0.0, 0.0, 1.0);
      v_color = vec4(1.0);
      EmitVertex();
      i++;
   }
   EndPrimitive();
}
