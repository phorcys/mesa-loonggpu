#version 450
/* The paired GS fixtures exercise different declared output budgets with
 * the same runtime emit sequence. */
layout(points) in;
layout(points, max_vertices = 16) out;
layout(location = 0) out vec4 v_color;
void main() {
   gl_Layer = gl_PrimitiveIDIn & 3;
   gl_Position = gl_in[0].gl_Position;
   v_color = vec4(0.0, float(gl_PrimitiveIDIn), 0.0, 1.0);
   EmitVertex();
   gl_Position = gl_in[0].gl_Position + vec4(1.0, 0.0, 0.0, 0.0);
   v_color = vec4(1.0, float(gl_PrimitiveIDIn), 0.0, 1.0);
   EmitVertex();
   gl_Position = gl_in[0].gl_Position + vec4(2.0, 0.0, 0.0, 0.0);
   v_color = vec4(2.0, float(gl_PrimitiveIDIn), 0.0, 1.0);
   EmitVertex();
   EndPrimitive();
}
