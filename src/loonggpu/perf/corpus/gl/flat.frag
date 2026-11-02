#version 330 core
/* The trivial fragment shader the vertex-heavy cases pair with: it keeps the
 * pixel cost constant so the vertex side is what the measurement sees. */
in vec2 v_uv;
out vec4 o_color;
void main() { o_color = vec4(v_uv, 0.5, 1.0); }
