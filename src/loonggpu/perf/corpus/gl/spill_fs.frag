#version 330 core
/* Register pressure: 40 independent values computed up front and all read at
 * the end, then updated in a loop.  If the driver ever spills in a fragment
 * shader, this is the shader that does it; the picture is a checksum of the
 * values, so a store/reload that loses a value changes pixels. */
in vec2 v_uv;
out vec4 o_color;

void main() {
  float s = v_uv.x + v_uv.y * 0.5;
  float a0 = s + 0.01, a1 = s * 1.01 + 0.02, a2 = s * 1.02 + 0.03, a3 = s * 1.03 + 0.04;
  float a4 = s * 1.04 + 0.05, a5 = s * 1.05 + 0.06, a6 = s * 1.06 + 0.07, a7 = s * 1.07 + 0.08;
  float a8 = s * 1.08 + 0.09, a9 = s * 1.09 + 0.10, b0 = s * 1.10 + 0.11, b1 = s * 1.11 + 0.12;
  float b2 = s * 1.12 + 0.13, b3 = s * 1.13 + 0.14, b4 = s * 1.14 + 0.15, b5 = s * 1.15 + 0.16;
  float b6 = s * 1.16 + 0.17, b7 = s * 1.17 + 0.18, b8 = s * 1.18 + 0.19, b9 = s * 1.19 + 0.20;
  float c0 = s * 1.20 + 0.21, c1 = s * 1.21 + 0.22, c2 = s * 1.22 + 0.23, c3 = s * 1.23 + 0.24;
  float c4 = s * 1.24 + 0.25, c5 = s * 1.25 + 0.26, c6 = s * 1.26 + 0.27, c7 = s * 1.27 + 0.28;
  float c8 = s * 1.28 + 0.29, c9 = s * 1.29 + 0.30, d0 = s * 1.30 + 0.31, d1 = s * 1.31 + 0.32;
  float d2 = s * 1.32 + 0.33, d3 = s * 1.33 + 0.34, d4 = s * 1.34 + 0.35, d5 = s * 1.35 + 0.36;
  float d6 = s * 1.36 + 0.37, d7 = s * 1.37 + 0.38, d8 = s * 1.38 + 0.39, d9 = s * 1.39 + 0.40;
  for (int i = 0; i < 8; i++) {
    float k = 1.0 + float(i) * 0.01;
    a0 = a0 * k + a1 * 0.5; a1 = a1 * k + a2 * 0.5; a2 = a2 * k + a3 * 0.5; a3 = a3 * k + a4 * 0.5;
    a4 = a4 * k + a5 * 0.5; a5 = a5 * k + a6 * 0.5; a6 = a6 * k + a7 * 0.5; a7 = a7 * k + a8 * 0.5;
    a8 = a8 * k + a9 * 0.5; a9 = a9 * k + b0 * 0.5; b0 = b0 * k + b1 * 0.5; b1 = b1 * k + b2 * 0.5;
    b2 = b2 * k + b3 * 0.5; b3 = b3 * k + b4 * 0.5; b4 = b4 * k + b5 * 0.5; b5 = b5 * k + b6 * 0.5;
    b6 = b6 * k + b7 * 0.5; b7 = b7 * k + b8 * 0.5; b8 = b8 * k + b9 * 0.5; b9 = b9 * k + c0 * 0.5;
    c0 = c0 * k + c1 * 0.5; c1 = c1 * k + c2 * 0.5; c2 = c2 * k + c3 * 0.5; c3 = c3 * k + c4 * 0.5;
    c4 = c4 * k + c5 * 0.5; c5 = c5 * k + c6 * 0.5; c6 = c6 * k + c7 * 0.5; c7 = c7 * k + c8 * 0.5;
    c8 = c8 * k + c9 * 0.5; c9 = c9 * k + d0 * 0.5; d0 = d0 * k + d1 * 0.5; d1 = d1 * k + d2 * 0.5;
    d2 = d2 * k + d3 * 0.5; d3 = d3 * k + d4 * 0.5; d4 = d4 * k + d5 * 0.5; d5 = d5 * k + d6 * 0.5;
    d6 = d6 * k + d7 * 0.5; d7 = d7 * k + d8 * 0.5; d8 = d8 * k + d9 * 0.5; d9 = d9 * k + a0 * 0.5;
  }
  float sum = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9
            + b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7 + b8 + b9
            + c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7 + c8 + c9
            + d0 + d1 + d2 + d3 + d4 + d5 + d6 + d7 + d8 + d9;
  o_color = vec4(fract(sum * 0.001), fract(sum * 0.0031), fract(sum * 0.0077), 1.0);
}
