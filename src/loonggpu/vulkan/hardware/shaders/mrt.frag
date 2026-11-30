#version 450
layout(location = 0) out vec4 out0;
layout(location = 1) out vec4 out1;
void main() {
   out0 = vec4(1.0, 0.0, 0.0, 1.0);
   out1 = vec4(0.0, 1.0, 0.0, 1.0);
}
