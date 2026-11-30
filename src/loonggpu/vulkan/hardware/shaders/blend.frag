#version 450
layout(location = 0) out vec4 color;
layout(push_constant) uniform Push { vec4 value; } pc;
void main() {
   color = pc.value;
}
