#version 450

layout(location = 0) out vec4 o_color;
layout(set = 0, binding = 0, std430) readonly buffer Data {
   uint values[];
};

void main()
{
   o_color = values[0] == 0xeca86420u ?
      vec4(0.0, 1.0, 0.0, 1.0) : vec4(1.0, 0.0, 1.0, 1.0);
}
