#version 450

layout(location = 0) in vec4 v_color;
layout(location = 0) out vec4 o_color;
layout(set = 0, binding = 0, std430) buffer Data {
   uint values[];
};

void main()
{
   atomicExchange(values[0], 0x13579bdfu);
   o_color = v_color;
}
