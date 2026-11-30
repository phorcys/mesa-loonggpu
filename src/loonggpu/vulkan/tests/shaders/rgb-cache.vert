#version 450
/* SPDX-License-Identifier: MIT */
layout(location = 7) in uvec4 attr;
void main()
{
   gl_Position = vec4(attr);
}
