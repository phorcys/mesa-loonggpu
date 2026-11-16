#version 450
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
void main()
{
   float x = uv.x;
   float acc = 0.0;
   int n = int(uv.y * 16.0);
   for (int i = 0; i < n; ++i) {
      acc += x * float(i + 1);
   }
   color = vec4(acc);
}
