#version 450
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
void main()
{
   float x = uv.x;
   float d = dFdx(x) + dFdy(x);
   if (d > 0.25)
      discard;
   if (x > 0.75) {
      color = vec4(1.0);
   } else {
      float y = x * 2.0;
      if (y > d)
         discard;
      color = vec4(y);
   }
}
