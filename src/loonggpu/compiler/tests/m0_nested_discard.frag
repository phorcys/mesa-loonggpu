#version 450
layout(location=0) in vec2 uv;
layout(location=0) out vec4 color;
layout(std430,binding=0) volatile buffer Buf {uint words[];};
void main() {
 uint id=uint(gl_FragCoord.x);
 float dx=dFdx(uv.x);
 if ((id & 1u)!=0u) {
    words[3u*id]=1u;
    if ((id & 2u)!=0u) {
       words[3u*id+1u]=2u;
       if (uv.y<0.125) discard;
    }
 }
 words[3u*id+2u]=3u;
 color=vec4(dx,uv,1.0);
}
