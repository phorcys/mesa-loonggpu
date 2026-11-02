#version 450
layout(location = 0) out vec4 o_color;

void main()
{
    vec2 frag = gl_FragCoord.xy;
    highp vec4 coords = vec4(frag.x / 64.0, frag.y / 64.0,
                             fract(frag.x * 0.13 + frag.y * 0.29), 0.9);
    int s = int(floor(coords.z * 1.5 + 2.0));
    highp vec4 tmp = coords;
    highp vec3 res = vec3(0.0);
    switch (s) {
        case 0: res = coords.xyz;    break;
        case 1: res = coords.wzy;    break;
        case 2:
            tmp = coords.yzwx;
        case 3:
            res = vec3(tmp);
            if (int(floor(coords.z * 1.5 + 2.0)) != 3)
                break;
        default: res = tmp.zyx;      break;
    }
    o_color = vec4(res, 1.0);
}
