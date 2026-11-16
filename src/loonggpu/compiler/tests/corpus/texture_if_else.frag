#version 450
/* Sibling branches that each sample the same sampler handle, with no earlier
 * use in the entry block.  Regression for review TEXGS-001: the sampler
 * descriptor cache used to be keyed by handle alone, so the else branch read
 * the descriptor temporaries the then branch had defined.
 * LCO_VALIDATE_DOMINANCE=1 shows the difference on stderr: before the fix it
 * reports "t62 is read in block 2 instruction 22 (samp_l) with no dominating
 * definition"; after the fix the sampler report is gone. */
layout(binding = 0) uniform sampler2D s;
layout(binding = 1, std430) buffer Out { vec4 v; };
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;

void main()
{
   if (uv.x > 0.5) {
      v = vec4(1.0);
      color = textureLod(s, uv, 0.0);
   } else {
      v = vec4(2.0);
      color = textureLod(s, uv * 2.0, 0.0);
   }
}
