#version 450
/* WP-31b: the descriptor and LOD variants the corpus did not reach.
 *
 * texture_grad.frag only uses textureGrad.  The offset and explicit-LOD forms
 * take different descriptor paths (the offset folds into the coordinate and the
 * LOD selects a different samp variant), which is what LOONG_ROBUST_IMG /
 * LOONGVK_ROBUST_IMG and the texture discard-loop guard
 * (LOONG_ALLOW_TEX_DISCARD_LOOP) decide about.  The reference value also keeps
 * a per-fragment quantity alive across the samples so the texture reads cannot
 * be hoisted out of the branch. */
layout(location = 0) in vec2 uv;
layout(location = 1) in vec4 tint;
layout(binding = 0) uniform sampler2D tex;
layout(location = 0) out vec4 colour;
void main() {
   vec4 tap = textureOffset(tex, uv, ivec2(1, -1));
   vec4 lod = textureLod(tex, uv * 0.5, 2.0);
   vec4 base = texture(tex, uv + tint.xy * 0.125);
   /* A branch on the fetched value keeps the texture reads live under the mask
    * paths as well. */
   colour = (tap.x + lod.y > base.z) ? (tap + lod) : (base * tint);
}
