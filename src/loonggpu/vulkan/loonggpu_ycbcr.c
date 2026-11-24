/* SPDX-License-Identifier: MIT */
#include "loonggpu_private.h"
#include "nir_builder.h"
#include "vk_nir_convert_ycbcr.h"

static const struct loonggpu_sampler_conversion *
conversion_at(const struct loonggpu_shader_layout *layout, uint32_t set, uint32_t binding,
              uint32_t element)
{
   if (set >= layout->set_count)
      return NULL;
   for (unsigned i = 0; i < layout->binding_count[set]; i++) {
      const struct loonggpu_descriptor_binding *b = &layout->bindings[set][i];
      if (b->binding == binding && b->conversions && element < b->count &&
          b->conversions[element].state.format != VK_FORMAT_UNDEFINED)
         return &b->conversions[element];
   }
   return NULL;
}

static const struct vk_ycbcr_conversion_state *
lookup_ycbcr(const void *data, uint32_t set, uint32_t binding, uint32_t element)
{
   const struct loonggpu_sampler_conversion *conversion = conversion_at(data, set, binding, element);
   return conversion ? &conversion->state : NULL;
}

/* Each texel is a 16-bit integer container. Drop the X bits before filtering
 * so that even mixed padding patterns give the same reconstructed chroma. */
static nir_def *
unpack_plane(nir_builder *b, nir_deref_instr *image, nir_def *plane, unsigned bits,
             nir_def *coord, unsigned component)
{
   nir_def *raw = nir_build_tex(b, nir_texop_tg4, .coord = coord,
                                .texture_deref = image, .sampler_deref = image);
   nir_tex_instr *tex = nir_instr_as_tex(nir_def_instr(raw));
   tex->component = component;
   nir_tex_instr_add_src(tex, nir_tex_src_plane, plane);
   /* A point sample of R16_UNORM round-trips all 16 bits in float32. */
   nir_def *word = nir_f2u32(b, nir_fround_even(b, nir_fmul_imm(b, raw, 65535.0f)));
   return nir_fmul_imm(b, nir_u2f32(b, nir_ushr_imm(b, word, 16 - bits)),
                       1.0f / ((1u << bits) - 1));
}

/* Vulkan selects magnification at lambda <= 0, including for a one-level
 * image. Gradients are in texels, before the implementation clamps the LOD. */
static nir_def *
minifying(nir_builder *b, nir_tex_instr *tex, nir_def *size, nir_def *coord,
          const struct loonggpu_sampler_conversion *sampler)
{
   if (sampler->min_lod > 0 || sampler->max_lod <= 0)
      return nir_imm_bool(b, sampler->max_lod > 0);

   nir_def *lod = nir_get_tex_src(tex, nir_tex_src_lod);
   if (!lod) {
      nir_def *dx = nir_get_tex_src(tex, nir_tex_src_ddx);
      nir_def *dy = nir_get_tex_src(tex, nir_tex_src_ddy);
      if (!dx && b->shader->info.stage == MESA_SHADER_FRAGMENT) {
         dx = nir_ddx(b, coord);
         dy = nir_ddy(b, coord);
      }
      if (dx && dy) {
         dx = nir_fmul(b, dx, size);
         dy = nir_fmul(b, dy, size);
         nir_def *rho2 = nir_fmax(b, nir_fdot2(b, dx, dx), nir_fdot2(b, dy, dy));
         lod = nir_fmul_imm(b, nir_flog2(b, rho2), 0.5f);
      } else {
         lod = nir_imm_float(b, 0);
      }
   }
   nir_def *bias = nir_get_tex_src(tex, nir_tex_src_bias);
   bias = bias ? nir_fadd_imm(b, bias, sampler->lod_bias) : nir_imm_float(b, sampler->lod_bias);
   lod = nir_fadd(b, lod, nir_fclamp(b, bias, nir_imm_float(b, -LOONGGPU_MAX_SAMPLER_LOD_BIAS),
                                        nir_imm_float(b, LOONGGPU_MAX_SAMPLER_LOD_BIAS)));
   nir_def *min_lod = nir_get_tex_src(tex, nir_tex_src_min_lod);
   if (min_lod)
      lod = nir_fmax(b, lod, min_lod);
   return nir_flt(b, nir_imm_float(b, 0), lod);
}

static bool
lower_padded_plane(nir_builder *b, nir_tex_instr *tex, void *data)
{
   nir_def *plane = nir_get_tex_src(tex, nir_tex_src_plane);
   if (!plane)
      return false;
   nir_deref_instr *image = nir_get_tex_deref(tex, nir_tex_src_texture_deref);
   nir_variable *var = nir_deref_instr_get_variable(image);
   unsigned element = image->deref_type == nir_deref_type_array ? nir_src_as_uint(image->arr.index) : 0;
   const struct loonggpu_sampler_conversion *sampler =
      conversion_at(data, var->data.descriptor_set, var->data.binding, element);
   unsigned p = nir_src_as_uint(nir_src_for_ssa(plane));
   unsigned bits = vk_format_get_bpc(vk_format_get_plane_format(sampler->state.format, p));
   if (bits != 10 && bits != 12)
      return false;

   b->cursor = nir_before_instr(&tex->instr);
   nir_def *coord = nir_get_tex_src(tex, nir_tex_src_coord);
   VkFilter min = p ? sampler->state.chroma_filter : sampler->min_filter;
   VkFilter mag = p ? sampler->state.chroma_filter : sampler->mag_filter;
   nir_def *extent = nir_txs(b, .dim = GLSL_SAMPLER_DIM_2D, .texture_deref = image,
                             .lod = nir_imm_int(b, 0));
   nir_tex_instr_add_src(nir_instr_as_tex(nir_def_instr(extent)), nir_tex_src_plane, plane);
   nir_def *size = nir_i2f32(b, extent);
   nir_def *xy = nir_fmul(b, nir_fsat(b, coord), size);
   bool nearest = min == VK_FILTER_NEAREST && mag == VK_FILTER_NEAREST;
   if (!nearest)
      xy = nir_fadd_imm(b, xy, -0.5f);
   nir_def *center = nir_fdiv(b, nir_fadd_imm(b, nir_ffloor(b, xy), 1), size);
   nir_def *weights = nir_ffract(b, xy);
   if (min != mag) {
      nir_def *linear = minifying(b, tex, size, coord, sampler);
      if (min == VK_FILTER_NEAREST)
         linear = nir_inot(b, linear);
      nir_def *nearest_weights = nir_b2f32(b, nir_fge(b, weights, nir_imm_float(b, 0.5f)));
      weights = nir_bcsel(b, linear, weights, nearest_weights);
   }
   /* Gather returns (i0,j1), (i1,j1), (i1,j0), (i0,j0). Use the
    * center of the four texels to keep its footprint stable at ties. */
   nir_def *channels[4] = { NULL, nir_imm_float(b, 0), nir_imm_float(b, 0),
                            nir_imm_float(b, 1) };
   unsigned components = p && vk_format_get_plane_count(sampler->state.format) == 2 ? 2 : 1;
   for (unsigned c = 0; c < components; c++) {
      nir_def *v = unpack_plane(b, image, plane, bits, center, c);
      if (nearest) {
         channels[c] = nir_channel(b, v, 3);
         continue;
      }
      nir_def *wx = nir_channel(b, weights, 0);
      nir_def *row0 = nir_flrp(b, nir_channel(b, v, 3), nir_channel(b, v, 2), wx);
      nir_def *row1 = nir_flrp(b, nir_channel(b, v, 0), nir_channel(b, v, 1), wx);
      channels[c] = nir_flrp(b, row0, row1, nir_channel(b, weights, 1));
   }
   nir_def_replace(&tex->def, nir_vec(b, channels, 4));
   return true;
}

void
loonggpu_lower_ycbcr(nir_shader *nir, const struct loonggpu_shader_layout *layout)
{
   if (nir_vk_lower_ycbcr_tex(nir, lookup_ycbcr, layout))
      nir_shader_tex_pass(nir, lower_padded_plane, nir_metadata_control_flow, (void *)layout);
}
