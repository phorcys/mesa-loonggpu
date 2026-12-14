/* Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 * Vulkan descriptor lowering uses the same packed slot map as the driver.
 */
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_builtin_builder.h"
#include "compiler/nir/nir_format_convert.h"
#include "lco_abi.h"
#include "lco_compile.h"
#include "lco_gather.h"
#include "lco_texture_footprint.h"
#include "loonggpu_format.h"
#include "loonggpu_shader.h"

struct descriptor_context {
   const struct loonggpu_shader_layout *layout;
   bool failed;
};

static const struct loonggpu_descriptor_binding *
descriptor_binding(const struct loonggpu_shader_layout *layout, uint32_t set, uint32_t binding)
{
   if (!layout || set >= layout->set_count || set >= 4)
      return NULL;
   for (uint32_t i = 0; i < layout->binding_count[set]; i++)
      if (layout->bindings[set][i].binding == binding)
         return &layout->bindings[set][i];
   return NULL;
}

static nir_def *
descriptor_handle(nir_builder *b, uint32_t set,
                  const struct loonggpu_descriptor_binding *binding,
                  nir_def *index)
{
   const uint32_t base = (set << LCO_ABI_VK_DESCRIPTOR_SET_SHIFT) |
                         (binding->slot * LCO_ABI_VK_DESCRIPTOR_SLOT_SIZE);
   const unsigned stride = (1 + binding->extra_planes) * LCO_ABI_VK_DESCRIPTOR_SLOT_SIZE;
   if (nir_def_instr(index)->type == nir_instr_type_load_const)
      return nir_imm_int(b, base + nir_src_as_uint(nir_src_for_ssa(index)) *
                                  stride);

   index = nir_umin_imm(b, index, binding->count - 1);
   return nir_iadd_imm(b, nir_imul_imm(b, index, stride),
                       base);
}

static bool
lower_buffer_descriptor(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct descriptor_context *ctx = data;
   switch (intr->intrinsic) {
   case nir_intrinsic_vulkan_resource_index: {
      const uint32_t set = nir_intrinsic_desc_set(intr);
      const struct loonggpu_descriptor_binding *binding =
         descriptor_binding(ctx->layout, set, nir_intrinsic_binding(intr));
      if (!binding || !binding->count ||
          (uint64_t)binding->slot + binding->count > LOONGGPU_UPDATE_AFTER_BIND_SLOTS ||
          (nir_src_is_const(intr->src[0]) &&
           nir_src_as_uint(intr->src[0]) >= binding->count) ||
          intr->def.num_components != 2 || intr->def.bit_size != 32) {
         ctx->failed = true;
         return false;
      }
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *handle = descriptor_handle(b, set, binding, intr->src[0].ssa);
      nir_def_replace(&intr->def, nir_vec2(b, handle, nir_imm_int(b, 0)));
      return true;
   }
   case nir_intrinsic_load_vulkan_descriptor:
      if (intr->def.num_components != 2 || intr->def.bit_size != 32 ||
          nir_src_num_components(intr->src[0]) != 2 ||
          nir_src_bit_size(intr->src[0]) != 32) {
         ctx->failed = true;
         return false;
      }
      nir_def_replace(&intr->def, intr->src[0].ssa);
      return true;
   default:
      return false;
   }
}

static nir_def *
deref_handle(nir_builder *b, nir_deref_instr *deref,
             const struct loonggpu_shader_layout *layout, bool non_uniform)
{
   nir_variable *var = deref ? nir_deref_instr_get_variable(deref) : NULL;
   if (!var || !(var->data.mode & (nir_var_uniform | nir_var_image)))
      return NULL;
   const struct loonggpu_descriptor_binding *binding =
      descriptor_binding(layout, var->data.descriptor_set, var->data.binding);
   if (!binding || !binding->count ||
       (uint64_t)binding->slot + binding->count > LOONGGPU_UPDATE_AFTER_BIND_SLOTS)
      return NULL;

   nir_def *dynamic_index = NULL;
   uint64_t element = 0;
   for (nir_deref_instr *d = deref; d->deref_type != nir_deref_type_var;
        d = nir_deref_instr_parent(d)) {
      if (d->deref_type != nir_deref_type_array)
         return NULL;
      unsigned length = glsl_get_length(nir_deref_instr_parent(d)->type);
      const unsigned stride = MAX2(1, glsl_get_aoa_size(d->type));
      /* OpTypeRuntimeArray leaves the outer dimension unsized. The
       * pipeline layout bounds its flat descriptor indices. */
      if (!length)
         length = DIV_ROUND_UP(binding->count, stride);
      if (nir_src_is_const(d->arr.index)) {
         const uint64_t index = nir_src_as_uint(d->arr.index);
         if (index >= length)
            return NULL;
         element += index * stride;
      } else {
         nir_def *index = nir_u2u32(b, d->arr.index.ssa);
         index = nir_imul_imm(b, nir_umin_imm(b, index, length - 1), stride);
         dynamic_index = dynamic_index ? nir_iadd(b, dynamic_index, index) : index;
      }
   }
   if (element >= binding->count)
      return NULL;
   nir_def *index = dynamic_index ? nir_iadd_imm(b, dynamic_index, element) :
                                  nir_imm_int(b, element);
   if (dynamic_index && !non_uniform)
      index = nir_read_first_invocation(b, index);
   return descriptor_handle(b, var->data.descriptor_set, binding, index);
}

/* The data instruction remains a regular LG200 load. A separate buffer
 * carries one code per virtual page. Keep the lookup inside the branch:
 * a fully bound resource has no residency buffer at all. */
static nir_def *
sparse_code(nir_builder *b, struct descriptor_context *ctx, nir_deref_instr *deref,
            bool non_uniform, enum glsl_sampler_dim dim, nir_def *coord,
            nir_def *lod)
{
   nir_variable *var = nir_deref_instr_get_variable(deref);
   nir_def *handle = deref_handle(b, deref, ctx->layout, non_uniform);
   const struct loonggpu_descriptor_binding *binding = var ?
      descriptor_binding(ctx->layout, var->data.descriptor_set, var->data.binding) : NULL;
   nir_def *zero = nir_imm_int(b, 0);
   if (!handle || !binding || !binding->sparse_offset) {
      ctx->failed = true;
      return zero;
   }
   handle = nir_iadd_imm(b, handle, binding->sparse_offset);
   enum gl_access_qualifier access = ACCESS_NON_WRITEABLE |
                                     (non_uniform ? ACCESS_NON_UNIFORM : 0);
   nir_def *levels = nir_get_ssbo_size(b, 32, nir_iadd_imm(b, handle, 48), .access = access);
   levels = nir_iand_imm(b, levels, 255);
   nir_push_if(b, nir_ine_imm(b, levels, 0));
   nir_def *base = nir_get_ssbo_size(b, 32, nir_iadd_imm(b, handle, 16), .access = access);
   nir_def *stride = nir_get_ssbo_size(b, 32, nir_iadd_imm(b, handle, 32), .access = access);
   nir_def *x = nir_channel(b, coord, 0);
   nir_def *offset;
   if (dim == GLSL_SAMPLER_DIM_BUF) {
      offset = nir_iadd(b, base, nir_imul(b, x, stride));
   } else {
      nir_def *level = nir_iadd(b, nir_iand_imm(b, base, 255), nir_umin(b, lod, nir_iadd_imm(b, levels, -1)));
      nir_def *layout = nir_load_ssbo(b, 4, 32, handle, nir_ishl_imm(b, level, 4),
                                      .align_mul = 16, .access = access);
      nir_def *y = coord->num_components > 1 ? nir_channel(b, coord, 1) : zero;
      nir_def *z = coord->num_components >= 3 ? nir_channel(b, coord, 2) : zero;
      offset = nir_iadd(b, nir_channel(b, layout, 0),
                        nir_imul(b, nir_iadd(b, z, stride), nir_channel(b, layout, 2)));
      /* A Morton microtile never straddles two pages. */
      offset = nir_iadd(b, offset, nir_imul(b, nir_iand_imm(b, y, ~3u),
                                            nir_channel(b, layout, 1)));
      offset = nir_iadd(b, offset, nir_ishl(b, nir_iand_imm(b, x, ~3u),
                                            nir_iadd_imm(b, nir_channel(b, layout, 3), 2)));
   }
   nir_def *page = nir_ushr_imm(b, offset, LOONGGPU_RESIDENCY_PAGE_SHIFT);
   nir_def *address = nir_iadd_imm(b, nir_ishl_imm(b, page, 2), LOONGGPU_RESIDENCY_HEADER);
   nir_def *bytes = nir_get_ssbo_size(b, 32, handle, .access = access);
   address = nir_umin(b, address, nir_iadd_imm(b, bytes, -4));
   nir_def *code = nir_load_ssbo(b, 1, 32, handle, address, .align_mul = 4, .access = access);
   nir_pop_if(b, NULL);
   return nir_if_phi(b, code, zero);
}

static void
append_sparse_code(nir_builder *b, nir_def *def, nir_def *code)
{
   nir_def *components[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < def->num_components; i++)
      components[i] = nir_channel(b, def, i);
   components[def->num_components] = nir_u2uN(b, code, def->bit_size);
   nir_def_rewrite_uses_after(def, nir_vec(b, components, def->num_components + 1));
}

static bool
lower_sparse_image(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_is_sparse_texels_resident:
      nir_def_replace(&intr->def, nir_b2bN(b, nir_ieq_imm(b, intr->src[0].ssa, 0),
                                          intr->def.bit_size));
      return true;
   case nir_intrinsic_sparse_residency_code_and:
      nir_def_replace(&intr->def, nir_ior(b, intr->src[0].ssa, intr->src[1].ssa));
      return true;
   case nir_intrinsic_image_deref_sparse_load:
      break;
   default:
      return false;
   }
   intr->intrinsic = nir_intrinsic_image_deref_load;
   intr->num_components = --intr->def.num_components;
   b->cursor = nir_before_instr(&intr->instr);
   enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   bool layered = nir_intrinsic_image_array(intr) || dim == GLSL_SAMPLER_DIM_3D ||
                  dim == GLSL_SAMPLER_DIM_CUBE;
   nir_def *coord = nir_trim_vector(b, intr->src[1].ssa, layered ? 3 : 2);
   nir_def *code = sparse_code(b, data, nir_src_as_deref(intr->src[0]),
                               nir_intrinsic_access(intr) & ACCESS_NON_UNIFORM,
                               dim, coord, nir_imm_int(b, 0));
   b->cursor = nir_after_instr(&intr->instr);
   append_sparse_code(b, &intr->def, code);
   return true;
}

/* Evaluate the same sampler LOD, wrap and filtering footprint as the
 * data access. Loop over the contributing taps to keep shader size bounded
 * for trilinear volume sampling. The residency test only reads page flags. */
static nir_def *
sparse_sample_code(nir_builder *b, struct descriptor_context *ctx, nir_tex_instr *tex,
                   nir_deref_instr *deref, nir_def *pos, nir_def *layer)
{
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *handle = deref_handle(b, deref, ctx->layout, tex->texture_non_uniform);
   int si = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   nir_deref_instr *sd = si >= 0 ? nir_src_as_deref(tex->src[si].src) : deref;
   nir_variable *sv = nir_deref_instr_get_variable(sd);
   nir_def *sh = deref_handle(b, sd, ctx->layout, tex->sampler_non_uniform);
   const struct loonggpu_descriptor_binding *sb = sv ?
      descriptor_binding(ctx->layout, sv->data.descriptor_set, sv->data.binding) : NULL;
   if (!handle || !sh || !sb || !sb->sparse_offset) {
      ctx->failed = true;
      return zero;
   }
   nir_def *state = nir_get_ssbo_size(b, 32, nir_iadd_imm(b, sh, sb->sparse_offset + 16),
      .access = ACCESS_NON_WRITEABLE | (tex->sampler_non_uniform ? ACCESS_NON_UNIFORM : 0));
   state = nir_ushr_imm(b, state, 8);
   bool cube = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
   bool gather = tex->op == nir_texop_tg4;
   unsigned dims = cube ? 2 : pos->num_components;
   nir_def *size = nir_txs(b, .texture_handle = handle, .lod = zero,
                           .dim = tex->sampler_dim, .is_array = tex->is_array);
   nir_def_as_tex(size)->texture_non_uniform = tex->texture_non_uniform;
   if (layer) {
      layer = nir_f2i32(b, nir_fround_even(b, nir_f2f32(b, layer)));
      layer = nir_imin(b, nir_imax_imm(b, layer, 0), nir_iadd_imm(b, nir_channel(b, size, dims), -1));
   }
   size = nir_trim_vector(b, size, dims);
   pos = nir_f2f32(b, pos);
   nir_def *projector = nir_get_tex_src(tex, nir_tex_src_projector);
   if (projector)
      pos = nir_fdiv(b, pos, nir_f2f32(b, projector));
   nir_def *lod = nir_get_tex_src(tex, nir_tex_src_lod);
   nir_def *dx = nir_get_tex_src(tex, nir_tex_src_ddx);
   nir_def *dy = nir_get_tex_src(tex, nir_tex_src_ddy);
   if (!lod && !dx && !gather && nir_shader_supports_implicit_lod(b->shader)) {
      dx = nir_ddx(b, pos);
      dy = nir_ddy(b, pos);
   }
   if (cube) {
      nir_def *face;
      if (!dx)
         dx = dy = nir_imm_zero(b, 3, 32);
      pos = lco_cube_project_footprint(b, pos, &face, &dx, &dy);
      layer = layer ? nir_iadd(b, nir_imul_imm(b, layer, 6), face) : face;
   }
   nir_def *first = zero, *last = zero;
   nir_def *axis = NULL, *samples = NULL;
   nir_def *linear = nir_imm_true(b);
   if (!gather) {
      nir_def *desc = lco_vulkan_sampler_descriptor(b, sh);
      nir_def_as_tex(desc)->sampler_non_uniform = tex->sampler_non_uniform;
      nir_def *bounds = nir_channel(b, desc, 1);
      nir_def *filters = nir_channel(b, desc, 2);
      bool aniso = ctx->layout->sampler_anisotropy && !sb->immutable_isotropic &&
                   dx && !lod && tex->dest_type == nir_type_float32 &&
                   (!tex->is_shadow || tex->is_new_style_shadow);
      lod = lod ? nir_f2f32(b, lod) : dx ? lco_gradient_lod(b, size, dx, dy) : nir_imm_float(b, 0);
      if (aniso) {
         nir_def *limit = nir_umax_imm(b, nir_ubfe_imm(b, state, 13, 5), 1);
         nir_def *anisotropic = lco_anisotropic_lod(b, dx, dy, nir_i2f32(b, size),
                                                   limit, &axis, &samples);
         lod = nir_bcsel(b, nir_ugt_imm(b, limit, 1), anisotropic, lod);
      }
      lod = nir_fadd(b, lod, lco_vulkan_sample_bias(b, filters, nir_get_tex_src(tex, nir_tex_src_bias)));
      nir_def *lo = nir_fmul_imm(b, nir_u2f32(b, nir_ubfe_imm(b, bounds, 0, 12)), 1.0f / 256);
      nir_def *hi = nir_fmul_imm(b, nir_u2f32(b, nir_ubfe_imm(b, bounds, 12, 12)), 1.0f / 256);
      nir_def *min_lod = nir_get_tex_src(tex, nir_tex_src_min_lod);
      if (min_lod)
         lo = nir_fmax(b, lo, min_lod);
      lod = nir_fclamp(b, lod, lo, hi);
      linear = nir_test_mask(b, nir_bcsel(b, nir_fge(b, nir_imm_float(b, 0), lod),
                                         nir_ushr_imm(b, state, 10), nir_ushr_imm(b, state, 9)), 1);
      nir_def *mip = nir_test_mask(b, state, 1 << 11);
      nir_def *nearest = nir_f2i32(b, nir_fadd_imm(b, nir_fceil(b, nir_fadd_imm(b, lod, 0.5f)), -1));
      first = nir_bcsel(b, mip, nir_f2i32(b, nir_ffloor(b, lod)), nearest);
      last = nir_bcsel(b, mip, nir_f2i32(b, nir_fceil(b, lod)), nearest);
      nir_def *levels = nir_build_tex(b, nir_texop_query_levels, .texture_handle = handle,
         .dim = tex->sampler_dim, .is_array = tex->is_array, .dest_type = nir_type_int32);
      nir_def_as_tex(levels)->texture_non_uniform = tex->texture_non_uniform;
      nir_def *max_level = nir_imax_imm(b, nir_iadd_imm(b, levels, -1), 0);
      first = nir_imin(b, max_level, first);
      last = nir_imin(b, max_level, last);
   }
   nir_variable *sum = nir_local_variable_create(b->impl, glsl_uint_type(), "missing");
   nir_variable *index = nir_local_variable_create(b->impl, glsl_uint_type(), "tap");
   nir_store_var(b, sum, zero, 1);
   nir_store_var(b, index, zero, 1);
   nir_def *taps = nir_bcsel(b, linear, nir_imm_int(b, 1 << dims), nir_imm_int(b, 1));
   nir_def *count = nir_bcsel(b, nir_ieq(b, first, last), taps, nir_iadd(b, taps, taps));
   nir_def *per_sample = count;
   if (samples)
      count = nir_imul(b, count, nir_f2u32(b, samples));
   nir_loop *loop = nir_push_loop(b);
   loop->control = nir_loop_control_dont_unroll;
   nir_def *i = nir_load_var(b, index);
   nir_def *local = nir_iand(b, i, nir_iadd_imm(b, per_sample, -1));
   if (samples) {
      /* per_sample is a power of two. Follow the same major-axis walk
       * as lco_lower_anisotropic_sample, including its tap centers. */
      nir_def *sample = nir_ushr(b, i, nir_ufind_msb(b, per_sample));
      nir_def *at = nir_fadd_imm(b, nir_fdiv(b,
         nir_fadd_imm(b, nir_u2f32(b, sample), 0.5f), samples), -0.5f);
      pos = nir_fadd(b, pos, nir_fmul(b, at, axis));
   }
   nir_def *level = nir_bcsel(b, nir_ult(b, local, taps), first, last);
   nir_def *extent = nir_imax_imm(b, nir_ishr(b, size, level), 1);
   nir_def *p = nir_bcsel(b, nir_test_mask(b, state, 1 << 12), pos,
                          nir_fmul(b, pos, nir_i2f32(b, extent)));
   p = nir_bcsel(b, linear, nir_fadd_imm(b, p, -0.5f), p);
   nir_def *tap = nir_f2i32(b, nir_ffloor(b, p));
   nir_def *offset = nir_get_tex_src(tex, nir_tex_src_offset);
   if (offset)
      tap = nir_iadd(b, tap, nir_i2i32(b, offset));
   if (gather) {
      nir_def *delta = nir_imm_ivec2(b, tex->tg4_offsets[0][0], tex->tg4_offsets[0][1]);
      for (unsigned t = 1; t < 4; t++)
         delta = nir_bcsel(b, nir_ieq_imm(b, i, t),
                           nir_imm_ivec2(b, tex->tg4_offsets[t][0], tex->tg4_offsets[t][1]), delta);
      tap = nir_iadd(b, tap, delta);
   } else {
      nir_def *delta[3];
      for (unsigned axis = 0; axis < dims; axis++) {
         nir_def *high = nir_test_mask(b, i, 1 << axis);
         nir_def *weight = nir_fneu_imm(b, nir_ffract(b, nir_channel(b, p, axis)), 0.0f);
         delta[axis] = nir_b2i32(b, nir_iand(b, linear, nir_iand(b, high, weight)));
      }
      tap = nir_iadd(b, tap, nir_vec(b, delta, dims));
   }
   nir_def *border = nir_imm_false(b);
   nir_def *unwrapped = tap;
   nir_def *wrapped[3];
   for (unsigned axis = 0; axis < dims; axis++) {
      nir_def *mode = cube ? nir_imm_int(b, 2) : nir_ubfe_imm(b, state, axis * 3, 3);
      nir_def *n = nir_channel(b, extent, axis);
      nir_def *v = nir_channel(b, tap, axis);
      nir_def *edge = nir_iadd_imm(b, n, -1);
      nir_def *mirror = nir_ior(b, nir_ieq_imm(b, mode, 1), nir_ieq_imm(b, mode, 4));
      border = nir_ior(b, border, nir_iand(b, nir_ieq_imm(b, mode, 3), nir_uge(b, v, n)));
      nir_def *m = nir_bcsel(b, nir_ilt_imm(b, v, 0), nir_inot(b, v), v);
      nir_def *t = nir_bcsel(b, mirror, m, v);
      nir_def *period = nir_bcsel(b, mirror, nir_iadd(b, n, n), n);
      nir_def *r = nir_imod(b, t, period);
      r = nir_bcsel(b, nir_ige(b, r, n), nir_isub(b, period, nir_iadd_imm(b, r, 1)), r);
      wrapped[axis] = nir_bcsel(b, nir_ult_imm(b, mode, 2), r,
                                 nir_imin(b, nir_imax_imm(b, t, 0), edge));
   }
   tap = nir_vec(b, wrapped, dims);
   if (cube) {
      /* For seamless filtering a footprint crossing an edge continues
       * onto the adjacent face. Map each center back through the cube. */
      nir_def *face = nir_umod_imm(b, layer, 6);
      nir_def *uv = nir_fadd_imm(b, nir_fmul_imm(b, nir_fdiv(b,
         nir_fadd_imm(b, nir_i2f32(b, unwrapped), 0.5f), nir_i2f32(b, extent)), 2), -1);
      nir_def *dir = lco_cube_unproject(b, face, nir_channel(b, uv, 0), nir_channel(b, uv, 1));
      nir_def *next, *gx = nir_imm_zero(b, 3, 32), *gy = gx;
      uv = lco_cube_project_footprint(b, dir, &next, &gx, &gy);
      nir_def *edge = nir_iand(b, nir_inot(b, nir_test_mask(b, state, 1 << 18)),
                               nir_bany(b, nir_uge(b, unwrapped, extent)));
      nir_def *xy = nir_f2i32(b, nir_fmul(b, uv, nir_i2f32(b, extent)));
      tap = nir_bcsel(b, edge, nir_imin(b, nir_imax_imm(b, xy, 0), nir_iadd_imm(b, extent, -1)), tap);
      layer = nir_bcsel(b, edge, nir_iadd(b, nir_isub(b, layer, face), next), layer);
   }
   if (layer)
      tap = nir_vector_insert_imm(b, nir_pad_vector(b, tap, dims + 1), layer, dims);
   nir_def *code = sparse_code(b, ctx, deref, tex->texture_non_uniform, tex->sampler_dim, tap, level);
   nir_def *missing = nir_ior(b, nir_load_var(b, sum), nir_bcsel(b, border, zero, code));
   nir_store_var(b, sum, missing, 1);
   i = nir_iadd_imm(b, i, 1);
   nir_store_var(b, index, i, 1);
   nir_push_if(b, nir_uge(b, i, count));
   nir_jump(b, nir_jump_break);
   nir_pop_if(b, NULL);
   nir_pop_loop(b, NULL);
   return nir_load_var(b, sum);
}

static bool
lower_sparse_texture(nir_builder *b, nir_tex_instr *tex, void *data)
{
   if (!tex->is_sparse)
      return false;
   struct descriptor_context *ctx = data;
   int ti = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (ti < 0 || ci < 0) {
      ctx->failed = true;
      return false;
   }
   nir_deref_instr *deref = nir_src_as_deref(tex->src[ti].src);
   tex->is_sparse = false;
   tex->def.num_components--;
   b->cursor = nir_before_instr(&tex->instr);
   int li = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   int oi = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   nir_def *coord = tex->src[ci].src.ssa;
   nir_def *lod = li >= 0 ? tex->src[li].src.ssa : nir_imm_int(b, 0);
   const bool fetch = tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms;
   unsigned dims = coord->num_components - tex->is_array;
   nir_def *pos = nir_trim_vector(b, coord, dims);
   nir_def *layer = tex->is_array ? nir_channel(b, coord, dims) : NULL;
   nir_def *code;
   if (fetch) {
      coord = nir_i2i32(b, coord);
      if (oi >= 0) {
         pos = nir_iadd(b, nir_i2i32(b, pos), nir_i2i32(b, tex->src[oi].src.ssa));
         coord = layer ? nir_vector_insert_imm(b, coord, nir_channel(b, pos, 0), 0) : pos;
         if (layer && dims > 1)
            coord = nir_vector_insert_imm(b, coord, nir_channel(b, pos, 1), 1);
      }
      code = sparse_code(b, ctx, deref, tex->texture_non_uniform,
                         tex->sampler_dim, coord, nir_u2u32(b, lod));
   } else {
      code = sparse_sample_code(b, ctx, tex, deref, pos, layer);
   }
   b->cursor = nir_after_instr(&tex->instr);
   append_sparse_code(b, &tex->def, code);
   return true;
}

static bool
lower_texture(nir_builder *b, nir_tex_instr *tex, void *data)
{
   struct descriptor_context *ctx = data;
   int texture = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   int sampler = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   const bool input_attachment = tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS ||
                                 tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS;
   if (texture < 0 && sampler < 0)
      return false;
   b->cursor = nir_before_instr(&tex->instr);
   const bool graphics = b->shader->info.stage != MESA_SHADER_COMPUTE;
   nir_deref_instr *texture_deref = texture >= 0 ? nir_src_as_deref(tex->src[texture].src) : NULL;
   nir_deref_instr *sampler_deref = sampler >= 0 ? nir_src_as_deref(tex->src[sampler].src) : NULL;
   /* A combined image sampler has one descriptor for both operands. */
   if (texture_deref && sampler_deref == texture_deref &&
       (tex->texture_non_uniform || tex->sampler_non_uniform))
      tex->texture_non_uniform = tex->sampler_non_uniform = true;
   nir_def *texture_handle = texture >= 0 ?
      deref_handle(b, texture_deref, ctx->layout, tex->texture_non_uniform) : NULL;
   nir_def *sampler_handle = sampler_deref == texture_deref ? texture_handle :
      deref_handle(b, sampler_deref, ctx->layout, tex->sampler_non_uniform);
   if ((texture >= 0 && !texture_handle) || (sampler >= 0 && !sampler_handle)) {
      ctx->failed = true;
      return false;
   }
   if (texture >= 0 && tex->is_array && tex->sampler_dim == GLSL_SAMPLER_DIM_2D &&
       !nir_tex_instr_is_query(tex)) {
      nir_variable *var = nir_deref_instr_get_variable(texture_deref);
      const struct loonggpu_descriptor_binding *binding =
         descriptor_binding(ctx->layout, var->data.descriptor_set, var->data.binding);
      if (binding->sparse_offset) {
         nir_def *meta = nir_get_ssbo_size(b, 32,
            nir_iadd_imm(b, texture_handle, binding->sparse_offset + 48),
            .access = ACCESS_NON_WRITEABLE | (tex->texture_non_uniform ? ACCESS_NON_UNIFORM : 0));
         nir_def *first = nir_ushr_imm(b, meta, 8);
         int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
         nir_def *coord = tex->src[ci].src.ssa;
         nir_def *layer = nir_channel(b, coord, 2);
         nir_def *index = tex->op == nir_texop_txf ? nir_i2i32(b, layer) :
            nir_f2i32(b, nir_fround_even(b, nir_f2f32(b, layer)));
         nir_def *size = nir_txs(b, .dim = GLSL_SAMPLER_DIM_2D, .is_array = true,
                                 .texture_handle = texture_handle, .lod = nir_imm_int(b, 0));
         nir_def_as_tex(size)->texture_non_uniform = tex->texture_non_uniform;
         index = nir_imin(b, nir_imax_imm(b, index, 0), nir_iadd_imm(b, nir_channel(b, size, 2), -1));
         nir_def *split = nir_ine_imm(b, first, 0);
         nir_def *delta = nir_imul_imm(b, nir_iadd(b, first, index), LCO_ABI_VK_DESCRIPTOR_SLOT_SIZE);
         texture_handle = nir_iadd(b, texture_handle, nir_bcsel(b, split, delta, nir_imm_int(b, 0)));
         tex->texture_non_uniform = true;
         nir_def *adjusted = nir_bcsel(b, split, nir_imm_zero(b, 1, layer->bit_size), layer);
         nir_src_rewrite(&tex->src[ci].src, nir_vector_insert_imm(b, coord, adjusted, 2));
      }
   }
   const int plane = nir_tex_instr_src_index(tex, nir_tex_src_plane);
   if (plane >= 0) {
      const unsigned offset = nir_src_as_uint(tex->src[plane].src) * LCO_ABI_VK_DESCRIPTOR_SLOT_SIZE;
      texture_handle = nir_iadd_imm(b, texture_handle, offset);
      if (sampler_handle)
         sampler_handle = nir_iadd_imm(b, sampler_handle, offset);
      nir_tex_instr_remove_src(tex, plane);
      texture = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   }
   const bool vertex = b->shader->info.stage == MESA_SHADER_VERTEX;
   if (vertex && texture >= 0 && tex->op == nir_texop_txl &&
       tex->is_array && tex->is_shadow && tex->sampler_dim == GLSL_SAMPLER_DIM_2D &&
       nir_tex_instr_src_index(tex, nir_tex_src_offset) < 0) {
      const int lod_index = nir_tex_instr_src_index(tex, nir_tex_src_lod);
      if (lod_index >= 0 && nir_src_is_zero(tex->src[lod_index].src)) {
         /* The shadow gradient tuple carries the array layer. A normalized
          * gradient of one base-level texel selects LOD zero. */
         nir_def *size = nir_txs(b, .dim = tex->sampler_dim, .is_array = true,
                                  .texture_handle = texture_handle);
         nir_instr_as_tex(nir_def_instr(size))->texture_non_uniform = tex->texture_non_uniform;
         nir_def *dx = nir_frcp(b, nir_i2f32(b, nir_channel(b, size, 0)));
         tex->op = nir_texop_txd;
         nir_tex_instr_remove_src(tex, lod_index);
         nir_tex_instr_add_src(tex, nir_tex_src_ddx, nir_vec2(b, dx, nir_imm_float(b, 0)));
         nir_tex_instr_add_src(tex, nir_tex_src_ddy, nir_imm_vec2(b, 0, 0));
         texture = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
      }
   }
   if (input_attachment) {
      const int coord = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      /* This graphics path rasterizes layer zero. The descriptor points to
       * the first layer of the attachment view. */
      nir_src_rewrite(&tex->src[coord].src,
                      nir_trim_vector(b, tex->src[coord].src.ssa, 2));
      tex->sampler_dim = tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS ?
         GLSL_SAMPLER_DIM_MS : GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      tex->is_array = false;
   }
   if (texture >= 0) {
      nir_tex_instr_remove_src(tex, texture);
      nir_tex_instr_add_src(tex, nir_tex_src_texture_handle, texture_handle);
   }
   sampler = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   if (sampler >= 0) {
      nir_variable *var = nir_deref_instr_get_variable(sampler_deref);
      const struct loonggpu_descriptor_binding *binding =
         descriptor_binding(ctx->layout, var->data.descriptor_set, var->data.binding);
      if (binding->immutable_isotropic)
         tex->backend_flags |= LCO_TEX_BACKEND_IMMUTABLE_ISOTROPIC;
      else if (tex->op == nir_texop_lod && ctx->layout->sampler_anisotropy &&
               texture_deref &&
               glsl_get_sampler_result_type(texture_deref->type) == GLSL_TYPE_FLOAT)
         tex->backend_flags |= LCO_TEX_BACKEND_ANISOTROPIC_LOD_QUERY;
      nir_tex_instr_remove_src(tex, sampler);
      nir_tex_instr_add_src(tex, nir_tex_src_sampler_handle, sampler_handle);
   }
   if (texture >= 0 && b->shader->info.stage != MESA_SHADER_COMPUTE &&
       tex->sampler_dim != GLSL_SAMPLER_DIM_BUF && !nir_tex_instr_is_query(tex) &&
       nir_alu_type_get_base_type(tex->dest_type) == nir_type_uint) {
      /* Z32S8 stencil uses the low byte of a 32-bit component. Ordinary
       * integer images carry an all-bits mask in the same descriptor word. */
      b->cursor = nir_after_instr(&tex->instr);
      nir_def *mask = nir_get_ssbo_size(b, tex->def.bit_size,
         nir_iadd_imm(b, texture_handle, LOONGGPU_TEXTURE_MASK_OFFSET),
         .access = ACCESS_NON_WRITEABLE | (tex->texture_non_uniform ? ACCESS_NON_UNIFORM : 0));
      nir_def_rewrite_uses_after(&tex->def, nir_iand(b, &tex->def, mask));
   }
   if (texture >= 0 && graphics && tex->op == nir_texop_txf &&
       tex->sampler_dim != GLSL_SAMPLER_DIM_BUF && !tex->is_sparse &&
       tex->def.bit_size == 32 && nir_alu_type_get_base_type(tex->dest_type) == nir_type_float) {
      /* Recover the byte from the texture unit's approximate UNORM value.
       * Splitting 1/255 keeps the final float correctly rounded for all bytes. */
      b->cursor = nir_after_instr(&tex->instr);
      nir_def *metadata = nir_get_ssbo_size(b, 32,
         nir_iadd_imm(b, texture_handle, LOONGGPU_TEXTURE_MASK_OFFSET),
         .access = ACCESS_NON_WRITEABLE | (tex->texture_non_uniform ? ACCESS_NON_UNIFORM : 0));
      const float scale = 1.0f / 255.0f;
      const float residual = (float)(1.0 / 255.0 - scale);
      const uint32_t saved = b->fp_math_ctrl;
      b->fp_math_ctrl = 0;
      nir_def *byte = nir_fround_even(b, nir_fmul_imm(b, &tex->def, 255.0f));
      nir_def *value = nir_ffma(b, byte, nir_imm_float(b, scale),
                                nir_fmul_imm(b, byte, residual));
      b->fp_math_ctrl = saved;
      nir_def_rewrite_uses_after(&tex->def, nir_bcsel(b,
         nir_ieq_imm(b, metadata, LOONGGPU_TEXTURE_UNORM8), value, &tex->def));
   }
   return true;
}

static nir_def *
load_storage_image_metadata(nir_builder *b, nir_block *preheader,
                            nir_def *handle, uint32_t offset, enum gl_access_qualifier access)
{
   const nir_cursor saved = b->cursor;
   if (preheader)
      b->cursor = nir_after_block_before_jump(preheader);
   nir_def *metadata_handle = nir_def_instr(handle)->type == nir_instr_type_load_const ?
      nir_imm_int(b, nir_src_as_uint(nir_src_for_ssa(handle)) + offset) :
      nir_iadd_imm(b, handle, offset);
   nir_def *value = nir_get_ssbo_size(b, 32, metadata_handle,
      .access = ACCESS_NON_WRITEABLE | (access & ACCESS_NON_UNIFORM));
   if (preheader)
      b->cursor = saved;
   return value;
}

static bool
lower_gather(nir_builder *b, nir_tex_instr *tex, void *data)
{
   if (tex->op != nir_texop_tg4 || tex->sampler_dim != GLSL_SAMPLER_DIM_2D ||
       tex->is_sparse || tex->is_gather_implicit_lod || tex->is_new_style_shadow ||
       !lco_gather_result_valid(tex) || !lco_gather_coord_source_valid(tex) ||
       !lco_gather_sources_unique(tex))
      return false;

   const int offset_index = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   if (lco_native_gather_eligible(tex) && (offset_index < 0 || !tex->is_shadow))
      return false;

   nir_def *coord = NULL, *offset = NULL, *comparator = NULL;
   nir_def *texture = NULL, *sampler = NULL;
   for (unsigned i = 0; i < tex->num_srcs; i++) {
      nir_def *src = tex->src[i].src.ssa;
      switch (tex->src[i].src_type) {
      case nir_tex_src_coord: coord = src; break;
      case nir_tex_src_offset: offset = src; break;
      case nir_tex_src_comparator: comparator = src; break;
      case nir_tex_src_texture_handle: texture = src; break;
      case nir_tex_src_sampler_handle: sampler = src; break;
      default: return false;
      }
   }
   if (!texture || !sampler || tex->is_shadow != (comparator != NULL) ||
       (offset && (!lco_gather_offset_source_valid(tex, offset_index) ||
                   nir_tex_instr_has_explicit_tg4_offsets(tex))))
      return false;

   b->cursor = nir_before_instr(&tex->instr);
   nir_def *size = nir_txs(b, .texture_handle = texture,
                          .dim = GLSL_SAMPLER_DIM_2D, .is_array = tex->is_array,
                          .lod = nir_imm_int(b, 0));
   nir_def *extent = nir_i2f32(b, nir_trim_vector(b, size, 2));
   nir_def *base = nir_f2i32(b, nir_ffloor(b, nir_fadd_imm(b,
      nir_fmul(b, nir_trim_vector(b, coord, 2), extent), -0.5f)));
   if (offset)
      base = nir_iadd(b, base, offset);

   /* Sample exact texel centers to preserve wrapping and the comparator. */
   nir_def *lod = nir_imm_float(b, 0);
   nir_def *taps[4];
   for (unsigned c = 0; c < ARRAY_SIZE(taps); c++) {
      nir_def *ivec = nir_iadd(b, base,
         nir_imm_ivec2(b, tex->tg4_offsets[c][0], tex->tg4_offsets[c][1]));
      nir_def *center = nir_fdiv(b, nir_fadd_imm(b, nir_i2f32(b, ivec), 0.5f), extent);
      nir_def *sample_coord = tex->is_array ?
         nir_vec3(b, nir_channel(b, center, 0), nir_channel(b, center, 1),
                  nir_channel(b, coord, 2)) : center;
      nir_def *sample = nir_build_tex(b, nir_texop_txl,
         .coord = sample_coord, .texture_handle = texture, .sampler_handle = sampler,
         .dim = GLSL_SAMPLER_DIM_2D, .is_array = tex->is_array,
         .comparator = comparator, .lod = lod,
         .dest_type = tex->dest_type, .can_speculate = tex->can_speculate);
      taps[c] = nir_channel(b, sample, tex->is_shadow ? 0 : tex->component);
   }
   nir_def_replace(&tex->def, nir_vec(b, taps, ARRAY_SIZE(taps)));
   return true;
}

struct storage_image_location {
   nir_def *column, *row, *pitch, *tiled, *slice_offset, *sample_slot;
   nir_def *in_bounds;
};

static void
storage_image_location(nir_builder *b, nir_intrinsic_instr *image, nir_def *handle,
                       nir_block *metadata, enum gl_access_qualifier access,
                       nir_def *extent, struct storage_image_location *location)
{
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(image);
   const bool one_dimensional = dim == GLSL_SAMPLER_DIM_1D;
   const bool array = nir_intrinsic_image_array(image);
   const bool size_has_layers = array || dim == GLSL_SAMPLER_DIM_3D;
   const bool has_slice = size_has_layers || dim == GLSL_SAMPLER_DIM_CUBE;
   nir_def *width = nir_iand_imm(b, extent, BITFIELD_MASK(LOONGGPU_STORAGE_IMAGE_DIM_BITS));
   nir_def *height = nir_iand_imm(b, nir_ushr_imm(b, extent, LOONGGPU_STORAGE_IMAGE_DIM_BITS),
                                 BITFIELD_MASK(LOONGGPU_STORAGE_IMAGE_DIM_BITS));
   nir_def *layout = load_storage_image_metadata(
      b, metadata, handle, LOONGGPU_STORAGE_IMAGE_PITCH_OFFSET, access);
   nir_def *layers = nir_ushr_imm(b, layout, LOONGGPU_STORAGE_IMAGE_PITCH_BITS);
   if (image->intrinsic == nir_intrinsic_image_deref_size) {
      if (dim == GLSL_SAMPLER_DIM_CUBE && array)
         layers = nir_udiv_imm(b, layers, 6);
      nir_def *size = width;
      if (one_dimensional && array)
         size = nir_vec2(b, width, layers);
      else if (!one_dimensional)
         size = size_has_layers ? nir_vec3(b, width, height, layers) :
                                 nir_vec2(b, width, height);
      nir_def_rewrite_uses(&image->def, size);
      return;
   }

   nir_def *x = nir_channel(b, image->src[1].ssa, 0);
   nir_def *y = one_dimensional ? nir_imm_int(b, 0) :
                                 nir_channel(b, image->src[1].ssa, 1);
   location->pitch = nir_iand_imm(b, layout, BITFIELD_MASK(LOONGGPU_STORAGE_IMAGE_PITCH_BITS));
   location->in_bounds = nir_iand(b, nir_ult(b, x, width), nir_ult(b, y, height));
   /* In a 4x4 Morton tile, the row is rounded down to a multiple of
    * four and the column is the tile's texel index plus its Morton index.
    * Choose those coordinates before scaling to bytes. */
   nir_def *intra = nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, y, 2), 2),
                          nir_ishl_imm(b, nir_iand_imm(b, x, 2), 1));
   intra = nir_ior(b, intra, nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, y, 1), 1),
                                   nir_iand_imm(b, x, 1)));
   location->tiled = dim == GLSL_SAMPLER_DIM_MS ? nir_imm_true(b) :
      nir_test_mask(b, extent, LOONGGPU_STORAGE_IMAGE_TILED_BIT);
   nir_def *tile_column = nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, x, ~3u), 2), intra);
   location->column = nir_bcsel(b, location->tiled, tile_column, x);
   location->row = nir_bcsel(b, location->tiled, nir_iand_imm(b, y, ~3u), y);
   if (dim == GLSL_SAMPLER_DIM_MS) {
      /* Four hardware slots are contiguous within each tiled texel. */
      nir_def *sample = image->src[2].ssa;
      unsigned slots = 0;
      for (unsigned i = 0; i < 4; i++)
         slots |= lco_vulkan_sample_slot(i) << (2 * i);
      location->sample_slot = nir_ubfe(b, nir_imm_int(b, slots),
                                     nir_ishl_imm(b, sample, 1), nir_imm_int(b, 2));
      location->in_bounds = nir_iand(b, location->in_bounds, nir_ult_imm(b, sample, 4));
   }
   if (has_slice) {
      nir_def *layer = nir_channel(b, image->src[1].ssa, one_dimensional ? 1 : 2);
      nir_def *stride = load_storage_image_metadata(
         b, metadata, handle, LOONGGPU_STORAGE_IMAGE_SLICE_OFFSET, access);
      location->in_bounds = nir_iand(b, location->in_bounds, nir_ult(b, layer, layers));
      location->slice_offset = nir_imul(b, layer, stride);
   }
}

static nir_def *
storage_image_byte_offset(nir_builder *b, const struct storage_image_location *location,
                          unsigned block_size)
{
   nir_def *pitch = nir_bcsel(b, location->tiled,
      nir_iand_imm(b, location->pitch, ~(4 * block_size - 1)), location->pitch);
   nir_def *offset = nir_iadd(b, nir_imul(b, location->row, pitch),
                             nir_imul_imm(b, location->column, block_size));
   if (location->sample_slot)
      offset = nir_iadd(b, nir_ishl_imm(b, offset, 2),
                       nir_imul_imm(b, location->sample_slot, block_size));
   if (location->slice_offset)
      offset = nir_iadd(b, offset, location->slice_offset);
   return offset;
}

/* GPIPE's buffer atomics take both a scalar descriptor and a scalar
 * byte offset. Drain lanes sharing both operands in one iteration. */
static bool
begin_buffer_atomic_group(nir_builder *b, nir_def **handle, nir_def **offset,
                          enum gl_access_qualifier access)
{
   const bool group_handle = (access & ACCESS_NON_UNIFORM) &&
                             !nir_src_is_const(nir_src_for_ssa(*handle));
   const bool group_offset = !nir_src_is_const(nir_src_for_ssa(*offset));
   if (!group_handle && !group_offset)
      return false;

   nir_push_loop(b);
   nir_def *match = nir_imm_true(b);
   if (group_handle) {
      nir_def *first = nir_read_first_invocation(b, *handle);
      match = nir_ieq(b, *handle, first);
      *handle = first;
   }
   if (group_offset) {
      nir_def *first = nir_read_first_invocation(b, *offset);
      match = nir_iand(b, match, nir_ieq(b, *offset, first));
      *offset = first;
   }
   nir_push_if(b, match)->control = nir_selection_control_divergent_always_taken;
   return true;
}

static void
end_buffer_atomic_group(nir_builder *b)
{
   nir_jump(b, nir_jump_break);
   nir_pop_if(b, NULL);
   nir_pop_loop(b, NULL);
}

static nir_def *
emit_storage_image_atomic(nir_builder *b, nir_intrinsic_instr *image,
                          nir_def *handle, nir_def *offset,
                          enum gl_access_qualifier access)
{
   const nir_atomic_op op = nir_intrinsic_atomic_op(image);
   if (image->intrinsic == nir_intrinsic_image_deref_atomic_swap)
      return nir_buffer_atomic_swap_loonggpu(
         b, 32, handle, offset, image->src[3].ssa, image->src[4].ssa,
         .access = access, .atomic_op = op);
   return nir_buffer_atomic_loonggpu(
      b, 32, handle, offset, image->src[3].ssa, .access = access, .atomic_op = op);
}

/* Each group uses the same address calculation and memory access width.
 * Only the conversion between packed words and shader components varies. */
static nir_def *
convert_storage_texel(nir_builder *b, bool load, nir_def *value, nir_def *index,
                      const enum pipe_format *formats, unsigned first, unsigned end)
{
   nir_def *result = NULL;
   if (!load)
      value = nir_pad_vector(b, value, 4);
   for (unsigned i = first; i < end; i++) {
      if (i != first)
         nir_push_if(b, nir_ieq_imm(b, index, i));
      nir_def *converted = load ? nir_format_unpack_rgba(b, value, formats[i]) :
                                  nir_format_pack_rgba(b, formats[i], value);
      if (i != first) {
         nir_pop_if(b, NULL);
         result = nir_if_phi(b, converted, result);
      } else {
         result = converted;
      }
   }
   return result;
}

static nir_def *
lower_storage_image_access(nir_builder *b, nir_intrinsic_instr *image,
                           nir_def *handle, const struct storage_image_location *location,
                           enum gl_access_qualifier access,
                           nir_def *extent, nir_def *index, const enum pipe_format *formats,
                           unsigned first, unsigned end)
{
   const nir_intrinsic_op op = image->intrinsic;
   const bool load = op == nir_intrinsic_image_deref_load;
   const bool size = op == nir_intrinsic_image_deref_size;
   const bool atomic = op == nir_intrinsic_image_deref_atomic ||
                       op == nir_intrinsic_image_deref_atomic_swap;
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(image);
   const unsigned block_size = size ? 0 : util_format_get_blocksize(formats[first]);
   nir_def *offset = NULL, *in_bounds = NULL;

   if (dim != GLSL_SAMPLER_DIM_BUF) {
      if (size)
         return NULL; /* The metadata-only query was handled above. */
      offset = storage_image_byte_offset(b, location, block_size);
      in_bounds = location->in_bounds;
   } else {
      nir_def *count = nir_iand_imm(b, extent, BITFIELD_MASK(LOONGGPU_TEXEL_BUFFER_OFFSET_SHIFT));
      if (size)
         return count;
      nir_def *index = nir_channel(b, image->src[1].ssa, 0);
      offset = nir_imul_imm(b, index, block_size);
      if (block_size < 4) {
         nir_def *prefix = nir_ubfe_imm(b, extent, LOONGGPU_TEXEL_BUFFER_OFFSET_SHIFT, 2);
         offset = nir_iadd(b, offset, prefix);
      }
      in_bounds = nir_ult(b, index, count);
   }

   const unsigned word_bits = block_size == 2 ? 16 : 32;
   const unsigned words = MAX2(1, block_size / 4);
   nir_def *byte_shift = NULL;
   const bool native_byte_store = block_size == 1 && op == nir_intrinsic_image_deref_store &&
                                  b->shader->info.stage == MESA_SHADER_COMPUTE;
   if (block_size == 1 && !size && !native_byte_store) {
      byte_shift = nir_imul_imm(b, nir_iand_imm(b, offset, 3), 8);
      offset = nir_iand_imm(b, offset, ~3u);
   }
   if (load) {
      nir_def *safe_offset = nir_bcsel(b, in_bounds, offset, nir_imm_int(b, 0));
      nir_def *packed = nir_load_ssbo(b, words, word_bits, handle, safe_offset,
                                    .align_mul = byte_shift ? 4 : block_size,
                                    .access = access);
      if (byte_shift)
         packed = nir_iand_imm(b, nir_ushr(b, packed, byte_shift), 0xff);
      nir_def *rgba = convert_storage_texel(b, true, nir_u2u32(b, packed), index, formats, first, end);
      rgba = nir_bcsel(b, in_bounds, rgba, nir_imm_zero(b, 4, 32));
      return nir_trim_vector(b, rgba, image->def.num_components);
   } else if (atomic) {
      nir_push_if(b, in_bounds);
      nir_def *old;
      if (b->shader->info.stage == MESA_SHADER_COMPUTE) {
         /* CPIPE's SSBO atomics accept per-invocation byte offsets. */
         if (op == nir_intrinsic_image_deref_atomic_swap)
            old = nir_ssbo_atomic_swap(b, 32, handle, offset, image->src[3].ssa,
                                       image->src[4].ssa,
                                       .atomic_op = nir_intrinsic_atomic_op(image),
                                       .access = access);
         else
            old = nir_ssbo_atomic(b, 32, handle, offset, image->src[3].ssa,
                                  .atomic_op = nir_intrinsic_atomic_op(image),
                                  .access = access);
      } else {
         const bool grouped = begin_buffer_atomic_group(b, &handle, &offset, access);
         old = emit_storage_image_atomic(b, image, handle, offset, access & ~ACCESS_NON_UNIFORM);
         if (grouped)
            end_buffer_atomic_group(b);
      }
      nir_push_else(b, NULL);
      nir_def *zero = nir_imm_int(b, 0);
      nir_pop_if(b, NULL);
      return nir_if_phi(b, old, zero);
   } else if (!size) {
      nir_def *packed = convert_storage_texel(b, false, image->src[3].ssa, index, formats, first, end);
      nir_push_if(b, in_bounds);
      if (native_byte_store) {
         nir_store_ssbo(b, nir_u2u8(b, packed), handle, offset,
                        .align_mul = 1, .access = access, .write_mask = 1);
      } else if (byte_shift) {
         /* Keep stores to adjacent texels independent within a dword. */
         nir_def *mask = nir_ishl(b, nir_imm_int(b, 0xff), byte_shift);
         nir_def *value = nir_iand(b, nir_ishl(b, packed, byte_shift), mask);
         if (b->shader->info.stage == MESA_SHADER_GEOMETRY) {
            /* Use the GS buffer atomic path for byte updates. The address
             * operand is uniform, so drain one word's lanes at a time. */
            nir_def *keep = nir_inot(b, mask);
            const bool grouped = begin_buffer_atomic_group(b, &handle, &offset, access);
            nir_buffer_atomic_loonggpu(b, 32, handle, offset, keep,
                                      .atomic_op = nir_atomic_op_iand,
                                      .access = access & ~ACCESS_NON_UNIFORM);
            nir_buffer_atomic_loonggpu(b, 32, handle, offset, value,
                                      .atomic_op = nir_atomic_op_ior,
                                      .access = access & ~ACCESS_NON_UNIFORM);
            if (grouped)
               end_buffer_atomic_group(b);
         } else {
            nir_ssbo_atomic(b, 32, handle, offset, nir_inot(b, mask),
                            .atomic_op = nir_atomic_op_iand, .access = access);
            nir_ssbo_atomic(b, 32, handle, offset, value,
                            .atomic_op = nir_atomic_op_ior, .access = access);
         }
      } else {
         nir_store_ssbo(b, nir_u2uN(b, packed, word_bits), handle, offset,
                        .align_mul = block_size, .access = access,
                        .write_mask = BITFIELD_MASK(words));
      }
      nir_pop_if(b, NULL);
   }
   return NULL;
}

static bool
lower_storage_image(nir_builder *b, nir_intrinsic_instr *image, void *data)
{
   const nir_intrinsic_op op = image->intrinsic;
   if (op == nir_intrinsic_image_deref_samples && nir_intrinsic_image_dim(image) == GLSL_SAMPLER_DIM_MS) {
      /* 4x is the only multisampled storage image layout on LG200. */
      b->cursor = nir_before_instr(&image->instr);
      nir_def_replace(&image->def, nir_imm_int(b, 4));
      return true;
   }
   if (op == nir_intrinsic_barrier) {
      const nir_variable_mode modes = nir_intrinsic_memory_modes(image);
      if (!(modes & nir_var_image))
         return false;
      nir_intrinsic_set_memory_modes(image, (modes & ~nir_var_image) | nir_var_mem_ssbo);
      return true;
   }

   const bool load = op == nir_intrinsic_image_deref_load;
   const bool size = op == nir_intrinsic_image_deref_size;
   const bool atomic = op == nir_intrinsic_image_deref_atomic ||
                       op == nir_intrinsic_image_deref_atomic_swap;
   if (!load && !size && !atomic && op != nir_intrinsic_image_deref_store)
      return false;

   struct descriptor_context *ctx = data;
   nir_deref_instr *deref = nir_src_as_deref(image->src[0]);
   nir_variable *var = deref ? nir_deref_instr_get_variable(deref) : NULL;
   enum pipe_format format = nir_intrinsic_format(image);
   if (format == PIPE_FORMAT_NONE && var)
      format = var->data.image.format;
   const unsigned block_size = loonggpu_storage_image_block_size(format);
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(image);
   const bool unsupported_array = nir_intrinsic_image_array(image) &&
      dim != GLSL_SAMPLER_DIM_1D && dim != GLSL_SAMPLER_DIM_2D &&
      dim != GLSL_SAMPLER_DIM_CUBE && dim != GLSL_SAMPLER_DIM_MS;
   const bool unformatted = format == PIPE_FORMAT_NONE && (load || op == nir_intrinsic_image_deref_store);
   if (!var || (!block_size && !size && !unformatted) || unsupported_array ||
       (atomic && format != PIPE_FORMAT_R32_UINT && format != PIPE_FORMAT_R32_SINT) ||
       (dim != GLSL_SAMPLER_DIM_1D && dim != GLSL_SAMPLER_DIM_2D &&
        dim != GLSL_SAMPLER_DIM_3D && dim != GLSL_SAMPLER_DIM_CUBE &&
        dim != GLSL_SAMPLER_DIM_MS && dim != GLSL_SAMPLER_DIM_BUF)) {
      ctx->failed = true;
      return false;
   }

   b->cursor = nir_before_instr(&image->instr);
   enum gl_access_qualifier access = nir_intrinsic_access(image) | var->data.access;
   nir_def *handle = deref_handle(b, deref, ctx->layout, access & ACCESS_NON_UNIFORM);
   if (!handle) {
      ctx->failed = true;
      return false;
   }
   nir_block *metadata = NULL;
   if (atomic && nir_def_instr(handle)->type == nir_instr_type_load_const) {
      /* Constant handles can be read outside application loops. */
      for (nir_cf_node *node = image->instr.block->cf_node.parent; node;
           node = node->parent) {
         if (node->type == nir_cf_node_loop)
            metadata = nir_loop_predecessor_block(nir_cf_node_as_loop(node));
      }
   }
   /* Select a single view per group before inspecting its format. The
    * address, conversion and bounds must all use that same descriptor. */
   const bool group_view = unformatted && (access & ACCESS_NON_UNIFORM) &&
                           !nir_src_is_const(nir_src_for_ssa(handle));
   nir_variable *finished = NULL, *loaded = NULL;
   if (group_view) {
      finished = nir_local_variable_create(b->impl, glsl_bool_type(), "view_finished");
      nir_store_var(b, finished, nir_imm_false(b), 1);
      if (load) {
         const glsl_type *type = glsl_vector_type(GLSL_TYPE_UINT, image->def.num_components);
         loaded = nir_local_variable_create(b->impl, type, "view_value");
      }
      nir_push_loop(b);
      nir_push_if(b, nir_load_var(b, finished));
      nir_jump(b, nir_jump_break);
      nir_pop_if(b, NULL);
      nir_def *first = nir_read_first_invocation(b, handle);
      nir_push_if(b, nir_ieq(b, handle, first))->control =
         nir_selection_control_divergent_always_taken;
      handle = first;
      access &= ~ACCESS_NON_UNIFORM;
   }
   nir_def *extent = load_storage_image_metadata(
      b, metadata, handle, LOONGGPU_STORAGE_IMAGE_EXTENT_OFFSET, access);
   struct storage_image_location location = {0};
   if (nir_intrinsic_image_dim(image) != GLSL_SAMPLER_DIM_BUF)
      storage_image_location(b, image, handle, unformatted ? NULL : metadata,
                             access, extent, &location);
   nir_def *result = NULL;
   if (unformatted) {
      const enum glsl_base_type result_type = glsl_get_sampler_result_type(deref->type);
      const unsigned type = result_type == GLSL_TYPE_UINT ? LOONGGPU_STORAGE_UINT :
                            result_type == GLSL_TYPE_INT ? LOONGGPU_STORAGE_SINT :
                                                         LOONGGPU_STORAGE_FLOAT;
      nir_def *index = nir_iand_imm(b, nir_ushr_imm(b, extent, LOONGGPU_STORAGE_IMAGE_FORMAT_SHIFT),
                                    LOONGGPU_STORAGE_FORMAT_COUNT - 1);
      const enum pipe_format *formats = loonggpu_storage_formats[type];
      if (load)
         result = nir_imm_zero(b, image->def.num_components, image->def.bit_size);
      for (unsigned first = 1; first < LOONGGPU_STORAGE_FORMAT_COUNT && formats[first];) {
         const unsigned bytes = util_format_get_blocksize(formats[first]);
         unsigned end = first + 1;
         while (end < LOONGGPU_STORAGE_FORMAT_COUNT && formats[end] &&
                util_format_get_blocksize(formats[end]) == bytes)
            end++;
         nir_push_if(b, nir_ult_imm(b, nir_iadd_imm(b, index, -(int)first), end - first));
         nir_def *value = lower_storage_image_access(b, image, handle, &location, access,
                                                     extent, index, formats, first, end);
         nir_pop_if(b, NULL);
         if (load)
            result = nir_if_phi(b, value, result);
         first = end;
      }
   } else {
      result = lower_storage_image_access(b, image, handle, &location, access,
                                          extent, NULL, &format, 0, 1);
   }
   if (group_view) {
      if (load)
         nir_store_var(b, loaded, result, BITFIELD_MASK(result->num_components));
      nir_store_var(b, finished, nir_imm_true(b), 1);
      nir_pop_if(b, NULL);
      nir_pop_loop(b, NULL);
      if (load)
         result = nir_load_var(b, loaded);
   }
   if (result)
      nir_def_rewrite_uses(&image->def, result);
   nir_instr_remove(&image->instr);
   return true;
}

static bool
lower_robust_texel_fetch(nir_builder *b, nir_tex_instr *tex, void *data)
{
   if (tex->op != nir_texop_txf && tex->op != nir_texop_txf_ms)
      return false;

   const int texture = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   if (texture < 0)
      return false;

   /* Duplicating checked fetches can exhaust the vector register file.
    * Keep the loop that contains the expanded coordinate and result checks. */
   for (nir_cf_node *node = tex->instr.block->cf_node.parent; node; node = node->parent) {
      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (loop->control == nir_loop_control_unroll)
            loop->control = nir_loop_control_dont_unroll;
         break;
      }
   }

   const int coord_index = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   const int lod_index = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   nir_def *handle = tex->src[texture].src.ssa;
   nir_def *coord = tex->src[coord_index].src.ssa;
   b->cursor = nir_before_instr(&tex->instr);
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *lod = lod_index >= 0 ? tex->src[lod_index].src.ssa : NULL;
   nir_def *valid_lod = NULL;
   if (lod && !nir_src_is_zero(tex->src[lod_index].src)) {
      nir_def *levels = nir_build_texture_query(b, tex, nir_texop_query_levels, 1,
                                                nir_type_int32, false, false);
      valid_lod = nir_ult(b, lod, levels);
      lod = nir_bcsel(b, valid_lod, lod, zero);
      nir_src_rewrite(&tex->src[lod_index].src, lod);
   }
   nir_def *size = nir_txs(b, .texture_handle = handle, .lod = lod,
                           .dim = tex->sampler_dim, .is_array = tex->is_array,
                           .dest_type = nir_type_int32);
   nir_def *valid = nir_ball(b, nir_ult(b, coord, size));
   if (valid_lod)
      valid = nir_iand(b, valid, valid_lod);

   if (tex->op == nir_texop_txf_ms) {
      const int sample_index = nir_tex_instr_src_index(tex, nir_tex_src_ms_index);
      nir_def *sample = tex->src[sample_index].src.ssa;
      nir_def *samples = nir_texture_samples(b, .texture_handle = handle,
                                              .dim = tex->sampler_dim,
                                              .is_array = tex->is_array,
                                              .dest_type = nir_type_int32);
      valid = nir_iand(b, valid, nir_ult(b, sample, samples));
      nir_src_rewrite(&tex->src[sample_index].src, nir_bcsel(b, valid, sample, zero));
   }

   /* Clamp the hardware fetch and discard the result for invalid lanes. */
   nir_src_rewrite(&tex->src[coord_index].src, nir_bcsel(b, valid, coord,
      nir_imm_zero(b, coord->num_components, coord->bit_size)));
   b->cursor = nir_after_instr(&tex->instr);
   nir_def *result = nir_bcsel(b, valid, &tex->def,
      nir_imm_zero(b, tex->def.num_components, tex->def.bit_size));
   nir_def_rewrite_uses_after(&tex->def, result);
   return true;
}

bool
loonggpu_shader_lower_descriptors(nir_shader *nir, const struct loonggpu_shader_layout *layout)
{
   /* SPIR-V access chains may represent even literal indices with integer
    * arithmetic/copies and redundant pointer casts. Canonicalize the
    * deref chain and expose constants before testing selector support. */
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_deref);
   } while (progress);
   if (layout && layout->lower_ycbcr)
      layout->lower_ycbcr(nir, layout);
   struct descriptor_context ctx = {.layout = layout};
   nir_shader_intrinsics_pass(nir, lower_buffer_descriptor, nir_metadata_control_flow, &ctx);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, nir_lower_input_attachments, &(nir_input_attachment_options){0});
   nir_shader_intrinsics_pass(nir, lower_sparse_image, nir_metadata_none, &ctx);
   nir_shader_tex_pass(nir, lower_sparse_texture, nir_metadata_none, &ctx);
   nir_shader_intrinsics_pass(nir, lower_storage_image, nir_metadata_none, &ctx);
   nir_shader_tex_pass(nir, lower_texture, nir_metadata_control_flow, &ctx);
   const nir_lower_non_uniform_access_options textures = {
      .types = nir_lower_non_uniform_texture_access | nir_lower_non_uniform_texture_query,
   };
   if (nir_has_non_uniform_access(nir, textures.types))
      NIR_PASS(_, nir, nir_lower_non_uniform_access, &textures);
   if (layout && layout->non_seamless_cube && !ctx.failed)
      lco_lower_vulkan_non_seamless_cube(nir);
   if (layout && layout->sampler_anisotropy && !ctx.failed)
      lco_lower_vulkan_anisotropy(nir, layout->sampler_minmax);
   nir_shader_tex_pass(nir, lower_gather, nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_opt_deref);
   NIR_PASS(_, nir, nir_opt_dce);
   return !ctx.failed;
}

void
loonggpu_shader_lower_robust_images(nir_shader *nir)
{
   NIR_PASS(_, nir, nir_lower_tex, &(nir_lower_tex_options){.lower_txf_offset = true});
   nir_shader_tex_pass(nir, lower_robust_texel_fetch, nir_metadata_control_flow, NULL);
}
