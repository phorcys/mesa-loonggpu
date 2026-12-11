/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Cube sampling as a 2D-array fetch.
 *
 * A cube sample is rewritten into a 2D-array sample whose third coordinate is
 * the projected face index: the direction is projected in the shader and the
 * array descriptor clamps the layer into base..last_array, so no
 * face-selecting state has to travel through the sampler.
 *
 * A 2D-array LINEAR sample clamps its 2x2 footprint at the layer edge, while
 * GLES3 (and GL with GL_TEXTURE_CUBE_MAP_SEAMLESS) requires the footprint to
 * continue onto the adjacent face.  The hardware has no cross-face scheme of
 * its own, so the seamless path builds the footprint from four level-explicit
 * texel fetches whose out-of-face coordinates are re-projected onto the
 * neighbouring face.
 *
 * For Gallium the projection and seamless taps are enabled through
 * LOONG_CUBE_PROJECT and LOONG_CUBE_SEAMLESS. Vulkan enables projection
 * and reads the bound sampler's filter and LOD state in the shader. */

#include "lco_nir_internal.h"
#include "lco_debug.h"
#include "lco_flags.h"

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"

#include <stdlib.h>

bool
lco_cube_project_enabled(void)
{
   /* Sampled with the rest of the compilation (flag table), not frozen for the
    * process: a test that toggles the switch between compiles must see it. */
   {
      /* Off by default: the natively-projected cube sample is the shipped
       * path.  lco_select_nir_tex_coords.c lowers a cube texture instruction
       * with the hardware cube instructions
       * (v_cubema_f32 / v_cubes_f32 / v_cubet_f32 / v_cubeface_f32) and feeds
       * the sampler the projected {s, t, face}, which is the contract LG200
       * implements.
       *
       * This pass instead rewrites the cube sample into a 2D-array fetch with
       * the projection recomputed in generic ALU (fabs / fge / bcsel / a
       * reciprocal divide).  That form does not agree with the hardware on
       * exact magnitude ties - v_cubeface prefers |z| >= |t| >= |s|, and the
       * reciprocal divide is not exact - so it stays behind
       * LOONG_CUBE_PROJECT=1. */
      const char *v = lco_flag_value(LCO_FLAG_CUBE_PROJECT);
      return v && v[0] == '1';
   }
}

/* The seamless tap path costs a footprint rebuild per level (one texture-size
 * query plus four fetches), so it has a switch of its own; =0 keeps the plain
 * array sample. Opt in with LOONG_CUBE_SEAMLESS=1. */
static bool
lco_cube_seamless_enabled(void)
{
   const char *v = lco_flag_value(LCO_FLAG_CUBE_SEAMLESS);
   return v && v[0] == '1';
}

/* A correctly-rounded fp32 divide does not exist on this ISA (the instruction
 * table has no divide opcode), so nir_fdiv is lowered to v_rcp_f32 plus a
 * multiply and carries a few ULP of error.  A cube face's projected coordinate
 * is compared against texel boundaries, and one ULP there moves the sample to
 * the neighbouring texel, so one Newton-Raphson step against the FMA residual
 * brings the quotient back to about half an ULP. */
static nir_def *
lco_cube_divide(nir_builder *b, nir_def *num, nir_def *den)
{
   nir_def *r = nir_frcp(b, den);
   nir_def *residual =
      nir_ffma(b, nir_fneg(b, den), r, nir_imm_float(b, 1.0f));
   r = nir_ffma(b, r, residual, r);
   return nir_fmul(b, num, r);
}

/* Per-face partials of the sc/tc/ma expressions, then the quotient rule, i.e.
 * d(u)/dg = 0.5 * (dsc * ma - sc * dma) / ma^2.  Same table and same formula as
 * loongvk_cube_projected_gradient, which CTS covers. */
static nir_def *
lco_cube_project_gradient(nir_builder *b, nir_def *face, nir_def *sc_sel,
                          nir_def *tc_sel, nir_def *ma_sel, nir_def *g)
{
   nir_def *ds = nir_channel(b, g, 0);
   nir_def *dt = nir_channel(b, g, 1);
   nir_def *dr = nir_channel(b, g, 2);
   nir_def *nd[6] = { nir_fneg(b, dr), dr, ds, ds, ds, nir_fneg(b, ds) };
   nir_def *nt[6] = {
      nir_fneg(b, dt), nir_fneg(b, dt), dr, nir_fneg(b, dr),
      nir_fneg(b, dt), nir_fneg(b, dt),
   };
   nir_def *nm[6] = {
      ds, nir_fneg(b, ds), dt, nir_fneg(b, dt), dr, nir_fneg(b, dr),
   };
   nir_def *ds_sel = nd[0];
   nir_def *dt_sel = nt[0];
   nir_def *dm_sel = nm[0];
   for (unsigned i = 6; i-- > 1;) {
      nir_def *f = nir_ieq(b, face, nir_imm_int(b, i));
      ds_sel = nir_bcsel(b, f, nd[i], ds_sel);
      dt_sel = nir_bcsel(b, f, nt[i], dt_sel);
      dm_sel = nir_bcsel(b, f, nm[i], dm_sel);
   }
   nir_def *ma2 = nir_fmul(b, ma_sel, ma_sel);
   nir_def *du = nir_fmul(
      b,
      lco_cube_divide(b, nir_fsub(b, nir_fmul(b, ds_sel, ma_sel),
                                  nir_fmul(b, sc_sel, dm_sel)),
                      ma2),
      nir_imm_float(b, 0.5f));
   nir_def *dv = nir_fmul(
      b,
      lco_cube_divide(b, nir_fsub(b, nir_fmul(b, dt_sel, ma_sel),
                                  nir_fmul(b, tc_sel, dm_sel)),
                      ma2),
      nir_imm_float(b, 0.5f));
   return nir_vec2(b, du, dv);
}

/* The projected form of one cube lookup.  face is the GL face number
 * (0=+X 1=-X 2=+Y 3=-Y 4=+Z 5=-Z), (u, v) the face-local coordinate in
 * [0,1], and the three selectors the face's sc/tc/ma partials for the
 * derivative rule. */
struct lco_cube_coords {
   nir_def *face;
   nir_def *sc_sel;
   nir_def *tc_sel;
   nir_def *ma_sel;
   nir_def *u;
   nir_def *v;
};

/* GL cube projection: major axis picks the face, then the face-local quotient
 * (sc/ma, tc/ma) is scaled into [0,1].  The same table loongvk_cube_project
 * uses; the seamless remap inverts it with lco_cube_unproject. */
static void
lco_cube_project_coords(nir_builder *b, nir_def *coord,
                        struct lco_cube_coords *out)
{
   nir_def *s = nir_channel(b, coord, 0);
   nir_def *t = nir_channel(b, coord, 1);
   nir_def *r = nir_channel(b, coord, 2);
   nir_def *as = nir_fabs(b, s);
   nir_def *at = nir_fabs(b, t);
   nir_def *ar = nir_fabs(b, r);
   nir_def *zero = nir_imm_float(b, 0.0f);

   nir_def *x_maj = nir_iand(b, nir_fge(b, as, at), nir_fge(b, as, ar));
   nir_def *y_maj = nir_iand(b, nir_fge(b, at, as), nir_fge(b, at, ar));
   nir_def *face_x = nir_bcsel(
      b, nir_fge(b, s, zero), nir_imm_int(b, 0), nir_imm_int(b, 1));
   nir_def *face_y = nir_bcsel(
      b, nir_fge(b, t, zero), nir_imm_int(b, 2), nir_imm_int(b, 3));
   nir_def *face_z = nir_bcsel(
      b, nir_fge(b, r, zero), nir_imm_int(b, 4), nir_imm_int(b, 5));
   nir_def *face =
      nir_bcsel(b, x_maj, face_x, nir_bcsel(b, y_maj, face_y, face_z));

   nir_def *sc[6] = { nir_fneg(b, r), r, s, s, s, nir_fneg(b, s) };
   nir_def *tc[6] = {
      nir_fneg(b, t), nir_fneg(b, t), r, nir_fneg(b, r),
      nir_fneg(b, t), nir_fneg(b, t),
   };
   nir_def *ma[6] = {
      s, nir_fneg(b, s), t, nir_fneg(b, t), r, nir_fneg(b, r),
   };
   nir_def *sc_sel = sc[0];
   nir_def *tc_sel = tc[0];
   nir_def *ma_sel = ma[0];
   for (unsigned i = 6; i-- > 1;) {
      nir_def *f = nir_ieq(b, face, nir_imm_int(b, i));
      sc_sel = nir_bcsel(b, f, sc[i], sc_sel);
      tc_sel = nir_bcsel(b, f, tc[i], tc_sel);
      ma_sel = nir_bcsel(b, f, ma[i], ma_sel);
   }

   nir_def *half = nir_imm_float(b, 0.5f);
   nir_def *u = nir_fmul(
      b, nir_fadd(b, lco_cube_divide(b, sc_sel, ma_sel), nir_imm_float(b, 1.0f)),
      half);
   nir_def *v = nir_fmul(
      b, nir_fadd(b, lco_cube_divide(b, tc_sel, ma_sel), nir_imm_float(b, 1.0f)),
      half);

   out->face = face;
   out->sc_sel = sc_sel;
   out->tc_sel = tc_sel;
   out->ma_sel = ma_sel;
   out->u = u;
   out->v = v;
}

nir_def *
lco_cube_project_footprint(nir_builder *b, nir_def *direction, nir_def **face,
                           nir_def **dx, nir_def **dy)
{
   struct lco_cube_coords c;
   lco_cube_project_coords(b, direction, &c);
   *face = c.face;
   *dx = lco_cube_project_gradient(b, c.face, c.sc_sel, c.tc_sel, c.ma_sel, *dx);
   *dy = lco_cube_project_gradient(b, c.face, c.sc_sel, c.tc_sel, c.ma_sel, *dy);
   return nir_vec2(b, c.u, c.v);
}

/* Inverse of the table above: a face-local (a, c) = (2u-1, 2v-1) back to a
 * direction.  Each face holds one axis at +-1 (that axis is its ma), so the
 * other two components are just the quotients.  Used only by the seamless
 * remap, which needs the direction a footprint tap points at after it leaves
 * the face. */
nir_def *
lco_cube_unproject(nir_builder *b, nir_def *face, nir_def *a, nir_def *c)
{
   nir_def *one = nir_imm_float(b, 1.0f);
   nir_def *neg_one = nir_imm_float(b, -1.0f);
   nir_def *na = nir_fneg(b, a);
   nir_def *nc = nir_fneg(b, c);
   nir_def *ps[6] = { one, neg_one, a, a, a, na };
   nir_def *pt[6] = { nc, nc, one, neg_one, nc, nc };
   nir_def *pr[6] = { na, a, c, nc, one, neg_one };
   nir_def *s_sel = ps[0];
   nir_def *t_sel = pt[0];
   nir_def *r_sel = pr[0];
   for (unsigned i = 6; i-- > 1;) {
      nir_def *f = nir_ieq(b, face, nir_imm_int(b, i));
      s_sel = nir_bcsel(b, f, ps[i], s_sel);
      t_sel = nir_bcsel(b, f, pt[i], t_sel);
      r_sel = nir_bcsel(b, f, pr[i], r_sel);
   }
   return nir_vec3(b, s_sel, t_sel, r_sel);
}

/* Build a 2D-array tex instruction against the texture the cube sample names.
 * The seamless taps are level-explicit texel fetches: the array *sampler*
 * clamps at the layer edge, which is exactly the behaviour the footprint must
 * not inherit.  Mirrors loongvk_build_2d_array_tex. */
static nir_def *
lco_cube_build_array_tex(nir_builder *b, nir_tex_instr *src, nir_texop op,
                         nir_def *coord, nir_def *lod, nir_alu_type dest_type)
{
   const int handle = nir_tex_instr_src_index(src, nir_tex_src_texture_handle);
   if (handle >= 0)
      return nir_build_tex(b, op, .coord = coord, .lod = lod,
                           .texture_handle = src->src[handle].src.ssa,
                           .dim = GLSL_SAMPLER_DIM_2D, .is_array = true,
                           .dest_type = dest_type);

   const int tex_idx = nir_tex_instr_src_index(src, nir_tex_src_texture_deref);
   if (nir_tex_instr_src_index(src, nir_tex_src_texture_offset) >= 0)
      return NULL;
   nir_deref_instr *deref = nir_get_tex_deref(src, nir_tex_src_texture_deref);
   if (tex_idx >= 0 && !deref)
      return NULL;

   nir_tex_instr *tex =
      nir_tex_instr_create(b->shader, (deref != NULL) + (coord != NULL) +
                                      (lod != NULL));
   tex->op = op;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->is_array = true;
   tex->is_shadow = false;
   tex->is_sparse = false;
   tex->can_speculate = false;
   tex->dest_type = dest_type;

   unsigned i = 0;
   tex->texture_index = src->texture_index;
   if (deref)
      tex->src[i++] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   if (coord) {
      tex->coord_components = coord->num_components;
      tex->src[i++] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   }
   if (lod)
      tex->src[i++] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);

   nir_def_init(&tex->instr, &tex->def, nir_tex_instr_dest_size(tex), 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

static nir_def *
lco_cube_tap_coord(nir_builder *b, nir_def *face, nir_def *first_face,
                   nir_def *xt, nir_def *yt, nir_def *level_size)
{
   nir_def *size_f = nir_i2f32(b, level_size);
   nir_def *half = nir_imm_float(b, 0.5f);
   nir_def *one = nir_imm_float(b, 1.0f);
   nir_def *two = nir_imm_float(b, 2.0f);
   nir_def *zero_i = nir_imm_int(b, 0);
   nir_def *max_i = nir_iadd_imm(b, level_size, -1);

   nir_def *xi = nir_f2i32(b, xt);
   nir_def *yi = nir_f2i32(b, yt);

   /* In-face tap: the clamped texel of the face being sampled. */
   nir_def *in_x = nir_imin(b, nir_imax(b, xi, zero_i), max_i);
   nir_def *in_y = nir_imin(b, nir_imax(b, yi, zero_i), max_i);

   /* Out-of-face tap: re-project through the tap's direction. */
   nir_def *a_t = nir_fsub(
      b, nir_fmul(b, nir_fdiv(b, nir_fadd(b, xt, half), size_f), two),
      one);
   nir_def *c_t = nir_fsub(
      b, nir_fmul(b, nir_fdiv(b, nir_fadd(b, yt, half), size_f), two),
      one);
   struct lco_cube_coords n;
   lco_cube_project_coords(b, lco_cube_unproject(b, face, a_t, c_t), &n);
   nir_def *out_x = nir_imin(
      b, nir_imax(b, nir_f2i32(b, nir_ffloor(b,
                           nir_fmul(b, n.u, size_f))),
                  zero_i),
      max_i);
   nir_def *out_y = nir_imin(
      b, nir_imax(b, nir_f2i32(b, nir_ffloor(b,
                           nir_fmul(b, n.v, size_f))),
                  zero_i),
      max_i);

   nir_def *inside = nir_iand(
      b,
      nir_iand(b, nir_ige(b, xi, zero_i), nir_ige(b, max_i, xi)),
      nir_iand(b, nir_ige(b, yi, zero_i), nir_ige(b, max_i, yi)));
   nir_def *tap_x = nir_bcsel(b, inside, in_x, out_x);
   nir_def *tap_y = nir_bcsel(b, inside, in_y, out_y);
   nir_def *tap_layer = nir_bcsel(b, inside, face, n.face);
   tap_layer = nir_iadd(b, first_face, tap_layer);

   return nir_vec3(b, tap_x, tap_y, tap_layer);
}

/* Compare at the center of the remapped texel before weighting the
 * bilinear footprint. The outer filter already selected the mip. */
static nir_def *
lco_cube_fetch_texel(nir_builder *b, nir_tex_instr *src, nir_def *coord,
                     nir_def *level, nir_def *extent)
{
   if (!src->is_shadow)
      return lco_cube_build_array_tex(b, src, nir_texop_txf, coord, level, src->dest_type);

   nir_def *xy = nir_fdiv(b, nir_fadd_imm(b, nir_i2f32(b, nir_trim_vector(b, coord, 2)), 0.5f),
                          nir_i2f32(b, extent));
   nir_def *layer = nir_i2f32(b, nir_channel(b, coord, 2));
   nir_def *sample = nir_build_tex(b, nir_texop_txl, .dim = GLSL_SAMPLER_DIM_2D,
      .is_array = true, .coord = nir_vec3(b, nir_channel(b, xy, 0), nir_channel(b, xy, 1), layer),
      .lod = nir_i2f32(b, level), .comparator = nir_get_tex_src(src, nir_tex_src_comparator),
      .texture_handle = nir_get_tex_src(src, nir_tex_src_texture_handle),
      .sampler_handle = nir_get_tex_src(src, nir_tex_src_sampler_handle), .dest_type = src->dest_type);
   nir_def_as_tex(sample)->backend_flags |= LCO_TEX_BACKEND_POINT_TAP;
   return sample;
}

static bool
lco_cube_use_filter_loop(nir_builder *b, nir_tex_instr *tex)
{
   if (!nir_get_tex_src(tex, nir_tex_src_texture_handle))
      return false;
   if (b->shader->info.stage == MESA_SHADER_GEOMETRY)
      return true;
   for (const nir_cf_node *node = tex->instr.block->cf_node.parent;
        node; node = node->parent) {
      if (node->type == nir_cf_node_loop)
         return true;
   }
   return false;
}

static nir_def *
lco_cube_reduce(nir_builder *b, nir_def *mode, nir_def *a, nir_def *value)
{
   return nir_bcsel(b, nir_ieq_imm(b, mode, 1),
                    nir_fmin(b, a, value), nir_fmax(b, a, value));
}

static nir_def *
lco_cube_accumulate(nir_builder *b, nir_def *mode, nir_def *acc,
                    nir_def *tap, nir_def *weight)
{
   nir_def *weighted = nir_fmul(b, tap, weight);
   if (acc)
      weighted = nir_fadd(b, acc, weighted);
   if (!mode)
      return weighted;
   /* The low-low tap always has positive weight. Later taps can fall
    * exactly on a texel center along either axis. */
   nir_def *extreme = acc ? nir_bcsel(b, nir_fneu_imm(b, weight, 0.0f),
                                      lco_cube_reduce(b, mode, acc, tap), acc) : tap;
   return nir_bcsel(b, nir_ieq_imm(b, mode, 0), weighted, extreme);
}

/* One mip level of a seamless cube sample: the four texels of the bilinear
 * footprint, each fetched from the face its coordinate actually lands on, then
 * mixed with the footprint weights.  The reference (tcu
 * remapCubeEdgeCoords / sampleCubeSeamlessBilinear) does exactly this: an
 * out-of-face tap is un-projected to a direction and re-projected, which
 * selects the neighbour face and a coordinate inside it. */
static nir_def *
lco_cube_seamless_level(nir_builder *b, nir_tex_instr *src, nir_def *face,
                        nir_def *u, nir_def *v, nir_def *level,
                        nir_def *level_size, nir_def *first_face, nir_def *mode)
{
   nir_def *size_f = nir_i2f32(b, level_size);
   nir_def *half = nir_imm_float(b, 0.5f);
   nir_def *one = nir_imm_float(b, 1.0f);
   nir_def *zero_i = nir_imm_int(b, 0);

   nir_def *xf = nir_fsub(b, nir_fmul(b, u, size_f), half);
   nir_def *yf = nir_fsub(b, nir_fmul(b, v, size_f), half);
   nir_def *x0f = nir_ffloor(b, xf);
   nir_def *y0f = nir_ffloor(b, yf);
   nir_def *fx = nir_fsub(b, xf, x0f);
   nir_def *fy = nir_fsub(b, yf, y0f);
   nir_def *one_minus_fx = nir_fsub(b, one, fx);
   nir_def *one_minus_fy = nir_fsub(b, one, fy);

   /* Reuse one address calculation and fetch for the four Vulkan filter taps. */
   if (lco_cube_use_filter_loop(b, src)) {
      nir_variable *index =
         nir_local_variable_create(b->impl, glsl_uint_type(), NULL);
      nir_variable *sum =
         nir_local_variable_create(b->impl, glsl_vector_type(GLSL_TYPE_FLOAT, src->def.num_components), NULL);
      const unsigned mask = BITFIELD_MASK(src->def.num_components);
      nir_store_var(b, index, zero_i, 1);
      nir_store_var(b, sum, nir_imm_zero(b, src->def.num_components, 32), mask);

      nir_loop *loop = nir_push_loop(b);
      loop->control = nir_loop_control_dont_unroll;
      nir_def *i = nir_load_var(b, index);
      nir_break_if(b, nir_uge_imm(b, i, 4));
      nir_def *tx = nir_iand_imm(b, i, 1);
      nir_def *ty = nir_ushr_imm(b, i, 1);
      nir_def *x = nir_fadd(b, x0f, nir_u2f32(b, tx));
      nir_def *y = nir_fadd(b, y0f, nir_u2f32(b, ty));
      nir_def *coord = lco_cube_tap_coord(b, face, first_face, x, y, level_size);
      nir_def *sample = lco_cube_fetch_texel(b, src, coord, level, level_size);
      nir_def *wx = nir_bcsel(b, nir_ine_imm(b, tx, 0), fx, one_minus_fx);
      nir_def *wy = nir_bcsel(b, nir_ine_imm(b, ty, 0), fy, one_minus_fy);
      nir_def *weight = nir_fmul(b, wx, wy);
      nir_def *acc = nir_bcsel(b, nir_ieq_imm(b, i, 0),
         lco_cube_accumulate(b, mode, NULL, sample, weight),
         lco_cube_accumulate(b, mode, nir_load_var(b, sum), sample, weight));
      nir_store_var(b, sum, acc, mask);
      nir_store_var(b, index, nir_iadd_imm(b, i, 1), 1);
      nir_pop_loop(b, loop);
      return nir_load_var(b, sum);
   }

   nir_def *acc = NULL;
   for (unsigned ty = 0; ty < 2; ++ty) {
      for (unsigned tx = 0; tx < 2; ++tx) {
         nir_def *xt = nir_fadd(b, x0f, nir_imm_float(b, (float)tx));
         nir_def *yt = nir_fadd(b, y0f, nir_imm_float(b, (float)ty));
         nir_def *coord = lco_cube_tap_coord(b, face, first_face, xt, yt, level_size);
         nir_def *tap = lco_cube_fetch_texel(b, src, coord, level, level_size);
         if (!tap)
            return NULL;

         nir_def *wx =
            nir_bcsel(b, nir_ieq(b, nir_imm_int(b, tx), zero_i), one_minus_fx,
                      fx);
         nir_def *wy =
            nir_bcsel(b, nir_ieq(b, nir_imm_int(b, ty), zero_i), one_minus_fy,
                      fy);
         nir_def *w = nir_fmul(b, wx, wy);
         acc = lco_cube_accumulate(b, mode, acc, tap, w);
      }
   }
   return acc;
}

static nir_def *
lco_cube_point_level(nir_builder *b, nir_tex_instr *tex,
                     const struct lco_cube_coords *c, nir_def *level,
                     nir_def *extent, nir_def *first_face)
{
   nir_def *scale = nir_i2f32(b, extent);
   nir_def *max_coord = nir_iadd_imm(b, extent, -1);
   nir_def *x = nir_imin(b, nir_f2i32(b, nir_fmul(b, c->u, scale)), max_coord);
   nir_def *y = nir_imin(b, nir_f2i32(b, nir_fmul(b, c->v, scale)), max_coord);
   return lco_cube_fetch_texel(b, tex, nir_vec3(b, x, y, nir_iadd(b, first_face, c->face)),
                               level, extent);
}

static nir_def *
lco_cube_filter_level(nir_builder *b, nir_tex_instr *tex,
                       const struct lco_cube_coords *c, nir_def *size,
                       nir_def *level, nir_def *linear, nir_def *first_face, nir_def *mode)
{
   nir_def *extent = nir_umax(b, nir_ushr(b, size, level), nir_imm_int(b, 1));
   const bool filterable = nir_alu_type_get_base_type(tex->dest_type) == nir_type_float;
   nir_def *filtered = NULL;
   if (filterable) {
      /* Keep point sampling and seamless taps on mutually exclusive paths. */
      nir_if *if_linear = nir_push_if(b, linear);
      if_linear->control = nir_selection_control_dont_flatten;
      filtered = lco_cube_seamless_level(b, tex, c->face, c->u, c->v, level,
                                         extent, first_face, mode);
      nir_push_else(b, NULL);
   }
   nir_def *point = lco_cube_point_level(b, tex, c, level, extent, first_face);
   if (!filterable)
      return point;
   nir_pop_if(b, NULL);
   return nir_if_phi(b, filtered, point);
}

static nir_def *
lco_cube_gradient_squared(nir_builder *b, nir_def *gradient)
{
   nir_def *x = nir_channel(b, gradient, 0);
   nir_def *y = nir_channel(b, gradient, 1);
   return nir_fadd(b, nir_fmul(b, x, x), nir_fmul(b, y, y));
}

static nir_def *
lco_cube_lod(nir_builder *b, nir_def *gx, nir_def *gy, nir_def *size)
{
   nir_def *square = nir_fmax(b, lco_cube_gradient_squared(b, gx),
                              lco_cube_gradient_squared(b, gy));
   return nir_fadd(b, nir_fmul_imm(b, nir_flog2(b, square), 0.5f),
                   nir_flog2(b, nir_i2f32(b, size)));
}

static nir_def *
lco_vulkan_cube_first_face(nir_builder *b, nir_tex_instr *tex, nir_def *coord)
{
   if (!tex->is_array)
      return nir_imm_int(b, 0);

   nir_def *size = lco_cube_build_array_tex(b, tex, nir_texop_txs, NULL,
                                            nir_imm_int(b, 0), nir_type_int32);
   if (!size)
      return NULL;
   nir_def *cubes = nir_udiv_imm(b, nir_channel(b, size, 2), 6);
   nir_def *last = nir_iadd_imm(b, nir_umax(b, cubes, nir_imm_int(b, 1)), -1);
   nir_def *layer = nir_ffloor(b, nir_fadd_imm(b, nir_channel(b, coord, 3), 0.5f));
   layer = nir_fmin(b, nir_fmax(b, layer, nir_imm_float(b, 0.0f)),
                    nir_u2f32(b, last));
   return nir_imul_imm(b, nir_f2i32(b, layer), 6);
}

/* A non-seamless lookup wraps on the initially selected face. Lower it
 * before anisotropy so all footprint taps keep this face and array layer.
 * The seamless arm continues through the cross-face cube filter. */
static bool
lco_non_seamless_cube_sample(nir_builder *b, nir_tex_instr *tex, void *unused)
{
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE ||
       (tex->op != nir_texop_tex && tex->op != nir_texop_txb &&
        tex->op != nir_texop_txd && tex->op != nir_texop_txl && tex->op != nir_texop_tg4))
      return false;

   nir_def *sampler = nir_get_tex_src(tex, nir_tex_src_sampler_handle);
   nir_def *coord = nir_get_tex_src(tex, nir_tex_src_coord);
   if (!sampler || !coord)
      return false;
   b->cursor = nir_before_instr(&tex->instr);
   nir_def *direction = nir_trim_vector(b, coord, 3);
   nir_def *dx = nir_get_tex_src(tex, nir_tex_src_ddx);
   nir_def *dy = nir_get_tex_src(tex, nir_tex_src_ddy);
   if ((tex->op == nir_texop_tex || tex->op == nir_texop_txb) &&
       nir_shader_supports_implicit_lod(b->shader)) {
      dx = nir_ddx(b, direction);
      dy = nir_ddy(b, direction);
   }

   nir_def *metadata = lco_vulkan_sampler_descriptor(b, sampler);
   nir_def_as_tex(metadata)->backend_flags = LCO_TEX_BACKEND_SAMPLER_METADATA;
   nir_if *on_face = nir_push_if(b, nir_test_mask(b, nir_channel(b, metadata, 1),
                                                 LCO_ABI_VK_SAMPLER_NON_SEAMLESS_CUBE));
   struct lco_cube_coords c;
   lco_cube_project_coords(b, direction, &c);
   nir_def *first = lco_vulkan_cube_first_face(b, tex, coord);
   nir_def *layer = nir_i2f32(b, nir_iadd(b, first, c.face));
   nir_def *uv = nir_vec3(b, c.u, c.v, layer);

   if (dx) {
      dx = lco_cube_project_gradient(b, c.face, c.sc_sel, c.tc_sel, c.ma_sel, dx);
      dy = lco_cube_project_gradient(b, c.face, c.sc_sel, c.tc_sel, c.ma_sel, dy);
   }
   nir_tex_instr *face = nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
   nir_builder_instr_insert(b, &face->instr);
   face->sampler_dim = GLSL_SAMPLER_DIM_2D;
   face->is_array = true;
   face->coord_components = 3;
   nir_src_rewrite(&face->src[nir_tex_instr_src_index(face, nir_tex_src_coord)].src, uv);
   if (dx) {
      nir_steal_tex_src(face, nir_tex_src_ddx);
      nir_steal_tex_src(face, nir_tex_src_ddy);
      nir_tex_instr_add_src(face, nir_tex_src_ddx, dx);
      nir_tex_instr_add_src(face, nir_tex_src_ddy, dy);
      /* Keep the instruction bias separate until the anisotropy or LOD
       * lowering has calculated the size of the projected footprint. */
      nir_def *bias = nir_steal_tex_src(face, nir_tex_src_bias);
      if (bias)
         nir_tex_instr_add_src(face, nir_tex_src_backend1, bias);
      face->backend_flags |= LCO_TEX_BACKEND_FACE_GRADIENT;
      face->op = nir_texop_txd;
   }
   nir_push_else(b, on_face);
   nir_tex_instr *seamless = nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
   nir_builder_instr_insert(b, &seamless->instr);
   nir_pop_if(b, on_face);
   nir_def_replace(&tex->def, nir_if_phi(b, &face->def, &seamless->def));
   return true;
}

void
lco_lower_vulkan_non_seamless_cube(nir_shader *nir)
{
   nir_shader_tex_pass(nir, lco_non_seamless_cube_sample, nir_metadata_none, NULL);
}

static nir_def *
lco_vulkan_cube_gather(nir_builder *b, nir_tex_instr *tex,
                        const struct lco_cube_coords *c, nir_def *first_face)
{
   const int texture = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   const int sampler = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
   const int compare = nir_tex_instr_src_index(tex, nir_tex_src_comparator);
   if (texture < 0 || (tex->is_shadow && (sampler < 0 || compare < 0)) ||
       tex->is_sparse || tex->is_gather_implicit_lod ||
       nir_tex_instr_has_explicit_tg4_offsets(tex) ||
       nir_tex_instr_src_index(tex, nir_tex_src_bias) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_offset) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_lod) >= 0)
      return NULL;

   nir_def *level = nir_imm_int(b, 0);
   nir_def *size = lco_cube_build_array_tex(b, tex, nir_texop_txs,
                                            NULL, level, nir_type_int32);
   nir_def *extent = nir_channel(b, size, 0);
   nir_def *scale = nir_i2f32(b, extent);
   nir_def *x = nir_ffloor(b, nir_fadd_imm(b, nir_fmul(b, c->u, scale), -0.5f));
   nir_def *y = nir_ffloor(b, nir_fadd_imm(b, nir_fmul(b, c->v, scale), -0.5f));
   static const int dx[] = {0, 1, 1, 0};
   static const int dy[] = {1, 1, 0, 0};
   nir_def *taps[4];
   for (unsigned i = 0; i < ARRAY_SIZE(taps); i++) {
      nir_def *coord = lco_cube_tap_coord(b, c->face, first_face,
         nir_fadd_imm(b, x, dx[i]), nir_fadd_imm(b, y, dy[i]), extent);
      if (tex->is_shadow) {
         nir_def *x_center = nir_fadd_imm(b, nir_i2f32(b, nir_channel(b, coord, 0)), 0.5f);
         nir_def *y_center = nir_fadd_imm(b, nir_i2f32(b, nir_channel(b, coord, 1)), 0.5f);
         nir_def *u = nir_fdiv(b, x_center, scale);
         nir_def *v = nir_fdiv(b, y_center, scale);
         nir_def *layer = nir_i2f32(b, nir_channel(b, coord, 2));
         nir_def *sample = nir_build_tex(b, nir_texop_txl,
            .coord = nir_vec3(b, u, v, layer), .lod = nir_imm_float(b, 0.0f),
            .comparator = tex->src[compare].src.ssa,
            .texture_handle = tex->src[texture].src.ssa,
            .sampler_handle = tex->src[sampler].src.ssa,
            .dim = GLSL_SAMPLER_DIM_2D, .is_array = true, .dest_type = tex->dest_type);
         taps[i] = nir_channel(b, sample, 0);
      } else {
         nir_def *sample = lco_cube_build_array_tex(b, tex, nir_texop_txf,
                                                    coord, level, tex->dest_type);
         taps[i] = nir_channel(b, sample, tex->component);
      }
   }
   return nir_vec4(b, taps[0], taps[1], taps[2], taps[3]);
}

static nir_def *
lco_vulkan_cube_sample(nir_builder *b, nir_tex_instr *tex,
                        const struct lco_cube_coords *c, nir_def *coord,
                        nir_def *first_face)
{
   const int sampler = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
   const int texture = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   const bool query_lod = tex->op == nir_texop_lod;
   nir_def *descriptor = (tex->backend_flags & LCO_TEX_BACKEND_CUBE_SAMPLER_STATE)
      ? nir_get_tex_src(tex, nir_tex_src_backend1) : NULL;
   if ((sampler < 0 && !descriptor) || texture < 0 ||
       (tex->is_shadow && !query_lod && (!tex->is_new_style_shadow || sampler < 0)) || tex->is_sparse)
      return NULL;

   nir_def *zero = nir_imm_int(b, 0);
   nir_def *size0 = lco_cube_build_array_tex(b, tex, nir_texop_txs,
                                            NULL, zero, nir_type_int32);
   nir_def *size = nir_channel(b, size0, 0);
   nir_def *levels = lco_cube_build_array_tex(b, tex, nir_texop_query_levels,
                                             NULL, NULL, nir_type_int32);
   nir_def *last = nir_imax(b, nir_iadd_imm(b, levels, -1), zero);
   if (!descriptor)
      descriptor = lco_vulkan_sampler_descriptor(b, tex->src[sampler].src.ssa);
   /* LG200_SAMPLER_DESCRIPTOR dword 1 packs unsigned 8.8 LOD bounds.
    * Dword 2 packs signed 8.8 bias and the filter selectors. */
   nir_def *bounds = nir_channel(b, descriptor, 1);
   nir_def *filters = nir_channel(b, descriptor, 2);
   nir_def *min_lod = nir_ubfe(b, bounds, zero, nir_imm_int(b, 12));
   nir_def *max_lod = nir_ubfe(b, bounds, nir_imm_int(b, 12), nir_imm_int(b, 12));
   nir_def *unit = nir_imm_float(b, 1.0f / 256.0f);
   nir_def *lod;
   if (tex->op == nir_texop_txl) {
      lod = tex->src[nir_tex_instr_src_index(tex, nir_tex_src_lod)].src.ssa;
   } else if (tex->op != nir_texop_txd && !nir_shader_supports_implicit_lod(b->shader)) {
      lod = nir_imm_float(b, 0.0f);
   } else {
      const int dx = nir_tex_instr_src_index(tex, nir_tex_src_ddx);
      const int dy = nir_tex_instr_src_index(tex, nir_tex_src_ddy);
      nir_def *gx = dx >= 0 ? tex->src[dx].src.ssa : nir_ddx(b, coord);
      nir_def *gy = dy >= 0 ? tex->src[dy].src.ssa : nir_ddy(b, coord);
      gx = lco_cube_project_gradient(b, c->face, c->sc_sel, c->tc_sel, c->ma_sel, gx);
      gy = lco_cube_project_gradient(b, c->face, c->sc_sel, c->tc_sel, c->ma_sel, gy);
      lod = lco_cube_lod(b, gx, gy, size);
      if (query_lod && sampler >= 0)
         lod = lco_vulkan_query_lod_footprint(b, tex, size0, gx, gy, lod);
   }
   /* Sampler bias applies to both explicit and implicit LOD. */
   nir_def *shader_bias = nir_get_tex_src(tex, nir_tex_src_bias);
   if (!(tex->backend_flags & LCO_TEX_BACKEND_BIAS_APPLIED))
      lod = nir_fadd(b, lod, lco_vulkan_sample_bias(b, filters, shader_bias));
   nir_def *unclamped_lod = lod;
   nir_def *shader_min = nir_get_tex_src(tex, nir_tex_src_min_lod);
   if (shader_min)
      lod = nir_fmax(b, lod, shader_min);

   lod = nir_fmax(b, lod, nir_fmul(b, nir_u2f32(b, min_lod), unit));
   lod = nir_fmin(b, lod, nir_fmul(b, nir_u2f32(b, max_lod), unit));
   nir_def *magnified = nir_fge(b, nir_imm_float(b, 0.0f), lod);
   nir_def *min_filter = nir_ubfe(b, filters, nir_imm_int(b, 22), nir_imm_int(b, 2));
   nir_def *mag_filter = nir_ubfe(b, filters, nir_imm_int(b, 20), nir_imm_int(b, 2));
   nir_def *linear = nir_ine(b, nir_bcsel(b, magnified, mag_filter, min_filter), zero);
   nir_def *mip_filter = nir_ubfe(b, filters, nir_imm_int(b, 26), nir_imm_int(b, 2));
   nir_def *mip_linear = nir_ieq_imm(b, mip_filter, 2);
   lod = nir_fmin(b, lod, nir_i2f32(b, last));
   /* Nearest mip filtering chooses the lower level on a half-integer tie. */
   nir_def *nearest = nir_fadd_imm(b, nir_fceil(b, nir_fadd_imm(b, lod, 0.5f)), -1.0f);
   if (query_lod)
      return nir_vec2(b, nir_bcsel(b, mip_linear, lod, nearest), unclamped_lod);

   nir_def *floor_lod = nir_ffloor(b, lod);
   nir_def *level = nir_f2i32(b, nir_bcsel(b, mip_linear, floor_lod, nearest));
   const bool filterable = nir_alu_type_get_base_type(tex->dest_type) == nir_type_float;
   nir_def *mode = (tex->backend_flags & LCO_TEX_BACKEND_REDUCTION) && filterable
      ? nir_ubfe_imm(b, nir_channel(b, descriptor, 0), 29, 2) : NULL;
   if (!filterable)
      return lco_cube_filter_level(b, tex, c, size, level, linear, first_face, mode);

   nir_def *fraction = nir_fsub(b, lod, floor_lod);
   nir_def *blend = nir_iand(b, mip_linear, nir_fneu(b, fraction, nir_imm_float(b, 0.0f)));
   if (lco_cube_use_filter_loop(b, tex)) {
      /* Fetch the low level once. Lanes requiring mip interpolation
       * continue to the high level using the same filter body. */
      nir_variable *index = nir_local_variable_create(b->impl, glsl_uint_type(), NULL);
      const unsigned components = tex->def.num_components;
      nir_variable *result = nir_local_variable_create(b->impl, glsl_vector_type(GLSL_TYPE_FLOAT, components), NULL);
      nir_store_var(b, index, zero, 1);
      nir_store_var(b, result, nir_imm_zero(b, components, 32), BITFIELD_MASK(components));
      nir_loop *loop = nir_push_loop(b);
      loop->control = nir_loop_control_dont_unroll;
      nir_def *i = nir_load_var(b, index);
      nir_def *value = lco_cube_filter_level(b, tex, c, size, nir_iadd(b, level, i),
                                             linear, first_face, mode);
      nir_def *first = nir_ieq_imm(b, i, 0);
      nir_def *prev = nir_load_var(b, result);
      nir_def *mixed = nir_flrp(b, prev, value, fraction);
      if (mode)
         mixed = nir_bcsel(b, nir_ieq_imm(b, mode, 0), mixed, lco_cube_reduce(b, mode, prev, value));
      nir_store_var(b, result, nir_bcsel(b, first, value, mixed), BITFIELD_MASK(components));
      nir_break_if(b, nir_inot(b, nir_iand(b, first, blend)));
      nir_store_var(b, index, nir_imm_int(b, 1), 1);
      nir_pop_loop(b, loop);
      return nir_load_var(b, result);
   }
   nir_def *low = lco_cube_filter_level(b, tex, c, size, level, linear, first_face, mode);
   /* The high mip is needed only where linear mip interpolation is active. */
   nir_if *if_blend = nir_push_if(b, blend);
   if_blend->control = nir_selection_control_dont_flatten;
   nir_def *high = lco_cube_filter_level(b, tex, c, size, nir_iadd_imm(b, level, 1),
                                          linear, first_face, mode);
   nir_def *mixed = nir_flrp(b, low, high, fraction);
   if (mode)
      mixed = nir_bcsel(b, nir_ieq_imm(b, mode, 0), mixed, lco_cube_reduce(b, mode, low, high));
   nir_push_else(b, NULL);
   nir_pop_if(b, NULL);
   return nir_if_phi(b, mixed, low);
}

static bool
lco_cube_project_tex(nir_builder *b, nir_tex_instr *tex, bool shader_is_fragment,
                      bool vulkan)
{
   const int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (coord_idx < 0)
      return false;
   nir_def *coord = tex->src[coord_idx].src.ssa;
   const bool query_lod = tex->op == nir_texop_lod;
   if (!coord || coord->num_components != 3 + (tex->is_array && !query_lod))
      return false;

   nir_def *first_face = vulkan && !query_lod
      ? lco_vulkan_cube_first_face(b, tex, coord) : nir_imm_int(b, 0);
   if (!first_face)
      return false;
   coord = nir_trim_vector(b, coord, 3);
   struct lco_cube_coords c;
   lco_cube_project_coords(b, coord, &c);

   if (tex->op == nir_texop_tg4) {
      nir_def *result = lco_vulkan_cube_gather(b, tex, &c, first_face);
      if (!result)
         return false;
      nir_def_replace(&tex->def, result);
      return true;
   }

   if (vulkan && ((tex->backend_flags & LCO_TEX_BACKEND_REDUCTION) ||
                  shader_is_fragment || tex->op == nir_texop_txl ||
                  tex->op == nir_texop_txd)) {
      nir_def *sample = lco_vulkan_cube_sample(b, tex, &c, coord, first_face);
      if (sample) {
         nir_def_rewrite_uses(&tex->def, sample);
         nir_instr_remove(&tex->instr);
         return true;
      }
   }
   if (query_lod)
      return false;

   nir_def *layer = nir_i2f32(b, nir_iadd(b, first_face, c.face));
   nir_def *new_coord = nir_vec3(b, c.u, c.v, layer);

   if (tex->op == nir_texop_txd) {
      const int dx = nir_tex_instr_src_index(tex, nir_tex_src_ddx);
      const int dy = nir_tex_instr_src_index(tex, nir_tex_src_ddy);
      if (dx < 0 || dy < 0)
         return false;
      nir_def *gx = lco_cube_project_gradient(b, c.face, c.sc_sel, c.tc_sel,
                                              c.ma_sel, tex->src[dx].src.ssa);
      nir_def *gy = lco_cube_project_gradient(b, c.face, c.sc_sel, c.tc_sel,
                                              c.ma_sel, tex->src[dy].src.ssa);
      nir_src_rewrite(&tex->src[dx].src, gx);
      nir_src_rewrite(&tex->src[dy].src, gy);
   }

   /* Differentiate the cube direction and project the gradients onto the
    * selected face. Taking derivatives of the projected coordinates would
    * cross discontinuities at face boundaries. */
   if ((tex->op == nir_texop_tex ||
        (vulkan && tex->op == nir_texop_txb && nir_get_tex_src(tex, nir_tex_src_min_lod))) &&
       shader_is_fragment) {
      nir_def *gx = nir_ddx(b, coord);
      nir_def *gy = nir_ddy(b, coord);
      nir_def *pgx = lco_cube_project_gradient(b, c.face, c.sc_sel, c.tc_sel,
                                               c.ma_sel, gx);
      nir_def *pgy = lco_cube_project_gradient(b, c.face, c.sc_sel, c.tc_sel,
                                               c.ma_sel, gy);
      /* LG200 has returned incorrect comparisons in the last fragment quads
       * with the array gradient sample. Give the compare sampler the LOD
       * computed from the projected gradients and the view's base extent.
       * The sampler still applies the descriptor's bias, clamps and filters. */
      const bool explicit_lod = vulkan ? tex->is_shadow : !tex->is_shadow;
      nir_def *size = explicit_lod && !tex->is_sparse
         ? lco_cube_build_array_tex(b, tex, nir_texop_txs, NULL,
                                    nir_imm_int(b, 0), nir_type_int32)
         : NULL;
      if (size) {
         nir_def *lod = lco_cube_lod(b, pgx, pgy, nir_channel(b, size, 0));
         nir_tex_instr_add_src(tex, nir_tex_src_lod, lod);
         tex->op = nir_texop_txl;
      } else {
         nir_tex_instr_add_src(tex, nir_tex_src_ddx, pgx);
         nir_tex_instr_add_src(tex, nir_tex_src_ddy, pgy);
         tex->op = nir_texop_txd;
      }
   } else if (tex->op == nir_texop_txb && shader_is_fragment) {
      /* A biased sample needs the same projected metric, so promote it to an
       * explicit-gradient sample too and fold the bias into the gradients:
       * lambda is log2(rho), so scaling the footprint by 2^bias adds the bias
       * to the selected level.  Keeping the native bias path would leave the
       * hardware deriving the level from the projected (u, v) quotient, which
       * is not the cube LOD metric. */
      const int bias_idx = nir_tex_instr_src_index(tex, nir_tex_src_bias);
      if (bias_idx >= 0) {
         nir_def *gx = nir_ddx(b, coord);
         nir_def *gy = nir_ddy(b, coord);
         nir_def *pgx = lco_cube_project_gradient(b, c.face, c.sc_sel, c.tc_sel,
                                                  c.ma_sel, gx);
         nir_def *pgy = lco_cube_project_gradient(b, c.face, c.sc_sel, c.tc_sel,
                                                  c.ma_sel, gy);
         nir_def *scale = nir_fexp2(b, tex->src[bias_idx].src.ssa);
         pgx = nir_fmul(b, pgx, scale);
         pgy = nir_fmul(b, pgy, scale);
         nir_tex_instr_remove_src(tex, bias_idx);
         nir_tex_instr_add_src(tex, nir_tex_src_ddx, pgx);
         nir_tex_instr_add_src(tex, nir_tex_src_ddy, pgy);
         tex->op = nir_texop_txd;
      }
   }

   nir_src_rewrite(&tex->src[coord_idx].src, new_coord);
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->is_array = true;
   tex->coord_components = 3;
   return true;
}

static bool
lco_is_explicit_cube_sample(const nir_tex_instr *tex)
{
   const bool has_sampler_state =
      tex->backend_flags & LCO_TEX_BACKEND_CUBE_SAMPLER_STATE;
   return tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE &&
          tex->op == nir_texop_txl && tex->dest_type == nir_type_float32 &&
          !tex->is_sparse && !tex->is_shadow && !tex->texture_non_uniform &&
          !tex->sampler_non_uniform && !tex->embedded_sampler &&
          tex->num_srcs == 4 &&
          !(tex->backend_flags & ~(LCO_TEX_BACKEND_CUBE_SAMPLER_STATE |
                                   LCO_TEX_BACKEND_CUBE_SELECTED_IMAGE)) &&
          nir_tex_instr_src_index(tex, nir_tex_src_coord) >= 0 &&
          nir_tex_instr_src_index(tex, nir_tex_src_lod) >= 0 &&
          nir_tex_instr_src_index(tex, nir_tex_src_texture_handle) >= 0 &&
          nir_tex_instr_src_index(tex, has_sampler_state ? nir_tex_src_backend1 :
                                                         nir_tex_src_sampler_handle) >= 0;
}

struct lco_cube_sample_arm {
   nir_tex_instr *tex;
   nir_alu_instr *add;
   unsigned sample_src;
};

static bool
lco_match_cube_sample_arm(nir_phi_src *src, struct lco_cube_sample_arm *arm)
{
   nir_instr *value = nir_def_instr(src->src.ssa);
   if (value != nir_block_last_instr(src->pred) ||
       !list_is_singular(&src->src.ssa->uses))
      return false;

   if (value->type == nir_instr_type_alu) {
      nir_alu_instr *add = nir_instr_as_alu(value);
      if (add->op != nir_op_fadd)
         return false;

      nir_instr *sample = nir_instr_prev(value);
      if (!sample || sample->type != nir_instr_type_tex)
         return false;
      nir_def *def = &nir_instr_as_tex(sample)->def;
      unsigned index = add->src[0].src.ssa == def ? 0 : 1;
      if (add->src[index].src.ssa != def || !list_is_singular(&def->uses))
         return false;

      arm->add = add;
      arm->sample_src = index;
      value = sample;
   }
   if (value->type != nir_instr_type_tex)
      return false;

   arm->tex = nir_instr_as_tex(value);
   return lco_is_explicit_cube_sample(arm->tex);
}

static bool
lco_cube_same_input(nir_def *a, nir_def *b)
{
   return a == b || (a && b && nir_def_is_const(a) && nir_def_is_const(b) &&
                     nir_instrs_equal(nir_def_instr(a), nir_def_instr(b)));
}

enum {
   LCO_CUBE_MAX_IMAGE_CHOICES = 8,
   LCO_CUBE_MAX_PHI_DEPTH = 7,
};

static bool
lco_cube_collect_images(nir_def *def, uint32_t images[LCO_CUBE_MAX_IMAGE_CHOICES],
                        unsigned *count,
                        unsigned depth)
{
   if (def->num_components != 1 || def->bit_size != 32 ||
       depth > LCO_CUBE_MAX_PHI_DEPTH)
      return false;
   if (nir_def_is_const(def)) {
      const uint32_t image = nir_src_as_uint(nir_src_for_ssa(def));
      for (unsigned i = 0; i < *count; ++i) {
         if (images[i] == image)
            return true;
      }
      if (*count == LCO_CUBE_MAX_IMAGE_CHOICES)
         return false;
      images[(*count)++] = image;
      return true;
   }

   nir_instr *instr = nir_def_instr(def);
   if (instr->type != nir_instr_type_phi)
      return false;
   nir_foreach_phi_src(src, nir_instr_as_phi(instr)) {
      if (!lco_cube_collect_images(src->src.ssa, images, count, depth + 1))
         return false;
   }
   return true;
}

static nir_def *
lco_cube_arm_sampler_state(nir_builder *b, nir_tex_instr *tex)
{
   nir_def *state = nir_get_tex_src(tex, nir_tex_src_backend1);
   if (state)
      return state;

   b->cursor = nir_before_instr(&tex->instr);
   return lco_vulkan_sampler_descriptor(b, nir_get_tex_src(tex, nir_tex_src_sampler_handle));
}

/* Keep the direction, image choice and sampler state per lane while sharing
 * the projection, filter and optional accumulation. */
static bool
lco_sink_cube_sample(nir_builder *b, nir_phi_instr *phi, void *unused)
{
   nir_block *block = phi->instr.block;
   nir_cf_node *prev = nir_cf_node_prev(&block->cf_node);
   if (!prev || prev->type != nir_cf_node_if || nir_block_num_preds(block) != 2)
      return false;
   nir_if *nif = nir_cf_node_as_if(prev);
   nir_block *then_block = nir_if_last_then_block(nif);
   nir_block *else_block = nir_if_last_else_block(nif);
   if (!nir_block_has_pred(block, then_block) ||
       !nir_block_has_pred(block, else_block))
      return false;

   nir_phi_src *then_src = nir_phi_get_src_from_block(phi, then_block);
   nir_phi_src *else_src = nir_phi_get_src_from_block(phi, else_block);
   struct lco_cube_sample_arm then_arm = {0}, else_arm = {0};
   if (!lco_match_cube_sample_arm(then_src, &then_arm) ||
       !lco_match_cube_sample_arm(else_src, &else_arm))
      return false;

   if (then_arm.tex->is_array != else_arm.tex->is_array ||
       then_arm.tex->can_speculate != else_arm.tex->can_speculate ||
       then_arm.tex->texture_index != else_arm.tex->texture_index ||
       then_arm.tex->sampler_index != else_arm.tex->sampler_index ||
       then_arm.tex->def.num_components != else_arm.tex->def.num_components ||
       then_arm.tex->def.bit_size != else_arm.tex->def.bit_size ||
       (then_arm.add == NULL) != (else_arm.add == NULL))
      return false;

   if (then_arm.add) {
      unsigned src = then_arm.sample_src;
      if (src != else_arm.sample_src ||
          then_arm.add->fp_math_ctrl != else_arm.add->fp_math_ctrl ||
          memcmp(then_arm.add->src[src].swizzle, else_arm.add->src[src].swizzle,
                 then_arm.add->def.num_components) ||
          !nir_alu_srcs_equal(then_arm.add, else_arm.add, 1 - src, 1 - src))
         return false;
   }

   nir_def *then_coord = nir_get_tex_src(then_arm.tex, nir_tex_src_coord);
   nir_def *else_coord = nir_get_tex_src(else_arm.tex, nir_tex_src_coord);
   if (then_coord->num_components != else_coord->num_components ||
       then_coord->bit_size != else_coord->bit_size)
      return false;

   if (!lco_cube_same_input(nir_get_tex_src(then_arm.tex, nir_tex_src_lod),
                            nir_get_tex_src(else_arm.tex, nir_tex_src_lod)))
      return false;

   nir_def *then_image = nir_get_tex_src(then_arm.tex, nir_tex_src_texture_handle);
   nir_def *else_image = nir_get_tex_src(else_arm.tex, nir_tex_src_texture_handle);
   const bool select_image = !lco_cube_same_input(then_image, else_image);
   if (select_image) {
      uint32_t images[LCO_CUBE_MAX_IMAGE_CHOICES];
      unsigned count = 0;
      if ((!nir_def_is_const(then_image) &&
           !(then_arm.tex->backend_flags & LCO_TEX_BACKEND_CUBE_SELECTED_IMAGE)) ||
          (!nir_def_is_const(else_image) &&
           !(else_arm.tex->backend_flags & LCO_TEX_BACKEND_CUBE_SELECTED_IMAGE)) ||
          !lco_cube_collect_images(then_image, images, &count, 1) ||
          !lco_cube_collect_images(else_image, images, &count, 1))
         return false;
   }

   nir_def *then_handle = nir_get_tex_src(then_arm.tex, nir_tex_src_sampler_handle);
   nir_def *else_handle = nir_get_tex_src(else_arm.tex, nir_tex_src_sampler_handle);
   const bool select_sampler = !then_handle || !else_handle ||
                               !lco_cube_same_input(then_handle, else_handle);
   if (select_sampler && ((then_handle && !nir_def_is_const(then_handle)) ||
                          (else_handle && !nir_def_is_const(else_handle))))
      return false;

   nir_def *sampler = NULL;
   if (select_sampler) {
      /* The descriptor loader needs a static or uniform address. Load each
       * descriptor on its original path and merge the words, so a varying
       * direction choice never turns the handle into a varying address. */
      nir_def *then_state = lco_cube_arm_sampler_state(b, then_arm.tex);
      nir_def *else_state = lco_cube_arm_sampler_state(b, else_arm.tex);
      b->cursor = nir_after_phis(block);
      sampler = nir_if_phi(b, then_state, else_state);
   }
   b->cursor = nir_after_phis(block);
   nir_def *coord = nir_if_phi(b, then_coord, else_coord);
   nir_def *image = select_image ? nir_if_phi(b, then_image, else_image) : NULL;
   b->cursor = nir_after_phis(block);

   nir_tex_instr *sample =
      nir_instr_as_tex(nir_instr_clone(b->shader, &then_arm.tex->instr));
   for (unsigned i = 0; i < sample->num_srcs; ++i) {
      nir_tex_src *src = &sample->src[i];
      if (src->src_type == nir_tex_src_coord) {
         src->src = nir_src_for_ssa(coord);
      } else if (image && src->src_type == nir_tex_src_texture_handle) {
         sample->backend_flags |= LCO_TEX_BACKEND_CUBE_SELECTED_IMAGE;
         src->src = nir_src_for_ssa(image);
      } else if (sampler && (src->src_type == nir_tex_src_sampler_handle ||
                             src->src_type == nir_tex_src_backend1)) {
         /* Temporary sampler state consumed by lco_vulkan_cube_sample(). */
         sample->backend_flags |= LCO_TEX_BACKEND_CUBE_SAMPLER_STATE;
         src->src_type = nir_tex_src_backend1;
         src->src = nir_src_for_ssa(sampler);
      } else if (nir_src_is_const(src->src)) {
         nir_def *imm = nir_build_imm(b, src->src.ssa->num_components,
                                     src->src.ssa->bit_size,
                                     nir_src_as_const_value(src->src));
         src->src = nir_src_for_ssa(imm);
      }
   }
   nir_builder_instr_insert(b, &sample->instr);

   nir_def *result = &sample->def;
   if (then_arm.add) {
      nir_alu_instr *add =
         nir_instr_as_alu(nir_instr_clone(b->shader, &then_arm.add->instr));
      add->src[then_arm.sample_src].src = nir_src_for_ssa(result);
      nir_builder_instr_insert(b, &add->instr);
      result = &add->def;
   }
   nir_def_replace(&phi->def, result);
   if (then_arm.add) {
      nir_instr_remove(&then_arm.add->instr);
      nir_instr_remove(&else_arm.add->instr);
   }
   nir_instr_remove(&then_arm.tex->instr);
   nir_instr_remove(&else_arm.tex->instr);
   return true;
}

static void
lco_merge_geometry_cube_samples(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_tex ||
             !lco_is_explicit_cube_sample(nir_instr_as_tex(instr)))
            continue;

         NIR_PASS(_, shader, nir_lower_vars_to_ssa);
         NIR_PASS(_, shader, nir_opt_copy_prop);
         NIR_PASS(_, shader, nir_opt_dce);
         if (nir_shader_phi_pass(shader, lco_sink_cube_sample, nir_metadata_control_flow, NULL))
            NIR_PASS(_, shader, nir_opt_dce);
         return;
      }
   }
}

static bool
lco_project_geometry_cube_sample(nir_builder *b, nir_tex_instr *tex)
{
   const int image_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   nir_def *image = tex->src[image_idx].src.ssa;
   if (nir_def_is_const(image))
      return lco_cube_project_tex(b, tex, false, true);

   /* Enumerate the bounded set of handles in uniform control flow so the
    * image descriptor address is scalar. Each lane only samples its image. */
   unsigned count = 0;
   uint32_t images[LCO_CUBE_MAX_IMAGE_CHOICES];
   if (!lco_cube_collect_images(image, images, &count, 0) || !count)
      return false;
   nir_variable *iteration =
      nir_local_variable_create(b->impl, glsl_uint_type(), NULL);
   nir_variable *result =
      nir_local_variable_create(b->impl, glsl_vec4_type(), NULL);
   nir_store_var(b, iteration, nir_imm_int(b, 0), 1);
   nir_store_var(b, result, nir_imm_zero(b, 4, 32), 0xf);
   nir_loop *loop = nir_push_loop(b);
   loop->control = nir_loop_control_dont_unroll;
   nir_def *i = nir_load_var(b, iteration);
   nir_break_if(b, nir_uge_imm(b, i, count));
   nir_def *handle = nir_imm_int(b, images[0]);
   for (unsigned j = 1; j < count; ++j)
      handle = nir_bcsel(b, nir_ieq_imm(b, i, j),
                         nir_imm_int(b, images[j]), handle);
   /* Materialize the uniform handle in a scalar register for the selector. */
   handle = nir_read_first_invocation(b, handle);
   nir_push_if(b, nir_ieq(b, image, handle));
   nir_tex_instr *sample =
      nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
   sample->src[image_idx].src = nir_src_for_ssa(handle);
   nir_builder_instr_insert(b, &sample->instr);
   nir_store_var(b, result, &sample->def, 0xf);
   nir_pop_if(b, NULL);
   nir_store_var(b, iteration, nir_iadd_imm(b, i, 1), 1);
   nir_pop_loop(b, loop);
   nir_def_replace(&tex->def, nir_load_var(b, result));
   b->cursor = nir_before_instr(&sample->instr);
   return lco_cube_project_tex(b, sample, false, true);
}

bool
lco_nir_lower_cube_to_array(nir_shader *shader, bool vulkan, bool sampler_minmax)
{
   if (vulkan && shader->info.stage == MESA_SHADER_GEOMETRY)
      lco_merge_geometry_cube_samples(shader);

   bool progress = false;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE || (!vulkan && tex->is_array))
               continue;
            if (tex->is_array && tex->op == nir_texop_txs) {
               tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
               nir_builder b = nir_builder_at(nir_after_instr(instr));
               nir_def *w = nir_channel(&b, &tex->def, 0);
               nir_def *h = nir_channel(&b, &tex->def, 1);
               nir_def *faces = nir_channel(&b, &tex->def, 2);
               nir_def *size = nir_vec3(&b, w, h, nir_udiv_imm(&b, faces, 6));
               nir_def_rewrite_uses_after(&tex->def, size);
               progress = true;
               continue;
            }
            if (tex->op != nir_texop_tex && tex->op != nir_texop_txb &&
                tex->op != nir_texop_txl && tex->op != nir_texop_txd &&
                !(vulkan && (tex->op == nir_texop_lod || tex->op == nir_texop_tg4)))
               continue;
            nir_builder b = nir_builder_at(nir_before_instr(instr));

            if (sampler_minmax)
               tex->backend_flags |= LCO_TEX_BACKEND_REDUCTION;
            if (tex->backend_flags & LCO_TEX_BACKEND_CUBE_SELECTED_IMAGE) {
               progress |= lco_project_geometry_cube_sample(&b, tex);
            } else if (lco_cube_project_tex(&b, tex,
                                     shader->info.stage ==
                                        MESA_SHADER_FRAGMENT, vulkan)) {
               progress = true;
               b.shader = NULL;
            }
         }
      }
      nir_progress(true, impl, nir_metadata_none);
   }
   return progress;
}

/* At variant selection Gallium supplies the filter, sampler clamps and mip
 * range for this particular view. Coordinates and gradients at this point
 * have already been transformed into the face-local 2D array space. */
static nir_def *
lco_gallium_cube_level(nir_builder *b, nir_tex_instr *tex,
                       const struct lco_cube_coords *c, nir_def *size,
                       nir_def *level, nir_def *magnified, unsigned filters)
{
   nir_def *extent = nir_umax(b, nir_ushr(b, size, level), nir_imm_int(b, 1));
   nir_def *zero = nir_imm_int(b, 0);
   bool min_linear = filters & LCO_CUBE_FILTER_MIN_LINEAR;
   bool mag_linear = filters & LCO_CUBE_FILTER_MAG_LINEAR;
   if (!min_linear && !mag_linear)
      return lco_cube_point_level(b, tex, c, level, extent, zero);
   nir_def *filtered = lco_cube_seamless_level(b, tex, c->face, c->u, c->v,
                                               level, extent, zero, NULL);
   if (min_linear && mag_linear)
      return filtered;
   nir_def *point = lco_cube_point_level(b, tex, c, level, extent, zero);
   return mag_linear ? nir_bcsel(b, magnified, filtered, point)
                     : nir_bcsel(b, magnified, point, filtered);
}

static nir_def *
lco_cube_seamless_sample(nir_builder *b, nir_tex_instr *tex,
                         const struct lco_sampler_lod_state *state)
{
   if (tex->op != nir_texop_tex && tex->op != nir_texop_txl &&
       tex->op != nir_texop_txd)
      return NULL;
   int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (coord_idx < 0 || tex->is_sparse ||
       nir_tex_instr_src_index(tex, nir_tex_src_texture_offset) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_sampler_offset) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_offset) >= 0)
      return NULL;
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *dims = lco_cube_build_array_tex(b, tex, nir_texop_txs, NULL,
                                            zero, nir_type_int32);
   if (!dims)
      return NULL;
   nir_def *size = nir_channel(b, dims, 0);
   nir_def *coord = tex->src[coord_idx].src.ssa;
   struct lco_cube_coords c = {
      .u = nir_channel(b, coord, 0),
      .v = nir_channel(b, coord, 1),
      .face = nir_f2i32(b, nir_channel(b, coord, 2)),
   };
   unsigned filters = state->cube_filter_flags;
   if (state->mip_filter_none && (filters & LCO_CUBE_FILTER_MIN_LINEAR) &&
       (filters & LCO_CUBE_FILTER_MAG_LINEAR))
      return lco_cube_seamless_level(b, tex, c.face, c.u, c.v, zero, size, zero, NULL);

   nir_def *lod;
   if (tex->op == nir_texop_txl) {
      lod = nir_get_tex_src(tex, nir_tex_src_lod);
   } else if (tex->op == nir_texop_txd) {
      lod = lco_cube_lod(b, nir_get_tex_src(tex, nir_tex_src_ddx),
                         nir_get_tex_src(tex, nir_tex_src_ddy), size);
   } else if (b->shader->info.stage == MESA_SHADER_FRAGMENT) {
      nir_def *uv = nir_trim_vector(b, coord, 2);
      lod = lco_cube_lod(b, nir_ddx(b, uv), nir_ddy(b, uv), size);
   } else {
      lod = nir_imm_float(b, 0.0f);
   }

   lod = nir_fadd_imm(b, lod, state->bias);
   lod = nir_fclamp(b, lod, nir_imm_float(b, state->min_lod),
                    nir_imm_float(b, state->max_lod));
   bool mip_linear = filters & LCO_CUBE_FILTER_MIP_LINEAR;
   nir_def *magnified = nir_fge(b, nir_imm_float(b, 0.0f), lod);
   if (state->mip_filter_none)
      return lco_gallium_cube_level(b, tex, &c, size, zero, magnified, filters);

   lod = nir_fclamp(b, lod, nir_imm_float(b, 0.0f),
                    nir_imm_float(b, state->last_level_rel));
   nir_def *floor_lod = nir_ffloor(b, lod);
   nir_def *level = mip_linear ? nir_f2i32(b, floor_lod) :
      nir_f2i32(b, nir_fadd_imm(b, nir_fceil(b, nir_fadd_imm(b, lod, 0.5f)), -1.0f));
   nir_def *low = lco_gallium_cube_level(b, tex, &c, size, level, magnified, filters);
   if (!mip_linear || !state->last_level_rel)
      return low;
   nir_def *next = nir_imin(b, nir_iadd_imm(b, level, 1),
                            nir_imm_int(b, state->last_level_rel));
   nir_def *high = lco_gallium_cube_level(b, tex, &c, size, next, magnified, filters);
   return nir_ffma(b, nir_fsub(b, high, low), nir_fsub(b, lod, floor_lod), low);
}

/* Per-variant second pass.  The projection above runs when the shader state is
 * created, before any sampler is bound, so the bound sampler's filter modes are
 * not known there; this pass runs on the variant's NIR, where the frontend has
 * filled sampler_lod for exactly the units it bound a CUBE view to.
 *
 * A unit whose cube_filter_flags is zero is left alone, which is what separates
 * a projected cube sample (now a 2D-array fetch) from a genuine
 * GL_TEXTURE_2D_ARRAY sample, whose view target is not a cube. */
bool
lco_nir_lower_cube_seamless(nir_shader *shader,
                            const struct lco_sampler_lod_state *sampler_lod, unsigned count)
{
   bool progress = false;
   if (!sampler_lod || !lco_cube_seamless_enabled())
      return false;


   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            /* Only the projected form: a 2D array carried as {u, v, face}. */
            if (tex->sampler_dim != GLSL_SAMPLER_DIM_2D || !tex->is_array ||
                tex->coord_components != 3 || tex->is_shadow)
               continue;
            if (tex->texture_index >= count)
               continue;
            const struct lco_sampler_lod_state *state =
               &sampler_lod[tex->texture_index];
            if (!state->cube_filter_flags)
               continue;
            /* A LINEAR filter on an integer format is not legal GL, so the
             * blend is always float; a unit that samples one anyway keeps the
             * plain array sample. */
            if (tex->dest_type != nir_type_float32 &&
                tex->dest_type != nir_type_float16)
               continue;
            nir_builder b = nir_builder_at(nir_before_instr(instr));
            nir_def *value = lco_cube_seamless_sample(&b, tex, state);
            if (!value) {
               b.shader = NULL;
               continue;
            }
            nir_def_rewrite_uses(&tex->def, value);
            nir_instr_remove(instr);
            b.shader = NULL;
            progress = true;
         }
      }
      nir_progress(true, impl, nir_metadata_none);
   }
   return progress;
}
