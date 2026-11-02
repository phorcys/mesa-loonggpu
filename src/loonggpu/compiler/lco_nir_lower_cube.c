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
 * Opt-in through LOONG_CUBE_PROJECT for the rewrite and LOONG_CUBE_SEAMLESS
 * for the seamless tap path (=0 restores the plain array sample). */

#include "lco_nir_internal.h"
#include "lco_debug.h"

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"

#include <stdlib.h>

bool
lco_cube_project_enabled(void)
{
   static int enabled = -1;
   if (enabled < 0) {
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
      const char *v = getenv("LOONG_CUBE_PROJECT");
      enabled = (v && v[0] == '1') ? 1 : 0;
   }
   return enabled == 1;
}

/* The seamless tap path costs a footprint rebuild per level (one texture-size
 * query plus four fetches), so it has a switch of its own; =0 keeps the plain
 * array sample for every unit.  Off by default: the machinery is complete for
 * the base-level form only, and a mipmapped cube sample needs the level from
 * the LOD metric first.  Opt in with LOONG_CUBE_SEAMLESS=1. */
static bool
lco_cube_seamless_enabled(void)
{
   static int enabled = -1;
   if (enabled < 0) {
      const char *v = getenv("LOONG_CUBE_SEAMLESS");
      enabled = (v && v[0] == '1') ? 1 : 0;
   }
   return enabled == 1;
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

/* Inverse of the table above: a face-local (a, c) = (2u-1, 2v-1) back to a
 * direction.  Each face holds one axis at +-1 (that axis is its ma), so the
 * other two components are just the quotients.  Used only by the seamless
 * remap, which needs the direction a footprint tap points at after it leaves
 * the face. */
static nir_def *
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
   const int tex_idx = nir_tex_instr_src_index(src, nir_tex_src_texture_deref);
   if (tex_idx < 0)
      return NULL;
   nir_deref_instr *deref = nir_src_as_deref(src->src[tex_idx].src);
   if (!deref)
      return NULL;

   nir_tex_instr *tex =
      nir_tex_instr_create(b->shader, 1 + (coord != NULL) + (lod != NULL));
   tex->op = op;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->is_array = true;
   tex->is_shadow = false;
   tex->is_sparse = false;
   tex->can_speculate = false;
   tex->dest_type = dest_type;

   unsigned i = 0;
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

/* One mip level of a seamless cube sample: the four texels of the bilinear
 * footprint, each fetched from the face its coordinate actually lands on, then
 * mixed with the footprint weights.  The reference (tcu
 * remapCubeEdgeCoords / sampleCubeSeamlessBilinear) does exactly this: an
 * out-of-face tap is un-projected to a direction and re-projected, which
 * selects the neighbour face and a coordinate inside it. */
static nir_def *
lco_cube_seamless_level(nir_builder *b, nir_tex_instr *src, nir_def *face,
                        nir_def *u, nir_def *v, nir_def *level,
                        nir_def *level_size)
{
   nir_def *size_f = nir_i2f32(b, level_size);
   nir_def *half = nir_imm_float(b, 0.5f);
   nir_def *one = nir_imm_float(b, 1.0f);
   nir_def *two = nir_imm_float(b, 2.0f);
   nir_def *zero_i = nir_imm_int(b, 0);
   nir_def *max_i = nir_iadd_imm(b, level_size, -1);

   nir_def *xf = nir_fsub(b, nir_fmul(b, u, size_f), half);
   nir_def *yf = nir_fsub(b, nir_fmul(b, v, size_f), half);
   nir_def *x0f = nir_ffloor(b, xf);
   nir_def *y0f = nir_ffloor(b, yf);
   nir_def *fx = nir_fsub(b, xf, x0f);
   nir_def *fy = nir_fsub(b, yf, y0f);
   nir_def *one_minus_fx = nir_fsub(b, one, fx);
   nir_def *one_minus_fy = nir_fsub(b, one, fy);

   nir_def *acc = NULL;
   for (unsigned ty = 0; ty < 2; ++ty) {
      for (unsigned tx = 0; tx < 2; ++tx) {
         nir_def *xt = nir_fadd(b, x0f, nir_imm_float(b, (float)tx));
         nir_def *yt = nir_fadd(b, y0f, nir_imm_float(b, (float)ty));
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

         nir_def *tap = lco_cube_build_array_tex(
            b, src, nir_texop_txf, nir_vec3(b, tap_x, tap_y, tap_layer), level,
            src->dest_type);
         if (!tap)
            return NULL;

         nir_def *wx =
            nir_bcsel(b, nir_ieq(b, nir_imm_int(b, tx), zero_i), one_minus_fx,
                      fx);
         nir_def *wy =
            nir_bcsel(b, nir_ieq(b, nir_imm_int(b, ty), zero_i), one_minus_fy,
                      fy);
         nir_def *w = nir_fmul(b, wx, wy);
         nir_def *wv = nir_vec4(b, w, w, w, w);
         acc = acc ? nir_fadd(b, acc, nir_fmul(b, tap, wv))
                   : nir_fmul(b, tap, wv);
      }
   }
   return acc;
}

/* Seamless replacement for a cube sample whose sampler filters LINEARly.
 * Returns NULL when the sample cannot be rebuilt this way, which leaves the
 * caller on the plain 2D-array rewrite.
 *
 * Only the level-0 (min_mip_filter = NONE) form is handled here: with no mip
 * filtering the sampled level is always the base level, so the footprint needs
 * no LOD metric and no level blend.  The mipmapped combinations additionally
 * need the LOD the reference derives from the projected gradients; they keep
 * the plain array sample until that step is implemented. */
static nir_def *
lco_cube_seamless_sample(nir_builder *b, nir_tex_instr *tex,
                         const struct lco_sampler_lod_state *state)
{
   const int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (coord_idx < 0)
      return NULL;
   nir_def *coord = tex->src[coord_idx].src.ssa;
   if (!coord || coord->num_components != 3)
      return NULL;
   if (!state->mip_filter_none)
      return NULL;
   /* A LINEAR filter on an integer format is not legal GL, so anything that
    * reaches here is float; keep the guard because the blend below is float
    * arithmetic. */
   if (tex->dest_type != nir_type_float32 &&
       tex->dest_type != nir_type_float16)
      return NULL;

   /* The pass runs after lco_nir_lower_cube_to_array, so the coordinate is
    * already the projected {u, v, face}: the face is the layer channel and the
    * taps reconstruct the direction from (u, v, face) themselves. */
   nir_def *u = nir_channel(b, coord, 0);
   nir_def *v = nir_channel(b, coord, 1);
   nir_def *face = nir_f2i32(b, nir_channel(b, coord, 2));

   nir_def *size = lco_cube_build_array_tex(b, tex, nir_texop_txs, NULL,
                                            nir_imm_int(b, 0), nir_type_int);
   if (!size)
      return NULL;
   nir_def *level_size =
      nir_imax(b, nir_channel(b, size, 0), nir_imm_int(b, 1));

   return lco_cube_seamless_level(b, tex, face, u, v, nir_imm_int(b, 0),
                                  level_size);
}

static bool
lco_cube_project_tex(nir_builder *b, nir_tex_instr *tex, bool shader_is_fragment)
{
   const int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (coord_idx < 0)
      return false;
   nir_def *coord = tex->src[coord_idx].src.ssa;
   if (!coord || coord->num_components != 3)
      return false;

   struct lco_cube_coords c;
   lco_cube_project_coords(b, coord, &c);

   nir_def *layer = nir_i2f32(b, c.face);
   nir_def *new_coord = nir_vec3(b, c.u, c.v, layer);

   /* An implicit-LOD cube sample cannot keep its implicit LOD once the
    * coordinate is the projected (u, v): the hardware would take the
    * derivative of the quotient projection, which is not the cube LOD metric.
    * Promote it to an explicit-gradient sample whose gradients are projected
    * through the same face-local quotient rule - the math
    * loongvk_cube_projected_gradient uses.  A biased sample is promoted the
    * same way below, with the bias folded into the gradients. */
   if (tex->op == nir_texop_tex && shader_is_fragment) {
      nir_def *gx = nir_ddx(b, coord);
      nir_def *gy = nir_ddy(b, coord);
      nir_def *pgx = lco_cube_project_gradient(b, c.face, c.sc_sel, c.tc_sel,
                                               c.ma_sel, gx);
      nir_def *pgy = lco_cube_project_gradient(b, c.face, c.sc_sel, c.tc_sel,
                                               c.ma_sel, gy);
      nir_tex_instr_add_src(tex, nir_tex_src_ddx, pgx);
      nir_tex_instr_add_src(tex, nir_tex_src_ddy, pgy);
      tex->op = nir_texop_txd;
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

bool
lco_nir_lower_cube_to_array(nir_shader *shader)
{
   bool progress = false;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE || tex->is_array)
               continue;
            /* Only the operations whose carrier this rewrite keeps intact:
             * an implicit sample, a bias sample and an explicit-LOD sample
             * carry nothing but coordinates, so replacing the coordinate with
             * {u, v, face} and the dimension with 2D-array is complete.  The
             * gradient forms would also need ddx/ddy projected, and the
             * gather/shadow forms have carriers of their own. */
            if (tex->op != nir_texop_tex && tex->op != nir_texop_txb &&
                tex->op != nir_texop_txl)
               continue;
            nir_builder b = nir_builder_at(nir_before_instr(instr));

            if (lco_cube_project_tex(&b, tex,
                                     shader->info.stage ==
                                        MESA_SHADER_FRAGMENT)) {
               progress = true;
               b.shader = NULL;
            }
         }
      }
      nir_progress(true, impl, nir_metadata_none);
   }
   return progress;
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
                            const struct lco_sampler_lod_state *sampler_lod)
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
            if (tex->texture_index >= LCO_SAMPLER_LOD_STATES)
               continue;
            const struct lco_sampler_lod_state *state =
               &sampler_lod[tex->texture_index];
            if (!(state->cube_filter_flags & (LCO_CUBE_FILTER_MIN_LINEAR |
                                              LCO_CUBE_FILTER_MAG_LINEAR)))
               continue;
            /* A LINEAR filter on an integer format is not legal GL, so the
             * blend is always float; a unit that samples one anyway keeps the
             * plain array sample. */
            if (tex->dest_type != nir_type_float32 &&
                tex->dest_type != nir_type_float16)
               continue;
            /* The level-0 form only: with min_mip_filter = NONE the sampled
             * level is the base level, so the footprint needs no LOD metric.
             * The mipmapped combinations need the LOD the reference derives
             * from the projected gradients and keep the plain sample until
             * that step lands. */
            if (!state->mip_filter_none)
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
