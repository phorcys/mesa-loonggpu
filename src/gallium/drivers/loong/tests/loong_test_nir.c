/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* NIR test programs (see loong_test_nir.h). */

#include "loong_test_nir.h"

#include "loong_state.h"
#include "loonggpu/compiler/lco_compile.h"
#include "compiler/nir/nir_builder.h"

#include <stdbool.h>

nir_shader *
build_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "loong Gallium VS");
   nir_def *value =
      nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_float32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_store_output(&b, value, nir_imm_int(&b, 0), .base = 0,
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_store_output(&b, value, nir_imm_int(&b, 0), .base = 0,
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_VAR0);
   return b.shader;
}

nir_shader *
build_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "loong Gallium FS");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *input = nir_load_interpolated_input(
      &b, 4, 32, barycentric, nir_imm_int(&b, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_VAR0);
   nir_store_output(&b, input, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   return b.shader;
}

nir_shader *
build_ssbo_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "loong SSBO residency FS");
   nir_def *value = nir_load_ssbo(
      &b, 1, 32, nir_imm_int(&b, 3), nir_imm_int(&b, 0), .align_mul = 4);
   nir_def *color = nir_u2f32(&b, value);
   nir_store_output(&b, nir_replicate(&b, color, 4), nir_imm_int(&b, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   return b.shader;
}

nir_shader *
build_legacy_color_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "loong legacy color FS");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_NONE);
   nir_def *input = nir_load_interpolated_input(
      &b, 4, 32, barycentric, nir_imm_int(&b, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_COL0);
   nir_store_output(&b, input, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   return b.shader;
}

static nir_def *
build_texture_sample(nir_builder *b, nir_def *coords, unsigned index,
                     enum glsl_sampler_dim dim, bool is_array)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 1);
   tex->op = nir_texop_tex;
   tex->sampler_dim = dim;
   tex->is_array = is_array;
   tex->dest_type = nir_type_float32;
   tex->coord_components = coords->num_components;
   tex->texture_index = index;
   tex->sampler_index = index;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coords);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

nir_shader *
build_texture_fs(unsigned first_index, unsigned second_index)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "loong texture FS");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *input = nir_load_interpolated_input(
      &b, 4, 32, barycentric, nir_imm_int(&b, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_VAR0);
   nir_def *coords = nir_trim_vector(&b, input, 2);
   nir_def *color = build_texture_sample(
      &b, coords, first_index, GLSL_SAMPLER_DIM_2D, false);
   if (second_index < LOONG_MAX_TEXTURE_SAMPLERS)
      color = nir_fadd(&b, color,
                       build_texture_sample(
                          &b, coords, second_index,
                          GLSL_SAMPLER_DIM_2D, false));
   nir_store_output(&b, color, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   return b.shader;
}

nir_shader *
build_shadow_texture_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "loong shadow texture FS");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *input = nir_load_interpolated_input(
      &b, 4, 32, barycentric, nir_imm_int(&b, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_VAR0);
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->is_shadow = true;
   tex->is_new_style_shadow = true;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->texture_index = 0;
   tex->sampler_index = 0;
   tex->src[0] = nir_tex_src_for_ssa(
      nir_tex_src_coord, nir_trim_vector(&b, input, 2));
   tex->src[1] = nir_tex_src_for_ssa(
      nir_tex_src_comparator, nir_imm_float(&b, 0.5f));
   nir_def_init(&tex->instr, &tex->def, 1, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_store_output(&b, nir_replicate(&b, &tex->def, 4),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   return b.shader;
}

nir_shader *
build_array_texture_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "loong array texture FS");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *input = nir_load_interpolated_input(
      &b, 4, 32, barycentric, nir_imm_int(&b, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_VAR0);
   nir_def *color = build_texture_sample(
      &b, nir_trim_vector(&b, input, 3), 0,
      GLSL_SAMPLER_DIM_2D, true);
   nir_store_output(&b, color, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   return b.shader;
}

nir_shader *
build_integer_msaa_texture_fs(bool array)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      array ? "loong integer MSAA-array texture FS"
            : "loong integer MSAA texture FS");
   nir_def *coord = array ? nir_imm_ivec3(&b, 1, 2, 1)
                          : nir_imm_ivec2(&b, 1, 2);
   nir_tex_instr *fetch = nir_tex_instr_create(b.shader, 2);
   fetch->op = nir_texop_txf_ms;
   fetch->sampler_dim = GLSL_SAMPLER_DIM_MS;
   fetch->is_array = array;
   fetch->dest_type = nir_type_uint32;
   fetch->coord_components = coord->num_components;
   fetch->texture_index = 0;
   fetch->sampler_index = 0;
   fetch->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   fetch->src[1] = nir_tex_src_for_ssa(nir_tex_src_ms_index,
                                        nir_imm_int(&b, 3));
   nir_def_init(&fetch->instr, &fetch->def, 4, 32);
   nir_builder_instr_insert(&b, &fetch->instr);
   nir_store_output(&b, nir_u2f32(&b, &fetch->def), nir_imm_int(&b, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   return b.shader;
}

nir_shader *
build_integer_output_fs(bool is_signed)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      is_signed ? "loong signed integer output FS"
                : "loong unsigned integer output FS");
   nir_store_output(&b, nir_imm_ivec4(&b, 1, 2, 3, 4),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = is_signed ? nir_type_int32 : nir_type_uint32,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   return b.shader;
}

nir_shader *
build_cube_texture_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "loong cube texture FS");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *input = nir_load_interpolated_input(
      &b, 4, 32, barycentric, nir_imm_int(&b, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_VAR0);
   nir_def *color = build_texture_sample(
      &b, nir_trim_vector(&b, input, 3), 0,
      GLSL_SAMPLER_DIM_CUBE, false);
   nir_store_output(&b, color, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   return b.shader;
}
