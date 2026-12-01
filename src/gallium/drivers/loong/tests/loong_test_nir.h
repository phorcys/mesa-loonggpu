/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* NIR programs the CPU test suite compiles through the real frontend: one
 * builder per shader shape a regression needs (plain VS/FS pair, an SSBO
 * consumer, a cube shadow sample, array/integer/multisample textures, the
 * legacy color FS).  Shared by the subsystem test binaries. */

#ifndef LOONG_TEST_NIR_H
#define LOONG_TEST_NIR_H

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "loonggpu/compiler/lco_compile.h"

/* Each returns a freshly built NIR shader owned by the caller (ralloc'd, free
 * with ralloc_free). */
nir_shader *build_vs(void);
nir_shader *build_fs(void);
nir_shader *build_ssbo_fs(void);
nir_shader *build_legacy_color_fs(void);
nir_shader *build_texture_fs(unsigned first_index, unsigned second_index);
nir_shader *build_shadow_texture_fs(void);
nir_shader *build_array_texture_fs(void);
nir_shader *build_integer_msaa_texture_fs(bool array);
nir_shader *build_integer_output_fs(bool is_signed);
nir_shader *build_cube_texture_fs(void);

#endif /* LOONG_TEST_NIR_H */
