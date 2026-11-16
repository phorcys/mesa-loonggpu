/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Helpers shared by the LCO test binaries.  They are defined in test_lco.c
 * and are non-static so the other test files can call them. */

struct lco_builder;

struct lco_instr *append_copy(struct lco_builder *builder, struct lco_index def, struct lco_index src);
void dump_binary(const char *label, const struct lco_binary *binary);
void dump_program(const char *label, const struct lco_program *program);
/* Fixture builders and census helpers shared by the test files. */
void append_live_vgpr_pressure(struct lco_program *program, struct lco_block *block, unsigned count);
nir_shader *build_divergent_while_break_shader(void);
nir_shader *build_vgpr_pressure_nir(void);
nir_shader *build_vgpr_pressure_nir_count(unsigned count);
nir_shader *build_vgpr_pressure_branched_nir(void);

/* A parameterised runner: its prototype cannot live in lco_test_util.h without
 * pulling mesa_shader_stage into the plain harness users. */
void expect_sio_channels(const struct lco_program *program, const struct lco_binary *binary,
                         uint32_t vertex_id, const uint32_t *expected, unsigned count);
void expect_stage_output(nir_shader *shader, const uint32_t *expected, unsigned count);
void test_constant_output(mesa_shader_stage stage, unsigned location,
                          const char *name);
