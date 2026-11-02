/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Helpers shared by the LCO test binaries.  They are defined in test_lco.c
 * and are non-static so the other test files can call them. */

struct lco_instr *append_copy(struct lco_builder *builder, struct lco_index def, struct lco_index src);
unsigned count_alu_instructions(nir_function_impl *impl, nir_op op, bool *all_scalar);
unsigned count_program_opcode(const struct lco_program *program, enum lco_opcode opcode);
unsigned count_gs_cut_payload_resets(const struct lco_program *program, unsigned sep_register);
unsigned count_emit_vertex(nir_shader *shader);
void dump_binary(const char *label, const struct lco_binary *binary);
void dump_program(const char *label, const struct lco_program *program);
bool entry_mask_capture(const struct lco_binary *binary);
void expect_vertex_descriptor_slots(const struct lco_program *program, const char *descriptor_message, const char *index_message);
bool cmat_call_store_mask_is(const nir_shader *shader, unsigned expected);
unsigned coopmat_narrow_mask_count(uint16_t element_type, unsigned bit_size);
/* How many ALU instructions read the runtime stride the test handed the
 * cooperative-matrix SSBO load; zero means the lowering dropped it. */
unsigned coopmat_ssbo_stride_reads(uint16_t element_type);

/* A spill slot may be shared only when the two masks' live spans cannot
 * interleave in execution order.  Layout order is a total order only on a
 * loop-free stretch, so a span that reaches across a block edge is never
 * reused; two disjoint spans inside one block still share a slot. */
struct lco_spill_slot_stats {
   unsigned saves; /* save instructions, one per spilled mask definition */
   unsigned slots; /* distinct scalar registers those saves define */
};

struct lco_spill_slot_stats count_spill_slots(const struct lco_program *program);
unsigned count_nir_texop(nir_shader *shader, nir_texop op);
const struct lco_instr *first_program_opcode(const struct lco_program *program,
                                             enum lco_opcode opcode);

enum hazard_middle {
   HAZARD_ALU,
   HAZARD_LOAD_BUFF,
   HAZARD_STORE_BUFF,
   HAZARD_LOAD_BUFF_U16,
   HAZARD_LOAD_BUFF_B128,
   HAZARD_STORE_BUFF_B16,
   HAZARD_STORE_BUFF_B128,
   HAZARD_LOAD_FLAT,
   HAZARD_LOAD_FLAT_B128,
   HAZARD_STORE_FLAT,
   HAZARD_SAMP,
};

/* Fixture builders and census helpers shared by the test files. */
void append_hazard_middle(struct lco_program *program, struct lco_builder *builder, enum hazard_middle middle);
void append_live_vgpr_pressure(struct lco_program *program, struct lco_block *block, unsigned count);
void append_mask_pressure_cluster(struct lco_program *program, struct lco_block *block);
void build_lane_mask_hazard_across_blocks(struct lco_program *program);
unsigned count_cmat_intrinsics(const nir_shader *shader);
unsigned count_load_constants(nir_function_impl *impl, bool *all_scalar);
unsigned count_mask_saves(const struct lco_program *program);
unsigned count_opcode_in_program(const struct lco_program *program, enum lco_opcode opcode);
unsigned count_output_stores(nir_shader *shader, unsigned location);
unsigned count_phi_instructions(nir_function_impl *impl, bool *all_scalar);
unsigned hazard_saves_for(enum hazard_middle middle);
bool lco_test_same_index(struct lco_index a, struct lco_index b);
const struct lco_instr *producer_of(const struct lco_program *program, const struct lco_index *src);
bool program_entry_mask_capture(const struct lco_program *program);
nir_shader *build_divergent_while_break_shader(void);
nir_shader *build_mirror_break_loop_shader(void);
nir_shader *build_narrow_umax_chain_shader(void);
nir_shader *build_scratch_spill_fixture(void);
nir_shader *build_vgpr_pressure_nir(void);
nir_shader *build_vgpr_pressure_nir_count(unsigned count);
nir_shader *build_vgpr_pressure_branched_nir(void);

/* A parameterised runner: its prototype cannot live in lco_test_util.h without
 * pulling mesa_shader_stage into the plain harness users. */
void test_constant_output(mesa_shader_stage stage, unsigned location,
                          const char *name);
