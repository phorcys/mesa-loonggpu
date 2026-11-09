/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */
#ifndef LCO_STATS_H
#define LCO_STATS_H

#include "lco_ir.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

struct lco_alloc_scope;
struct lco_program;
struct lco_binary;
struct lco_compile_options;
struct nir_shader;
struct nir_instr;

/* Counts at an IR boundary. A phi transfer contributes one per written
 * word, including the scratch move for a residual parallel-copy cycle. */
struct lco_transfer_stats {
   size_t vector_selects, entry_captures, phi_transfer_words, gate_fill_moves, predicate_saves;
};

/* Static properties of one successfully packed stage. Gaps cover producers
 * and checks in the same block with a known LG200 wait class. */
struct lco_packed_stats {
   struct lco_gate_stats gates;
   struct lco_transfer_stats transfers;
   size_t checks, ir_spill_loads, ir_spill_stores;
   uint64_t wait_gap_instructions, wait_gap_samples;
   /* One bin per encoded four-bit CHECK mask, one distance sample per
    * drained class with a known producer in this block. */
   size_t checks_by_domain[16];
   uint64_t gap_instructions_by_class[4], gap_samples_by_class[4];
};

void lco_measure_packed_program(const struct lco_program *program,
                                struct lco_packed_stats *packed);

/* One caller-owned observer per stage compilation. The NIR retries and all
 * allocator clones borrow it for the duration of that compilation. */
struct lco_compile_stats {
   FILE *stream;
   /* Synchronous read-only access to the successful machine attempt. */
   void (*observe_packed)(const struct lco_program *, void *);
   void *observer_data;
   unsigned next_id;
   unsigned parent;
   bool measure_allocations;
   bool collect_coverage;
   size_t wrapper_allocations, wrapper_peak_bytes;
   unsigned work_units;
   unsigned engine_attempts;
   unsigned machine_attempts;
   /* Pass-boundary calls across all attempts of this stage. */
   unsigned fast_validations, full_validations, dominance_validations;
   struct {
      unsigned passed, invalid_ir, witness, unproven, literal_limit, state_limit, oom;
   } lane_coverage;
   uint64_t started_ns;
   struct lco_packed_stats packed;
   size_t clones;
   uint64_t clone_bytes;
};

struct lco_attempt {
   unsigned id, parent;
   unsigned stage;
   size_t instructions;
   uint64_t started_ns;
};

void lco_stats_phase(const struct lco_program *program, const char *phase,
                     unsigned round, bool after_ra, unsigned status);
void lco_stats_selection(FILE *stream, unsigned stage, struct nir_instr *instr,
                         unsigned status);
void lco_stats_program(FILE *stream, const struct lco_program *program,
                       const struct lco_binary *packed);
void lco_stats_begin(struct lco_compile_stats *stats, struct lco_alloc_scope *allocations);
void lco_stats_nir_input(struct lco_compile_stats *stats, const struct nir_shader *nir,
                         const struct lco_compile_options *options);
void lco_stats_end(struct lco_compile_stats *stats, struct lco_alloc_scope *allocations,
                   unsigned stage, const struct lco_binary *binary);
struct lco_attempt lco_attempt_begin(struct lco_program *program);
void lco_attempt_end(struct lco_program *program, struct lco_attempt attempt,
                     const char *name, bool engine, bool ok, unsigned failure);
#endif
