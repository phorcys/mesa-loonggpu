/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_EVAL_H
#define LCO_EVAL_H

/* A result-level interpreter for the IR the selector produces.
 *
 * A contract test states what a program must compute; the only honest way to
 * check that offline is to run the program the compiler built through a
 * reference interpretation and compare it with a CPU oracle.  Shape checks
 * ("the pass emits v_min_f32") freeze the current implementation.
 *
 * Scope: the eight-lane ALU, the lane-wide buffer carrier and the control flow
 * the numerical fixtures use.  An opcode outside the model is reported, never
 * guessed: lco_eval_run returns false and names it, so a fixture that starts
 * emitting something new fails loudly instead of silently comparing zeros.
 *
 * The modelled instruction semantics are the ones the ISA specifies for the
 * exact variants used:
 *   - v_fcvt_f16_f32 rounds to nearest even (RTNE) and does not flush; its
 *     result is the 16-bit f16 pattern;
 *   - v_fcvt_f32_f16 widens exactly.  The half-subnormal row is an explicit
 *     daz policy, not the default: whether the hardware flushes that input by
 *     default is not established, and the model does not enable it, because
 *     doing so would turn an open question into an assumption;
 *   - v_select_b32 selects per lane: bit `lane` of the condition word set takes
 *     src0, clear takes src1.  A "nonzero condition means true" model gets a
 *     divergent merge wrong, which is exactly the bug this is here to catch;
 *   - a gated instruction writes only the lanes its PJ2-selected mask covers,
 *     and the four mask registers are the hardware's, not the scalar window's.
 *     The gate applies to the lane file only: a scalar or lane-mask destination
 *     is one word the whole wave shares, so it is written in every lane slot
 *     whatever mask the instruction runs under - a mask that gates the
 *     instruction computing another mask would otherwise lose the word the
 *     scalar readers use;
 *   - v_med3_f32 and v_min_f32/v_max_f32 propagate NaN rather than ordering
 *     it. The plain NIR min/max fixtures exercise the selector's NaN
 *     correction with either operand NaN.
 * Subnormal arithmetic below the f16 input range is not modelled. */

#include "lco_ir.h"

#include <stdbool.h>
#include <stdint.h>

/* IEEE rounding modes used by the half-conversion fixtures. */
enum lco_round_mode {
   LCO_ROUND_NEAREST_EVEN,
   LCO_ROUND_TOWARD_ZERO,
   LCO_ROUND_DOWN,
   LCO_ROUND_UP,
};

/* Round an f32 bit pattern to f16 (returned as the 16-bit pattern).  NaN is
 * quieted, infinity and overflow go to the f16 infinity, and the subnormal
 * range is rounded on the fixed 2^-24 grid. */
uint16_t lco_round_f32_to_f16(uint32_t bits, enum lco_round_mode mode);
/* The same rounding for an f64 source: the reference for the f64->f16
 * lowering, which must round from the full 53-bit significand. */
uint16_t lco_round_f64_to_f16(uint64_t bits, enum lco_round_mode mode);

/* Widen an f16 pattern exactly.  p denormals_are_zero models the widening
 * carrier's daz behaviour (the subnormal case: 0x0001 -> 0x0). */
uint32_t lco_f16_to_f32_bits(uint16_t half, bool denormals_are_zero);

#define LCO_EVAL_LANES 8
#define LCO_EVAL_MAX_LANES 32
#define LCO_EVAL_TEMPS 4096
#define LCO_EVAL_VGPRS 256
#define LCO_EVAL_SGPRS 256
#define LCO_EVAL_STEPS 100000

/* Single-invocation immediate SIO transfers (u-l-i-g, ISA families/sio).
 * written distinguishes an unwritten channel from a staged zero. */
struct lco_eval_sio {
   uint32_t channel[32];
   uint32_t written;
   unsigned committed;
};

struct lco_eval {
   unsigned lanes;
   struct lco_eval_sio sio[2];
   uint32_t temps[LCO_EVAL_TEMPS][LCO_EVAL_MAX_LANES];
   uint32_t vgpr[LCO_EVAL_VGPRS][LCO_EVAL_MAX_LANES];
   uint32_t sgpr[LCO_EVAL_SGPRS];
   uint32_t scc;
   /* The four lane-mask registers, one bit per lane, exactly as the hardware
    * keeps them.  The launch sets p0 to the wave's own lanes and leaves p1..p3
    * undefined; the model starts those at zero so a program that reads one
    * before writing it fails the same way twice. */
   uint32_t mask[LCO_PREDICATE_COUNT];
   /* The lanes the instruction being executed may write: all of them unless it
    * carries an execution domain, in which case it is the mask that domain's
    * register holds. */
   uint32_t lane_enable;
   /* Every lane-wide load returns this; the fixtures have one input and want
    * it to be the value under test.  A fixture that wants divergence instead
    * gives one value per lane, and then each lane of a load returns its own. */
   uint32_t load_value;
   uint32_t load_value_lane[LCO_EVAL_MAX_LANES];
   bool per_lane_load;
   /* A small memory image.  A load or store whose address is a constant reads
    * or writes here instead of the single input value, so a fixture can say
    * "read the same word twice with a store in between" and check what the
    * compiler does with it.  Word addresses; the array is zeroed at init. */
   uint32_t memory[64];
   /* Optional complete single-binding SSBO image for GLSL replay. */
   uint32_t *ssbo;
   size_t ssbo_words;
   /* DWORD-aligned workgroup storage for lane exchange and spill slots. */
   uint32_t shared[64];
   /* Optional read-only scalar flat address window for resource records. */
   const uint32_t *flat;
   size_t flat_words;
   uint64_t flat_base;
   /* The first lane-wide store's data, lane by lane. */
   bool stored;
   uint32_t stored_value[LCO_EVAL_MAX_LANES];
   /* Set when the program contains an opcode the model does not cover. */
   bool unsupported;
   enum lco_opcode unsupported_opcode;
   unsigned steps;
   unsigned executed_instructions;
};

void lco_eval_init(struct lco_eval *state, uint32_t load_value);
/* The same, with one input per lane, so a compare over the input is
 * divergent and the program has to merge two paths. */
void lco_eval_init_lanes(struct lco_eval *state, const uint32_t *values,
                         unsigned count);
bool lco_eval_run(const struct lco_program *program, struct lco_eval *state);
const char *lco_eval_unsupported_name(const struct lco_eval *state);

#endif /* LCO_EVAL_H */
