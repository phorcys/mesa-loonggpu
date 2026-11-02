/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#ifndef LCO_FLAGS_H
#define LCO_FLAGS_H

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

/* Every environment switch the compiler reads, in one table.  Listing them
 * gives a cache key something to cover - a binary produced under one setting
 * must not be served for another - and gives a report one place to ask which
 * settings were active.  Switches that only dump IR or time it (the
 * LCO_DUMP_*, LOONG_DUMP_*, *_TRACE_*, *_DIAG* family plus LCO_TIME_STAGES
 * and LOONG_DEBUG_DEPTH) stay outside and go through lco_debug.[ch]; everything
 * else is in, because a missing entry would silently alias two different
 * compilations.  The offline
 * tool's own switches are outside too: it sets compile options rather than
 * reading the compiler's environment.
 *
 * Reading is not cached: tests and probes toggle these variables between
 * compilations. */
enum lco_flag {
   LCO_FLAG_NO_HOIST_LOADS,
   LCO_FLAG_DIVERGENT_LOOP_MAX,
   LCO_FLAG_GS_SW_INVOC_UNROLL,
   /* Read through Mesa's debug_get_bool_option(), not getenv(); the table
    * entry keeps its value in the fingerprint while the call site keeps the
    * boolean parsing. */
   LCO_FLAG_GS_STATIC_EMIT,
   /* Same pattern as GS_STATIC_EMIT: the table owns the name, the call site
    * keeps debug_get_bool_option() parsing. */
   LCO_FLAG_GS_FORCE_DYNAMIC,
   LCO_FLAG_GS_HW_INVOC_LOOP,
   LCO_FLAG_GS_NO_PREFIX,
   /* A numeric NDC shift parsed with strtof at the call site. */
   LCO_FLAG_POS_SHIFT_X,
   LCO_FLAG_GS_LAYER_MODE,
   LCO_FLAG_GS_LAYER_GA,
   LCO_FLAG_GS_WRITE_ORDER,
   LCO_FLAG_GS_PID,
   LCO_FLAG_GS_SKIP_FIRST_DANCE,
   /* The single migration switch of the geometry-record rewrite
    * (analysis/lco/gs-rewrite.md section 3): the emitter takes the record's
    * channels, descriptors and payload count from the computed plan instead
    * of the captured tables.  It disappears when every shape has moved. */
   LCO_FLAG_NO_ROUND_OFFSET_LAYER,
   LCO_FLAG_CHECK_STAGES,
   /* Controlled A/B for the check domain bits (lco_pack.c).  It is in the
    * table, and therefore in the codegen fingerprint, and is deliberately not
    * cached so a probe can compare two values in one process. */
   LCO_FLAG_CHECK_DOMAIN,
   LCO_FLAG_NO_SINK_LOADS,
   LCO_FLAG_VALIDATE_PASSES,
   /* Escape hatch (default off): use the linear-approximation dead-code
    * elimination instead of the CFG-liveness one.  The liveness DCE is now the
    * default (P1-LIVE-05); this switch keeps the old path available for A/B. */
   LCO_FLAG_LEGACY_DCE,
   /* Escape hatch (default off): use the pre-2026-10 wait placement.  The
    * default now moves a check down over independent lane-ALU work, drops a
    * check a previous one already satisfied, and narrows a retained check to
    * the pending classes it saw (P1-WAIT-01/02, unblocked by P2-13).  This
    * switch restores the full-domain check after every memory operation for
    * A/B; see lco_waitcnt.c. */
   LCO_FLAG_LEGACY_CHECKS,
   /* Migration switch (default off): reorder independent lane-ALU work within
    * a block to expose more instruction-level parallelism.  See
    * lco_schedule.c lco_schedule_ilp(). */
   LCO_FLAG_SCHEDULE_ILP,
   LCO_FLAG_ENABLE_DIVERGENT_WHILE_BREAK,
   /* P1 of the four-mask model: run lco_nir_canonicalize_cf() -- prove the CFG
    * shapes the mask equations assume (and swap a mirrored loop terminator so
    * its break is the then arm) -- and stop applying the single-exec rewrites
    * (the C25 terminator merge and the bounded divergent-loop run-mask
    * rewrite).  Default off: the mask model that consumes the shapes lands in
    * P2-P4, so the default pipeline must stay byte-identical until then. */
   LCO_FLAG_CF_CANON,
   LCO_FLAG_GS_UNROLL,
   LCO_FLAG_ROBUST_IMG,
   LCO_FLAG_GS_ALLOW_DIVERGENT_EMIT_LOOP,
   /* Escape hatch for the texture-fetch-feeds-discard-inside-a-runtime-loop
    * refusal (see lco_select_nir.c): the shape wedges the gfx ring on this
    * part, so it is refused by default. */
   LCO_FLAG_ALLOW_TEX_DISCARD_LOOP,
   LCO_FLAG_GS_LAYER_F32,
   LCO_FLAG_GS_LAYER_SPECIAL,
   /* Probe: keep the strip recipe's GK emit-index operand on the site's
    * position in the static sequence instead of the vertex ordinal inside its
    * primitive (the pre-round-215 form). */
   LCO_FLAG_GS_READ_BASES,
   LCO_FLAG_GS_WIDE_SEP,
   /* Probe: carry a geometry stage's clip/cull distances in the varying plane
    * instead of position-adjacently. */
   LCO_FLAG_GS_DIST_VARYING_PLANE,
   LCO_FLAG_IF_MASK_DELAY,
   LCO_FLAG_LANE_SPILL_SAVES,
   LCO_FLAG_MASK_HAZARD_FLAT,
   LCO_FLAG_MASK_HAZARD_SAMPLES,
   LCO_FLAG_MASK_SPILL_OFF,
   LCO_FLAG_NO_MASK_HAZARD,
   /* A2: cap on NIR values spilled to the per-invocation private segment.
    * Zero (unset) keeps the pass a no-op. */
   LCO_FLAG_SCRATCH_SPILL,
   /* A5 ILP: sink pure lane-ALU results to just before their first use, so a
    * producer and its consumer are adjacent.  Off by default. */
   LCO_FLAG_SINK_ALU,
   /* Opt-in (default off): use the opcode table's latency_class in the
    * dependency DAG's height model, and model an unknown class as a middle
    * latency instead of "fast".  Off keeps the default path's bytes; P4-2 has
    * not built a measured replacement for the class column yet. */
   LCO_FLAG_DAG_LATENCY_CLASS,
   /* Opt-in (default off): run the optimization trio (loop-load hoist,
    * copy-prop, DCE) until the program fingerprint stops changing, capped at
    * 64 rounds with a structured failure.  Off keeps the single-pass bytes. */
   LCO_FLAG_OPTIMIZE_FIXPOINT,
   /* Semantic switches that were read with getenv() at their call sites.  The
    * codegen fingerprint already covers them, because
    * lco_fingerprint_from_environ() hashes every owned name it finds in environ
    * rather than walking this table - but nothing could *enumerate* them, so
    * neither lco_flags_print() nor a reader could list the compiler's knobs.
    * They are here for that, and so the reads go through lco_flag_value(). */
   LCO_FLAG_IR_SPILL_FORCE,
   LCO_FLAG_MASK_SAVE_P1,
   LCO_FLAG_ALLOW_MIXED_DEFS,
   LCO_FLAG_WAITCNT_NO_DROP,
   LCO_FLAG_WAITCNT_NO_MOVE,
   /* The geometry/cube/RA experiment switches: they change generated code (or
    * which allocator runs), so they belong in the enumeration and are read
    * through lco_flag_value() like every other switch. */
   LCO_FLAG_VN,
   LCO_FLAG_VN_MIN,
   LCO_FLAG_VN_MAX_DEMAND,
   LCO_FLAG_VN_MAX_DISTANCE,
   LCO_FLAG_NO_LOAD_CSE,
   LCO_FLAG_NO_BOOL_FOLD,
   LCO_FLAG_IR_SPILL_STATS,
   LCO_FLAG_WAITCNT_STATS,
   LCO_FLAG_DEBUG_CONVEX_GROUPS,
   LCO_FLAG_VN_STATS,
   LCO_FLAG_MASK_EMIT_DEBUG,
   LCO_FLAG_REACHING_DUMP,
   LCO_FLAG_MASK_EMIT_STATS,
   LCO_FLAG_PROBE_FORCE_SCRATCH_SPILL,
   LCO_FLAG_DEBUG_DEPTH,
   LCO_FLAG_VALIDATE_FULL,
   LCO_FLAG_VALIDATE_FAST,
   LCO_FLAG_VALIDATE_DOMINANCE,
   LCO_FLAG_TIME_STAGES,
   LCO_FLAG_SPILL_SLOT_CHECK,
   LCO_FLAG_SHAPE_CENSUS,
   LCO_FLAG_REMAT_REPORT,
   LCO_FLAG_RA_TIME,
   LCO_FLAG_RA_INTERVAL_REPORT,
   LCO_FLAG_RA_CONVEX_STATS,
   LCO_FLAG_POST_RA_COALESCE_STATS,
   LCO_FLAG_PHI_STATS,
   LCO_FLAG_PASS_JSON,
   LCO_FLAG_NIR_OP_HISTOGRAM,
   LCO_FLAG_IR_SPILL_STATS3,
   LCO_FLAG_IR_SPILL_STATS2,
   LCO_FLAG_DUMP_PASS_IR,
   LCO_FLAG_DOMINANCE_DEBUG,
   LCO_FLAG_DEBUG_WAIT_MODEL,
   LCO_FLAG_DAG_SCHEDULE_STATS,
   LCO_FLAG_COMPILE_STATS,
   LCO_FLAG_BOOL_STATS,
   LCO_FLAG_ALLOC_TRACE,
   LCO_FLAG_ALLOC_FAIL_TRACE,
   LCO_FLAG_ALLOC_FAIL_ONLY,
   /* N12: turn the carry-gate fold off.  It is on by default now that the gate
    * matrix probe reports 1024/1024 lanes correct with the fold emitted (A/B
    * against the unfolded path, carries and non-carries both covered); the
    * switch stays so a regression can be bisected against the six-instruction
    * shape without a rebuild. */
   LCO_FLAG_NO_ADDC_GATE,
   /* Knobs that used to be read with getenv() at their call sites (N26/P3-5).
    * They belong here so lco_flags_print() lists them and the codegen
    * fingerprint covers them; the read semantics are unchanged. */
   LCO_FLAG_ADDC_GATE_DEBUG,
   LCO_FLAG_COPY_PROP_STATS,
   LCO_FLAG_RA_KILL_TIE_DISABLE,
   LCO_FLAG_RA_CONVEX_STAGE,
   LCO_FLAG_RA_PREASSIGN,
   LCO_FLAG_GS_TRACE_ROUTE,
   LCO_FLAG_ISEL_PHI,
   LCO_FLAG_ISEL_PHI_LOOPS,
   LCO_FLAG_GS_READ_ASCEND,
   /* The ascending geometry-input read order is the default now (it is what
    * u-l-i-g's SIO chapter requires: a read that does not move forward in the
    * ring stalls the stage).  This restores the old per-site order for A/B. */
   LCO_FLAG_GS_NO_READ_ASCEND,
   LCO_FLAG_GS_READ_BASES_LINEAR,
   LCO_FLAG_GS_TRACE_ORDER,
   LCO_FLAG_GS_TRACE_POS,
   LCO_FLAG_GS_TRACE_DECLARED,
   LCO_FLAG_GS_TRACE_PREFIX,
   LCO_FLAG_GS_ROUTE_TRACE,
   LCO_FLAG_ISEL_PHI_FORWARD_ONLY,
   LCO_FLAG_COUNT,
};

const char *lco_flag_env_name(enum lco_flag flag);

/* The variable's value, or NULL when it is unset. */
const char *lco_flag_value(enum lco_flag flag);

/* True when the variable is set at all, the common truthiness test. */
static inline bool
lco_flag_enabled(enum lco_flag flag)
{
   return lco_flag_value(flag) != NULL;
}

/* FNV-1a over "name=value\n" for every flag above: two processes that differ
 * in any of them produce different fingerprints.
 *
 * Sampled once per process and kept: the environment is a launch-time input
 * for the in-memory variant list, the disk cache and the per-draw shader keys,
 * and all three have to agree on the value, so a single sample is the honest
 * answer (ACO parses ACO_DEBUG into a global word once behind a once_flag;
 * radv hashes its compiler info into the device cache key at device creation).
 * The per-draw path calls this, so the common case is one relaxed load.
 * lco_codegen_fingerprint_relatch() asks for a new sample; only tools that
 * change an owned switch after startup (the compiler suite) need it. */
uint32_t lco_codegen_fingerprint(void);
void lco_codegen_fingerprint_relatch(void);

/* Print every flag and its value, for a diagnostics dump. */
void lco_flags_print(FILE *out);

#endif
