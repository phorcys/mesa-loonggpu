/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include "lco_debug.h"
#include "lco_flags.h"
#include "lco_quirk.h"

#include <stdlib.h>
#include <string.h>

   static const char *const lco_flag_names[LCO_FLAG_COUNT] = {
   [LCO_FLAG_NO_HOIST_LOADS] = "LCO_NO_HOIST_LOADS",
   [LCO_FLAG_DIVERGENT_LOOP_MAX] = "LOONG_DIVERGENT_LOOP_MAX",
   [LCO_FLAG_GS_SW_INVOC_UNROLL] = "LOONG_GS_SW_INVOC_UNROLL",
   [LCO_FLAG_GS_STATIC_EMIT] = "LOONG_GS_STATIC_EMIT",
   [LCO_FLAG_GS_FORCE_DYNAMIC] = "LOONG_GS_FORCE_DYNAMIC",
   [LCO_FLAG_GS_HW_INVOC_LOOP] = "LOONG_GS_HW_INVOC_LOOP",
   [LCO_FLAG_GS_NO_PREFIX] = "LOONG_GS_NO_PREFIX",
   [LCO_FLAG_POS_SHIFT_X] = "LOONGVK_POS_SHIFT_X",
   [LCO_FLAG_GS_LAYER_MODE] = "LOONG_GS_LAYER_MODE",
   [LCO_FLAG_GS_LAYER_GA] = "LOONG_GS_LAYER_GA",
   [LCO_FLAG_GS_WRITE_ORDER] = "LOONG_GS_WRITE_ORDER",
   [LCO_FLAG_GS_PID] = "LOONG_GS_PID",
   [LCO_FLAG_GS_SKIP_FIRST_DANCE] = "LOONG_GS_SKIP_FIRST_DANCE",
   [LCO_FLAG_NO_ROUND_OFFSET_LAYER] = "LOONGVK_NO_ROUND_OFFSET_LAYER",
   [LCO_FLAG_CHECK_STAGES] = "LCO_CHECK_STAGES",
   [LCO_FLAG_CHECK_DOMAIN] = "LOONG_CHECK_DOMAIN",
   [LCO_FLAG_NO_SINK_LOADS] = "LCO_NO_SINK_LOADS",
   [LCO_FLAG_VALIDATE_PASSES] = "LCO_VALIDATE_PASSES",
   [LCO_FLAG_LEGACY_DCE] = "LCO_LEGACY_DCE",
   [LCO_FLAG_LEGACY_CHECKS] = "LCO_LEGACY_CHECKS",
   [LCO_FLAG_SCHEDULE_ILP] = "LCO_SCHEDULE_ILP",
   [LCO_FLAG_ENABLE_DIVERGENT_WHILE_BREAK] = "LOONGVK_ENABLE_DIVERGENT_WHILE_BREAK",
   [LCO_FLAG_CF_CANON] = "LCO_CF_CANON",
   [LCO_FLAG_GS_UNROLL] = "LOONGVK_GS_UNROLL",
   [LCO_FLAG_ROBUST_IMG] = "LOONGVK_ROBUST_IMG",
   [LCO_FLAG_GS_ALLOW_DIVERGENT_EMIT_LOOP] = "LOONG_GS_ALLOW_DIVERGENT_EMIT_LOOP",
   [LCO_FLAG_ALLOW_TEX_DISCARD_LOOP] = "LOONG_ALLOW_TEX_DISCARD_LOOP",
   [LCO_FLAG_GS_LAYER_F32] = "LOONG_GS_LAYER_F32",
   [LCO_FLAG_GS_LAYER_SPECIAL] = "LOONG_GS_LAYER_SPECIAL",
   [LCO_FLAG_GS_READ_BASES] = "LOONG_GS_READ_BASES",
   [LCO_FLAG_GS_WIDE_SEP] = "LOONG_GS_WIDE_SEP",
   [LCO_FLAG_GS_DIST_VARYING_PLANE] = "LOONG_GS_DIST_VARYING_PLANE",
   [LCO_FLAG_IF_MASK_DELAY] = "LOONG_IF_MASK_DELAY",
   [LCO_FLAG_LANE_SPILL_SAVES] = "LOONG_LANE_SPILL_SAVES",
   [LCO_FLAG_MASK_HAZARD_FLAT] = "LOONG_MASK_HAZARD_FLAT",
   [LCO_FLAG_MASK_HAZARD_SAMPLES] = "LOONG_MASK_HAZARD_SAMPLES",
   [LCO_FLAG_MASK_SPILL_OFF] = "LOONG_MASK_SPILL_OFF",
   [LCO_FLAG_NO_MASK_HAZARD] = "LOONG_NO_MASK_HAZARD",
   [LCO_FLAG_SCRATCH_SPILL] = "LOONG_SCRATCH_SPILL",
   [LCO_FLAG_SINK_ALU] = "LOONG_SINK_ALU",
   [LCO_FLAG_DAG_LATENCY_CLASS] = "LCO_DAG_LATENCY_CLASS",
   [LCO_FLAG_OPTIMIZE_FIXPOINT] = "LCO_OPTIMIZE_FIXPOINT",
   [LCO_FLAG_IR_SPILL_FORCE] = "LCO_IR_SPILL_FORCE",
   [LCO_FLAG_MASK_SAVE_P1] = "LCO_MASK_SAVE_P1",
   [LCO_FLAG_ALLOW_MIXED_DEFS] = "LCO_ALLOW_MIXED_DEFS",
   [LCO_FLAG_WAITCNT_NO_DROP] = "LCO_WAITCNT_NO_DROP",
   [LCO_FLAG_WAITCNT_NO_MOVE] = "LCO_WAITCNT_NO_MOVE",
   [LCO_FLAG_VN] = "LCO_VN",
   [LCO_FLAG_VN_MIN] = "LCO_VN_MIN",
   [LCO_FLAG_VN_MAX_DEMAND] = "LCO_VN_MAX_DEMAND",
   [LCO_FLAG_VN_MAX_DISTANCE] = "LCO_VN_MAX_DISTANCE",
   [LCO_FLAG_NO_LOAD_CSE] = "LCO_NO_LOAD_CSE",
   [LCO_FLAG_NO_BOOL_FOLD] = "LCO_NO_BOOL_FOLD",
   [LCO_FLAG_IR_SPILL_STATS] = "LCO_IR_SPILL_STATS",
   [LCO_FLAG_WAITCNT_STATS] = "LCO_WAITCNT_STATS",
   [LCO_FLAG_DEBUG_CONVEX_GROUPS] = "LCO_DEBUG_CONVEX_GROUPS",
   [LCO_FLAG_VN_STATS] = "LCO_VN_STATS",
   [LCO_FLAG_MASK_EMIT_DEBUG] = "LCO_MASK_EMIT_DEBUG",
   [LCO_FLAG_REACHING_DUMP] = "LCO_REACHING_DUMP",
   [LCO_FLAG_MASK_EMIT_STATS] = "LCO_MASK_EMIT_STATS",
   [LCO_FLAG_PROBE_FORCE_SCRATCH_SPILL] = "LOONGVK_PROBE_FORCE_SCRATCH_SPILL",
   [LCO_FLAG_DEBUG_DEPTH] = "LOONG_DEBUG_DEPTH",
   [LCO_FLAG_VALIDATE_FULL] = "LCO_VALIDATE_FULL",
   [LCO_FLAG_VALIDATE_FAST] = "LCO_VALIDATE_FAST",
   [LCO_FLAG_VALIDATE_DOMINANCE] = "LCO_VALIDATE_DOMINANCE",
   [LCO_FLAG_TIME_STAGES] = "LCO_TIME_STAGES",
   [LCO_FLAG_SPILL_SLOT_CHECK] = "LCO_SPILL_SLOT_CHECK",
   [LCO_FLAG_SHAPE_CENSUS] = "LCO_SHAPE_CENSUS",
   [LCO_FLAG_REMAT_REPORT] = "LCO_REMAT_REPORT",
   [LCO_FLAG_RA_TIME] = "LCO_RA_TIME",
   [LCO_FLAG_RA_INTERVAL_REPORT] = "LCO_RA_INTERVAL_REPORT",
   [LCO_FLAG_RA_CONVEX_STATS] = "LCO_RA_CONVEX_STATS",
   [LCO_FLAG_POST_RA_COALESCE_STATS] = "LCO_POST_RA_COALESCE_STATS",
   [LCO_FLAG_PHI_STATS] = "LCO_PHI_STATS",
   [LCO_FLAG_PASS_JSON] = "LCO_PASS_JSON",
   [LCO_FLAG_NIR_OP_HISTOGRAM] = "LCO_NIR_OP_HISTOGRAM",
   [LCO_FLAG_IR_SPILL_STATS3] = "LCO_IR_SPILL_STATS3",
   [LCO_FLAG_IR_SPILL_STATS2] = "LCO_IR_SPILL_STATS2",
   [LCO_FLAG_DUMP_PASS_IR] = "LCO_DUMP_PASS_IR",
   [LCO_FLAG_DOMINANCE_DEBUG] = "LCO_DOMINANCE_DEBUG",
   [LCO_FLAG_DEBUG_WAIT_MODEL] = "LCO_DEBUG_WAIT_MODEL",
   [LCO_FLAG_DAG_SCHEDULE_STATS] = "LCO_DAG_SCHEDULE_STATS",
   [LCO_FLAG_COMPILE_STATS] = "LCO_COMPILE_STATS",
   [LCO_FLAG_BOOL_STATS] = "LCO_BOOL_STATS",
   [LCO_FLAG_ALLOC_TRACE] = "LCO_ALLOC_TRACE",
   [LCO_FLAG_ALLOC_FAIL_TRACE] = "LCO_ALLOC_FAIL_TRACE",
   [LCO_FLAG_ALLOC_FAIL_ONLY] = "LCO_ALLOC_FAIL_ONLY",
   [LCO_FLAG_NO_ADDC_GATE] = "LCO_NO_ADDC_GATE",
   [LCO_FLAG_ADDC_GATE_DEBUG] = "LCO_ADDC_GATE_DEBUG",
   [LCO_FLAG_COPY_PROP_STATS] = "LCO_COPY_PROP_STATS",
   [LCO_FLAG_RA_KILL_TIE_DISABLE] = "LCO_RA_KILL_TIE_DISABLE",
   [LCO_FLAG_RA_CONVEX_STAGE] = "LCO_RA_CONVEX_STAGE",
   [LCO_FLAG_RA_PREASSIGN] = "LCO_RA_PREASSIGN",
   [LCO_FLAG_GS_TRACE_ROUTE] = "LOONG_GS_TRACE_ROUTE",
   [LCO_FLAG_ISEL_PHI] = "LCO_ISEL_PHI",
   [LCO_FLAG_ISEL_PHI_LOOPS] = "LCO_ISEL_PHI_LOOPS",
   [LCO_FLAG_ISEL_PHI_FORWARD_ONLY] = "LCO_ISEL_PHI_FORWARD_ONLY",
   [LCO_FLAG_GS_READ_ASCEND] = "LOONG_GS_READ_ASCEND",
   [LCO_FLAG_GS_NO_READ_ASCEND] = "LOONG_GS_NO_READ_ASCEND",
   [LCO_FLAG_GS_READ_BASES_LINEAR] = "LOONG_GS_READ_BASES_LINEAR",
   [LCO_FLAG_GS_TRACE_ORDER] = "LOONG_GS_TRACE_ORDER",
   [LCO_FLAG_GS_TRACE_POS] = "LOONG_GS_TRACE_POS",
   [LCO_FLAG_GS_TRACE_DECLARED] = "LOONG_GS_TRACE_DECLARED",
   [LCO_FLAG_GS_TRACE_PREFIX] = "LOONG_GS_TRACE_PREFIX",
   [LCO_FLAG_GS_ROUTE_TRACE] = "LOONG_GS_ROUTE_TRACE",
};

const char *
lco_flag_env_name(enum lco_flag flag)
{
   if (flag < 0 || flag >= LCO_FLAG_COUNT)
      return NULL;
   return lco_flag_names[flag];
}

const char *
lco_flag_value(enum lco_flag flag)
{
   const char *name = lco_flag_env_name(flag);
   return name ? getenv(name) : NULL;
}

/* The switches this repository owns, by prefix.
 *
 * Byte dispatch rather than three strncmp() calls: the fingerprint runs on the
 * per-draw variant-key path and tests this for every entry of environ, where
 * the old three calls were 13% of a 950-draw frame on their own.  A name
 * shorter than the prefix fails on its NUL like it did with strncmp. */
static bool
lco_flags_is_owned(const char *name)
{
   if (name[0] != 'L')
      return false;
   if (name[1] == 'C')
      return name[2] == 'O' && name[3] == '_';
   if (name[1] != 'O' || name[2] != 'O' || name[3] != 'N' || name[4] != 'G')
      return false;
   if (name[5] == '_')
      return true;
   return name[5] == 'V' && name[6] == 'K' && name[7] == '_';
}

static int
lco_flags_compare(const void *a, const void *b)
{
   return strcmp(*(const char *const *)a, *(const char *const *)b);
}

/* FNV-1a over every owned switch in environ.  This is the *sampling* form:
 * lco_codegen_fingerprint() below keeps its result for the process, because
 * the environment is a launch-time input for every layer that keys on it. */
static uint32_t
lco_fingerprint_from_environ(void)
{
   /* FNV-1a, 32-bit; a cache discriminator, not a security hash.
    *
    * The input is every environment variable this repository owns, not the
    * table above: a switch read through Mesa's debug_get_bool_option()/
    * debug_get_num_option() (LOONG_GS_STATIC_EMIT was one) is invisible to a
    * getenv sweep, and a fingerprint that misses a switch lets one cache entry
    * serve two different compilations.  Reading environ covers switches the
    * table has never heard of, including the diagnostics - which only makes a
    * cache entry more conservative.
    *
    * This runs on the variant-key path of every draw, so it is allocation
    * free and single pass.  The previous version duplicated every owned name
    * with malloc(), sorted the names with qsort() and then hashed
    * getenv(name) + value; on glmark2's ideas scene (950 draws/frame) that
    * walk was 20% strncmp, 7.6% strchrnul and 12% malloc/free, i.e. half of
    * the frame's CPU time, in the fingerprint alone.
    *
    * Order independence was the reason for the sort; folding each owned
    * "name=value" entry with XOR gives the same property without it (XOR is
    * commutative).  environ cannot hold two entries with the same name, so no
    * pair cancels. */
   extern char **environ;
   uint32_t hash = 0;
   for (char **entry = environ; entry && *entry; ++entry) {
      const char *text = *entry;
      if (!lco_flags_is_owned(text))
         continue;
      uint32_t one = 2166136261u;
      for (const char *p = text; *p; ++p)
         one = (one ^ (uint8_t)*p) * 16777619u;
      one = (one ^ '\n') * 16777619u;
      hash ^= one;
   }
   return hash;
}

/* The sampled value.
 *
 * ACO is the model to copy here: aco_ir.cpp parses ACO_DEBUG into a single
 * uint64_t debug_flags behind a once_flag, and radv hashes its compiler info
 * into device->cache_hash once, in radv_device_init_cache_key() at device
 * creation.  Neither re-reads the environment per compilation, let alone per
 * draw: a codegen switch cannot change under a running process in either
 * design, so a per-use sweep buys nothing and costs everything.
 *
 * The same contract here: sample once, keep the word, and let an explicit
 * relatch (the compiler suite's fingerprint checks) ask for a new sample.
 * There is no spin: a thread that loses the race to publish computes the same
 * value locally (the environment did not change between them) and returns it,
 * so the fast path is one relaxed load and a slow path can never deadlock. */
static uint32_t lco_fingerprint_latched;
static unsigned char lco_fingerprint_state; /* 0 none, 1 publishing, 2 ready */

uint32_t
lco_codegen_fingerprint(void)
{
   if (__atomic_load_n(&lco_fingerprint_state, __ATOMIC_ACQUIRE) == 2)
      return __atomic_load_n(&lco_fingerprint_latched, __ATOMIC_RELAXED);

   const uint32_t value = lco_fingerprint_from_environ();
   unsigned char expected = 0;
   if (__atomic_compare_exchange_n(&lco_fingerprint_state, &expected, 1, false,
                                   __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
      __atomic_store_n(&lco_fingerprint_latched, value, __ATOMIC_RELAXED);
      __atomic_store_n(&lco_fingerprint_state, 2, __ATOMIC_RELEASE);
   }
   return value;
}

void
lco_codegen_fingerprint_relatch(void)
{
   __atomic_store_n(&lco_fingerprint_state, 0, __ATOMIC_RELEASE);
}

void
lco_flags_print(FILE *out)
{
   if (!out)
      return;
   fprintf(out, "lco codegen flags (fingerprint %08x)\n",
           lco_codegen_fingerprint());
   lco_quirk_print(out);
   lco_debug_print(out);
   for (unsigned flag = 0; flag < LCO_FLAG_COUNT; ++flag) {
      const char *name = lco_flag_names[flag];
      const char *value = getenv(name);
      fprintf(out, "  %s=%s\n", name, value ? value : "(unset)");
   }

   /* The fingerprint hashes every owned variable, not just the table (the
    * debug_get_* readers are why), so list the ones the table does not name:
    * the dump then shows exactly what the fingerprint was computed over. */
   extern char **environ;
   bool header_written = false;
   for (char **entry = environ; entry && *entry; ++entry) {
      if (!lco_flags_is_owned(*entry))
         continue;
      const char *equals = strchr(*entry, '=');
      const size_t length = equals ? (size_t)(equals - *entry) : strlen(*entry);
      bool in_table = false;
      for (unsigned flag = 0; flag < LCO_FLAG_COUNT && !in_table; ++flag) {
         const char *name = lco_flag_names[flag];
         in_table = strlen(name) == length && strncmp(name, *entry, length) == 0;
      }
      if (in_table)
         continue;
      if (!header_written) {
         fprintf(out, "  (owned and fingerprinted, not in the table)\n");
         header_written = true;
      }
      fprintf(out, "  %.*s=%s\n", (int)length, *entry, equals ? equals + 1 : "");
   }
}
