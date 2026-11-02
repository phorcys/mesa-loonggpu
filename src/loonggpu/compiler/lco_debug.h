/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#ifndef LCO_DEBUG_H
#define LCO_DEBUG_H

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* One door for the compiler's diagnostic channels.
 *
 * Every diagnostic switch used to be read with getenv() at its own site, with
 * its own prefix and its own truthiness rule; two of them sat in per-instruction
 * loops.  A channel now has a name, the legacy variable still works, and
 * LCO_DEBUG selects channels by name (or all) for a run.
 *
 * This is deliberately separate from lco_flags.[ch]: the flags table holds the
 * switches that change codegen and therefore belong in the cache fingerprint,
 * while this holds only switches that change what is printed.  A semantic
 * switch read here would be a bug. */
enum lco_debug_channel {
   LCO_DEBUG_IR,          /* LCO_DUMP_IR: final IR and code array */
   LCO_DEBUG_IR_FAIL,     /* LCO_DUMP_IR_FAIL: IR dumped when a pass fails */
   LCO_DEBUG_PASS_IR,     /* LCO_DUMP_PASS_IR: IR after a named pass */
   LCO_DEBUG_TIME,        /* LCO_TIME_STAGES: per-pass time */
   LCO_DEBUG_STATS,       /* LCO_PASS_STATS: per-pass time and IR size */
   LCO_DEBUG_FLAGS,       /* LCO_DUMP_FLAGS: flags, fingerprint and quirks */
   LCO_DEBUG_CFG,         /* LOONG_DUMP_CFG: branch layout walk */
   LCO_DEBUG_HOIST,       /* LOONG_DUMP_HOIST: loop-load hoist decisions */
   LCO_DEBUG_SPILL,       /* LCO_DUMP_SPILL: lane-mask spill decisions */
   LCO_DEBUG_SPILL_IR,    /* LCO_DUMP_SPILL_IR: IR before spilling */
   LCO_DEBUG_SPILL_FAIL,  /* LCO_DUMP_SPILL_FAIL: why the spill budget failed */
   LCO_DEBUG_HAZARD_SCAN, /* LOONG_DUMP_HAZARD_SCAN: hazard candidate scan */
   LCO_DEBUG_LM,          /* LCO_DUMP_LM: lane-mask allocation trace */
   LCO_DEBUG_RA,          /* LCO_DUMP_RA: register allocation dump */
   LCO_DEBUG_RA_MASK,     /* LCO_DUMP_RA_MASK: live lane masks */
   LCO_DEBUG_RA_SLOTS,    /* LCO_DUMP_RA_SLOTS: slot state */
   LCO_DEBUG_RA_PINS,     /* LCO_DUMP_RA_PINS: pinned registers */
   LCO_DEBUG_NIR,         /* LOONG_DUMP_NIR: NIR before selection */
   LCO_DEBUG_LOOPS,       /* LOONG_DUMP_LOOPS: loop placement diagnostics */
   LCO_DEBUG_SPILL_RETRY, /* LCO_TRACE_SPILL_RETRY: scratch-spill retries */
   LCO_DEBUG_PJ2,          /* LCO_DUMP_PJ2: the per-instruction mask selector */
   LCO_DEBUG_INTERVALS,    /* LCO_DUMP_INTERVALS: every live range, in order */
   LCO_DEBUG_MASK_MODEL,   /* LCO_MASK_MODEL: the P2 mask plan and its check */
   LCO_DEBUG_C25,         /* LCO_TRACE_C25: the C25 loop-carried shape */
   LCO_DEBUG_DIVIF,        /* LCO_TRACE_DIVIF: divergent-if plan decisions */
   LCO_DEBUG_DCH,          /* LOONGVK_TRACE_DCH: descriptor cache */
   LCO_DEBUG_GSFWD,        /* LOONGVK_TRACE_GSFWD: GS distance forwarding */
   LCO_DEBUG_GSREAD,       /* LOONGVK_TRACE_GSREAD: GS input reads */
   LCO_DEBUG_GSIN,         /* LOONGVK_TRACE_GSIN: GS input window */
   LCO_DEBUG_GSWIN,        /* LOONGVK_TRACE_GSWIN: GS ring window */
   LCO_DEBUG_GSEMIT,       /* LOONGVK_TRACE_GSEMIT: GS emit */
   LCO_DEBUG_GSEMIT_TRACE, /* LOONG_GS_TRACE_EMIT: emit recipe trace */
   LCO_DEBUG_GSEMIT2,      /* LOONG_GS_TRACE_EMIT2: emit2 route trace */
   LCO_DEBUG_GSINVDEC,     /* LOONG_GS_TRACE_INVDEC: invocation decode */
   LCO_DEBUG_XFB,          /* LOONG_DUMP_XFB: transform-feedback stores */
   LCO_DEBUG_XFB_DIAG,     /* LOONG_XFB_DIAG */
   LCO_DEBUG_XFB_DIAG2,    /* LOONG_XFB_DIAG2 */
   LCO_DEBUG_XFB_DIAG3,    /* LOONG_XFB_DIAG3 */
   LCO_DEBUG_COORDS,       /* LOONG_DUMP_COORDS: coordinate preparation */
   LCO_DEBUG_COOPMAT,      /* LCO_DUMP_COOPMAT: cooperative matrix lowering */
   LCO_DEBUG_CUBE,         /* LCO_TRACE_CUBE: cube coordinate path */
   LCO_DEBUG_COPIES,       /* LCO_DUMP_COPIES: copy lowering */
   LCO_DEBUG_COVERAGE,     /* LCO_DUMP_COVERAGE: coverage export */
   LCO_DEBUG_CULL_DIAG,    /* LOONG_CULL_DIAG: clip/cull diagnostics */
   LCO_DEBUG_FSSLOT,       /* LOONG_TRACE_FSSLOT: fragment interpolation slot */
   LCO_DEBUG_TOOL_NIR,     /* LCO_DUMP_NIR: offline tool, NIR before lowering */
   LCO_DEBUG_COUNT,
};

/* One truthiness rule for the switches read with getenv() at their own site:
 * unset, empty, "0", "false", "no" and "off" are off, anything else is on.
 * A switch read as `getenv(name) != NULL` makes `NAME=0` mean ON, which is the
 * opposite of what every other switch in the tree means and was measured as a
 * real inconsistency (review item R17/N26). */
static inline bool
lco_env_flag(const char *name)
{
   const char *value = name ? getenv(name) : NULL;
   if (!value || !*value)
      return false;
   if (!strcmp(value, "0") || !strcmp(value, "false") ||
       !strcmp(value, "FALSE") || !strcmp(value, "no") ||
       !strcmp(value, "off"))
      return false;
   return true;
}

/* True when the channel is selected, either by its legacy variable or by
 * LCO_DEBUG (a comma/space separated list of channel names, or all/1). */
bool lco_debug_enabled(enum lco_debug_channel channel);

/* The legacy variable name of a channel, for a report. */
const char *lco_debug_name(enum lco_debug_channel channel);

/* Print every channel and whether it is selected. */
void lco_debug_print(FILE *out);

#endif
