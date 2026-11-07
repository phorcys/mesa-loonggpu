/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include "lco_debug.h"
#include "lco_flags.h"

#include <stdlib.h>
#include <string.h>

static const char *const lco_debug_names[LCO_DEBUG_COUNT] = {
   [LCO_DEBUG_IR] = "LCO_DUMP_IR",
   [LCO_DEBUG_IR_FAIL] = "LCO_DUMP_IR_FAIL",
   [LCO_DEBUG_PASS_IR] = "LCO_DUMP_PASS_IR",
   [LCO_DEBUG_TIME] = "LCO_TIME_STAGES",
   [LCO_DEBUG_STATS] = "LCO_PASS_STATS",
   [LCO_DEBUG_FLAGS] = "LCO_DUMP_FLAGS",
   [LCO_DEBUG_CFG] = "LOONG_DUMP_CFG",
   [LCO_DEBUG_HOIST] = "LOONG_DUMP_HOIST",
   [LCO_DEBUG_SPILL] = "LCO_DUMP_SPILL",
   [LCO_DEBUG_SPILL_IR] = "LCO_DUMP_SPILL_IR",
   [LCO_DEBUG_SPILL_FAIL] = "LCO_DUMP_SPILL_FAIL",
   [LCO_DEBUG_HAZARD_SCAN] = "LOONG_DUMP_HAZARD_SCAN",
   [LCO_DEBUG_LM] = "LCO_DUMP_LM",
   [LCO_DEBUG_RA] = "LCO_DUMP_RA",
   [LCO_DEBUG_RA_MASK] = "LCO_DUMP_RA_MASK",
   [LCO_DEBUG_RA_SLOTS] = "LCO_DUMP_RA_SLOTS",
   [LCO_DEBUG_RA_PINS] = "LCO_DUMP_RA_PINS",
   [LCO_DEBUG_NIR] = "LOONG_DUMP_NIR",
   [LCO_DEBUG_LOOPS] = "LOONG_DUMP_LOOPS",
   [LCO_DEBUG_SPILL_RETRY] = "LCO_TRACE_SPILL_RETRY",
   [LCO_DEBUG_PJ2] = "LCO_DUMP_PJ2",
   [LCO_DEBUG_INTERVALS] = "LCO_DUMP_INTERVALS",
   [LCO_DEBUG_MASK_MODEL] = "LCO_DUMP_MASK_MODEL",
   [LCO_DEBUG_C25] = "LCO_TRACE_C25",
   [LCO_DEBUG_DIVIF] = "LCO_TRACE_DIVIF",
   [LCO_DEBUG_DCH] = "LOONGVK_TRACE_DCH",
   [LCO_DEBUG_GSREAD] = "LOONGVK_TRACE_GSREAD",
   [LCO_DEBUG_GSIN] = "LOONGVK_TRACE_GSIN",
   [LCO_DEBUG_GSWIN] = "LOONGVK_TRACE_GSWIN",
   [LCO_DEBUG_GSEMIT] = "LOONGVK_TRACE_GSEMIT",
   [LCO_DEBUG_GSEMIT_TRACE] = "LOONG_GS_TRACE_EMIT",
   [LCO_DEBUG_GSEMIT2] = "LOONG_GS_TRACE_EMIT2",
   [LCO_DEBUG_GSINVDEC] = "LOONG_GS_TRACE_INVDEC",
   [LCO_DEBUG_XFB] = "LOONG_DUMP_XFB",
   [LCO_DEBUG_XFB_DIAG] = "LOONG_XFB_DIAG",
   [LCO_DEBUG_XFB_DIAG2] = "LOONG_XFB_DIAG2",
   [LCO_DEBUG_XFB_DIAG3] = "LOONG_XFB_DIAG3",
   [LCO_DEBUG_COORDS] = "LOONG_DUMP_COORDS",
   [LCO_DEBUG_COOPMAT] = "LCO_DUMP_COOPMAT",
   [LCO_DEBUG_CUBE] = "LCO_TRACE_CUBE",
   [LCO_DEBUG_COPIES] = "LCO_DUMP_COPIES",
   [LCO_DEBUG_COVERAGE] = "LCO_DUMP_COVERAGE",
   [LCO_DEBUG_CULL_DIAG] = "LOONG_CULL_DIAG",
   [LCO_DEBUG_FSSLOT] = "LOONG_TRACE_FSSLOT",
   [LCO_DEBUG_TOOL_NIR] = "LCO_DUMP_NIR",
};


/* Short names for the dump-facing channels, so one variable can select what a
 * reader wants to see: LCO_DUMP=ir,nir,stats instead of three variables whose
 * names have to be remembered (plan section 3.7).  "asm" is deliberately absent:
 * LCO_DUMP_IR already prints the packed code words next to the IR, so a separate
 * name would promise a second dump that does not exist.  A channel without an
 * entry stays reachable through its own variable and through LCO_DEBUG. */
static const char *const lco_debug_short_names[LCO_DEBUG_COUNT] = {
   [LCO_DEBUG_IR] = "ir",
   [LCO_DEBUG_IR_FAIL] = "ir-fail",
   [LCO_DEBUG_PASS_IR] = "pass-ir",
   [LCO_DEBUG_TIME] = "time",
   [LCO_DEBUG_STATS] = "stats",
   [LCO_DEBUG_FLAGS] = "flags",
   [LCO_DEBUG_NIR] = "nir",
   [LCO_DEBUG_PJ2] = "pj2",
   [LCO_DEBUG_MASK_MODEL] = "mask-model",
   [LCO_DEBUG_INTERVALS] = "intervals",
   [LCO_DEBUG_CFG] = "cfg",
   [LCO_DEBUG_SPILL] = "spill",
   [LCO_DEBUG_SPILL_IR] = "spill-ir",
   [LCO_DEBUG_RA] = "ra",
   [LCO_DEBUG_LM] = "lm",
   [LCO_DEBUG_COPIES] = "copies",
   [LCO_DEBUG_COVERAGE] = "coverage",
   [LCO_DEBUG_COOPMAT] = "coopmat",
   [LCO_DEBUG_COORDS] = "coords",
   [LCO_DEBUG_XFB] = "xfb",
};

const char *
lco_debug_name(enum lco_debug_channel channel)
{
   if (channel < 0 || channel >= LCO_DEBUG_COUNT)
      return NULL;
   return lco_debug_names[channel];
}

/* Does the LCO_DEBUG list select this channel?  The list is comma, semicolon or
 * whitespace separated; a token matches the whole legacy name. */
static bool
lco_debug_list_has(const char *list, const char *name)
{
   const size_t name_length = strlen(name);
   for (const char *p = list; *p;) {
      while (*p == ',' || *p == ';' || *p == ' ' || *p == '\t' || *p == '\n')
         ++p;
      const char *start = p;
      while (*p && *p != ',' && *p != ';' && *p != ' ' && *p != '\t' &&
             *p != '\n')
         ++p;
      if ((size_t)(p - start) == name_length &&
          strncmp(start, name, name_length) == 0)
         return true;
   }
   return false;
}


static bool
lco_debug_selected(enum lco_debug_channel channel, const char *dump, const char *list)
{
   const char *name = lco_debug_names[channel];
   if (lco_env_flag(name))
      return true;
   const char *short_name = lco_debug_short_names[channel];
   if (dump && short_name && lco_debug_list_has(dump, short_name))
      return true;
   return list && (!strcmp(list, "1") || !strcmp(list, "all") ||
                   lco_debug_list_has(list, name));
}

uint64_t
lco_debug_sample(void)
{
   _Static_assert(LCO_DEBUG_COUNT <= 64, "debug channel mask overflow");
   const char *dump = getenv("LCO_DUMP");
   const char *list = getenv("LCO_DEBUG");
   uint64_t mask = 0;
   for (unsigned c = 0; c < LCO_DEBUG_COUNT; ++c)
      if (lco_debug_selected(c, dump, list))
         mask |= UINT64_C(1) << c;
   return mask;
}

bool
lco_debug_enabled(enum lco_debug_channel channel)
{
   if ((unsigned)channel >= LCO_DEBUG_COUNT)
      return false;
   const struct lco_flag_scope *scope = lco_flag_scope_current();
   if (scope)
      return (scope->debug_channels >> channel) & 1;
   return lco_debug_selected(channel, getenv("LCO_DUMP"), getenv("LCO_DEBUG"));
}

void
lco_debug_print(FILE *out)
{
   if (!out)
      return;
   fputs("lco debug channels\n", out);
   for (unsigned c = 0; c < LCO_DEBUG_COUNT; ++c)
      fprintf(out, "  %-24s %s\n", lco_debug_names[c],
              lco_debug_enabled((enum lco_debug_channel)c) ? "on" : "off");
}
