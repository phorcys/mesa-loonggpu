/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#ifndef LCO_FLAGS_H
#define LCO_FLAGS_H

#include "compiler/shader_enums.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

/* The outer compile owns the effective values. Nested requests share them. */
enum lco_flag {
#define LCO_FLAG(id, env, effect, syntax, fallback) LCO_FLAG_##id,
#include "lco_flags.def"
#undef LCO_FLAG
   LCO_FLAG_COUNT,
};

const char *lco_flag_env_name(enum lco_flag flag);

const char *lco_flag_value(enum lco_flag flag);
unsigned lco_ra_spill_rounds(void);
unsigned lco_retry_attempts(void);

/* True when the switch reads as on: a set, non-"off" value, or a default. */
bool lco_flag_bool(enum lco_flag flag);
int64_t lco_flag_number(enum lco_flag flag);
int64_t lco_flag_number_or(enum lco_flag flag, int64_t fallback);

/* WP-33 (quirk/test binding): what a switch is *for*.  Until now "does it
 * change the product?" was a comment next to each flag, which meant a new
 * switch could be added without anyone deciding, and a diagnostic switch could
 * drift into changing the emitted code unnoticed.  The classification is the
 * table in lco_flags.c; the flag matrix test reads it from LCO_DUMP_FLAGS and
 * checks the behaviour against it.
 *
 *   codegen     selects an implementation path; changing it can change the
 *               packed code (and therefore must be in the cache key)
 *   tune        a numeric threshold or limit feeding those paths; same
 *               property, but the value is a number to tune
 *   diagnostic  observes, counts or asserts; never the product
 *
 * Every switch is classified; lco_flag_codegen_effect() is total. */
enum lco_flag_effect {
   LCO_FLAG_EFFECT_CODEGEN = 0,
   LCO_FLAG_EFFECT_TUNE,
   LCO_FLAG_EFFECT_DIAGNOSTIC,
};

const char *lco_flag_effect_name(enum lco_flag_effect effect);
enum lco_flag_effect lco_flag_codegen_effect(enum lco_flag flag);

/* True when the variable is set at all, the common truthiness test. */
static inline bool
lco_flag_enabled(enum lco_flag flag)
{
   return lco_flag_value(flag) != NULL;
}

/* The outer NIR or machine-IR request owns this snapshot. Nested machine
 * compilation, including rescue attempts, reads the same values. */
struct lco_flag_scope {
   const char *values[LCO_FLAG_COUNT];
   char *storage;
   uint64_t debug_channels;
   uint32_t fingerprint;
};
const struct lco_flag_scope *lco_flag_scope_current(void);
bool lco_flag_scope_begin(struct lco_flag_scope *scope);
void lco_flag_scope_end(struct lco_flag_scope *scope);

/* Cached policy identity for driver variant lookup. Tools that change the
 * environment between lookups can explicitly invalidate the published word. */
uint32_t lco_codegen_fingerprint(void);
void lco_codegen_fingerprint_relatch(void);

/* Print every flag and its value, for a diagnostics dump. */
void lco_flags_print(FILE *out);

#endif
