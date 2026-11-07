/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include "lco_alloc.h"
#include "lco_debug.h"
#include "lco_flags.h"
#include "lco_quirk.h"
#include "lco_wait_class.h"
#include "util/u_debug.h"

#include <stdlib.h>
#include <string.h>

enum lco_flag_syntax {
   LCO_SYNTAX_TEXT,
   LCO_SYNTAX_BOOL,
   LCO_SYNTAX_ENV_BOOL,
   LCO_SYNTAX_DEFAULT_BOOL,
   LCO_SYNTAX_INTEGER,
   LCO_SYNTAX_PRESENT,
   LCO_SYNTAX_ZERO_OFF,
};

struct lco_flag_description {
   const char *name;
   enum lco_flag_effect effect;
   enum lco_flag_syntax syntax;
   const char *fallback;
};

static const struct lco_flag_description flags[LCO_FLAG_COUNT] = {
#define LCO_FLAG(id, env, effect, syntax, fallback) \
   [LCO_FLAG_##id] = {env, LCO_FLAG_EFFECT_##effect, LCO_SYNTAX_##syntax, fallback},
#include "lco_flags.def"
#undef LCO_FLAG
};

const char *
lco_flag_effect_name(enum lco_flag_effect effect)
{
   switch (effect) {
   case LCO_FLAG_EFFECT_CODEGEN:
      return "codegen";
   case LCO_FLAG_EFFECT_TUNE:
      return "tune";
   case LCO_FLAG_EFFECT_DIAGNOSTIC:
      return "diagnostic";
   }
   return "?";
}

enum lco_flag_effect
lco_flag_codegen_effect(enum lco_flag flag)
{
   if (flag < 0 || flag >= LCO_FLAG_COUNT)
      return LCO_FLAG_EFFECT_DIAGNOSTIC;
   return flags[flag].effect;
}

const char *
lco_flag_env_name(enum lco_flag flag)
{
   if (flag < 0 || flag >= LCO_FLAG_COUNT)
      return NULL;
   return flags[flag].name;
}

/* "0", "false", "no" (any case) spell "off" for a boolean flag that has a
 * default; everything else is a value. */
static bool
lco_flag_spells_off(const char *value)
{
   if (!value)
      return false;
   return strcmp(value, "0") == 0 || strcasecmp(value, "false") == 0 ||
          strcasecmp(value, "no") == 0;
}

static _Thread_local const struct lco_flag_scope *active_scope;

const struct lco_flag_scope *
lco_flag_scope_current(void)
{
   return active_scope;
}

/* Preserve the decimal override accepted by the allocator, including partial
 * numbers. The default is also the maximum amount of parking work. */
static unsigned
parse_ra_spill_rounds(const char *raw)
{
   const unsigned cap = 4;
   return raw && *raw ? MIN2(strtoul(raw, NULL, 10), cap) : cap;
}

unsigned
lco_ra_spill_rounds(void)
{
   return parse_ra_spill_rounds(lco_flag_value(LCO_FLAG_RA_SPILL_ROUNDS));
}

static unsigned
parse_retry_attempts(const char *value)
{
   char *end = NULL;
   const long parsed = value ? strtol(value, &end, 0) : -1;
   if (!value || !end || end == value || *end != '\0' || parsed < 1)
      return 4;
   return parsed > 1024 ? 1024 : (unsigned)parsed;
}

unsigned
lco_retry_attempts(void)
{
   return parse_retry_attempts(lco_flag_value(LCO_FLAG_RA_RETRY_ATTEMPTS));
}

static const char *
lco_flag_value_uncached(enum lco_flag flag)
{
   const struct lco_flag_description *desc = &flags[flag];
   const char *raw = getenv(desc->name);
   if (!raw && flag == LCO_FLAG_RA_SPILL_ROUNDS)
      raw = getenv("LCO_RA_CONVEX_SPILL_ROUNDS");
   switch (desc->syntax) {
   case LCO_SYNTAX_BOOL:
      return debug_parse_bool_option(raw, desc->fallback != NULL) ? "1" : NULL;
   case LCO_SYNTAX_DEFAULT_BOOL:
      if (raw && lco_flag_spells_off(raw))
         return NULL;
      break;
   case LCO_SYNTAX_ENV_BOOL:
      return lco_env_value_enabled(raw) ? "1" : NULL;
   case LCO_SYNTAX_ZERO_OFF:
      return raw && !strcmp(raw, "0") ? NULL : "1";
   case LCO_SYNTAX_PRESENT:
      return raw ? "1" : NULL;
   default:
      break;
   }
   return raw ? raw : desc->fallback;
}

const char *
lco_flag_value(enum lco_flag flag)
{
   if (flag < 0 || flag >= LCO_FLAG_COUNT)
      return NULL;
   if (active_scope)
      return active_scope->values[flag];
   return lco_flag_value_uncached(flag);
}

/* CHECK encodes the low four bits. Keep the diagnostic override's historical
 * base-0 parsing, including its zero result for a nonnumeric string. */
static uint8_t
parse_check_domain(const char *value)
{
   return strtoul(value, NULL, 0) & 0xfu;
}

uint32_t
lco_check_domain(void)
{
   return parse_check_domain(lco_flag_value(LCO_FLAG_CHECK_DOMAIN));
}

bool
lco_flag_bool(enum lco_flag flag)
{
   const char *value = lco_flag_value(flag);
   if (!value || !*value || lco_flag_spells_off(value) ||
       strcasecmp(value, "off") == 0)
      return false;
   char *end = NULL;
   const unsigned long number = strtoul(value, &end, 0);
   if (end && end != value && *end == '\0')
      return number != 0;
   return true;
}

int64_t
lco_flag_number_or(enum lco_flag flag, int64_t fallback)
{
   return debug_parse_num_option(lco_flag_value(flag), fallback);
}

int64_t
lco_flag_number(enum lco_flag flag)
{
   return lco_flag_number_or(flag, debug_parse_num_option(flags[flag].fallback, 0));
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

static uint32_t
lco_hash_key_part(uint32_t hash, const char *part)
{
   for (const char *p = part; *p; ++p)
      hash = (hash ^ (uint8_t)*p) * 16777619u;
   return hash * 16777619u; /* Include the string terminator. */
}

static bool
lco_env_name_matches(const char *entry, size_t length, const char *name)
{
   return strlen(name) == length && !memcmp(name, entry, length);
}

static bool
lco_env_has_classified_effect(const char *entry, size_t length)
{
   /* The compatibility alias contributes through the resolved tuning option. */
   if (lco_env_name_matches(entry, length, "LCO_RA_CONVEX_SPILL_ROUNDS"))
      return true;
   /* Retired settings have no effect on the product or its cache key. */
#define LCO_RETIRED(name) if (lco_env_name_matches(entry, length, #name)) return true;
#include "lco_retired_flags.def"
#undef LCO_RETIRED
   /* The pipeline ABI builder reads this trace directly after compilation. */
   if (lco_env_name_matches(entry, length, "LOONGVK_TRACE_GSFWD") ||
       lco_env_name_matches(entry, length, "LCO_DEBUG") ||
       lco_env_name_matches(entry, length, "LCO_DUMP") ||
       lco_env_name_matches(entry, length, "LCO_DUMP_NIR_BIN"))
      return true;
   for (unsigned f = 0; f < LCO_FLAG_COUNT; ++f)
      if (lco_env_name_matches(entry, length, flags[f].name))
         return true;
   for (unsigned c = 0; c < LCO_DEBUG_COUNT; ++c)
      if (lco_env_name_matches(entry, length, lco_debug_name(c)))
         return true;
   return false;
}

/* Hash compiler options by effective value. Other driver knobs under the
 * owned prefixes can affect specialization or ABI and still contribute. */
static uint32_t
lco_fingerprint_from_environ(const char *const *sample, uint64_t channels)
{
   uint32_t hash = 2166136261u;
   for (unsigned f = 0; f < LCO_FLAG_COUNT; ++f) {
      if (lco_flag_codegen_effect(f) == LCO_FLAG_EFFECT_DIAGNOSTIC)
         continue;
      const char *value = sample ? sample[f] : lco_flag_value_uncached(f);
      char number[32];
      if (f == LCO_FLAG_RA_SPILL_ROUNDS) {
         snprintf(number, sizeof(number), "%u", parse_ra_spill_rounds(value));
         value = number;
      } else if (f == LCO_FLAG_RA_RETRY_ATTEMPTS) {
         snprintf(number, sizeof(number), "%u", parse_retry_attempts(value));
         value = number;
      } else if (f == LCO_FLAG_CHECK_DOMAIN) {
         snprintf(number, sizeof(number), "%u", (unsigned)parse_check_domain(value));
         value = number;
      } else if (value && flags[f].syntax == LCO_SYNTAX_INTEGER) {
         char *end;
         long long parsed = strtoll(value, &end, 0);
         if (end == value) {
            value = flags[f].fallback;
         } else {
            snprintf(number, sizeof(number), "%lld", parsed);
            value = number;
         }
      }
      hash = lco_hash_key_part(hash, flags[f].name);
      hash = (hash ^ (value != NULL)) * 16777619u;
      if (value)
         hash = lco_hash_key_part(hash, value);
   }

   /* These channels change color exports or emit transform feedback stores. */
   const enum lco_debug_channel instrumentation[] = {
      LCO_DEBUG_COORDS, LCO_DEBUG_XFB_DIAG, LCO_DEBUG_XFB_DIAG3,
   };
   for (unsigned i = 0; i < sizeof(instrumentation) / sizeof(instrumentation[0]); ++i) {
      enum lco_debug_channel channel = instrumentation[i];
      if ((channels >> channel) & 1)
         hash = lco_hash_key_part(hash, lco_debug_name(channel));
   }

   extern char **environ;
   for (char **entry = environ; entry && *entry; ++entry) {
      if (lco_flags_is_owned(*entry) &&
          !lco_env_has_classified_effect(*entry, strcspn(*entry, "=")))
         hash ^= lco_hash_key_part(2166136261u, *entry);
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
   if (active_scope)
      return active_scope->fingerprint;
   if (__atomic_load_n(&lco_fingerprint_state, __ATOMIC_ACQUIRE) == 2)
      return __atomic_load_n(&lco_fingerprint_latched, __ATOMIC_RELAXED);

   const uint32_t value = lco_fingerprint_from_environ(NULL, lco_debug_sample());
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

bool
lco_flag_scope_begin(struct lco_flag_scope *scope)
{
   if (active_scope)
      return true;
   size_t bytes = 0;
   for (unsigned f = 0; f < LCO_FLAG_COUNT; ++f) {
      scope->values[f] = lco_flag_value_uncached(f);
      if (scope->values[f]) {
         size_t len = strlen(scope->values[f]) + 1;
         if (len > SIZE_MAX - bytes)
            return false;
         bytes += len;
      }
   }
   scope->storage = lco_malloc(bytes ? bytes : 1);
   if (!scope->storage)
      return false;
   char *cursor = scope->storage;
   for (unsigned f = 0; f < LCO_FLAG_COUNT; ++f) {
      if (!scope->values[f])
         continue;
      size_t len = strlen(scope->values[f]) + 1;
      memcpy(cursor, scope->values[f], len);
      scope->values[f] = cursor;
      cursor += len;
   }
   scope->debug_channels = lco_debug_sample();
   scope->fingerprint = lco_fingerprint_from_environ(scope->values, scope->debug_channels);
   __atomic_store_n(&lco_fingerprint_latched, scope->fingerprint, __ATOMIC_RELAXED);
   __atomic_store_n(&lco_fingerprint_state, 2, __ATOMIC_RELEASE);
   active_scope = scope;
   return true;
}

void
lco_flag_scope_end(struct lco_flag_scope *scope)
{
   if (active_scope == scope) {
      active_scope = NULL;
      lco_free(scope->storage);
   }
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
      const char *name = flags[flag].name;
      const char *effective = lco_flag_value((enum lco_flag)flag);
      fprintf(out, "  %s=%s\n", name, effective ? effective : "(unset)");
   }

   /* WP-33: the classification, one line per class.  Kept as a block after the
    * per-flag lines instead of a suffix on each of them: the per-flag format is
    * used in bug reports, and this is the part a
    * reader needs when asking "which of these can change my codegen?".
    *
    * WP-33b: the counts go through lco_flag_codegen_effect(), the accessor, so
    * the dump and any other caller cannot disagree about a switch's class
    * (before this the counts were read off the table directly and the accessor
    * had no caller at all). */
   unsigned effect_counts[3] = { 0, 0, 0 };
   for (unsigned flag = 0; flag < LCO_FLAG_COUNT; ++flag) {
      const enum lco_flag_effect effect =
         lco_flag_codegen_effect((enum lco_flag)flag);
      if ((unsigned)effect < 3)
         effect_counts[effect]++;
   }
   fprintf(out, "  effect summary: %u codegen, %u tune, %u diagnostic\n",
           effect_counts[LCO_FLAG_EFFECT_CODEGEN],
           effect_counts[LCO_FLAG_EFFECT_TUNE],
           effect_counts[LCO_FLAG_EFFECT_DIAGNOSTIC]);
   for (unsigned effect = 0; effect < 3; ++effect) {
      fprintf(out, "  %s:", lco_flag_effect_name((enum lco_flag_effect)effect));
      for (unsigned flag = 0; flag < LCO_FLAG_COUNT; ++flag) {
         if (lco_flag_codegen_effect((enum lco_flag)flag) ==
             (enum lco_flag_effect)effect)
            fprintf(out, " %s", flags[flag].name);
      }
      fputc('\n', out);
   }

   /* Driver-owned inputs can also contribute to specialization. */
   extern char **environ;
   bool header_written = false;
   for (char **entry = environ; entry && *entry; ++entry) {
      if (!lco_flags_is_owned(*entry))
         continue;
      const char *equals = strchr(*entry, '=');
      const size_t length = equals ? (size_t)(equals - *entry) : strlen(*entry);
      if (lco_env_has_classified_effect(*entry, length))
         continue;
      if (!header_written) {
         fprintf(out, "  (other driver policy in the current environment)\n");
         header_written = true;
      }
      fprintf(out, "  %.*s=%s\n", (int)length, *entry, equals ? equals + 1 : "");
   }
}
