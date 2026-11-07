/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_flags.h"
#include "lco_alloc.h"

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static _Thread_local unsigned fail_after;
/* The ordinal the current injection was armed with, so a trace can name the
 * injection even after fail_after has counted down to zero. */
static _Thread_local unsigned fail_ordinal;
static _Thread_local bool accounting;
static _Thread_local size_t live_blocks;
/* Outstanding wrapper blocks.  A TU can call lco_free() on memory it got from
 * system malloc (the streamout kernel frees mixed NIR/program objects), so a
 * bare counter underflows.  Track the pointers themselves; a free of an
 * untracked pointer is ignored by the accounting. */
struct lco_alloc_block {
   void *ptr;
   size_t size;
   char kind; /* 'm' malloc, 'c' calloc, 'r' realloc */
   /* Call site, recorded only under LCO_ALLOC_TRACE so the hot path stays a
    * plain wrapper in production. */
   void *caller;
   /* Monotonic allocation order, so a caller can ask what appeared during one
    * phase (the live set itself is compacted on free and holds no order). */
   size_t serial;
};
static _Thread_local bool trace_callers;
static _Thread_local struct lco_alloc_scope *current_scope;
static _Thread_local size_t next_serial = 1;

static void *
lco_alloc_caller(void)
{
   return trace_callers ? __builtin_return_address(0) : NULL;
}
static _Thread_local struct lco_alloc_block *live_set;
static _Thread_local size_t live_capacity;
static _Thread_local void *caller_hint;

void
lco_alloc_caller_hint(void *caller)
{
   /* First writer wins: a factory records its caller, then the factory itself
    * records its own site; the outer attribution is the useful one. */
   if (trace_callers && !caller_hint)
      caller_hint = caller;
}

static size_t
lco_alloc_find(const void *ptr)
{
   for (size_t i = 0; i < live_blocks; ++i)
      if (live_set[i].ptr == ptr)
         return i;
   return SIZE_MAX;
}

static bool
lco_alloc_reserve(void)
{
   if (live_blocks == live_capacity) {
      const size_t capacity = live_capacity ? live_capacity * 2 : 16;
      struct lco_alloc_block *grown =
         realloc(live_set, capacity * sizeof(*grown));
      if (!grown)
         return false;
      live_set = grown;
      live_capacity = capacity;
   }
   return true;
}

static void
lco_alloc_track(void *ptr, size_t size, char kind)
{
   const void *caller = caller_hint ? caller_hint : lco_alloc_caller();
   caller_hint = NULL;
   for (struct lco_alloc_scope *scope = current_scope; scope; scope = scope->parent) {
      ++scope->allocations;
      scope->live_bytes += size;
      if (scope->peak_bytes < scope->live_bytes)
         scope->peak_bytes = scope->live_bytes;
   }
   live_set[live_blocks].ptr = ptr;
   live_set[live_blocks].size = size;
   live_set[live_blocks].kind = kind;
   live_set[live_blocks].caller = (void *)caller;
   live_set[live_blocks].serial = next_serial++;
   ++live_blocks;
}

static void
lco_alloc_untrack(size_t index)
{
   for (struct lco_alloc_scope *scope = current_scope; scope; scope = scope->parent) {
      if (live_set[index].serial >= scope->first_serial)
         scope->live_bytes -= live_set[index].size;
   }
   live_set[index] = live_set[--live_blocks];
}

/* Counts every allocation that returned NULL, injected or real.  A caller that
 * keeps going after one (the allocator has a conservative fallback for its
 * loop-carried pinning, for instance) can then tell whether a difference in the
 * generated code came from memory pressure instead of from the input. */
#include <execinfo.h>

static _Thread_local size_t failure_count;

static bool
lco_alloc_should_fail(void)
{
   if (!fail_after)
      return false;
   if (--fail_after == 0) {
      ++failure_count;
      /* LCO_ALLOC_FAIL_TRACE: which allocation failed, and the site that
       * asked for it.  The address is only meaningful inside the producing
       * binary (PIE): resolve it against the symbol table, e.g. with
       * addr2line -f -C after subtracting the load base. */
      if (lco_flag_value(LCO_FLAG_ALLOC_FAIL_TRACE)) {
         /* LCO_ALLOC_FAIL_ONLY=<nth> restricts the trace to one injection;
          * otherwise every injection prints a backtrace and buries the one
          * that is being investigated. */
         const char *only = lco_flag_value(LCO_FLAG_ALLOC_FAIL_ONLY);
         if (!only || (unsigned)strtoul(only, NULL, 10) == fail_ordinal) {
            void *frames[4];
            const int depth = backtrace(frames, 4);
            fprintf(stderr, "lco alloc fail #%zu (injection nth=%u)",
                    failure_count, fail_ordinal);
            backtrace_symbols_fd(frames, depth, 2);
         }
      }
      return true;
   }
   return false;
}

size_t
lco_alloc_failure_count(void)
{
   return failure_count;
}

void *
lco_malloc_external(size_t size)
{
   if (lco_alloc_should_fail())
      return NULL;
   void *ptr = malloc(size);
   if (!ptr && size)
      ++failure_count;
   return ptr;
}

void *
lco_malloc(size_t size)
{
   if (lco_alloc_should_fail())
      return NULL;
   if (accounting && !lco_alloc_reserve()) {
      ++failure_count;
      return NULL;
   }
   void *ptr = malloc(size);
   if (accounting && ptr)
      lco_alloc_track(ptr, size, 'm');
   if (!ptr && size)
      ++failure_count;
   return ptr;
}

void *
lco_calloc(size_t count, size_t size)
{
   if (lco_alloc_should_fail())
      return NULL;
   if (accounting && !lco_alloc_reserve()) {
      ++failure_count;
      return NULL;
   }
   void *ptr = calloc(count, size);
   if (accounting && ptr)
      lco_alloc_track(ptr, count * size, 'c');
   if (!ptr && count && size)
      ++failure_count;
   return ptr;
}

void *
lco_realloc(void *ptr, size_t size)
{
   if (lco_alloc_should_fail())
      return NULL;
   const size_t index = accounting && ptr ? lco_alloc_find(ptr) : SIZE_MAX;
   /* Reserve tracking space before realloc can take ownership of ptr. */
   if (accounting && index == SIZE_MAX && size && !lco_alloc_reserve()) {
      ++failure_count;
      return NULL;
   }
   if (!size) {
      if (index != SIZE_MAX)
         lco_alloc_untrack(index);
      free(ptr);
      return NULL;
   }
   void *grown = realloc(ptr, size);
   if (!grown) {
      ++failure_count;
      return NULL;
   }
   if (accounting) {
      if (index != SIZE_MAX)
         lco_alloc_untrack(index);
      lco_alloc_track(grown, size, 'r');
   }
   return grown;
}

void
lco_free(void *ptr)
{
   if (accounting && ptr) {
      const size_t index = lco_alloc_find(ptr);
      if (index != SIZE_MAX)
         lco_alloc_untrack(index);
   }
   free(ptr);
}

unsigned
lco_alloc_fail_after(unsigned nth)
{
   unsigned remaining = fail_after;
   fail_after = nth;
   fail_ordinal = nth;
   return remaining;
}

void
lco_alloc_accounting(bool enable)
{
   accounting = enable;
   trace_callers = enable && lco_flag_value(LCO_FLAG_ALLOC_TRACE);
   if (!enable) {
      free(live_set);
      live_set = NULL;
      live_capacity = 0;
      live_blocks = 0;
   }
}

void
lco_alloc_scope_begin(struct lco_alloc_scope *scope)
{
   *scope = (struct lco_alloc_scope){
      .parent = current_scope,
      .first_serial = next_serial,
      .enabled_accounting = !accounting,
   };
   if (scope->enabled_accounting)
      lco_alloc_accounting(true);
   current_scope = scope;
}

void
lco_alloc_scope_end(struct lco_alloc_scope *scope)
{
   current_scope = scope->parent;
   if (scope->enabled_accounting)
      lco_alloc_accounting(false);
}

void
lco_alloc_accounting_reset(void)
{
   free(live_set);
   live_set = NULL;
   live_capacity = 0;
   live_blocks = 0;
}

size_t
lco_alloc_live_blocks(void)
{
   return live_blocks;
}

size_t
lco_alloc_serial(void)
{
   return next_serial;
}

void
lco_alloc_dump_since(size_t since, FILE *out)
{
   if (!out || !accounting)
      return;
   size_t count = 0;
   for (size_t i = 0; i < live_blocks; ++i)
      if (live_set[i].serial >= since)
         ++count;
   fprintf(out, "lco alloc: %zu block(s) allocated since serial %zu\n", count,
           since);
   for (size_t i = 0; i < live_blocks; ++i) {
      if (live_set[i].serial < since)
         continue;
      fprintf(out, "  block %zu: %zu bytes (%c), serial %zu", i,
              live_set[i].size, live_set[i].kind, live_set[i].serial);
      if (live_set[i].caller)
         fprintf(out, " from lco_malloc+0x%lx",
                 (unsigned long)((const char *)live_set[i].caller -
                                 (const char *)lco_malloc));
      fprintf(out, "\n");
   }
}

void
lco_alloc_dump_live(FILE *out)
{
   if (!out || !accounting)
      return;
   fprintf(out, "lco alloc: %zu live block(s)\n", live_blocks);
   /* Sizes only: pointers move between runs, and a repeated size is what
    * identifies the structure that leaked. */
   for (size_t i = 0; i < live_blocks; ++i) {
      fprintf(out, "  block %zu: %zu bytes (%c)", i, live_set[i].size,
              live_set[i].kind);
      if (live_set[i].caller)
         fprintf(out, " from lco_malloc+0x%lx",
                 (unsigned long)((const char *)live_set[i].caller -
                                 (const char *)lco_malloc));
      fprintf(out, "\n");
   }
}
