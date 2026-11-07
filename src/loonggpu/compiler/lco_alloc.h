/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_ALLOC_H
#define LCO_ALLOC_H

#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>

/* Allocation accounting and a deterministic single-failure hook for the
 * out-of-memory tests.  Production code never arms the hook; with it disabled
 * these are thin wrappers around the C allocator.  Keeping them here (instead
 * of a linker hook) lets the tests fail exactly one allocation inside the
 * pass under test and then check that every partially built structure is
 * released. */
void *lco_malloc(size_t size);
/* A driver-owned allocation released with free(), outside LCO accounting. */
void *lco_malloc_external(size_t size);
void *lco_calloc(size_t count, size_t size);
void *lco_realloc(void *ptr, size_t size);
void lco_free(void *ptr);

/* Fail the nth allocation after this call (1 = the next one), then disarm.
 * Zero disables the hook. Return the remaining count of the previous hook. */
unsigned lco_alloc_fail_after(unsigned nth);
/* How many allocations have returned NULL so far (injected failures included). */
size_t lco_alloc_failure_count(void);

/* Outstanding blocks allocated through the wrappers.  Accounting is off by
 * default so two concurrent compilations never race on a counter; a
 * single-threaded test enables it around the code it inspects. */
void lco_alloc_accounting(bool enable);
void lco_alloc_accounting_reset(void);
size_t lco_alloc_live_blocks(void);

/* Requested bytes of LCO wrapper allocations made within this scope.
 * The caller owns the scope and closes it on the same thread. */
struct lco_alloc_scope {
   struct lco_alloc_scope *parent;
   size_t first_serial, allocations, live_bytes, peak_bytes;
   bool enabled_accounting;
};

void lco_alloc_scope_begin(struct lco_alloc_scope *scope);
void lco_alloc_scope_end(struct lco_alloc_scope *scope);

/* Attribute the next tracked allocation to this caller instead of the
 * immediate one.  Wrappers that allocate on a caller's behalf (the
 * instruction factory) report their own caller so a leak names the site that
 * created the object, not the factory. */
void lco_alloc_caller_hint(void *caller);

/* Monotonic allocation counter: sample it before a phase and pass the value to
 * lco_alloc_dump_since() to see exactly what that phase left behind. */
size_t lco_alloc_serial(void);

/* Print the blocks still outstanding whose allocation serial is >= since. */
void lco_alloc_dump_since(size_t since, FILE *out);

/* Print the outstanding blocks with their sizes so a leak found by the
 * accounting can be attributed to a structure.  Does nothing unless accounting
 * is enabled. */
void lco_alloc_dump_live(FILE *out);

#endif
