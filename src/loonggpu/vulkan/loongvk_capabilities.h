/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * Capability table: which extension/feature rows this driver advertises, why,
 * and whether that advertisement counts as conformance.
 *
 * A capability is advertised only once its implementation exists and its CTS
 * rows pass.  A row that is advertised so that an application starts is marked
 * as such: experimental, off by default, and never part of a conformance
 * result.
 */

#ifndef LOONGVK_CAPABILITIES_H
#define LOONGVK_CAPABILITIES_H

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

enum loongvk_capability_state {
   /* Implemented and covered by CTS rows that pass: may be advertised by
    * default, and counts as conformance. */
   LOONGVK_CAPABILITY_IMPLEMENTED,
   /* Runs, but its CTS row set does not pass yet: the capability is advertised
    * only through @gate and never counts as a conformance result. */
   LOONGVK_CAPABILITY_EXPERIMENTAL,
   /* Nothing implements it: never advertised, whatever the environment says. */
   LOONGVK_CAPABILITY_UNIMPLEMENTED,
};

struct loongvk_capability {
   /* Extension or feature name, spelled the way the spec does. */
   const char *name;
   enum loongvk_capability_state state;
   /* Environment switch that enables an EXPERIMENTAL row; NULL for a row that
    * is enabled by state alone (always for IMPLEMENTED, never for
    * EXPERIMENTAL). */
   const char *gate;
   /* Where the implementation lives (file:symbol). */
   const char *implementation;
   /* What makes @state true: the rows that pass, or the defect that keeps the
    * row out. */
   const char *note;
};

extern const struct loongvk_capability loongvk_capabilities[];
extern const unsigned loongvk_capabilities_count;

/* Look a row up by name; NULL when the name is not in the table. */
const struct loongvk_capability *loongvk_capability_find(const char *name);

/* Is this capability advertised right now?
 *
 * Fail closed: an unknown name is not advertised, an UNIMPLEMENTED row is never
 * advertised, an IMPLEMENTED row is, and an EXPERIMENTAL row only through its
 * gate and never in conformance mode.  Driver code must ask this instead of
 * writing a literal into the extension/feature table, so the table stays the
 * single place where an advertisement is decided.
 */
bool loongvk_capability_enabled(const char *name);

/* Conformance mode: LOONGVK_CONFORMANCE=1 turns every non-conformance
 * advertisement off, so a CTS run reports what the driver can actually claim
 * instead of what it can be talked into exposing. */
bool loongvk_capability_conformance_mode(void);

/* True when the row may be counted in a conformance result: IMPLEMENTED, and
 * not advertised through a gate. */
bool loongvk_capability_is_conformance(const char *name);

#ifdef __cplusplus
}
#endif

#endif /* LOONGVK_CAPABILITIES_H */
