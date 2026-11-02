/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* The mock winsys the CPU test suite drives the driver through: no GPU, no
 * kernel.  cs_submit only copies the IB out, bo_map hands back malloc'ed
 * storage, fences signal on demand, and every callback counts its calls so a
 * test can assert "the driver allocated exactly one IB" or "the BO list was
 * destroyed once".  Split out of test_loong_gallium.c so sibling test
 * binaries (and the DRM test) share one implementation. */

#ifndef LOONG_TEST_MOCK_H
#define LOONG_TEST_MOCK_H

#include "loonggpu/common/loong_cmd.h"
#include "loonggpu/common/loong_winsys.h"
#include "loong_context.h"
#include "loong_shader_cache.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "util/simple_mtx.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

struct mock_bo_storage;

/* Replay a submitted indirect buffer the way the command processor does: walk
 * its records, apply each write window to @state, and report how many dwords
 * the records covered (*@consumed), which the caller can compare with the
 * submitted length minus the tail.  This is the oracle for the record form -
 * a batch of deltas is only correct if replaying it reproduces, for every
 * record, the state block that record's draw was built from.  Returns false
 * when the stream does not parse. */
bool loong_test_replay_state(const uint32_t *ib, size_t ib_dwords,
                             uint32_t state[LOONG_DRAW_STATE_DWORDS],
                             size_t *consumed);

/* One failure counter for every CPU test binary that links this mock: the
 * CHECK() macro increments it and the runner reports it, so a mock-side
 * invariant (a BO must be unmapped before destroy, a VA must be freed) fails
 * the same run as a driver-side one. */
extern unsigned loong_test_failures;

/* Deny-all persistent-variant-cache hook: install on loong_screen(screen) so
 * counters do not depend on the user's shader cache directory. */
extern const struct loong_shader_cache_ops loong_test_deny_cache_ops;

#define CHECK(condition, message)                                              \
   do {                                                                        \
      if (!(condition)) {                                                      \
         fprintf(stderr, "FAIL: %s\n", message);                              \
         loong_test_failures++;                                                \
      }                                                                        \
   } while (0)

struct mock_winsys {
   struct loong_winsys base;
   struct loong_winsys_info info;
   unsigned destroys;
   unsigned bo_creates;
   unsigned bo_destroys;
   unsigned bo_maps;
   unsigned bo_unmaps;
   unsigned bo_imports;
   unsigned bo_exports;
   unsigned va_allocs;
   unsigned va_fixed_allocs;
   unsigned va_frees;
   unsigned va_maps;
   unsigned va_unmaps;
   unsigned cs_creates;
   unsigned cs_destroys;
   unsigned reset_queries;
   unsigned bo_list_creates;
   unsigned bo_list_updates;
   unsigned bo_list_destroys;
   unsigned submits;
   unsigned fence_waits;
   uint64_t last_ib_address;
   uint32_t last_ib_size;
   uint32_t last_residency_count;
   struct mock_bo *last_resident_bo;
   /* The whole submitted indirect buffer, not just its first envelope: a
    * batch's later records are deltas, so a test that wants to know what the
    * submission means has to replay all of it (loong_test_replay_state). */
   uint32_t last_ib[LOONG_BATCH_DRAW_CAPACITY * LOONG_FULL_STATE_IB_DWORDS];
   uint64_t last_fence_timeout;
   uint64_t bo_alignment;
   uint64_t next_gpu_va;
   uint64_t last_fixed_va;
   enum loong_bo_domain bo_domain;
   unsigned bo_flags;
   unsigned va_access;
   uint32_t next_bo_handle;
   struct mock_bo_storage *storages;
   /* When set, this winsys serves fixed-address objects from a registry
    * shared with other mock winsys instances, so tests can model two
    * screens on one kernel VM. */
   struct mock_fixed_registry *fixed_registry;
   bool fail_bo_create;
   bool fail_bo_import;
   bool fail_bo_export;
   bool fail_bo_map;
   bool null_bo_map;
   bool fail_va_alloc;
   bool fail_va_map;
   bool fail_cs_create;
   bool fail_reset_query;
   bool fail_bo_list_create;
   bool fail_submit;
   bool fence_signaled;
   /* Test-only: a blocking wait (timeout_ns != 0) signals the fence and
    * reports it signalled.  A real GPU signals asynchronously; the mock has no
    * worker, so this is how a test can leave a submission in flight and still
    * exercise a successful drain (the zero-timeout polls used by reaping and
    * by the access tracker's pruning are not affected). */
   bool fence_signal_on_wait;
   /* Waits that could block (timeout_ns != 0), i.e. the real drains, as
    * opposed to the zero-timeout polls reaping and tracker pruning use. */
   unsigned fence_blocking_waits;
   uint32_t reset_state;
   uint32_t reset_hangs;
   uint64_t reset_epoch;
   bool reclaim_safe; /* Explicit mock-only retirement/quiescence contract. */
};

struct mock_bo_storage {
   struct mock_bo_storage *next;
   struct mock_bo *bo;
   uint64_t size;
   unsigned references;
   uint32_t handle;
   uint8_t *data;
};

struct mock_bo {
   struct mock_winsys *ws;
   struct mock_bo_storage *storage;
   uint64_t size;
   uint64_t alignment;
   uint64_t gpu_address;
   unsigned map_count;
   uint8_t *data;
};

struct mock_va {
   struct mock_winsys *ws;
   struct mock_bo *mapped_bo;
   uint64_t address;
   uint64_t size;
   uint64_t alignment;
};

struct mock_cs_context {
   struct mock_winsys *ws;
   uint64_t epoch;
};

struct mock_bo_list {
   struct mock_winsys *ws;
   uint32_t count;
   struct mock_bo *bos[96];
};

struct mock_fence {
   struct mock_winsys *ws;
   unsigned references;
   bool signaled;
   uint64_t epoch;
};

/* One fixed-address object of a mock VM.  The registry stands in for the
 * kernel VM: entries are keyed by address and shared by every mock winsys
 * pointed at the same registry, exactly like the DRM winsys' per-(file,
 * address) singleton. */
struct mock_fixed {
   struct mock_fixed *next;
   uint64_t address;
   uint64_t size;
   unsigned refs;
   struct mock_bo *bo;
   struct mock_va *va;
   simple_mtx_t lock;
};

struct mock_fixed_registry {
   simple_mtx_t lock;
   struct mock_fixed *list;
};

/* Fixed-address object callbacks: a test installs them on a second mock so
 * two screens can model one kernel VM. */
int mock_fixed_bo_get(struct loong_winsys *ws_base, uint64_t address,
                      uint64_t size, uint64_t alignment,
                      struct loong_bo **out_bo, struct loong_va **out_va,
                      simple_mtx_t **out_lock, bool *created);
void mock_fixed_bo_put(struct loong_winsys *ws_base, uint64_t address);
/* Storage behind a BO handle, for a test that inspects bytes a submission
 * wrote. */
struct mock_bo_storage *mock_find_storage(struct mock_winsys *ws,
                                          uint32_t handle);

/* A mock winsys plus the screen and context created on top of it: the fixture
 * a context-driven subsystem test starts from.  destroy() on both, in order,
 * is what the mock's counter checks expect. */
struct loong_test_env {
   struct mock_winsys mock;
   struct pipe_screen *screen;
   struct pipe_context *ctx;
};

/* Flush + wait for the accumulated batch (mock fences signal on wait). */
void loong_test_flush_batch(struct pipe_context *ctx);

bool loong_test_env_init(struct loong_test_env *env);
void loong_test_env_fini(struct loong_test_env *env);

/* Reset @ws to the default mock state (all fences signaled, no injected
 * failures, all counters zero) and install the callback vtable. */
void mock_winsys_init(struct mock_winsys *ws);

#endif /* LOONG_TEST_MOCK_H */
