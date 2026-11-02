/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * Ordering between a compute dispatch and the work that produced its inputs.
 *
 * The dispatch publishes its stream (writes WIDX) and rings the doorbell; from
 * that moment the device may start fetching.  Anything that wrote the
 * dispatch's bound memory has to have finished before that publication, and a
 * submission returning VK_SUCCESS is not that proof: a submission return only
 * orders the queue, it does not wait for completion.
 *
 * The wait is a conservative CPU wait on each distinct bound BO.  This file
 * holds only the decision and the dedup, so it can be exercised without a
 * device; the caller supplies the wait itself.
 */
#ifndef LOONGVK_CS_ORDER_H
#define LOONGVK_CS_ORDER_H

#include <stdbool.h>
#include <stdint.h>

#include <vulkan/vulkan.h>

struct loong_bo;

/* Returns 0 when @bo is idle, a negative errno otherwise. */
typedef int (*loongvk_cs_wait_fn)(void *ctx, struct loong_bo *bo);

/*
 * Wait for every distinct BO in @bos.  Repeated BOs are waited for once: a
 * dispatch that binds one image as both storage and sampled must not double the
 * wait.  The first failure stops the walk and is returned: work that cannot be
 * proven finished must not be published over.
 */
VkResult
loongvk_cs_wait_producers(struct loong_bo *const *bos, unsigned count,
                          loongvk_cs_wait_fn wait, void *ctx);

#endif /* LOONGVK_CS_ORDER_H */
