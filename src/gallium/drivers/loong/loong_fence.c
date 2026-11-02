/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loong_fence.h"

#include "loong_screen.h"
#include "pipe/p_context.h"

static void
loong_pipe_fence_reference(struct pipe_screen *pscreen,
                           struct pipe_fence_handle **dst,
                           struct pipe_fence_handle *src)
{
   struct loong_winsys *ws = loong_screen(pscreen)->ws;
   ws->fence_reference((struct loong_fence **)dst,
                       (struct loong_fence *)src);
}

static bool
loong_pipe_fence_finish(struct pipe_screen *pscreen,
                        struct pipe_context *pctx,
                        struct pipe_fence_handle *fence,
                        uint64_t timeout_ns)
{
   struct loong_winsys *ws = loong_screen(pscreen)->ws;
   bool signaled = false;
   return !ws->fence_wait((struct loong_fence *)fence, timeout_ns,
                          &signaled) && signaled;
}

static int
loong_pipe_fence_get_fd(struct pipe_screen *pscreen,
                        struct pipe_fence_handle *fence)
{
   struct loong_winsys *ws = loong_screen(pscreen)->ws;
   int fd = -1;
   if (ws->fence_export_fd((struct loong_fence *)fence,
                           LOONG_FENCE_FD_SYNC_FILE, &fd))
      return -1;
   return fd;
}

void
loong_fence_screen_init(struct pipe_screen *screen)
{
   screen->fence_reference = loong_pipe_fence_reference;
   screen->fence_finish = loong_pipe_fence_finish;
   screen->fence_get_fd = loong_pipe_fence_get_fd;
}
