/* Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT */
#include "loong_winsys.h"

#include <stdio.h>
#include <stdlib.h>

/* Diagnostics do not own resources or depend on a particular DRM backend. */
void
loong_bo_alloc_trace_used(const char *tag, uint64_t used, uint64_t size,
                          const void *bo)
{
   const char *path = getenv("LOONG_DUMP_VAMAP_FILE");
   if (!path && !getenv("LOONG_DUMP_VAMAP"))
      return;
   FILE *stream = path ? fopen(path, "a") : stderr;
   if (!stream)
      return;
   fprintf(stream, "loong: BO %p purpose=%s used=%llu size=%llu\n", bo,
           tag ? tag : "unknown", (unsigned long long)used,
           (unsigned long long)size);
   if (path)
      fclose(stream);
}

void
loong_bo_alloc_trace(const char *tag, uint64_t size, const void *bo)
{
   loong_bo_alloc_trace_used(tag, size, size, bo);
}
