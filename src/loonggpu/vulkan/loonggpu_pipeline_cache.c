/* SPDX-License-Identifier: MIT */
/*
 * Pipeline cache entry points.
 *
 * The cache object itself is Mesa's generic vk_pipeline_cache: it owns the
 * serialized-object set, the header UUID and the merge/export rules.  The
 * driver only has to define the entry points and the object type it wants to
 * store (compute shader binaries, see loonggpu_pipeline.c).
 */
#include "loonggpu_private.h"

#include "vk_common_entrypoints.h"

#include "loonggpu_entrypoints.h"

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreatePipelineCache(VkDevice device,
                             const VkPipelineCacheCreateInfo *pCreateInfo,
                             const VkAllocationCallbacks *pAllocator,
                             VkPipelineCache *pPipelineCache)
{
   return vk_common_CreatePipelineCache(device, pCreateInfo, pAllocator,
                                        pPipelineCache);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroyPipelineCache(VkDevice device, VkPipelineCache pipelineCache,
                              const VkAllocationCallbacks *pAllocator)
{
   vk_common_DestroyPipelineCache(device, pipelineCache, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetPipelineCacheData(VkDevice device, VkPipelineCache pipelineCache,
                              size_t *pDataSize, void *pData)
{
   return vk_common_GetPipelineCacheData(device, pipelineCache, pDataSize, pData);
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_MergePipelineCaches(VkDevice device, VkPipelineCache dstCache,
                             uint32_t srcCacheCount,
                             const VkPipelineCache *pSrcCaches)
{
   return vk_common_MergePipelineCaches(device, dstCache, srcCacheCount,
                                        pSrcCaches);
}
