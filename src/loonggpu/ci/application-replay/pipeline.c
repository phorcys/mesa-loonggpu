/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE
#include <vulkan/vulkan.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static unsigned module_count;

static long long now_ns(clockid_t clock)
{
   struct timespec ts;
   if (clock_gettime(clock, &ts) != 0) exit(2);
   return ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

VKAPI_ATTR VkResult VKAPI_CALL
vkCreateShaderModule(VkDevice device, const VkShaderModuleCreateInfo *info,
                     const VkAllocationCallbacks *alloc, VkShaderModule *out)
{
   PFN_vkCreateShaderModule create = (PFN_vkCreateShaderModule)dlsym(RTLD_NEXT, "vkCreateShaderModule");
   if (getenv("VKMARK_CAPTURE_REQUEST")) {
      char path[64];
      snprintf(path, sizeof(path), "module-%u.spv", module_count);
      FILE *file = fopen(path, "wb");
      if (!file || fwrite(info->pCode, 1, info->codeSize, file) != info->codeSize || fclose(file)) exit(2);
   }
   module_count++;
   return create(device, info, alloc, out);
}

VKAPI_ATTR VkResult VKAPI_CALL
vkCreateDescriptorSetLayout(VkDevice device, const VkDescriptorSetLayoutCreateInfo *info,
                            const VkAllocationCallbacks *alloc, VkDescriptorSetLayout *out)
{
   PFN_vkCreateDescriptorSetLayout create = (PFN_vkCreateDescriptorSetLayout)dlsym(RTLD_NEXT, "vkCreateDescriptorSetLayout");
   for (unsigned i = 0; i < info->bindingCount; ++i) {
      const VkDescriptorSetLayoutBinding *b = &info->pBindings[i];
      printf("descriptor binding=%u type=%u count=%u stages=%u\n",
             b->binding, b->descriptorType, b->descriptorCount, b->stageFlags);
   }
   return create(device, info, alloc, out);
}

VKAPI_ATTR VkResult VKAPI_CALL
vkCreateRenderPass(VkDevice device, const VkRenderPassCreateInfo *info,
                   const VkAllocationCallbacks *alloc, VkRenderPass *out)
{
   PFN_vkCreateRenderPass create = (PFN_vkCreateRenderPass)dlsym(RTLD_NEXT, "vkCreateRenderPass");
   for (unsigned i = 0; i < info->attachmentCount; ++i) {
      const VkAttachmentDescription *a = &info->pAttachments[i];
      printf("attachment format=%u samples=%u load=%u store=%u initial=%u final=%u\n",
             a->format, a->samples, a->loadOp, a->storeOp, a->initialLayout, a->finalLayout);
   }
   return create(device, info, alloc, out);
}

VKAPI_ATTR VkResult VKAPI_CALL
vkCreateGraphicsPipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                          const VkGraphicsPipelineCreateInfo *infos,
                          const VkAllocationCallbacks *alloc, VkPipeline *pipelines)
{
   PFN_vkCreateGraphicsPipelines create = (PFN_vkCreateGraphicsPipelines)dlsym(RTLD_NEXT, "vkCreateGraphicsPipelines");
   if (count != 1 || cache != VK_NULL_HANDLE || module_count != 2) exit(2);
   const VkGraphicsPipelineCreateInfo *p = infos;
   const VkPipelineVertexInputStateCreateInfo *vi = p->pVertexInputState;
   const VkPipelineViewportStateCreateInfo *vp = p->pViewportState;
   printf("pipeline stages=%u topology=%u cull=%u front=%u samples=%u depth=%u blend=%u color_mask=%u subpass=%u\n",
          p->stageCount, p->pInputAssemblyState->topology, p->pRasterizationState->cullMode,
          p->pRasterizationState->frontFace, p->pMultisampleState->rasterizationSamples,
          p->pDepthStencilState ? p->pDepthStencilState->depthTestEnable : 0,
          p->pColorBlendState->pAttachments[0].blendEnable, p->pColorBlendState->pAttachments[0].colorWriteMask,
          p->subpass);
   for (unsigned i = 0; i < p->stageCount; i++)
      printf("stage flags=%u entry=%s specialization=%u\n", p->pStages[i].stage, p->pStages[i].pName,
             p->pStages[i].pSpecializationInfo != NULL);
   for (unsigned i = 0; i < vi->vertexBindingDescriptionCount; i++) {
      const VkVertexInputBindingDescription *b = &vi->pVertexBindingDescriptions[i];
      printf("vertex binding=%u stride=%u rate=%u\n", b->binding, b->stride, b->inputRate);
   }
   for (unsigned i = 0; i < vi->vertexAttributeDescriptionCount; i++) {
      const VkVertexInputAttributeDescription *a = &vi->pVertexAttributeDescriptions[i];
      printf("attribute location=%u binding=%u format=%u offset=%u\n", a->location, a->binding, a->format, a->offset);
   }
   printf("viewport width=%.0f height=%.0f scissor_w=%u scissor_h=%u\n",
          vp->pViewports[0].width, vp->pViewports[0].height, vp->pScissors[0].extent.width, vp->pScissors[0].extent.height);
   long long cpu = now_ns(CLOCK_PROCESS_CPUTIME_ID);
   long long wall = now_ns(CLOCK_MONOTONIC);
   VkResult ret = create(device, cache, count, infos, alloc, pipelines);
   wall = now_ns(CLOCK_MONOTONIC) - wall;
   cpu = now_ns(CLOCK_PROCESS_CPUTIME_ID) - cpu;
   printf("request rc=%d cpu_ns=%lld wall_ns=%lld\n", ret, cpu, wall);
   /* End this compile-only application replay before it records or submits a frame. */
   if (ret == VK_SUCCESS) vkDestroyPipeline(device, pipelines[0], alloc);
   fflush(NULL);
   _Exit(ret == VK_SUCCESS ? 0 : 1);
}

VKAPI_ATTR VkResult VKAPI_CALL
vkQueueSubmit(VkQueue queue, uint32_t count, const VkSubmitInfo *submits, VkFence fence)
{
   fputs("unexpected queue submission before graphics pipeline\n", stderr);
   _Exit(3);
}
