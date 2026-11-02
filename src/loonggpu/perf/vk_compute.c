/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * loonggpu_vk_compute - GPU-side timing for the LCO compute corpus.
 *
 * The graphics half of the corpus (gl_perf.c) brackets draws with a hardware
 * timestamp.  This driver exposes no Vulkan timestamp (loongvk_query.c: the
 * LG200 has no native timestamp register, so VkQueryPool timestamps are host
 * clocks), so the compute half measures a GPU-bound batch instead: the same
 * dispatch recorded N times into one command buffer, submitted once, and timed
 * from submit to fence signal with a monotonic clock.  The report is
 * nanoseconds per dispatch and per work item, plus a verification of every
 * output word against a CPU reference - a timing win cannot hide a wrong
 * result.
 *
 * Usage:
 *   loonggpu_vk_compute --spv FILE --kernel NAME --verify KIND
 *                       --count N --local L --iterations K [--csv]
 *
 * The kernel must follow the corpus convention: binding 0 is the input SSBO
 * (uint[]), binding 1 the output SSBO (uint[]), binding 2 a 16-byte UBO
 * { n, seed, p0, p1 }, and one invocation handles one element.
 */

#include <vulkan/vulkan.h>

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_LOCAL 1024

static const char *kernel_name = "kernel";
static const char *verify_kind = "none";
static unsigned count = 65536;
static unsigned local = 64;
static unsigned iterations = 64;
static bool csv;

static void
die(const char *what, VkResult result)
{
   fprintf(stderr, "loonggpu_vk_compute: %s%s%s\n", what,
           result == VK_SUCCESS ? "" : ": VkResult ",
           result == VK_SUCCESS ? "" : "");
   if (result != VK_SUCCESS)
      fprintf(stderr, "  (VkResult %d)\n", (int)result);
   exit(1);
}

static double
monotonic_ns(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static unsigned
lcg(unsigned *state)
{
   *state = *state * 1664525u + 1013904223u;
   return *state;
}

static void *
read_file(const char *path, size_t *size)
{
   FILE *file = fopen(path, "rb");
   if (!file) {
      fprintf(stderr, "loonggpu_vk_compute: cannot open %s\n", path);
      exit(1);
   }
   fseek(file, 0, SEEK_END);
   const long length = ftell(file);
   fseek(file, 0, SEEK_SET);
   void *data = malloc((size_t)length);
   if (!data || fread(data, 1, (size_t)length, file) != (size_t)length) {
      fprintf(stderr, "loonggpu_vk_compute: cannot read %s\n", path);
      exit(1);
   }
   fclose(file);
   *size = (size_t)length;
   return data;
}

/* ---- the CPU references, written to match the kernels word for word ---- */

static unsigned
reference(uint32_t *in, unsigned i, unsigned n, unsigned seed)
{
   const uint32_t a = in[i];
   if (!strcmp(verify_kind, "copy"))
      return a;
   if (!strcmp(verify_kind, "branchy")) {
      uint32_t v = a;
      uint32_t acc = 0u;
      uint32_t k = 0u;
      while (k < 16u) {
         if ((v & 7u) == 0u && k > 2u)
            break;
         if ((v & 3u) == 1u) {
            acc += v * (k + 1u);
            k += 2u;
            continue;
         }
         for (uint32_t j = 0u; j < 3u; ++j)
            acc ^= (v >> (j + k) % 29u) + k;
         acc = acc * 1664525u + 1013904223u;
         k++;
      }
      return acc;
   }
   if (!strcmp(verify_kind, "hash")) {
      uint32_t v = a ^ seed;
      for (uint32_t k = 0u; k < 32u; ++k) {
         v ^= v << 13;
         v ^= v >> 17;
         v ^= v << 5;
         v += k * 2654435761u;
         v = (v << 7) | (v >> 25);
      }
      return v;
   }
   if (!strcmp(verify_kind, "pressure")) {
      uint32_t s = a + seed;
      uint32_t v[40];
      v[0] = s + 1u;  v[1] = s * 3u + 2u;  v[2] = s ^ 5u;   v[3] = s + 7u;
      v[4] = s * 11u; v[5] = s ^ 13u;      v[6] = s + 17u;  v[7] = s * 19u;
      v[8] = s ^ 23u; v[9] = s + 29u;      v[10] = s * 31u; v[11] = s ^ 37u;
      v[12] = s + 41u; v[13] = s * 43u;    v[14] = s ^ 47u; v[15] = s + 53u;
      v[16] = s * 59u; v[17] = s ^ 61u;    v[18] = s + 67u; v[19] = s * 71u;
      v[20] = s ^ 73u; v[21] = s + 79u;    v[22] = s * 83u; v[23] = s ^ 89u;
      v[24] = s + 97u; v[25] = s * 101u;   v[26] = s ^ 103u; v[27] = s + 107u;
      v[28] = s * 109u; v[29] = s ^ 113u;  v[30] = s + 127u; v[31] = s * 131u;
      v[32] = s ^ 137u; v[33] = s + 139u;  v[34] = s * 149u; v[35] = s ^ 151u;
      v[36] = s + 157u; v[37] = s * 163u;  v[38] = s ^ 167u; v[39] = s + 173u;
      /* The shader's chain is sequential: v0 is already updated when v39 reads
       * it, so the reference updates in place in the same order. */
      for (uint32_t k = 0u; k < 8u; ++k) {
         const uint32_t m = k * 7u + 3u;
         for (unsigned j = 0; j < 40; ++j)
            v[j] = v[j] * m + v[(j + 1) % 40];
      }
      uint32_t sum = 0u;
      for (unsigned j = 0; j < 40; ++j)
         sum += v[j];
      return sum;
   }
   (void)n;
   return 0;
}

/* The batch kernel reads four words per invocation and writes their weighted
 * sum into the first of them, so its reference needs the input array too.  The
 * reads of one invocation cover words no other invocation writes
 * (base = 4 * i), which is what makes the kernel race-free. */
static void
reference_batch(uint32_t *in, uint32_t *out, unsigned n, unsigned seed)
{
   const unsigned q = n / 4u;
   for (unsigned i = 0; i < n && q; ++i)
      out[i] = in[i] * 3u + in[(i + q) % n] * 5u + in[(i + 2u * q) % n] * 7u +
               in[(i + 3u * q) % n] * 11u;
}

/* The LDS kernel reads its neighbours, so its reference needs the whole array. */
static void
reference_lds(uint32_t *in, uint32_t *out, unsigned n, unsigned seed)
{
   enum { TILE = 64 };
   uint32_t tile[TILE];
   for (unsigned base = 0; base < n; base += TILE) {
      const unsigned lanes = (n - base < TILE) ? n - base : TILE;
      for (unsigned lane = 0; lane < lanes; ++lane)
         tile[lane] = in[base + lane] * 3u + seed;
      /* Both reads happen after the first barrier and before the second
       * store, so they see the tile as written above - not as rewritten by an
       * earlier lane of this loop (writing tile[] in place here was the bug in
       * the first version of this reference: lane 63 read lane 0's new value). */
      for (unsigned lane = 0; lane < lanes; ++lane) {
         const uint32_t mine = tile[lane];
         const uint32_t other = (lanes == TILE) ? tile[(lane + 1u) & 63u]
                                                : tile[lane];
         out[base + lane] = (mine ^ other) + mine;
      }
   }
}

int
main(int argc, char **argv)
{
   const char *spv_path = NULL;
   for (int i = 1; i < argc; ++i) {
      if (!strcmp(argv[i], "--spv") && i + 1 < argc)
         spv_path = argv[++i];
      else if (!strcmp(argv[i], "--kernel") && i + 1 < argc)
         kernel_name = argv[++i];
      else if (!strcmp(argv[i], "--verify") && i + 1 < argc)
         verify_kind = argv[++i];
      else if (!strcmp(argv[i], "--count") && i + 1 < argc)
         count = (unsigned)strtoul(argv[++i], NULL, 0);
      else if (!strcmp(argv[i], "--local") && i + 1 < argc)
         local = (unsigned)strtoul(argv[++i], NULL, 0);
      else if (!strcmp(argv[i], "--iterations") && i + 1 < argc)
         iterations = (unsigned)strtoul(argv[++i], NULL, 0);
      else if (!strcmp(argv[i], "--csv"))
         csv = true;
      else {
         fprintf(stderr, "usage: %s --spv FILE --kernel NAME --verify KIND"
                         " --count N --local L --iterations K [--csv]\n",
                 argv[0]);
         return 2;
      }
   }
   if (!spv_path) {
      fprintf(stderr, "loonggpu_vk_compute: --spv is required\n");
      return 2;
   }
   if (local == 0 || local > MAX_LOCAL) {
      fprintf(stderr, "loonggpu_vk_compute: --local must be 1..%d\n", MAX_LOCAL);
      return 2;
   }
   if (iterations == 0 || count == 0) {
      fprintf(stderr, "loonggpu_vk_compute: --iterations and --count must be"
                      " positive\n");
      return 2;
   }

   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "loonggpu_vk_compute",
      .apiVersion = VK_API_VERSION_1_0,
   };
   VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance = VK_NULL_HANDLE;
   VkResult result = vkCreateInstance(&instance_info, NULL, &instance);
   if (result != VK_SUCCESS)
      die("vkCreateInstance", result);

   uint32_t physical_count = 0;
   result = vkEnumeratePhysicalDevices(instance, &physical_count, NULL);
   if (result != VK_SUCCESS || physical_count == 0)
      die("no Vulkan physical device", result);
   VkPhysicalDevice *physicals = calloc(physical_count, sizeof(*physicals));
   vkEnumeratePhysicalDevices(instance, &physical_count, physicals);
   VkPhysicalDevice physical = physicals[0];
   free(physicals);

   VkPhysicalDeviceProperties properties;
   vkGetPhysicalDeviceProperties(physical, &properties);

   uint32_t family_count = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, NULL);
   VkQueueFamilyProperties *families = calloc(family_count, sizeof(*families));
   vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, families);
   uint32_t family = UINT32_MAX;
   for (uint32_t i = 0; i < family_count; ++i)
      if (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
         family = i;
         break;
      }
   free(families);
   if (family == UINT32_MAX)
      die("no compute queue", VK_SUCCESS);

   const float priority = 1.0f;
   VkDeviceQueueCreateInfo queue_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = family,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue_info,
   };
   VkDevice device = VK_NULL_HANDLE;
   result = vkCreateDevice(physical, &device_info, NULL, &device);
   if (result != VK_SUCCESS)
      die("vkCreateDevice", result);
   VkQueue queue = VK_NULL_HANDLE;
   vkGetDeviceQueue(device, family, 0, &queue);

   const VkDeviceSize bytes = (VkDeviceSize)count * sizeof(uint32_t);
   struct buffer {
      VkBuffer buffer;
      VkDeviceMemory memory;
      void *map;
   } in = {0}, out = {0}, params = {0};
   struct buffer *buffers[3] = { &in, &out, &params };
   const VkDeviceSize sizes[3] = { bytes, bytes, 16 };
   for (unsigned i = 0; i < 3; ++i) {
      VkBufferCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = sizes[i],
         .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                  VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
         .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      };
      result = vkCreateBuffer(device, &info, NULL, &buffers[i]->buffer);
      if (result != VK_SUCCESS)
         die("vkCreateBuffer", result);
      VkMemoryRequirements requirements;
      vkGetBufferMemoryRequirements(device, buffers[i]->buffer, &requirements);
      VkPhysicalDeviceMemoryProperties memory;
      vkGetPhysicalDeviceMemoryProperties(physical, &memory);
      uint32_t type = UINT32_MAX;
      const VkMemoryPropertyFlags wanted =
         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
      for (uint32_t k = 0; k < memory.memoryTypeCount; ++k)
         if ((requirements.memoryTypeBits & (1u << k)) &&
             (memory.memoryTypes[k].propertyFlags & wanted) == wanted) {
            type = k;
            break;
         }
      if (type == UINT32_MAX)
         die("no host-visible coherent memory type", VK_SUCCESS);
      VkMemoryAllocateInfo allocate = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = requirements.size,
         .memoryTypeIndex = type,
      };
      result = vkAllocateMemory(device, &allocate, NULL, &buffers[i]->memory);
      if (result != VK_SUCCESS)
         die("vkAllocateMemory", result);
      result = vkBindBufferMemory(device, buffers[i]->buffer,
                                  buffers[i]->memory, 0);
      if (result != VK_SUCCESS)
         die("vkBindBufferMemory", result);
      result = vkMapMemory(device, buffers[i]->memory, 0, sizes[i], 0,
                           &buffers[i]->map);
      if (result != VK_SUCCESS)
         die("vkMapMemory", result);
   }

   uint32_t *input = in.map;
   uint32_t *output = out.map;
   uint32_t *uniform = params.map;
   unsigned state = 0x12345678u;
   for (unsigned i = 0; i < count; ++i)
      input[i] = lcg(&state) ^ (i * 2654435761u);
   const unsigned seed = 0x9e3779b9u;
   uniform[0] = count;
   uniform[1] = seed;
   uniform[2] = 0;
   uniform[3] = 0;
   memset(output, 0, bytes);

   VkDescriptorSetLayoutBinding bindings[3] = {
      { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
      { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
      { .binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
   };
   VkDescriptorSetLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 3,
      .pBindings = bindings,
   };
   VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
   result = vkCreateDescriptorSetLayout(device, &layout_info, NULL, &set_layout);
   if (result != VK_SUCCESS)
      die("vkCreateDescriptorSetLayout", result);

   VkDescriptorPoolSize pool_sizes[2] = {
      { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 2 },
      { .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1 },
   };
   VkDescriptorPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 2,
      .pPoolSizes = pool_sizes,
   };
   VkDescriptorPool pool = VK_NULL_HANDLE;
   result = vkCreateDescriptorPool(device, &pool_info, NULL, &pool);
   if (result != VK_SUCCESS)
      die("vkCreateDescriptorPool", result);
   VkDescriptorSetAllocateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &set_layout,
   };
   VkDescriptorSet set = VK_NULL_HANDLE;
   result = vkAllocateDescriptorSets(device, &set_info, &set);
   if (result != VK_SUCCESS)
      die("vkAllocateDescriptorSets", result);
   VkDescriptorBufferInfo in_info = { .buffer = in.buffer, .range = bytes };
   VkDescriptorBufferInfo out_info = { .buffer = out.buffer, .range = bytes };
   VkDescriptorBufferInfo params_info = { .buffer = params.buffer, .range = 16 };
   VkWriteDescriptorSet writes[3] = {
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
        .dstBinding = 0, .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo = &in_info },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
        .dstBinding = 1, .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo = &out_info },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
        .dstBinding = 2, .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        .pBufferInfo = &params_info },
   };
   vkUpdateDescriptorSets(device, 3, writes, 0, NULL);

   size_t code_size = 0;
   void *code = read_file(spv_path, &code_size);
   VkShaderModuleCreateInfo module_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = code_size,
      .pCode = code,
   };
   VkShaderModule module = VK_NULL_HANDLE;
   result = vkCreateShaderModule(device, &module_info, NULL, &module);
   if (result != VK_SUCCESS)
      die("vkCreateShaderModule", result);
   free(code);

   VkPipelineLayoutCreateInfo pipeline_layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
   };
   VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
   result = vkCreatePipelineLayout(device, &pipeline_layout_info, NULL,
                                   &pipeline_layout);
   if (result != VK_SUCCESS)
      die("vkCreatePipelineLayout", result);
   VkComputePipelineCreateInfo pipeline_info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = module,
         .pName = "main",
      },
      .layout = pipeline_layout,
   };
   VkPipeline pipeline = VK_NULL_HANDLE;
   result = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline_info,
                                     NULL, &pipeline);
   if (result != VK_SUCCESS)
      die("vkCreateComputePipelines", result);

   VkCommandPoolCreateInfo command_pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = family,
   };
   VkCommandPool command_pool = VK_NULL_HANDLE;
   result = vkCreateCommandPool(device, &command_pool_info, NULL, &command_pool);
   if (result != VK_SUCCESS)
      die("vkCreateCommandPool", result);
   VkCommandBufferAllocateInfo command_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = command_pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer command = VK_NULL_HANDLE;
   result = vkAllocateCommandBuffers(device, &command_info, &command);
   if (result != VK_SUCCESS)
      die("vkAllocateCommandBuffers", result);
   VkFenceCreateInfo fence_info = {
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
   };
   VkFence fence = VK_NULL_HANDLE;
   result = vkCreateFence(device, &fence_info, NULL, &fence);
   if (result != VK_SUCCESS)
      die("vkCreateFence", result);

   const unsigned groups = (count + local - 1) / local;
   VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   result = vkBeginCommandBuffer(command, &begin);
   if (result != VK_SUCCESS)
      die("vkBeginCommandBuffer", result);
   vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE,
                           pipeline_layout, 0, 1, &set, 0, NULL);
   for (unsigned i = 0; i < iterations; ++i) {
      vkCmdDispatch(command, groups, 1, 1);
      /* Dispatch N+1 may read what N wrote (the LDS kernel does not, but the
       * corpus convention allows it), so order them with a barrier rather than
       * letting the batch measure a pipeline overlap the kernels do not have. */
      VkMemoryBarrier barrier = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
         .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
         .dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                          VK_ACCESS_SHADER_WRITE_BIT,
      };
      vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                           &barrier, 0, NULL, 0, NULL);
   }
   result = vkEndCommandBuffer(command);
   if (result != VK_SUCCESS)
      die("vkEndCommandBuffer", result);

   VkSubmitInfo submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &command,
   };
   /* One warm-up submission so pipeline creation and the first touch of the
    * buffers are not part of the measurement. */
   result = vkQueueSubmit(queue, 1, &submit, fence);
   if (result != VK_SUCCESS)
      die("vkQueueSubmit (warm-up)", result);
   result = vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
   if (result != VK_SUCCESS)
      die("vkWaitForFences (warm-up)", result);
   vkResetFences(device, 1, &fence);

   const double start = monotonic_ns();
   result = vkQueueSubmit(queue, 1, &submit, fence);
   if (result != VK_SUCCESS)
      die("vkQueueSubmit", result);
   result = vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
   if (result != VK_SUCCESS)
      die("vkWaitForFences", result);
   const double elapsed = monotonic_ns() - start;

   unsigned mismatches = 0;
   unsigned first_bad = 0;
   if (!strcmp(verify_kind, "batch")) {
      uint32_t *expected = calloc(count, sizeof(*expected));
      reference_batch(input, expected, count, seed);
      for (unsigned i = 0; i < count; ++i)
         if (output[i] != expected[i]) {
            if (mismatches == 0)
               first_bad = i;
            ++mismatches;
         }
      free(expected);
   } else if (!strcmp(verify_kind, "lds")) {
      uint32_t *expected = calloc(count, sizeof(*expected));
      reference_lds(input, expected, count, seed);
      for (unsigned i = 0; i < count; ++i)
         if (output[i] != expected[i]) {
            if (mismatches == 0)
               first_bad = i;
            ++mismatches;
         }
      free(expected);
   } else if (strcmp(verify_kind, "none")) {
      for (unsigned i = 0; i < count; ++i) {
         const unsigned expected = reference(input, i, count, seed);
         if (output[i] != expected) {
            if (mismatches == 0)
               first_bad = i;
            ++mismatches;
         }
      }
   }

   const double per_dispatch = elapsed / iterations;
   const double per_item = per_dispatch / count;
   if (csv) {
      printf("%s,%u,%u,%u,%u,%.1f,%.4f,%u,%u\n", kernel_name, count, local,
             groups, iterations, per_dispatch, per_item, mismatches, first_bad);
   } else {
      printf("kernel=%-9s device=%s count=%u local=%u groups=%u iters=%u "
             "ns_dispatch=%.1f ns_item=%.4f mismatches=%u%s%u\n",
             kernel_name, properties.deviceName, count, local, groups,
             iterations, per_dispatch, per_item, mismatches,
             mismatches ? " first_bad=" : "", mismatches ? first_bad : 0);
   }
   vkDeviceWaitIdle(device);
   return mismatches ? 3 : 0;
}
