/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "vk_common_entrypoints.h"
#include "vk_device.h"
#include "vk_instance.h"
#include "vk_physical_device.h"
#include "vk_pipeline_cache.h"

#include "util/blob.h"
#include "util/set.h"

#include <stdio.h>

struct test_object {
   struct vk_pipeline_cache_object base;
   bool supported;
   uint32_t value;
};

static unsigned failures;

static void
check(bool condition, const char *message)
{
   if (!condition) {
      fprintf(stderr, "%s\n", message);
      failures++;
   }
}

static bool
serialize(struct vk_pipeline_cache_object *base, struct blob *blob)
{
   struct test_object *object = container_of(base, struct test_object, base);
   if (!object->supported)
      return false;
   return blob_write_uint32(blob, object->value);
}

static const struct vk_pipeline_cache_object_ops object_ops = {
   .serialize = serialize,
};

static void
test_export(struct vk_device *device, bool supported, bool unsupported,
            bool reverse)
{
   struct vk_pipeline_cache cache = {0};
   vk_object_base_init(device, &cache.base, VK_OBJECT_TYPE_PIPELINE_CACHE);
   cache.base.client_visible = true;
   simple_mtx_init(&cache.lock, mtx_plain);
   cache.object_cache = _mesa_set_create(NULL, NULL, _mesa_key_pointer_equal);
   struct test_object objects[2] = {
      {.supported = true, .value = 0x12345678},
      {.supported = false},
   };
   for (unsigned i = 0; i < 2; i++) {
      vk_pipeline_cache_object_init(device, &objects[i].base, &object_ops,
                                     &objects[i].value, sizeof(uint32_t));
      if (i == 0 ? supported : unsupported)
         _mesa_set_add_pre_hashed(cache.object_cache,
                                  (i ^ reverse) ? 15 : 0, &objects[i].base);
   }

   VkPipelineCache handle = vk_pipeline_cache_to_handle(&cache);
   VkDevice dev = vk_device_to_handle(device);
   size_t size = 0;
   check(vk_common_GetPipelineCacheData(dev, handle, &size, NULL) == VK_SUCCESS,
         "cache size query failed");
   uint8_t *data = malloc(size + 16);
   memset(data, 0x5a, size + 16);
   size_t written = size;
   check(vk_common_GetPipelineCacheData(dev, handle, &written, data) == VK_SUCCESS,
         "exact cache size could not export objects that support serialization");
   check(written == size, "cache export disagreed with its size query");
   for (unsigned i = 0; i < 16; i++)
      check(data[size + i] == 0x5a, "cache export overwrote its trailing guard");

   struct blob_reader reader;
   blob_reader_init(&reader, data, written);
   blob_read_bytes(&reader, sizeof(cache.header));
   check(blob_read_uint32(&reader) == supported,
         "cache export included an unserializable object or lost a valid one");
   if (supported) {
      blob_read_uint32(&reader); /* Object type. */
      uint32_t key_size = blob_read_uint32(&reader);
      uint32_t data_size = blob_read_uint32(&reader);
      blob_read_bytes(&reader, key_size);
      blob_reader_align(&reader, VK_PIPELINE_CACHE_BLOB_ALIGN);
      check(data_size == sizeof(uint32_t) &&
            blob_read_uint32(&reader) == objects[0].value,
            "cache export changed its supported payload");
   }
   check(!reader.overrun && reader.current == reader.end,
         "cache export did not end at the last complete object");

   written = size - 1;
   check(vk_common_GetPipelineCacheData(dev, handle, &written, data) == VK_INCOMPLETE,
         "a truncated cache export did not report VK_INCOMPLETE");

   free(data);
   _mesa_set_destroy(cache.object_cache, NULL);
   simple_mtx_destroy(&cache.lock);
   vk_object_base_finish(&cache.base);
}

int
main(void)
{
   /* Serialization failures use the runtime logger, which needs an instance
    * even though this test has no Vulkan device or debug callbacks.
    */
   struct vk_instance instance = {0};
   vk_object_base_instance_init(&instance, &instance.base, VK_OBJECT_TYPE_INSTANCE);
   instance.base.client_visible = true;
   list_inithead(&instance.debug_utils.callbacks);
   list_inithead(&instance.debug_report.callbacks);
   struct vk_physical_device physical = {.instance = &instance};
   struct vk_device device = {.physical = &physical};
   vk_object_base_init(&device, &device.base, VK_OBJECT_TYPE_DEVICE);
   test_export(&device, false, false, false);
   test_export(&device, false, true, false);
   test_export(&device, true, false, false);
   test_export(&device, true, true, false);
   test_export(&device, true, true, true);
   vk_object_base_finish(&device.base);
   vk_object_base_finish(&instance.base);
   printf("pipeline cache export: %u failures\n", failures);
   return failures != 0;
}
