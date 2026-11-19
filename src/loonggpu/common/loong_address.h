/* SPDX-License-Identifier: MIT */
#ifndef LOONG_ADDRESS_H
#define LOONG_ADDRESS_H
#include <stdbool.h>
#include <stdint.h>

/* A borrowed, explicitly scoped diagnostic view. This owns no mappings and
 * supplies no lifetime/retirement guarantee; submit capture remains mandatory. */
struct loong_address_space {
   bool (*contains)(void *data, uint64_t address, uint64_t size);
   void *data;
};

static inline bool
loong_address_contains(struct loong_address_space space, uint64_t address,
                       uint64_t size)
{
   return size && size - 1 <= UINT64_MAX - address &&
          space.contains && space.contains(space.data, address, size);
}
#endif
