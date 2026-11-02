/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static inline bool
lg200_cmd_value_fits(uint64_t value, unsigned bits)
{
   return bits == 64 || value < (UINT64_C(1) << bits);
}

static inline bool
lg200_cmd_insert(uint32_t *words, size_t word_count, unsigned start,
                 unsigned bits, uint64_t value)
{
   if (!words || !bits || bits > 64 || !lg200_cmd_value_fits(value, bits) ||
       start / 32 >= word_count || (start + bits - 1) / 32 >= word_count)
      return false;

   unsigned consumed = 0;
   while (consumed < bits) {
      unsigned bit = start + consumed;
      unsigned word = bit / 32;
      unsigned shift = bit % 32;
      unsigned count = bits - consumed;
      if (count > 32 - shift)
         count = 32 - shift;
      uint32_t mask =
         count == 32 ? UINT32_MAX : ((UINT32_C(1) << count) - 1);
      uint32_t part = (uint32_t)(value >> consumed) & mask;
      words[word] |= part << shift;
      consumed += count;
   }
   return true;
}

static inline uint64_t
lg200_cmd_extract(const uint32_t *words, size_t word_count, unsigned start,
                  unsigned bits)
{
   if (!words || !bits || bits > 64 || start / 32 >= word_count ||
       (start + bits - 1) / 32 >= word_count)
      return 0;

   uint64_t value = 0;
   unsigned consumed = 0;
   while (consumed < bits) {
      unsigned bit = start + consumed;
      unsigned word = bit / 32;
      unsigned shift = bit % 32;
      unsigned count = bits - consumed;
      if (count > 32 - shift)
         count = 32 - shift;
      uint32_t mask =
         count == 32 ? UINT32_MAX : ((UINT32_C(1) << count) - 1);
      value |= (uint64_t)((words[word] >> shift) & mask) << consumed;
      consumed += count;
   }
   return value;
}

/* Generated declarations follow. */
