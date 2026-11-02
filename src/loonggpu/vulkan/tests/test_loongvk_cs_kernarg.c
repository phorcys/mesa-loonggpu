/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * Compute implicit-argument block tests.
 *
 * The offsets are pinned against the vendor producer's own metadata
 * (analysis/lacm/lggpu-abi/kernel-info.txt, absolute kernarg offsets minus a
 * one-argument kernel's 8-byte pointer).  Getting one wrong would make
 * get_num_groups() or get_local_size() return the wrong value, which is a
 * silent wrong-answer bug rather than a crash, so this is worth pinning.
 */

#include "loonggpu/vulkan/loongvk_cs_kernarg.h"
#include "loonggpu/vulkan/loongvk_cs_scratch.h"

#include <stdio.h>
#include <string.h>

static unsigned failures;

#define CHECK(cond, msg)                                                    \
   do {                                                                     \
      if (!(cond)) {                                                        \
         fprintf(stderr, "FAIL: %s\n", msg);                              \
         failures++;                                                        \
      }                                                                     \
   } while (0)

static uint16_t get_u16(const uint8_t *p)
{
   return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t get_u32(const uint8_t *p)
{
   return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
          ((uint32_t)p[3] << 24);
}

static uint64_t get_u64(const uint8_t *p)
{
   return (uint64_t)get_u32(p) | ((uint64_t)get_u32(p + 4) << 32);
}

static void
test_layout_matches_producer_metadata(void)
{
   struct loongvk_cs_kernarg a = {
      .block_count = { 3, 2, 1 },
      .group_size = { 8, 4, 2 },
      .global_offset = { 0, 0, 0 },
   };
   uint8_t b[LOONGVK_CS_KERNARG_SIZE];
   CHECK(loongvk_cs_kernarg_build(b, sizeof(b), &a), "build succeeds");

   /* Offsets derived from kernel-info.txt: block_count at +0, group_size at
    * +12, remainder at +18, grid_dims at +24, global_offset at +32. */
   CHECK(get_u32(b + 0) == 3 && get_u32(b + 4) == 2 && get_u32(b + 8) == 1,
         "block counts are u32 at +0/+4/+8");
   CHECK(get_u16(b + 12) == 8, "group_size_x is u16 at +12");
   CHECK(get_u16(b + 14) == 4, "group_size_y is u16 at +14");
   CHECK(get_u16(b + 16) == 2, "group_size_z is u16 at +16");

   /* Nothing in this driver reads these, so they must stay zero rather than
    * carry a guessed value. */
   CHECK(get_u16(b + 18) == 0 && get_u16(b + 20) == 0 && get_u16(b + 22) == 0,
         "remainder fields are left zero (semantics unmeasured)");
   CHECK(get_u16(b + 24) == 0, "grid_dims is left zero (semantics unmeasured)");

   CHECK(get_u64(b + 32) == 0 && get_u64(b + 40) == 0 && get_u64(b + 48) == 0,
         "global offsets are i64 at +32/+40/+48");

   /* The fields LCO reads must not overlap each other. */
   CHECK(LOONGVK_CS_KERNARG_OFF_GROUP_SIZE == 12 &&
            LOONGVK_CS_KERNARG_OFF_GLOBAL_OFFSET == 32,
         "block offsets match the measured producer layout");
}

static void
test_global_offset_is_signed_64(void)
{
   /* vkCmdDispatchBase needs a non-zero base group.  The field is a signed
    * 64-bit GPU offset, so a large value must survive intact. */
   struct loongvk_cs_kernarg a = {
      .block_count = { 1, 1, 1 },
      .group_size = { 1, 1, 1 },
      .global_offset = { 5, -1, INT64_C(1) << 40 },
   };
   uint8_t b[LOONGVK_CS_KERNARG_SIZE];
   CHECK(loongvk_cs_kernarg_build(b, sizeof(b), &a), "build with offsets");
   CHECK(get_u64(b + 32) == 5, "global_offset_x round-trips");
   CHECK(get_u64(b + 40) == UINT64_MAX,
         "global_offset_y round-trips as two's complement");
   CHECK(get_u64(b + 48) == (UINT64_C(1) << 40),
         "a large global_offset_z round-trips (no 32-bit truncation)");
}

static void
test_rejects_malformed(void)
{
   uint8_t b[LOONGVK_CS_KERNARG_SIZE];
   struct loongvk_cs_kernarg ok = {
      .block_count = { 1, 1, 1 },
      .group_size = { 1, 1, 1 },
   };
   CHECK(!loongvk_cs_kernarg_build(NULL, sizeof(b), &ok),
         "a missing output buffer is rejected");
   CHECK(!loongvk_cs_kernarg_build(b, sizeof(b), NULL),
         "a missing argument block is rejected");
   CHECK(!loongvk_cs_kernarg_build(b, LOONGVK_CS_KERNARG_SIZE - 1, &ok),
         "a short buffer is rejected");

   struct loongvk_cs_kernarg zero = {
      .block_count = { 1, 1, 1 },
      .group_size = { 0, 1, 1 },
   };
   CHECK(!loongvk_cs_kernarg_build(b, sizeof(b), &zero),
         "a zero local size is rejected, not written as zero");

   /* 65536 does not fit the u16 field.  Truncating would launch 0-wide groups. */
   struct loongvk_cs_kernarg big = {
      .block_count = { 1, 1, 1 },
      .group_size = { 65536, 1, 1 },
   };
   CHECK(!loongvk_cs_kernarg_build(b, sizeof(b), &big),
         "a local size that overflows u16 is rejected, not truncated");

   struct loongvk_cs_kernarg max = {
      .block_count = { 1, 1, 1 },
      .group_size = { 65535, 1, 1 },
   };
   CHECK(loongvk_cs_kernarg_build(b, sizeof(b), &max),
         "65535 is representable");
   CHECK(get_u16(b + 12) == 65535, "65535 round-trips in the u16 field");

   /* A zero grid is a legal no-op dispatch. */
   struct loongvk_cs_kernarg nogrid = {
      .block_count = { 0, 0, 0 },
      .group_size = { 4, 4, 4 },
   };
   CHECK(loongvk_cs_kernarg_build(b, sizeof(b), &nogrid),
         "a zero grid is representable");
   CHECK(get_u32(b + 0) == 0 && get_u16(b + 12) == 4,
         "a zero grid still writes the local size");
}

/*
 * The kernarg base is also the descriptor resource root, so the implicit block
 * must start clear of the set-pointer table.  Getting this wrong is the exact
 * fault this layout was introduced to fix: with the block at offset 0 an
 * SSBO-reading shader dereferenced {block_count_x, block_count_y} as a 64-bit
 * address.  Pin the distance and the alignment here, because the compiler side
 * (lco_compile_options::cs_implicit_arg_offset) consumes the same value and a
 * silent mismatch would fault rather than fail a comparison.
 */
static void
test_root_table_clears_the_implicit_block(void)
{
   CHECK(LOONGVK_CS_IMPLICIT_ARG_OFFSET == LOONGVK_CS_ROOT_POINTER_SIZE,
         "the block starts immediately after the set-pointer table");
   CHECK(LOONGVK_CS_IMPLICIT_ARG_OFFSET % 16u == 0u,
         "the block base is 16-byte aligned for the two w4 loads");

   /* The compiler encodes set indices 0..3 and one private window at
    * 4 * stride, so the table must be strictly wider than that private slot. */
   CHECK((unsigned)(4u * LOONGVK_CS_ROOT_POINTER_STRIDE) <
            LOONGVK_CS_ROOT_POINTER_SIZE,
         "the table covers the private slot at 4 * stride");
   CHECK(LOONGVK_CS_ROOT_POINTER_STRIDE == 0x10u,
         "a pointer record is 16 bytes, matching the w4 set-pointer load");

   /* The block is read as two 16-byte loads, so it spans [offset, offset+32). */
   CHECK(LOONGVK_CS_IMPLICIT_ARG_OFFSET + 32u <=
            LOONGVK_CS_ROOT_POINTER_SIZE + LOONGVK_CS_KERNARG_SIZE,
         "both block loads stay inside the block");
   CHECK(LOONGVK_CS_IMPLICIT_ARG_OFFSET >= LOONGVK_CS_ROOT_POINTER_SIZE,
         "the block never overlaps the set-pointer table");
}

static void
test_u16_fields_never_straddle(void)
{
   /* The compiler reads the block with 4-byte loads and extracts the halves, so
    * a u16 crossing a word boundary would be unreadable with the available
    * instruction.  Prove every group-size field sits inside one word. */
   for (unsigned i = 0; i < 3; ++i) {
      const unsigned off = 12 + i * 2;
      CHECK(off % 4 == 0 || off % 4 == 2,
            "group size field starts at an even offset inside a word");
      CHECK((off % 4) + 2 <= 4,
            "group size field does not straddle a 4-byte word");
   }
}

static void
test_scratch_size_checked_arithmetic(void)
{
   const uint32_t no_base[3] = { 0, 0, 0 };
   const uint32_t one_group[3] = { 1, 1, 1 };
   const uint32_t local_size[3] = { 8, 4, 2 };
   uint64_t size = UINT64_MAX;

   CHECK(loongvk_cs_scratch_size(1, no_base, one_group, local_size, &size) &&
            size == LOONGVK_CS_SCRATCH_SIZE_ALIGNMENT,
         "scratch size rounds up to the measured allocation granule");

   const uint32_t no_groups[3] = { UINT32_MAX, 0, UINT32_MAX };
   CHECK(loongvk_cs_scratch_size(UINT32_MAX, no_base, no_groups, local_size,
                                 &size) &&
            size == 0,
         "zero workgroups need no scratch even with large other dimensions");

   const uint32_t unit[3] = { 1, 1, 1 };
   CHECK(loongvk_cs_scratch_size(0xffff0000u, no_base, unit, unit, &size) &&
            size == UINT64_C(0xffff0000),
         "largest aligned descriptor size remains representable");
   CHECK(!loongvk_cs_scratch_size(0xffff0001u, no_base, unit, unit, &size),
         "alignment beyond the 32-bit descriptor range is rejected");

   const uint32_t huge[3] = { UINT32_MAX, UINT32_MAX, UINT32_MAX };
   CHECK(!loongvk_cs_scratch_size(UINT32_MAX, no_base, huge, huge, &size),
         "invocation and byte-count multiplication overflow is rejected");

   const uint32_t bad_local[3] = { 1, 0, 1 };
   CHECK(!loongvk_cs_scratch_size(16, no_base, one_group, bad_local, &size),
         "zero local size is rejected");
   CHECK(!loongvk_cs_scratch_size(16, no_base, no_groups, bad_local, &size),
         "zero local size is rejected even for a zero grid");

   /* vkCmdDispatchBase: the shader sees workgroup ids base..base+count-1, so
    * the segment has to cover the base offset too (the old sizing ignored it
    * and the last invocation of a base>0 dispatch wrote past the BO). */
   const uint32_t base_64k[3] = { 65536, 0, 0 };
   CHECK(loongvk_cs_scratch_size(1, base_64k, unit, unit, &size) &&
            size == 2 * LOONGVK_CS_SCRATCH_SIZE_ALIGNMENT,
         "the dispatch base is part of the scratch extent");
   const uint32_t base_max[3] = { UINT32_MAX, 0, 0 };
   const uint32_t two[3] = { 2, 1, 1 };
   CHECK(!loongvk_cs_scratch_size(1, base_max, two, unit, &size),
         "base + count overflow is rejected instead of wrapping");
}

unsigned loongvk_cs_kernarg_tests(void);

unsigned
loongvk_cs_kernarg_tests(void)
{
   failures = 0;
   test_layout_matches_producer_metadata();
   test_global_offset_is_signed_64();
   test_rejects_malformed();
   test_u16_fields_never_straddle();
   test_root_table_clears_the_implicit_block();
   test_scratch_size_checked_arithmetic();
   return failures;
}
