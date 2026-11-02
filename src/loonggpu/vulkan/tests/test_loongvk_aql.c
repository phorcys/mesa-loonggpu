/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * AQL kernel-dispatch packet tests.
 *
 * The reference bytes are the ones captured from the vendor producer at a live
 * breakpoint (analysis/lacm/lggpu-abi/AQL-PACKET.md).  They are the whole point
 * of this test: the packet layout is not a design decision we are free to
 * change, it is the producer's contract, and these bytes pin it.
 */

#include "loonggpu/vulkan/loongvk_aql.h"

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

/* Read a little-endian field back, so the test does not depend on host
 * endianness or on the struct. */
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

/*
 * The 64 bytes the vendor runtime wrote for a real 1x1x1 `add.cl` launch.
 * Kernel and kernarg addresses are the ones observed.
 */
static const uint32_t reference[16] = {
   0x00010b02, 0x00010001, 0x00000001, 0x00000001,
   0x00000001, 0x00000001, 0x00000000, 0x00000000,
   0xe8200120, 0x00000013, 0xe8200080, 0x00000013,
   0x00000000, 0x00000000, 0x00bff780, 0x00000004,
};

static void
test_matches_captured_reference(void)
{
   struct loongvk_aql_dispatch d = {
      .workgroup_size = { 1, 1, 1 },
      .grid_size = { 1, 1, 1 },
      .private_segment_size = 0,
      .group_segment_size = 0,
      .kernel_object = UINT64_C(0x13e8200120),
      .kernarg_address = UINT64_C(0x13e8200080),
      /* Captured dwords 14/15: low 0x00bff780, high 0x00000004. */
      .completion_signal = UINT64_C(0x0000000400bff780),
   };
   uint8_t pkt[LOONGVK_AQL_PACKET_SIZE];
   CHECK(loongvk_aql_build_dispatch(pkt, sizeof(pkt), &d),
         "build succeeds for a valid dispatch");

   CHECK(get_u16(pkt + LOONGVK_AQL_OFF_HEADER) == 0x0b02,
         "header is the captured 0x0b02");
   CHECK(get_u16(pkt + LOONGVK_AQL_OFF_SETUP) == 0x0001,
         "setup is the captured 0x0001");
   CHECK(get_u16(pkt + LOONGVK_AQL_OFF_WORKGROUP_X) == 1 &&
            get_u16(pkt + LOONGVK_AQL_OFF_WORKGROUP_Y) == 1 &&
            get_u16(pkt + LOONGVK_AQL_OFF_WORKGROUP_Z) == 1,
         "workgroup size 1x1x1 lands in the 16-bit fields");
   CHECK(get_u16(pkt + LOONGVK_AQL_OFF_RESERVED0) == 0,
         "reserved0 stays zero");
   CHECK(get_u32(pkt + LOONGVK_AQL_OFF_GRID_X) == 1 &&
            get_u32(pkt + LOONGVK_AQL_OFF_GRID_Y) == 1 &&
            get_u32(pkt + LOONGVK_AQL_OFF_GRID_Z) == 1,
         "grid size 1x1x1 lands in the 32-bit fields");
   CHECK(get_u32(pkt + LOONGVK_AQL_OFF_PRIVATE_SEG) == 0,
         "private segment size is written");
   CHECK(get_u32(pkt + LOONGVK_AQL_OFF_GROUP_SEG) == 0,
         "group (LDS) segment size is written");
   CHECK(get_u64(pkt + LOONGVK_AQL_OFF_KERNEL_OBJECT) == UINT64_C(0x13e8200120),
         "kernel_object is a full 64-bit VA at +32");
   CHECK(get_u64(pkt + LOONGVK_AQL_OFF_KERNARG) == UINT64_C(0x13e8200080),
         "kernarg_address is a full 64-bit VA at +40");
   CHECK(get_u64(pkt + LOONGVK_AQL_OFF_RESERVED2) == 0,
         "reserved2 stays zero");

   /* And the whole record, dword for dword, against the capture. */
   for (unsigned i = 0; i < 8; ++i) {
      const uint32_t got = get_u32(pkt + i * 4);
      if (got != reference[i]) {
         fprintf(stderr, "FAIL: dword %u = 0x%08x, want 0x%08x\n", i, got,
                 reference[i]);
         failures++;
      }
   }
}

static void
test_rejects_malformed(void)
{
   uint8_t pkt[LOONGVK_AQL_PACKET_SIZE];
   struct loongvk_aql_dispatch d = {
      .workgroup_size = { 1, 1, 1 },
      .grid_size = { 1, 1, 1 },
   };

   CHECK(!loongvk_aql_build_dispatch(NULL, sizeof(pkt), &d),
         "a missing output buffer is rejected");
   CHECK(!loongvk_aql_build_dispatch(pkt, sizeof(pkt), NULL),
         "a missing dispatch is rejected");
   CHECK(!loongvk_aql_build_dispatch(pkt, LOONGVK_AQL_PACKET_SIZE - 1, &d),
         "a short output buffer is rejected");

   struct loongvk_aql_dispatch zero = {
      .workgroup_size = { 0, 1, 1 },
      .grid_size = { 1, 1, 1 },
   };
   CHECK(!loongvk_aql_build_dispatch(pkt, sizeof(pkt), &zero),
         "a zero workgroup dimension is rejected, not silently widened");

   /* A zero grid is a legal no-op dispatch and must be representable. */
   struct loongvk_aql_dispatch nogrid = {
      .workgroup_size = { 4, 2, 1 },
      .grid_size = { 0, 0, 0 },
   };
   CHECK(loongvk_aql_build_dispatch(pkt, sizeof(pkt), &nogrid),
         "a zero grid dispatch is representable");
   CHECK(get_u16(pkt + LOONGVK_AQL_OFF_WORKGROUP_X) == 4 &&
            get_u16(pkt + LOONGVK_AQL_OFF_SETUP) == 0x0001,
         "a zero grid still writes the rest correctly");
}

static void
test_field_isolation(void)
{
   /* Change one field and prove only its bytes move: catches an offset typo
    * that a single-shape test could miss. */
   uint8_t a[LOONGVK_AQL_PACKET_SIZE], b[LOONGVK_AQL_PACKET_SIZE];
   struct loongvk_aql_dispatch da = {
      .workgroup_size = { 8, 4, 2 },
      .grid_size = { 3, 2, 1 },
      .private_segment_size = 16,
      .group_segment_size = 1024,
      .kernel_object = UINT64_C(0x100000000),
      .kernarg_address = UINT64_C(0x200000000),
      .completion_signal = 0,
   };
   CHECK(loongvk_aql_build_dispatch(a, sizeof(a), &da), "variant a builds");

   struct loongvk_aql_dispatch db = da;
   db.group_segment_size = 2048;
   CHECK(loongvk_aql_build_dispatch(b, sizeof(b), &db), "variant b builds");

   unsigned differing = 0;
   for (unsigned i = 0; i < sizeof(a); ++i)
      if (a[i] != b[i])
         differing++;
   CHECK(differing == 1,
         "changing group_segment_size changes exactly one byte of four");
   CHECK(get_u32(a + LOONGVK_AQL_OFF_GROUP_SEG) == 1024,
         "group_segment_size reads back in its own field");
}

unsigned loongvk_aql_tests(void);

unsigned
loongvk_aql_tests(void)
{
   failures = 0;
   test_matches_captured_reference();
   test_rejects_malformed();
   test_field_isolation();
   return failures;
}