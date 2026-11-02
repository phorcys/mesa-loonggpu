/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* MCS dispatch builder tests.
 *
 * The reference stream is one 1x1x1 dispatch, 144 bytes of commands padded to
 * 192 by the driver's 64-byte alignment rule.  It is reproduced here byte for
 * byte, so a wrong opcode, argument, id or order fails in the unit test instead
 * of on the GPU.
 */

#include "loonggpu/vulkan/loongvk_kd.h"
#include "loonggpu/vulkan/loongvk_mcs.h"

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

static uint32_t
get_u16(const uint8_t *p)
{
   return (uint32_t)p[0] | ((uint32_t)p[1] << 8);
}

static uint32_t
get_u32(const uint8_t *p)
{
   return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
          ((uint32_t)p[3] << 24);
}

/*
 * The reference dispatch: the addresses and register counts of one 1x1x1 launch
 * of a kernel with 8 SGPRs and 8 VGPRs.
 */
static struct loongvk_mcs_dispatch
live_dispatch(void)
{
   struct loongvk_mcs_dispatch d = {
      .kd_flags = 0x0facu,
      .kernel_object = UINT64_C(0x00000013e8200120),
      .entry = UINT64_C(0x00000013e80099a8),
      .kernarg_address = UINT64_C(0x00000013e8200080),
      .completion_signal = UINT64_C(0x0000000400bff780),
      /* rsrc1 = ceil(8 / 8) << 6 | ceil(8 / 4) = 0x42. */
      .num_sgprs = 8,
      .num_vgprs = 8,
      .shared_segment_size = 0,
      .group_size = { 1, 1, 1 },
      .grid_size = { 1, 1, 1 },
      /* No float controls: rsrc1 is 0x083C2076, denorm mode NO_FLUSH.  UNSET
       * states that explicitly, so the byte-identity check below does not
       * quietly test mode 0 = flush instead. */
      .float_mode = LOONGVK_KD_FLOAT_MODE_UNSET,
      .group_aperture_hi = 0x00010000u,
      .private_aperture_hi = 0x00020000u,
      .scratch_resource_descriptor = { 0, 0x80000000u, 0, 0x00ca4facu },
   };
   return d;
}

/* The reference stream, padded to the 64-byte alignment the driver
 * publishes. */
static const uint8_t vendor_reference[192] = {
    0x89, 0x01, 0x30, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00,
    0x00, 0x00, 0x02, 0x00, 0x89, 0x08, 0x40, 0x00, 0xa8, 0x99, 0x00, 0xe8,
    0x13, 0x00, 0x00, 0x00, 0x42, 0x00, 0x00, 0x00, 0x76, 0x20, 0x3c, 0x08,
    0x89, 0x10, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80,
    0x00, 0x00, 0x00, 0x00, 0xac, 0x4f, 0xca, 0x00, 0x89, 0x14, 0x20, 0x00,
    0x20, 0x01, 0x20, 0xe8, 0x13, 0x00, 0x00, 0x00, 0x89, 0x16, 0x20, 0x00,
    0x80, 0x00, 0x20, 0xe8, 0x13, 0x00, 0x00, 0x00, 0x89, 0x18, 0x20, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x89, 0x1a, 0x10, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x87, 0x07, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x8d, 0x00, 0x00, 0x00,
    0x8b, 0x0f, 0x00, 0x00, 0x8a, 0x00, 0x00, 0x00, 0x80, 0xf7, 0xbf, 0x00,
    0x04, 0x00, 0x00, 0x00, 0x16, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
};

static void
test_matches_vendor_reference(void)
{
   struct loongvk_mcs_dispatch d = live_dispatch();
   uint8_t buf[LOONGVK_MCS_MAX_LEN];
   size_t len = 0;

   CHECK(loongvk_mcs_build_dispatch(buf, sizeof(buf), &d, &len),
         "the live dispatch builds");
   CHECK(len == sizeof(vendor_reference),
         "the stream is padded to 192 bytes (vendor 144 + 48 of NOP)");

   unsigned differing = 0;
   for (unsigned i = 0; i < sizeof(vendor_reference); ++i)
      if (buf[i] != vendor_reference[i])
         differing++;
   CHECK(differing == 0, "the stream is byte-identical to the vendor's");

   /* Pin the first difference's offset so a regression names the field. */
   if (differing) {
      for (unsigned i = 0; i < sizeof(vendor_reference); ++i) {
         if (buf[i] != vendor_reference[i]) {
            fprintf(stderr,
                    "  first mismatch at +0x%x: got 0x%02x want 0x%02x\n", i,
                    buf[i], vendor_reference[i]);
            break;
         }
      }
   }
}

static void
test_command_headers(void)
{
   struct loongvk_mcs_dispatch d = live_dispatch();
   uint8_t buf[LOONGVK_MCS_MAX_LEN];
   size_t len = 0;
   CHECK(loongvk_mcs_build_dispatch(buf, sizeof(buf), &d, &len), "builds");

   /* The opcode is the low byte of each command dword. */
   CHECK((get_u32(buf + 0x00) & 0xff) == LOONGVK_MCS_OP_STSCFG,
         "command 1 is stscfg");
   CHECK((get_u32(buf + 0x10) & 0xff) == LOONGVK_MCS_OP_STSCFG,
         "command 2 is stscfg");
   CHECK((get_u32(buf + 0x24) & 0xff) == LOONGVK_MCS_OP_STSCFG,
         "the scratch config is stscfg");
   CHECK((get_u32(buf + 0x38) & 0xff) == LOONGVK_MCS_OP_STSCFG,
         "the .kd config is stscfg");
   CHECK((get_u32(buf + 0x44) & 0xff) == LOONGVK_MCS_OP_STSCFG,
         "the kernarg config is stscfg");
   CHECK((get_u32(buf + 0x5c) & 0xff) == LOONGVK_MCS_OP_STSCFG,
         "the private-size config is stscfg");
   CHECK((get_u32(buf + 0x64) & 0xff) == LOONGVK_MCS_OP_GROUP,
         "the grid command is group");
   CHECK(get_u32(buf + 0x74) == LOONGVK_MCS_OP_WAIT, "then wait");
   CHECK(get_u32(buf + 0x78) == 0x00000f8b, "then cinv(0xf, 0)");
   CHECK((get_u32(buf + 0x7c) & 0xff) == LOONGVK_MCS_OP_SBMT, "then sbmt");
   CHECK(get_u32(buf + 0x88) == LOONGVK_MCS_OP_WBDBAR, "then wbdbar");

   /* stscfg encodes the dword id in bits 19:8 and the count in bits 31:20. */
   CHECK(((get_u32(buf + 0x00) >> 8) & 0xfff) == (4 >> 2),
         "the aperture command's id is the dword index 4");
   CHECK(((get_u32(buf + 0x00) >> 20) & 0xfff) == 3, "with three payload dwords");
   CHECK(((get_u32(buf + 0x10) >> 8) & 0xfff) == (0x20 >> 2),
         "the implicit block keeps id 0x20");
   CHECK(((get_u32(buf + 0x10) >> 20) & 0xfff) == 4, "with four payload dwords");
}

static void
test_group_divides_on_lg200(void)
{
   /* LG200 divides the grid by the local size; LG210 rounds up.  A 7-workgroup
    * grid over a local size of 2 must be 3 here, and would be 4 if the LG210
    * formula were used by mistake. */
   struct loongvk_mcs_dispatch d = live_dispatch();
   d.grid_size[0] = 7;
   d.group_size[0] = 2;
   d.grid_size[1] = 4;
   d.group_size[1] = 4;
   d.grid_size[2] = 1;
   d.group_size[2] = 1;

   uint8_t buf[LOONGVK_MCS_MAX_LEN];
   size_t len = 0;
   CHECK(loongvk_mcs_build_dispatch(buf, sizeof(buf), &d, &len), "builds");
   CHECK(get_u32(buf + 0x68) == 3, "7 / 2 divides to 3 on LG200, not ceil to 4");
   CHECK(get_u32(buf + 0x6c) == 1, "4 / 4 is 1");
   CHECK(get_u32(buf + 0x70) == 1, "1 / 1 is 1");
}

static void
test_completion_signal_is_a_64bit_va(void)
{
   struct loongvk_mcs_dispatch d = live_dispatch();
   d.completion_signal = UINT64_C(0x0000000400bff780);
   uint8_t buf[LOONGVK_MCS_MAX_LEN];
   size_t len = 0;
   CHECK(loongvk_mcs_build_dispatch(buf, sizeof(buf), &d, &len), "builds");
   /* The sbmt payload is the signal split into lo/hi dwords. */
   CHECK(get_u32(buf + 0x80) == 0x00bff780u, "signal low dword");
   CHECK(get_u32(buf + 0x84) == 0x00000004u, "signal high dword");
}

static void
test_field_isolation(void)
{
   /* Moving the kernarg must move exactly the two kernarg payload dwords and
    * nothing else: catches an id or order regression that a single-shape test
    * could miss. */
   uint8_t a[LOONGVK_MCS_MAX_LEN], b[LOONGVK_MCS_MAX_LEN];
   struct loongvk_mcs_dispatch da = live_dispatch();
   struct loongvk_mcs_dispatch db = da;
   db.kernarg_address = UINT64_C(0x000000deadbeef00);

   size_t la = 0, lb = 0;
   CHECK(loongvk_mcs_build_dispatch(a, sizeof(a), &da, &la), "a builds");
   CHECK(loongvk_mcs_build_dispatch(b, sizeof(b), &db, &lb), "b builds");
   CHECK(la == lb, "the length does not depend on the kernarg address");

   /* The kernarg payload is the two dwords at stream offsets 0x48 and 0x4c.
    * Every byte that moves must lie inside them: an id or ordering regression
    * would move bytes somewhere else. */
   unsigned differing = 0, outside = 0;
   for (unsigned i = 0; i < la; ++i) {
      if (a[i] == b[i])
         continue;
      differing++;
      if (i < 0x48 || i >= 0x50)
         outside++;
   }
   CHECK(differing > 0, "changing the kernarg changes something");
   CHECK(outside == 0, "only the kernarg's two payload dwords move");
}


/*
 * The ring byte offset has to leave room for the worst-case stream, because the
 * driver publishes the stream's end as the byte write pointer and the kernel
 * refuses a write pointer >= the ring size.  A guard of the form
 * `slot + MAX_LEN > ring_size` admits the boundary slot ring_size - MAX_LEN,
 * whose maximal stream ends exactly at ring_size, so that slot must wrap.
 */
static void
test_ring_offset_leaves_room_for_a_maximal_stream(void)
{
   const uint32_t ring = LOONGVK_MCS_MAX_LEN * 4u + 64u; /* any 64-aligned size */
   const uint32_t first = 0u;

   /* The boundary slot must wrap: a maximal stream from it ends at the ring. */
   const uint32_t boundary = ring - LOONGVK_MCS_MAX_LEN;
   CHECK(boundary % 64u == 0u, "the boundary slot is 64-byte aligned");
   CHECK(loongvk_mcs_ring_offset(boundary, ring, first) == first,
         "the last slot a maximal stream could start from wraps");

   /* One 64-byte step earlier must still be usable... */
   CHECK(loongvk_mcs_ring_offset(boundary - 64u, ring, first) == boundary - 64u,
         "the slot one stream earlier still fits");
   /* ...and its worst case must end strictly below the ring. */
   CHECK(boundary - 64u + LOONGVK_MCS_MAX_LEN < ring,
         "the worst case from that slot stays below the ring size");

   /* Every admitted slot must satisfy the kernel's own rule for any length. */
   for (uint32_t slot = first; slot < ring; slot += 64u) {
      const uint32_t chosen = loongvk_mcs_ring_offset(slot, ring, first);
      CHECK(chosen == first || chosen == slot,
            "the choice is either the slot or the wrap target");
      CHECK(chosen + LOONGVK_MCS_MAX_LEN < ring,
            "an admitted slot can never publish a write pointer >= ring size");
      CHECK(chosen < ring && chosen % 64u == 0u,
            "an admitted slot is aligned and inside the ring");
   }

   /* A slot that is already out of range wraps rather than being published. */
   CHECK(loongvk_mcs_ring_offset(ring, ring, first) == first,
         "a slot at the ring size wraps");
   CHECK(loongvk_mcs_ring_offset(ring + 64u, ring, first) == first,
         "a slot past the ring size wraps");

   /* Stepping past a stream rounds up to 64 and is then wrapped. */
   CHECK(loongvk_mcs_next_offset(first, 1u) == first + 64u,
         "a 1-byte stream advances one 64-byte slot");
   CHECK(loongvk_mcs_next_offset(first, 64u) == first + 64u,
         "a 64-byte stream advances one slot");
   CHECK(loongvk_mcs_next_offset(first, 65u) == first + 128u,
         "a 65-byte stream advances two slots");
   CHECK(loongvk_mcs_next_offset(first, LOONGVK_MCS_MAX_LEN) ==
            first + LOONGVK_MCS_MAX_LEN,
         "a maximal stream advances exactly its length");
}

static void
test_rejects_malformed(void)
{
   uint8_t buf[LOONGVK_MCS_MAX_LEN];
   size_t len = 0;
   struct loongvk_mcs_dispatch ok = live_dispatch();

   CHECK(!loongvk_mcs_build_dispatch(NULL, sizeof(buf), &ok, &len),
         "a missing output buffer is rejected");
   CHECK(!loongvk_mcs_build_dispatch(buf, sizeof(buf), NULL, &len),
         "a missing dispatch is rejected");
   CHECK(!loongvk_mcs_build_dispatch(buf, sizeof(buf), &ok, NULL),
         "a missing length out-parameter is rejected");
   CHECK(!loongvk_mcs_build_dispatch(buf, LOONGVK_MCS_MAX_LEN - 1, &ok, &len),
         "a short output buffer is rejected");

   struct loongvk_mcs_dispatch bad = ok;
   bad.group_size[2] = 0;
   CHECK(!loongvk_mcs_build_dispatch(buf, sizeof(buf), &bad, &len),
         "a zero local size is rejected (the group command would divide by it)");

   bad = ok;
   bad.kd_flags = 0x0fac | 0x1000;
   CHECK(!loongvk_mcs_build_dispatch(buf, sizeof(buf), &bad, &len),
         "an unknown .kd flag bit is rejected rather than silently ignored");
}

/*
 * The .kd record is patched per dispatch.  These pin the exact offsets it
 * writes, so a record that keeps its creation-time zeros, and therefore
 * describes a different launch than the one requested, is caught here.
 */
static void
test_patch_kd_writes_vendor_fields(void)
{
   uint8_t kd[LOONGVK_KD_SIZE];
   memset(kd, 0xAA, sizeof(kd));
   struct loongvk_mcs_dispatch d = live_dispatch();
   d.group_size[0] = 64;
   d.group_size[1] = 2;
   d.group_size[2] = 1;
   /* Global size, as the AQL packet carries it. */
   d.grid_size[0] = 256;
   d.grid_size[1] = 8;
   d.grid_size[2] = 1;

   CHECK(loongvk_mcs_patch_kd(kd, sizeof(kd), &d), "the .kd patches");

   /* The group-size fields are packed u16 (x at +4, y at +6, z at +8), so a
    * 32-bit read would straddle two of them. */
   CHECK(get_u16(kd + 4) == 64u, ".kd +4 carries group_size_x");
   CHECK(get_u16(kd + 6) == 2u, ".kd +6 carries group_size_y");
   CHECK(get_u16(kd + 8) == 1u, ".kd +8 carries group_size_z");
   CHECK(get_u32(kd + 12) == 256u, ".kd +12 carries the GLOBAL grid_size_x");
   CHECK(get_u32(kd + 16) == 8u, ".kd +16 carries grid_size_y");
   CHECK(get_u32(kd + 20) == 1u, ".kd +20 carries grid_size_z");
   CHECK(get_u32(kd + 28) == 0u, ".kd +28 carries the shared size");
   CHECK(get_u32(kd + 40) == (uint32_t)d.kernarg_address,
         ".kd +40 carries the kernarg address (lo)");
   CHECK(get_u32(kd + 44) == (uint32_t)(d.kernarg_address >> 32),
         ".kd +44 carries the kernarg address (hi)");

   /* The resource words in the record must equal the stream's id-0x20 copy,
    * or the descriptor and the MCS disagree about the launch shape. */
   uint8_t stream[LOONGVK_MCS_MAX_LEN];
   size_t len = 0;
   CHECK(loongvk_mcs_build_dispatch(stream, sizeof(stream), &d, &len),
         "the stream builds for the same dispatch");
   CHECK(get_u32(kd + 48) == get_u32(stream + 0x1c),
         ".kd +48 (rsrc0) equals the stream's id-0x20 rsrc0");
   CHECK(get_u32(kd + 52) == get_u32(stream + 0x20),
         ".kd +52 (rsrc1) equals the stream's id-0x20 rsrc1");
}

static void
test_patch_kd_rejects_malformed(void)
{
   uint8_t kd[LOONGVK_KD_SIZE];
   struct loongvk_mcs_dispatch ok = live_dispatch();

   CHECK(!loongvk_mcs_patch_kd(NULL, sizeof(kd), &ok),
         "a missing .kd is rejected");
   CHECK(!loongvk_mcs_patch_kd(kd, sizeof(kd), NULL),
         "a missing dispatch is rejected");
   CHECK(!loongvk_mcs_patch_kd(kd, LOONGVK_KD_SIZE - 1, &ok),
         "a short .kd is rejected");

   struct loongvk_mcs_dispatch bad = ok;
   bad.group_size[1] = 0;
   CHECK(!loongvk_mcs_patch_kd(kd, sizeof(kd), &bad),
         "a zero local size is rejected");
}

/*
 * A second reference stream with a non-trivial geometry: 2x2x4 workgroups of
 * 1x4x2 invocations, the shape of the CTS case
 * dEQP-VK.compute.pipeline.basic.copy_ssbo_multiple_groups.
 *
 * The 1x1x1 reference above cannot stand in for this one.  With every dimension
 * at 1, a wrong division in the group command, a swapped x/y/z payload and a
 * transposed local size all produce the same bytes.
 */
static const uint8_t vendor_reference_groups_2x2x4_local_1x4x2[192] = {
    0x89, 0x01, 0x30, 0x00, 0x00, 0x0c, 0x10, 0x00, 0x00, 0x00, 0x01, 0x00,
    0x00, 0x00, 0x02, 0x00, 0x89, 0x08, 0x40, 0x00, 0xa8, 0x99, 0x00, 0xe8,
    0x13, 0x00, 0x00, 0x00, 0x42, 0x00, 0x00, 0x00, 0x76, 0x20, 0x3c, 0x08,
    0x89, 0x10, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80,
    0x00, 0x00, 0x00, 0x00, 0xac, 0x4f, 0xca, 0x00, 0x89, 0x14, 0x20, 0x00,
    0x20, 0x01, 0x20, 0xe8, 0x13, 0x00, 0x00, 0x00, 0x89, 0x16, 0x20, 0x00,
    0x80, 0x00, 0x20, 0xe8, 0x13, 0x00, 0x00, 0x00, 0x89, 0x18, 0x20, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x89, 0x1a, 0x10, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x87, 0x07, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00,
    0x02, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x8d, 0x00, 0x00, 0x00,
    0x8b, 0x0f, 0x00, 0x00, 0x8a, 0x00, 0x00, 0x00, 0x80, 0xf7, 0xbf, 0x00,
    0x04, 0x00, 0x00, 0x00, 0x16, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
};

static void
test_matches_vendor_reference_cts_geometry(void)
{
   struct loongvk_mcs_dispatch d = live_dispatch();
   /* The dispatch supplies a workgroup COUNT; the AQL grid_size the stream and
    * the .kd carry is the GLOBAL work-item count, so multiply it out here. */
   d.group_size[0] = 1; d.group_size[1] = 4; d.group_size[2] = 2;
   d.grid_size[0] = 2 * 1; d.grid_size[1] = 2 * 4; d.grid_size[2] = 4 * 2;

   uint8_t buf[LOONGVK_MCS_MAX_LEN];
   size_t len = 0;
   CHECK(loongvk_mcs_build_dispatch(buf, sizeof(buf), &d, &len),
         "the CTS-geometry dispatch builds");
   CHECK(len == sizeof(vendor_reference_groups_2x2x4_local_1x4x2),
         "the CTS stream is the same 192-byte padded length");

   unsigned differing = 0;
   for (unsigned i = 0; i < sizeof(vendor_reference_groups_2x2x4_local_1x4x2); ++i)
      if (buf[i] != vendor_reference_groups_2x2x4_local_1x4x2[i])
         differing++;
   CHECK(differing == 0,
         "the CTS stream is byte-identical to the vendor's own emitters");

   /* The aperture command's first payload dword is the packed workgroup size:
    * one 10-bit (size - 1) field per dimension.  This is the only channel that
    * tells the hardware the local size; emitting 0 makes it run one lane per
    * workgroup.  Every field of a 1x1x1 dispatch packs to 0, so the reference
    * above cannot check the packing. */
   CHECK(get_u32(buf + 4) == 0x00100c00u,
         "local 1x4x2 packs the workgroup word to 0x00100c00");

   /* The 1x1x1 shape must pack to all zero, as the reference implies. */
   {
      struct loongvk_mcs_dispatch one = live_dispatch();
      uint8_t one_buf[LOONGVK_MCS_MAX_LEN];
      size_t one_len = 0;
      CHECK(loongvk_mcs_build_dispatch(one_buf, sizeof(one_buf), &one, &one_len),
            "the 1x1x1 dispatch builds");
      CHECK(get_u32(one_buf + 4) == 0,
            "local 1x1x1 packs the workgroup word to 0");
   }

   struct loongvk_mcs_dispatch wg = live_dispatch();
   wg.group_size[0] = 1; wg.group_size[1] = 4; wg.group_size[2] = 2;
   wg.grid_size[0] = 2; wg.grid_size[1] = 8; wg.grid_size[2] = 8;
   uint8_t wbuf[LOONGVK_MCS_MAX_LEN];
   size_t wlen = 0;
   CHECK(loongvk_mcs_build_dispatch(wbuf, sizeof(wbuf), &wg, &wlen),
         "the 1x4x2 dispatch builds");
   CHECK(get_u32(wbuf + 4) == 0x00100c00u,
         "local 1x4x2 packs to (0)|(3<<10)|(1<<20) = 0x00100c00");

   struct loongvk_mcs_dispatch wg3 = live_dispatch();
   wg3.group_size[0] = 4; wg3.group_size[1] = 4; wg3.group_size[2] = 4;
   wg3.grid_size[0] = 8; wg3.grid_size[1] = 8; wg3.grid_size[2] = 8;
   CHECK(loongvk_mcs_build_dispatch(wbuf, sizeof(wbuf), &wg3, &wlen),
         "the 4x4x4 dispatch builds");
   CHECK(get_u32(wbuf + 4) == 0x00300c03u,
         "local 4x4x4 packs to the vendor's live 0x00300c03");

   if (differing) {
      for (unsigned i = 0; i < sizeof(vendor_reference_groups_2x2x4_local_1x4x2); ++i) {
         if (buf[i] != vendor_reference_groups_2x2x4_local_1x4x2[i]) {
            fprintf(stderr, "  first mismatch at +0x%x: got 0x%02x want 0x%02x\n",
                    i, buf[i], vendor_reference_groups_2x2x4_local_1x4x2[i]);
            break;
         }
      }
   }
}

unsigned loongvk_mcs_tests(void);

unsigned
loongvk_mcs_tests(void)
{
   failures = 0;
   test_matches_vendor_reference();
   test_matches_vendor_reference_cts_geometry();
   test_ring_offset_leaves_room_for_a_maximal_stream();
   test_command_headers();
   test_group_divides_on_lg200();
   test_completion_signal_is_a_64bit_va();
   test_field_isolation();
   test_rejects_malformed();
   test_patch_kd_writes_vendor_fields();
   test_patch_kd_rejects_malformed();
   return failures;
}
