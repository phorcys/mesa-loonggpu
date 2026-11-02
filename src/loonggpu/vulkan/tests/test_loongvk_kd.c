/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Kernel descriptor (`.kd`) tests.
 *
 * The expected values are the words the record must carry.  They pin the
 * record so a layout or bit-packing mistake fails here rather than on the GPU.
 */

#include "loonggpu/vulkan/loongvk_kd.h"
#include "loonggpu/vulkan/loongvk_mcs.h"

#include <stdio.h>
#include <stdlib.h>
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
test_granulated_formula(void)
{
   /*
    * The +0x30 word carries ceil(vgpr / 4) in bits 5:0 and ceil(sgpr / 8) in
    * bits 9:6.  The four cases below cover an exact split, a rounded-up VGPR
    * count and an SGPR count that is not a multiple of 8.
    */
   CHECK(loongvk_kd_granulated(12, 4) == 129, "base kernel word is 129");
   CHECK(loongvk_kd_granulated(12, 8) == 130, "float3 kernel word is 130");
   CHECK(loongvk_kd_granulated(12, 20) == 133, "float16 kernel word is 133");
   CHECK(loongvk_kd_granulated(20, 6) == 194,
         "private-array kernel word is 194");

   /* Unpacking a word must recover both granule counts: the field decode in the
    * KMD rests on that. */
   CHECK((129 & 0x3f) == 1 && ((129 >> 6) & 0xf) == 2,
         "129 unpacks to vgpr granule 1, sgpr granule 2");
   CHECK((194 & 0x3f) == 2 && ((194 >> 6) & 0xf) == 3,
         "194 unpacks to vgpr granule 2, sgpr granule 3");

   /* Rounding is ceil, not floor: 6 VGPRs is 2 granules, not 1. */
   CHECK((loongvk_kd_granulated(12, 6) & 0x3f) == 2,
         "6 VGPRs rounds up to 2 granules");
}

static void
test_record_layout(void)
{
   struct loongvk_kd kd = {
      .num_sgprs = 12,
      .num_vgprs = 4,
      .shared_segment_size = 0,
      .entry = UINT64_C(0x13e80099a8),
   };
   uint8_t buf[LOONGVK_KD_SIZE];
   CHECK(loongvk_kd_build(buf, sizeof(buf), &kd), "build succeeds");

   CHECK(get_u32(buf + LOONGVK_KD_OFF_FLAGS) == 0x0fac,
         "flags word is the measured 0x0fac");
   CHECK(get_u64(buf + LOONGVK_KD_OFF_ENTRY) == UINT64_C(0x13e80099a8),
         "entry is a 64-bit VA at +0x20");
   CHECK(get_u32(buf + LOONGVK_KD_OFF_GRANULATED) == 129,
         "granulated word lands at +0x30");
   CHECK(get_u32(buf + LOONGVK_KD_OFF_RSRC1) == 118,
         "rsrc1 is the measured 118 at +0x34");

   /* The AQL packet carries grid size, group size and kernarg, so the record
    * built by the AQL path leaves all three zero. */
   CHECK(get_u32(buf + LOONGVK_KD_OFF_KERNEL_SIZE_X) == 0 &&
            get_u32(buf + LOONGVK_KD_OFF_KERNEL_SIZE_Y) == 0 &&
            get_u32(buf + LOONGVK_KD_OFF_KERNEL_SIZE_Z) == 0,
         "grid is left zero (the AQL packet carries it)");
   CHECK(get_u16(buf + LOONGVK_KD_OFF_GROUP_SIZE_X) == 0,
         "group size is left zero (the implicit block carries it)");
   CHECK(get_u64(buf + LOONGVK_KD_OFF_KERNARG) == 0,
         "kernarg address is left zero (the AQL packet carries it)");
   CHECK(get_u32(buf + LOONGVK_KD_OFF_PRIVATE_SIZE) == 0,
         "private segment size is zero");
}

static void
test_shared_segment_size(void)
{
   /* 256 bytes of LDS goes to +0x1c and must NOT touch the granulated word. */
   struct loongvk_kd kd = {
      .num_sgprs = 12,
      .num_vgprs = 6,
      .shared_segment_size = 256,
      .entry = UINT64_C(0x100000000),
   };
   uint8_t buf[LOONGVK_KD_SIZE];
   CHECK(loongvk_kd_build(buf, sizeof(buf), &kd), "LDS record builds");
   CHECK(get_u32(buf + LOONGVK_KD_OFF_SHARED_SIZE) == 256,
         "shared_segment_size lands at +0x1c");
   CHECK(get_u32(buf + LOONGVK_KD_OFF_GRANULATED) == 130,
         "LDS does not change the granulated word");
}


/*
 * The per-dispatch rsrc words at +0x30/+0x34 fold the launch shape in:
 *
 *   rsrc1' = ((waves*0x400000 + 0x7C00000) & 0xF8000000)
 *          | ((rsrc1 | (2 << 12)) & 0x7C02FFF) | 0x3C0000
 *   rsrc0' = (rsrc0 & ~0x1FFC00) | ((shared*8 + 0x3F8) & 0x1FFC00)
 *
 * A one-wave dispatch builds rsrc1 0x083C2076 and rsrc0 0x42; a 64-lane
 * dispatch builds rsrc1 0x103C2076 and leaves rsrc0 alone.
 */
static void
test_dispatch_rsrc_words(void)
{
   struct loongvk_mcs_dispatch d = {
      .kd_flags = 0x0facu,
      .kernel_object = UINT64_C(0x13e8200120),
      .entry = UINT64_C(0x13e80099a8),
      .kernarg_address = UINT64_C(0x13e8200080),
      .completion_signal = UINT64_C(0x400bff780),
      .num_sgprs = 8,
      .num_vgprs = 8,
      .group_size = { 1, 1, 1 },
      .grid_size = { 1, 1, 1 },
      /* A shader with no float controls keeps the default word.  UNSET says so
       * explicitly, because mode 0 is a real value and a zeroed field would
       * silently mean "flush". */
      .float_mode = LOONGVK_KD_FLOAT_MODE_UNSET,
   };
   uint8_t kd[LOONGVK_KD_SIZE];

   /* A one-wave dispatch leaves rsrc1 at its default word. */
   CHECK(loongvk_mcs_patch_kd(kd, sizeof(kd), &d), "1x1x1 patches");
   CHECK(get_u32(kd + LOONGVK_KD_OFF_RSRC1) == 0x083C2076u,
         "local 1x1x1 folds to the live-captured 0x083C2076");
   CHECK(get_u32(kd + LOONGVK_KD_OFF_GRANULATED) == 0x42u,
         "no shared memory leaves the granulated word at the measured 0x42");

   /* 64 lanes: the wave count moves the top bits and nothing else. */
   d.group_size[0] = 64;
   CHECK(loongvk_mcs_patch_kd(kd, sizeof(kd), &d), "64x1x1 patches");
   CHECK(get_u32(kd + LOONGVK_KD_OFF_RSRC1) == 0x103C2076u,
         "local 64x1x1 folds to the live-captured 0x103C2076");
   CHECK((get_u32(kd + LOONGVK_KD_OFF_RSRC1) & 0x07FFFFFFu) == 0x003C2076u,
         "the wave count changes only the top bits, not the rsrc1 body");

   /* The wave term counts total waves, not just the x dimension: a 64-lane
    * workgroup spread over y or z must fold like 64x1x1.  If the term used only
    * group_size[0] the word would stay at the one-wave value. */
   const uint32_t waves64 = get_u32(kd + LOONGVK_KD_OFF_RSRC1);
   d.group_size[0] = 1; d.group_size[1] = 64; d.group_size[2] = 1;
   CHECK(loongvk_mcs_patch_kd(kd, sizeof(kd), &d), "1x64x1 patches");
   CHECK(get_u32(kd + LOONGVK_KD_OFF_RSRC1) == waves64,
         "64 lanes in y fold like 64x1x1 (the wave term is not x-only)");
   d.group_size[0] = 1; d.group_size[1] = 1; d.group_size[2] = 64;
   CHECK(loongvk_mcs_patch_kd(kd, sizeof(kd), &d), "1x1x64 patches");
   CHECK(get_u32(kd + LOONGVK_KD_OFF_RSRC1) == waves64,
         "64 lanes in z fold like 64x1x1 (the wave term is not x-only)");
   CHECK(waves64 != 0x083C2076u,
         "a 64-lane group differs from a 1-lane group at all");

   /* The wave term is five bits (rsrc1 bits 31:27), so it saturates at 31 waves
    * and wraps at 32.  Both ends matter for the advertised
    * maxComputeWorkGroupInvocations = 1024: the barrier families build
    * 31x31 = 961 invocations = 31 waves, the largest representable value, while
    * a 1024-invocation workgroup is exactly 32 waves and folds to field 0,
    * numerically indistinguishable from "no waves".  A change to the advertised
    * limit or to the fold would silently move the boundary, so both are pinned
    * here. */
   d.group_size[0] = 961; d.group_size[1] = 1; d.group_size[2] = 1;
   CHECK(loongvk_mcs_patch_kd(kd, sizeof(kd), &d), "31x1x1 patches");
   CHECK((get_u32(kd + LOONGVK_KD_OFF_RSRC1) & 0xF8000000u) == 0xF8000000u,
         "961 invocations (31 waves) is the largest representable field value");
   d.group_size[0] = 1024;
   CHECK(loongvk_mcs_patch_kd(kd, sizeof(kd), &d), "1024x1x1 patches");
   CHECK((get_u32(kd + LOONGVK_KD_OFF_RSRC1) & 0xF8000000u) == 0x00000000u,
         "1024 invocations (32 waves) wraps the five-bit wave field to zero");

   /* Shared memory folds into rsrc0 and must leave rsrc1 alone. */
   d.group_size[0] = 1; d.group_size[1] = 1; d.group_size[2] = 1;
   d.shared_segment_size = 0;
   CHECK(loongvk_mcs_patch_kd(kd, sizeof(kd), &d), "no shared patches");
   const uint32_t rsrc1_before = get_u32(kd + LOONGVK_KD_OFF_RSRC1);
   d.shared_segment_size = 4096;
   CHECK(loongvk_mcs_patch_kd(kd, sizeof(kd), &d), "shared patches");
   CHECK(get_u32(kd + LOONGVK_KD_OFF_RSRC1) == rsrc1_before,
         "the shared size does not disturb rsrc1");
   /* 4096 bytes -> (4096*8 + 0x3F8) & 0x1FFC00 = 0x8000 in the high field. */
   CHECK((get_u32(kd + LOONGVK_KD_OFF_GRANULATED) & 0x1FFC00u) == 0x8000u,
         "4096 shared bytes fold into the granulated size field");
}

/*
 * The floating-point mode lives in rsrc1 bits 21:14.  Two things must hold at
 * once:
 *
 *   - a dispatch whose shader declared no float controls keeps denorm mode
 *     NO_FLUSH (0x083C2076), which is why float_mode == 0 is substituted with
 *     the DEFAULT rather than leaving the field zero;
 *   - a dispatch whose shader requested DenormFlushToZero gets mode 0
 *     (FLUSH_SOURCE_OUTPUT) in both denorm fields.
 *
 * The mode is observable in results: under a flushing mode v_abs_f32 of the
 * subnormal 0x000003f0 returns 0x00000000, and under NO_FLUSH it returns the
 * input unchanged.
 */
static void
test_float_mode_field(void)
{
   uint8_t kd[LOONGVK_KD_SIZE];
   struct loongvk_mcs_dispatch d = {
      .kd_flags = 0x0facu,
      .kernel_object = UINT64_C(0x13e8200120),
      .entry = UINT64_C(0x13e80099a8),
      .kernarg_address = UINT64_C(0x13e8200080),
      .completion_signal = UINT64_C(0x400bff780),
      .num_sgprs = 8,
      .num_vgprs = 8,
      .group_size = { 1, 1, 1 },
      .grid_size = { 1, 1, 1 },
      /* A shader with no float controls keeps the default word.  UNSET says so
       * explicitly, because mode 0 is a real value and a zeroed field would
       * silently mean "flush". */
      .float_mode = LOONGVK_KD_FLOAT_MODE_UNSET,
   };

   /* No float controls declared: rsrc1 keeps its default word. */
   CHECK(loongvk_mcs_patch_kd(kd, sizeof(kd), &d), "no-mode patches");
   const uint32_t none = get_u32(kd + LOONGVK_KD_OFF_RSRC1);
   CHECK(none == 0x083C2076u,
         "a shader with no float controls keeps the vendor byte-identity");
   CHECK(((none >> 18) & 0x3u) == LOONGVK_KD_DENORM_NO_FLUSH &&
            ((none >> 20) & 0x3u) == LOONGVK_KD_DENORM_NO_FLUSH,
         "the hardware default denorm mode is NO_FLUSH");

   /* DenormFlushToZero requested: both denorm fields become
    * FLUSH_SOURCE_OUTPUT, and nothing outside bits 14:21 may move. */
   d.float_mode = LOONGVK_KD_FLOAT_MODE_FLUSH;
   CHECK(loongvk_mcs_patch_kd(kd, sizeof(kd), &d), "flush-mode patches");
   const uint32_t flush = get_u32(kd + LOONGVK_KD_OFF_RSRC1);
   CHECK(((flush >> 18) & 0x3u) == LOONGVK_KD_DENORM_FLUSH_SOURCE_OUTPUT &&
            ((flush >> 20) & 0x3u) == LOONGVK_KD_DENORM_FLUSH_SOURCE_OUTPUT,
         "DenormFlushToZero sets both denorm fields to FLUSH_SOURCE_OUTPUT");
   CHECK((flush & ~0x003FC000u) == (none & ~0x003FC000u),
         "the float mode touches only rsrc1 bits 14:21");
}

static void
test_rejects_malformed(void)
{
   uint8_t buf[LOONGVK_KD_SIZE];
   struct loongvk_kd ok = { .num_sgprs = 12, .num_vgprs = 4, .entry = 1 };

   CHECK(!loongvk_kd_build(NULL, sizeof(buf), &ok),
         "a missing output buffer is rejected");
   CHECK(!loongvk_kd_build(buf, sizeof(buf), NULL),
         "a missing descriptor is rejected");
   CHECK(!loongvk_kd_build(buf, LOONGVK_KD_SIZE - 1, &ok),
         "a short output buffer is rejected");

   struct loongvk_kd no_entry = { .num_sgprs = 12, .num_vgprs = 4, .entry = 0 };
   CHECK(!loongvk_kd_build(buf, sizeof(buf), &no_entry),
         "a zero entry is rejected rather than dispatching nowhere");
}

static void
test_union_field_is_isolated(void)
{
   /* Changing the register counts must move only the +0x30 dword. */
   uint8_t a[LOONGVK_KD_SIZE], b[LOONGVK_KD_SIZE];
   struct loongvk_kd ka = { .num_sgprs = 12, .num_vgprs = 4, .entry = 0x1000 };
   struct loongvk_kd kb = { .num_sgprs = 20, .num_vgprs = 4, .entry = 0x1000 };
   CHECK(loongvk_kd_build(a, sizeof(a), &ka), "a builds");
   CHECK(loongvk_kd_build(b, sizeof(b), &kb), "b builds");

   unsigned diff = 0;
   for (unsigned i = 0; i < sizeof(a); ++i)
      if (a[i] != b[i])
         diff++;
   /* sgpr 2 -> 3 granule changes only the value at +0x30, one byte. */
   CHECK(diff == 1,
         "changing the sgpr granule changes exactly one byte");
}


static void
test_register_count_bounds(void)
{
   /* +0x30 encodes ceil(sgpr/8) in four bits and ceil(vgpr/4) in six.  The
    * largest representable counts are 120 and 252; 256 would wrap to a granule
    * of zero, which describes a shader that uses no VGPRs at all. */
   CHECK(loongvk_kd_register_counts_valid(102, 252) &&
            !loongvk_kd_register_counts_valid(0, 256) &&
            !loongvk_kd_register_counts_valid(121, 4),
         "the granule field bounds are enforced");

   uint8_t buf[LOONGVK_KD_SIZE];
   struct loongvk_kd kd = {
      .num_sgprs = 16,
      .num_vgprs = 256,
      .entry = 0x1000,
   };
   CHECK(!loongvk_kd_build(buf, sizeof(buf), &kd),
         "256 VGPRs is rejected instead of wrapping to granule zero");
   kd.num_vgprs = 252;
   CHECK(loongvk_kd_build(buf, sizeof(buf), &kd),
         "252 VGPRs still builds");
   CHECK(get_u32(buf + LOONGVK_KD_OFF_GRANULATED) == (63u | (2u << 6)),
         "252 VGPRs encodes the maximum six-bit granule");

   struct loongvk_mcs_dispatch d = {
      .kd_flags = 0x0facu,
      .kernel_object = 0x1000,
      .entry = 0x1000,
      .kernarg_address = 0x2000,
      .completion_signal = 0x3000,
      .num_sgprs = 8,
      .num_vgprs = 256,
      .group_size = { 1, 1, 1 },
      .grid_size = { 1, 1, 1 },
      .float_mode = LOONGVK_KD_FLOAT_MODE_UNSET,
   };
   uint8_t record[LOONGVK_KD_SIZE] = {0};
   CHECK(!loongvk_mcs_patch_kd(record, sizeof(record), &d),
         "a dispatch with an unencodable VGPR count is refused");
}


static void
test_private_segment_size_carrier(void)
{
   struct loongvk_mcs_dispatch d = {
      .kd_flags = 0x0facu,
      .kernel_object = 0x1000,
      .entry = 0x1000,
      .kernarg_address = 0x2000,
      .completion_signal = 0x3000,
      .num_sgprs = 12,
      .num_vgprs = 8,
      .shared_segment_size = 0,
      .private_segment_size = 0x1234,
      .group_size = { 1, 1, 1 },
      .grid_size = { 1, 1, 1 },
      .float_mode = LOONGVK_KD_FLOAT_MODE_UNSET,
   };
   uint8_t kd[LOONGVK_KD_SIZE] = {0};
   CHECK(loongvk_mcs_patch_kd(kd, sizeof(kd), &d),
         "a scratch dispatch patches");
   CHECK(get_u32(kd + LOONGVK_KD_OFF_PRIVATE_SIZE) == 0x1234,
         "the per-dispatch private segment size reaches .kd +0x18 too");

   /*
    * The private segment size has a second carrier: the STSCFG command gated by
    * .kd flag bit 0x100 (en_sgpr_private_size).  Which one the hardware reads
    * is not established, and a shader cannot tell them apart - LCO emits
    * absolute flat scratch accesses with a compile-time stride, reading neither
    * value
    * (test_compute_scratch_carriers in the compiler suite pins that).  The
    * driver therefore makes the two agree, so a launch path that reads only one
    * of them still describes the same segment.  The command offsets are the
    * ones test_loongvk_mcs.c pins for the 0x0fac flag set.
    */
   uint8_t mcs[LOONGVK_MCS_MAX_LEN];
   size_t len = 0;
   CHECK(loongvk_mcs_build_dispatch(mcs, sizeof(mcs), &d, &len),
         "a scratch dispatch builds an MCS stream");
   CHECK((get_u32(mcs + 0x5c) & 0xff) == LOONGVK_MCS_OP_STSCFG,
         "the private-size carrier is an stscfg command");
   CHECK(((get_u32(mcs + 0x5c) >> 20) & 0xfff) == 1,
         "with exactly one payload dword");
   CHECK(get_u32(mcs + 0x60) == get_u32(kd + LOONGVK_KD_OFF_PRIVATE_SIZE),
         "both private-size carriers carry the same number");

   /*
    * The two single-carrier switches must each remove exactly one copy.  If one
    * of them zeroed both, a comparison of the two launches would compare two
    * identical streams and would establish nothing.
    */
   setenv("LOONGVK_PROBE_PRIVATE_STSCFG_ONLY", "1", 1);
   memset(kd, 0, sizeof(kd));
   len = 0;
   CHECK(loongvk_mcs_patch_kd(kd, sizeof(kd), &d) &&
             get_u32(kd + LOONGVK_KD_OFF_PRIVATE_SIZE) == 0 &&
             loongvk_mcs_build_dispatch(mcs, sizeof(mcs), &d, &len) &&
             get_u32(mcs + 0x60) == 0x1234,
         "STSCFG-only zeroes the .kd copy and keeps the STSCFG copy");
   unsetenv("LOONGVK_PROBE_PRIVATE_STSCFG_ONLY");

   setenv("LOONGVK_PROBE_PRIVATE_KD_ONLY", "1", 1);
   memset(kd, 0, sizeof(kd));
   len = 0;
   CHECK(loongvk_mcs_patch_kd(kd, sizeof(kd), &d) &&
             get_u32(kd + LOONGVK_KD_OFF_PRIVATE_SIZE) == 0x1234 &&
             loongvk_mcs_build_dispatch(mcs, sizeof(mcs), &d, &len) &&
             get_u32(mcs + 0x60) == 0,
         "KD-only keeps the .kd copy and zeroes the STSCFG copy");
   unsetenv("LOONGVK_PROBE_PRIVATE_KD_ONLY");
}

/*
 * The LDS window contract.
 *
 * loongvk_mcs_patch_kd() folds a declared window into rsrc0 as
 * (shared * 8 + 0x3F8) & 0x1FFC00: 128-byte granules, biased by 0x3F8 and
 * inserted at bits 20:10.  The table below is that fold evaluated, so a change
 * to the granule, the bias or the field width fails here instead of producing a
 * descriptor that under-declares LDS - which on the GPU presents as a fault
 * inside the LDS aperture, not as a size error.
 *
 * The aperture half pins the other end of the contract: the kernel driver fixes
 * lds_base = 1 << 48 and scratch_base = 2 << 48, the hardware is programmed
 * with the base's bits 47:32, and so every shared-memory access lands at
 * 0x1_0000_0000 + <32-bit offset>.  A fault address inside that window is an
 * LDS fault whose offset is the distance from the base.
 */
static void
test_lds_window_contract(void)
{
   /* The aperture word is the base's bits 47:32, so the window a shared-memory
    * access lands in starts at (0x10000 << 32) = 0x1_0000_0000_0000 - 256 TiB,
    * not at the 4 GiB boundary where the compute carrier puts its buffers.
    *
    * For both carrier faults pinned here the base bits 47:32 are 0, so neither
    * address can be a shared-memory access.  Read as global addresses they are
    * exactly one 16 KiB GPU page past a carrier BO (0x100084000 past text at
    * 0x100080000, 0x100094000 past .kd at 0x100090000).  The two readings
    * share every digit once the carrier's 4 GiB-based VAs are taken for LDS
    * offsets. */
   const uint64_t aperture = (uint64_t)LOONGVK_LDS_APERTURE_HI
                             << LOONGVK_APERTURE_GRANULE_SHIFT;
   CHECK(aperture == LOONGVK_LDS_APERTURE_BASE,
         "the aperture word is the driver's base >> 32");
   CHECK(aperture == (UINT64_C(1) << 48),
         "the group aperture is MAKE_LDS_APP_BASE_VI()");
   CHECK(UINT64_C(0x100084000) < aperture,
         "0x100084000 is BELOW the LDS aperture, so it is not an LDS access");
   CHECK(UINT64_C(0x100084000) - UINT64_C(0x100080000) == 0x4000,
         "it is one 16 KiB GPU page past the carrier's text BO");
   CHECK(UINT64_C(0x100094000) - UINT64_C(0x100090000) == 0x4000,
         "and the other measured fault is one page past the .kd BO");
   CHECK(LOONGVK_LDS_APERTURE_HI == 0x00010000u &&
            LOONGVK_SCRATCH_APERTURE_HI == 0x00020000u,
         "the aperture words are the driver's lds/scratch base >> 32");

   /* The fold evaluated: granulated_shm_size for a declared window. */
   static const struct { uint32_t bytes, field; } folds[] = {
      { 0, 0x00000 },     { 128, 0x00400 },    { 256, 0x00800 },
      { 512, 0x01000 },   { 4096, 0x08000 },   { 16384, 0x20000 },
   };
   uint8_t kd[LOONGVK_KD_SIZE];
   for (unsigned i = 0; i < sizeof(folds) / sizeof(folds[0]); ++i) {
      struct loongvk_mcs_dispatch d = {
         .kd_flags = 0x0facu,
         .kernel_object = UINT64_C(0x13e8200120),
         .entry = UINT64_C(0x13e80099a8),
         .kernarg_address = UINT64_C(0x13e8200080),
         .completion_signal = UINT64_C(0x400bff780),
         .num_sgprs = 8,
         .num_vgprs = 6,
         .shared_segment_size = folds[i].bytes,
         .group_size = { 1, 1, 1 },
         .grid_size = { 1, 1, 1 },
         .group_aperture_hi = LOONGVK_LDS_APERTURE_HI,
         .private_aperture_hi = LOONGVK_SCRATCH_APERTURE_HI,
      };
      memset(kd, 0, sizeof(kd));
      CHECK(loongvk_mcs_patch_kd(kd, sizeof(kd), &d), "kd patches");
      CHECK((get_u32(kd + LOONGVK_KD_OFF_GRANULATED) & 0x1FFC00u) ==
               folds[i].field,
            "the vendor fold's granulated_shm_size for this window");
      CHECK(get_u32(kd + LOONGVK_KD_OFF_SHARED_SIZE) == folds[i].bytes,
            "the .kd +0x1c copy carries the declared bytes, not the granule");
   }

   /* Representability: the field is 11 bits of 128-byte granules.  One past the
    * bound folds to a field that wrapped, which is the silent under-declaration
    * this check exists to refuse. */
   CHECK(loongvk_mcs_lds_representable(0), "no LDS is representable");
   CHECK(loongvk_mcs_lds_representable(16384), "16 KiB is representable");
   CHECK(loongvk_mcs_lds_representable(LOONGVK_LDS_MAX_REPRESENTABLE),
         "the largest nameable window is representable");
   CHECK(!loongvk_mcs_lds_representable(LOONGVK_LDS_MAX_REPRESENTABLE + 1),
         "one byte past the field is refused");

   struct loongvk_mcs_dispatch big = {
      .kd_flags = 0x0facu,
      .kernel_object = UINT64_C(0x13e8200120),
      .entry = UINT64_C(0x13e80099a8),
      .kernarg_address = UINT64_C(0x13e8200080),
      .completion_signal = UINT64_C(0x400bff780),
      .num_sgprs = 8,
      .num_vgprs = 6,
      .shared_segment_size = LOONGVK_LDS_MAX_REPRESENTABLE + 1,
      .group_size = { 1, 1, 1 },
      .grid_size = { 1, 1, 1 },
      .group_aperture_hi = LOONGVK_LDS_APERTURE_HI,
      .private_aperture_hi = LOONGVK_SCRATCH_APERTURE_HI,
   };
   uint8_t mcs[LOONGVK_MCS_MAX_LEN];
   size_t len = 0;
   CHECK(!loongvk_mcs_patch_kd(kd, sizeof(kd), &big),
         "an unrepresentable window is refused by the .kd patch");
   CHECK(!loongvk_mcs_build_dispatch(mcs, sizeof(mcs), &big, &len),
         "an unrepresentable window is refused by the stream builder");

   /* A dispatch that declares LDS needs an aperture to place it in: the KMD
    * refuses the queue in this state ("No group region found."), so the builder
    * applies the same rule one level down. */
   struct loongvk_mcs_dispatch no_res = {
      .kd_flags = 0x0facu,
      .kernel_object = UINT64_C(0x13e8200120),
      .entry = UINT64_C(0x13e80099a8),
      .kernarg_address = UINT64_C(0x13e8200080),
      .completion_signal = UINT64_C(0x400bff780),
      .num_sgprs = 8,
      .num_vgprs = 6,
      .shared_segment_size = 512,
      .group_size = { 1, 1, 1 },
      .grid_size = { 1, 1, 1 },
      .group_aperture_hi = 0,
      .private_aperture_hi = LOONGVK_SCRATCH_APERTURE_HI,
   };
   len = 0;
   CHECK(!loongvk_mcs_build_dispatch(mcs, sizeof(mcs), &no_res, &len),
         "LDS declared with no group aperture is refused");
   no_res.shared_segment_size = 0;
   len = 0;
   CHECK(loongvk_mcs_build_dispatch(mcs, sizeof(mcs), &no_res, &len),
         "the same dispatch without LDS still builds");
}

unsigned loongvk_kd_tests(void);

unsigned
loongvk_kd_tests(void)
{
   failures = 0;
   test_granulated_formula();
   test_record_layout();
   test_shared_segment_size();
   test_lds_window_contract();
   test_dispatch_rsrc_words();
   test_float_mode_field();
   test_rejects_malformed();
   test_union_field_is_isolated();
   test_register_count_bounds();
   test_private_segment_size_carrier();
   return failures;
}