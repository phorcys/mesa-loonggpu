/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * LG200 MCS dispatch builder.  See loonggpu_mcs.h for the stream layout.
 *
 * The command order below is fixed and must stay in this order.
 */

#include "lco_debug.h"
#include "loonggpu_cs_limits.h"
#include "loonggpu_mcs.h"
#include "lg200_cmd_pack.h"

#include "loonggpu_kd.h"

#include <stdlib.h>
#include <string.h>

/* Only these opcodes share the SCMD32 encoding. MCS STSCFG/SBMT use
 * different values and must not be equated with their GPIPE namesakes. */
_Static_assert(LOONGGPU_MCS_OP_NOP == LG200_STREAM_COMMAND_OPCODE_NO_OPERATION,
               "shared NOP opcode");
_Static_assert(LOONGGPU_MCS_OP_WB32 == LG200_STREAM_COMMAND_OPCODE_WRITEBACK_32,
               "shared WB32 opcode");
_Static_assert(LOONGGPU_MCS_OP_WB64 == LG200_STREAM_COMMAND_OPCODE_WRITEBACK_64,
               "shared WB64 opcode");
_Static_assert(LOONGGPU_MCS_OP_WBDBAR == LG200_STREAM_COMMAND_OPCODE_DBAR,
               "shared WBDBAR opcode");
_Static_assert(LOONGGPU_MCS_OP_POLL == LG200_STREAM_COMMAND_OPCODE_POLL,
               "shared POLL opcode");

/* The two names that exist in both namespaces deliberately differ: MCS STSCFG /
 * SBMT are MC_ITEM tags, SCMD32 STSCFG / SBMT are ring frames.  Pin the
 * difference so a later "cleanup" cannot fold one into the other. */
_Static_assert(LOONGGPU_MCS_OP_STSCFG != LG200_STREAM_COMMAND_OPCODE_STATE_CONFIG,
               "MCS STSCFG is not the SCMD32 STSCFG");
_Static_assert(LOONGGPU_MCS_OP_SBMT != LG200_STREAM_COMMAND_OPCODE_SUBMIT,
               "MCS SBMT is not the SCMD32 SBMT");

/*
 * Every emitter ORs its bitfields into the dword already at the write cursor
 * instead of storing a fresh value.  Since each command is emitted at a
 * different offset the two are equivalent for a zeroed buffer, but the masking
 * is reproduced exactly so a stream built into a dirty buffer is still
 * correct.
 */
struct writer {
   uint8_t *buf;
   size_t len;
   size_t cap;
   bool overflow;
};

static void
w_u32(struct writer *w, size_t off, uint32_t v)
{
   w->buf[off + 0] = (uint8_t)(v & 0xffu);
   w->buf[off + 1] = (uint8_t)((v >> 8) & 0xffu);
   w->buf[off + 2] = (uint8_t)((v >> 16) & 0xffu);
   w->buf[off + 3] = (uint8_t)((v >> 24) & 0xffu);
}

static void
w_u32_direct(uint8_t *p, uint32_t v)
{
   p[0] = (uint8_t)(v & 0xffu);
   p[1] = (uint8_t)((v >> 8) & 0xffu);
   p[2] = (uint8_t)((v >> 16) & 0xffu);
   p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static uint32_t
r_u32(const uint8_t *p)
{
   return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
          ((uint32_t)p[3] << 24);
}

static bool
reserve(struct writer *w, size_t n)
{
   if (w->len + n > w->cap) {
      w->overflow = true;
      return false;
   }
   return true;
}

/* MC_ITEM_NOP_TAG { op:8, reserved:24 }: only the low byte is cleared. */
static void
emit_nop(struct writer *w)
{
   if (!reserve(w, 4))
      return;
   const uint32_t old = r_u32(w->buf + w->len);
   w_u32(w, w->len, (old & 0xffffff00u) | LOONGGPU_MCS_OP_NOP);
   w->len += 4;
}

/*
 * MC_ITEM_STSCFG_TAG { op:8, offset:12, num:12 }.
 *
 * The header is 0x89 | ((id >> 2) << 8) | (num << 20): the id is a dword index,
 * so its low two bits are dropped, and the payload is num dwords of 4 bytes
 * each directly after the header.
 */
static void
emit_stscfg(struct writer *w, uint32_t id, const uint32_t *dwords, uint32_t num)
{
   if (!reserve(w, 4u + 4u * num))
      return;
   const uint32_t old = r_u32(w->buf + w->len);
   uint32_t header = (old & ~((0xfffu << 8) | (0xfffu << 20))) |
                     (((id >> 2) & 0xfffu) << 8) | ((num & 0xfffu) << 20) |
                     LOONGGPU_MCS_OP_STSCFG;
   w_u32(w, w->len, header);
   for (uint32_t i = 0; i < num; ++i)
      w_u32(w, w->len + 4u + 4u * i, dwords[i]);
   w->len += 4u + 4u * num;
}

/* MC_ITEM_GROUP_TAG { op:8, xid_enable:1, yid_enable:1, zid_enable:1 }. */
static void
emit_group(struct writer *w, uint32_t enable_bits, const uint32_t counts[3])
{
   if (!reserve(w, 16))
      return;
   const uint32_t old = r_u32(w->buf + w->len);
   const uint32_t header = (old & ~((1u << 8) | (1u << 9) | (1u << 10))) |
                           (enable_bits & ((1u << 8) | (1u << 9) | (1u << 10))) |
                           LOONGGPU_MCS_OP_GROUP;
   w_u32(w, w->len + 0, header);
   w_u32(w, w->len + 4, counts[0]);
   w_u32(w, w->len + 8, counts[1]);
   w_u32(w, w->len + 12, counts[2]);
   w->len += 16;
}

/* MC_ITEM_WAIT_TAG { op:8, reserved1:8, sid:4, reserved2:12 } - sid 0 here. */
static void
emit_wait(struct writer *w)
{
   if (!reserve(w, 4))
      return;
   w_u32(w, w->len, LOONGGPU_MCS_OP_WAIT);
   w->len += 4;
}

/* MC_ITEM_CINV_TAG { op:8, cache_inv_tag:4, reserved1:4, eop:1,
 * reserved2:15 }. */
static void
emit_cinv(struct writer *w, uint32_t tag, uint32_t eop)
{
   if (!reserve(w, 4))
      return;
   uint32_t v = LOONGGPU_MCS_OP_CINV | ((tag & 0xfu) << 8) | ((eop & 1u) << 16);
   w_u32(w, w->len, v);
   w->len += 4;
}

/* MC_ITEM_SBMT_TAG { op:8, skip:1, reserved:23 }.  A dispatch passes skip = 0
 * and then writes the 64-bit signal after the header. */
static void
emit_sbmt(struct writer *w, uint32_t skip, uint64_t signal)
{
   if (!reserve(w, 12))
      return;
   const uint32_t old = r_u32(w->buf + w->len);
   const uint32_t header = (old & ~(1u << 8)) | ((skip & 1u) << 8) |
                           LOONGGPU_MCS_OP_SBMT;
   w_u32(w, w->len + 0, header);
   w_u32(w, w->len + 4, (uint32_t)(signal & 0xffffffffu));
   w_u32(w, w->len + 8, (uint32_t)(signal >> 32));
   w->len += 12;
}

/* MC_ITEM_WBDBAR_TAG { op:8, reserved:24 }: the last command of the stream. */
static void
emit_wbdbar(struct writer *w)
{
   if (!reserve(w, 4))
      return;
   w_u32(w, w->len, LOONGGPU_MCS_OP_WBDBAR);
   w->len += 4;
}

/*
 * The workgroup-size word the aperture command carries in its first payload
 * dword: one 10-bit field per dimension, each holding (size - 1).  The second
 * and third payload dwords are the group and private apertures.
 *
 * This word is the only place the local size reaches hardware.  Without it the
 * firmware derives one wave per workgroup, so exactly one lane runs regardless
 * of the local size the shader declared.
 */
static uint32_t
shape_workgroup_size(const uint16_t group_size[3])
{
   return ((uint32_t)(group_size[0] - 1) & 0x3ffu) |
          (((uint32_t)(group_size[1] - 1) & 0x3ffu) << 10) |
          (((uint32_t)(group_size[2] - 1) & 0x3ffu) << 20);
}

/*
 * The launch-shape word:
 *
 *   rsrc1' = (ceil(local_x*local_y*local_z / 32) << 27)
 *            | ((rsrc1 | (2 << 12)) & 0x7C02FFF)
 *            | 0x3C0000
 *
 * The 0x3C0000 term is rsrc1's floating-point execution mode, not a reserved
 * constant:
 *
 *   bit 14:15  float_round_mode_32
 *   bit 16:17  float_round_mode_16_64
 *   bit 18:19  float_denorm_mode_32
 *   bit 20:21  float_denorm_mode_16_64
 *
 * The mask above (0x7C02FFF) deliberately clears bits 14..21, so these fields
 * are entirely supplied by the term OR-ed in below; the mode is therefore not
 * inherited from rsrc1 and cannot be left to a default.
 *
 * Mode 0 is FLUSH_SOURCE_OUTPUT, 1 FLUSH_OUTPUT, 2 FLUSH_SOURCE and 3
 * FLUSH_NONE.  Vulkan's DenormFlushToZero execution mode requires flushing both
 * on input and on output, i.e. mode 0, which is the value
 * LOONGGPU_KD_FLOAT_MODE_FLUSH carries in both denorm fields (loonggpu_kd.h).
 */
static uint32_t
shape_rsrc1(uint32_t rsrc1, const uint16_t group_size[3], uint32_t float_mode)
{
   const uint32_t invocations = (uint32_t)group_size[0] * group_size[1] * group_size[2];
   const uint32_t waves = (invocations + LCO_ABI_WAVE_SIZE - 1) / LCO_ABI_WAVE_SIZE;
   const uint32_t high = waves << 27;
   const uint32_t keep = (rsrc1 | (2u << 12)) & 0x7C02FFFu;
   /* A caller that did not specify a mode gets the hardware default.  UNSET is
    * a bit outside the mode fields precisely so it cannot collide with mode
    * 0. */
   const uint32_t mode = (float_mode == LOONGGPU_KD_FLOAT_MODE_UNSET)
                            ? LOONGGPU_KD_FLOAT_MODE_DEFAULT
                            : float_mode;
   return high | keep | (mode & 0x003FC000u);
}

/*
 * The resource word, with the shared size folded in:
 *
 *   rsrc0' = (rsrc0 & ~0x1FFC00) | ((shared * 8 + 0x3F8) & 0x1FFC00)
 *
 * The shared size field is granulated_shm_size (bits 20:10; 128-byte granules
 * with a 0x3f8 bias), matching the .kd's own bitfield.  With no shared memory
 * this is the identity.
 */
/* Environment overrides for the two carriers of the launch parameters: an
 * unset variable keeps the computed value. */
static uint32_t
probe_num_sgprs(uint32_t num_sgprs)
{
   const char *value = getenv("LOONGGPU_PROBE_FORCE_SGPR");
   if (value) {
      const unsigned long forced = strtoul(value, NULL, 0);
      if (forced <= 252)
         return (uint32_t)forced;
   }
   return num_sgprs;
}

static bool
probe_private_stscfg_only(void)
{
   return lco_env_flag("LOONGGPU_PROBE_PRIVATE_STSCFG_ONLY");
}

static bool
probe_private_kd_only(void)
{
   return lco_env_flag("LOONGGPU_PROBE_PRIVATE_KD_ONLY");
}

/*
 * Whether a declared LDS window can be named by granulated_shm_size.  Exported
 * so the launch path rejects a shader whose shared size the descriptor cannot
 * represent, rather than letting the fold below truncate it. This check
 * describes the producer's encoding bound, not a measured hardware fault
 * address or a native CPIPE queue/aperture contract.
 */
bool
loonggpu_mcs_lds_representable(uint32_t shared_bytes)
{
   return shared_bytes <= LOONGGPU_LDS_MAX_REPRESENTABLE &&
          shared_bytes <= LOONGGPU_LDS_PHYSICAL_BYTES;
}

static uint32_t
shape_rsrc0(uint32_t rsrc0, uint32_t shared_bytes)
{
   /* granulated_shm_size = floor((shared * 8 + 0x3F8) / 1024) in 128-byte
    * granules, which for 0/128/256/512/4096/16384/131072 bytes is
    * 0/1/2/4/32/128/1024.  A
    * kernel with no shared memory leaves the field zero, and a kernel that
    * declares 256 bytes of LDS still has granulated_shm_size 0 in its .kd:
    * folding the real size in at dispatch time is this function's job. */
   const uint32_t shm = (uint32_t)(((uint64_t)shared_bytes * 8u + 0x3F8u) &
                                   0x1FFC00u);
   return (rsrc0 & ~0x1FFC00u) | shm;
}

/*
 * .kd byte offsets this patch touches.  They agree with the record's own named
 * offsets in loonggpu_kd.h.
 */
#define KD_OFF_GROUP_SIZE_X 4u
#define KD_OFF_GROUP_SIZE_Y 6u
#define KD_OFF_GROUP_SIZE_Z 8u
#define KD_OFF_GRID_SIZE_X 12u
#define KD_OFF_GRID_SIZE_Y 16u
#define KD_OFF_GRID_SIZE_Z 20u
#define KD_OFF_SHARED_SIZE 28u
#define KD_OFF_ENTRY 32u
#define KD_OFF_KERNARG 40u
#define KD_OFF_GRANULATED 48u
#define KD_OFF_RSRC1 52u

static void
put_u16(uint8_t *p, uint16_t v)
{
   p[0] = (uint8_t)(v & 0xffu);
   p[1] = (uint8_t)((v >> 8) & 0xffu);
}

static void
put_u64(uint8_t *p, uint64_t v)
{
   w_u32_direct(p, (uint32_t)(v & 0xffffffffu));
   w_u32_direct(p + 4, (uint32_t)(v >> 32));
}

bool
loonggpu_mcs_patch_kd(uint8_t *kd, size_t kd_size,
                     const struct loonggpu_mcs_dispatch *d)
{
   if (!kd || !d || kd_size < 96u)
      return false;
   if (!loonggpu_kd_register_counts_valid(d->num_sgprs, d->num_vgprs))
      return false;
   const uint32_t local_size[3] = {
      d->group_size[0], d->group_size[1], d->group_size[2],
   };
   if (!loonggpu_mcs_lds_representable(d->shared_segment_size) ||
       !loonggpu_compute_launch_valid(local_size, d->shared_segment_size,
                                      loonggpu_compute_max_invocations(d->drm_features)))
      return false;

   const uint32_t rsrc0 = shape_rsrc0(
      loonggpu_kd_granulated(probe_num_sgprs(d->num_sgprs), d->num_vgprs),
      d->shared_segment_size);
   const uint32_t rsrc1 = shape_rsrc1(LOONGGPU_KD_RSRC1, d->group_size, d->float_mode);

   /* Geometry.  grid_size is the GLOBAL size, the same value the AQL packet
    * carries and the group command divides by the local size. */
   put_u16(kd + KD_OFF_GROUP_SIZE_X, d->group_size[0]);
   put_u16(kd + KD_OFF_GROUP_SIZE_Y, d->group_size[1]);
   put_u16(kd + KD_OFF_GROUP_SIZE_Z, d->group_size[2]);
   w_u32_direct(kd + KD_OFF_GRID_SIZE_X, d->grid_size[0]);
   w_u32_direct(kd + KD_OFF_GRID_SIZE_Y, d->grid_size[1]);
   w_u32_direct(kd + KD_OFF_GRID_SIZE_Z, d->grid_size[2]);

   /* Shared size and the kernarg address, which moves per dispatch once the
    * caller stages its arguments. */
   w_u32_direct(kd + KD_OFF_SHARED_SIZE, d->shared_segment_size);
   /* The private (scratch) segment size has two carriers: this descriptor
    * field and the STSCFG EN_SGPR_PRIVATE_SIZE word below.  Both are written so
    * a firmware path that reads either one sees the same number. */
   w_u32_direct(kd + LOONGGPU_KD_OFF_PRIVATE_SIZE,
                probe_private_stscfg_only() ? 0u : d->private_segment_size);
   put_u64(kd + KD_OFF_KERNARG, d->kernarg_address);
   put_u64(kd + KD_OFF_ENTRY, d->entry);

   /* The two resource words, shaped exactly as the stream's id-0x20 copy. */
   w_u32_direct(kd + KD_OFF_GRANULATED, rsrc0);
   w_u32_direct(kd + KD_OFF_RSRC1, rsrc1);

   return true;
}

bool
loonggpu_mcs_build_dispatch(uint8_t *out, size_t out_size,
                           const struct loonggpu_mcs_dispatch *d, size_t *out_len)
{
   if (!out || !d || !out_len || out_size < LOONGGPU_MCS_MAX_LEN)
      return false;
   const uint32_t local_size[3] = {
      d->group_size[0], d->group_size[1], d->group_size[2],
   };
   if (!loonggpu_mcs_lds_representable(d->shared_segment_size) ||
       !loonggpu_compute_launch_valid(local_size, d->shared_segment_size,
                                      loonggpu_compute_max_invocations(d->drm_features)))
      return false;

   /*
    * The compatibility producer requires a nonzero group selector for a
    * dispatch that declares LDS. Queue creation does not supply this value. */
   if (d->shared_segment_size != 0 && d->group_aperture_hi == 0)
      return false;

   /* The group command divides the grid by the local size, so a local size of
    * zero would fault.  The .kd flag word must be a subset of the defined bits:
    * an unknown bit would silently change which commands are emitted. */
   const uint32_t kd_known =
      LOONGGPU_MCS_KD_EN_SGPR_PRIVATE_BUFFER | LOONGGPU_MCS_KD_EN_SGPR_DISPATCH_PTR |
      LOONGGPU_MCS_KD_EN_SGPR_QUEUE_PTR | LOONGGPU_MCS_KD_EN_SGPR_KERNARG_PTR |
      LOONGGPU_MCS_KD_EN_SGPR_DISPATCH_ID | LOONGGPU_MCS_KD_EN_SGPR_FLAT_PRIVATE_INIT |
      LOONGGPU_MCS_KD_EN_SGPR_PRIVATE_SIZE | LOONGGPU_MCS_KD_EN_SGPR_GROUP_ID_X |
      LOONGGPU_MCS_KD_EN_SGPR_GROUP_ID_Y | LOONGGPU_MCS_KD_EN_SGPR_GROUP_ID_Z;
   if (d->kd_flags & ~kd_known)
      return false;

   memset(out, 0, LOONGGPU_MCS_MAX_LEN);
   struct writer w = { .buf = out, .len = 0, .cap = LOONGGPU_MCS_MAX_LEN,
                       .overflow = false };

   const uint32_t rsrc0 = shape_rsrc0(
      loonggpu_kd_granulated(probe_num_sgprs(d->num_sgprs), d->num_vgprs),
      d->shared_segment_size);
   const uint32_t rsrc1 = shape_rsrc1(LOONGGPU_KD_RSRC1, d->group_size, d->float_mode);

   /*
    * 1. The segment apertures.  num = 3 and, as the first command, the id is
    *    always 4 regardless of the flags.
    */
   {
      const uint32_t ap[3] = { shape_workgroup_size(d->group_size),
                               d->group_aperture_hi,
                               d->private_aperture_hi };
      emit_stscfg(&w, 4, ap, 3);
   }

   /*
    * 2. The implicit block: the kernel entry (as a lo/hi dword pair, not a
    *    64-bit store) and the two resource words.  The id 0x20 is fixed.
    */
   {
      const uint32_t blk[4] = {
         (uint32_t)(d->entry & 0xffffffffu), (uint32_t)(d->entry >> 32),
         rsrc0, rsrc1,
      };
      emit_stscfg(&w, 0x20, blk, 4);
   }

   /*
    * 3. The .kd flag-driven configuration commands.  cid starts at 0x40; the
    *    first command advances it with OR 0x10 and every later one with + 8.
    *    The id of each command therefore depends on which earlier ones fired.
    */
   {
      uint32_t cid = LOONGGPU_MCS_CFG_FIRST_ID;

      if (d->kd_flags & LOONGGPU_MCS_KD_EN_SGPR_PRIVATE_BUFFER) {
         emit_stscfg(&w, cid, d->scratch_resource_descriptor, 4);
         cid |= 0x10;
      }
      if (d->kd_flags & LOONGGPU_MCS_KD_EN_SGPR_DISPATCH_PTR) {
         const uint32_t kd[2] = { (uint32_t)(d->kernel_object & 0xffffffffu),
                                  (uint32_t)(d->kernel_object >> 32) };
         emit_stscfg(&w, cid, kd, 2);
         cid += 8;
      }
      if (d->kd_flags & LOONGGPU_MCS_KD_EN_SGPR_QUEUE_PTR) {
         const uint32_t ap[2] = { d->group_aperture_hi, d->group_aperture_hi };
         emit_stscfg(&w, cid, ap, 2);
         cid += 8;
      }
      if (d->kd_flags & LOONGGPU_MCS_KD_EN_SGPR_KERNARG_PTR) {
         const uint32_t ka[2] = { (uint32_t)(d->kernarg_address & 0xffffffffu),
                                  (uint32_t)(d->kernarg_address >> 32) };
         emit_stscfg(&w, cid, ka, 2);
         cid += 8;
      }
      if (d->kd_flags & LOONGGPU_MCS_KD_EN_SGPR_DISPATCH_ID) {
         const uint32_t zero[2] = { 0, 0 };
         emit_stscfg(&w, cid, zero, 2);
         cid += 8;
      }
      if (d->kd_flags & LOONGGPU_MCS_KD_EN_SGPR_FLAT_PRIVATE_INIT) {
         const uint32_t sb[2] = { d->scratch_backing_lo, d->scratch_backing_hi };
         emit_stscfg(&w, cid, sb, 2);
         cid += 8;
      }
      if (d->kd_flags & LOONGGPU_MCS_KD_EN_SGPR_PRIVATE_SIZE) {
         const uint32_t v = probe_private_kd_only()
                               ? 0u
                               : d->has_scratch ? d->scratch_slot_size_log2
                                                : d->private_segment_size;
         emit_stscfg(&w, cid, &v, 1);
      }
   }

   /*
    * 4. The dispatch command.  On LG200 it emits nothing: the LG210 variant
    *    writes 0x8e plus a 64-bit operand and must not be used here, so the
    *    step is present only as this comment.
    */

   /*
    * 4b. Optional head invalidate.  Placed between the last state command and
    *     the group command so the cache is clean before the waves fetch
    *     anything, while the state block above is already complete.
    */
   if (d->pre_cinv)
      emit_cinv(&w, 0xf, 0);

   /*
    * 5. The group command.  The three dwords are a WORKGROUP count: writing the
    *    GLOBAL size would launch one workgroup per work item - every invocation
    *    runs, but each one reports gl_LocalInvocationID = 0 and a different
    *    gl_WorkGroupID, so the grouping is destroyed.  Dividing by the local
    *    size is correct.
    *
    *    The per-workgroup thread count does NOT come from here: it is the
    *    packed workgroup size in the aperture command's first payload dword
    *    (see shape_workgroup_size).  The three enable bits come from kd_flags
    *    bits 9/10/11.
    */
   {
      const uint32_t counts[3] = {
         d->grid_size[0] / d->group_size[0],
         d->grid_size[1] / d->group_size[1],
         d->grid_size[2] / d->group_size[2],
      };
      const uint32_t enable = ((d->kd_flags >> 9) & 7u) << 8;
      emit_group(&w, enable, counts);
   }

   /* 6. wait, 7. cinv(0xf, 0), 8. the completion signal, 9. wbdbar. */
   emit_wait(&w);
   emit_cinv(&w, 0xf, 0);
   emit_sbmt(&w, 0, d->completion_signal);
   emit_wbdbar(&w);

   if (w.overflow)
      return false;

   /*
    * 10. Pad to 64 bytes so the byte write pointer this driver publishes stays
    *     64-byte aligned, which is what the kernel's DOORBELL validation
    *     demands.  MCS is self-delimiting, so NOP padding is always safe.
    */
   while ((w.len & 0x3fu) != 0)
      emit_nop(&w);
   if (w.overflow || w.len > LOONGGPU_MCS_MAX_LEN)
      return false;

   *out_len = w.len;
   return true;
}
