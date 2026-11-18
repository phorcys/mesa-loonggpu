/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * LG200 MCS (Micro-Code Stream) dispatch builder.
 *
 * The CPIPE user ring does not carry HSA AQL packets.  A kernel dispatch is a
 * sequence of MCS commands copied into the ring: a perfectly formed AQL packet
 * at the right write pointer is ignored because the firmware is waiting for
 * MCS.  This file builds that stream.
 *
 * The command order is fixed; the stream is only valid when the commands appear
 * in the order loonggpu_mcs_build_dispatch() emits them.
 *
 * This builder is deliberately pure: it writes bytes into a caller buffer and
 * allocates nothing, so a unit test can pin the stream against a reference
 * before anything reaches the CPIPE.
 */

#ifndef LOONGGPU_MCS_H
#define LOONGGPU_MCS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/*
 * One command is a little-endian dword with the opcode in the low byte,
 * followed by an opcode-specific payload of further dwords.  The MC_ITEM_*_TAG
 * structs name the header bitfields.
 *
 * The opcode byte is only meaningful inside its own command stream.  Three
 * namespaces exist on this chip and they must not be compared:
 *
 *   MCS      the microcode command stream a compute queue consumes
 *            (MC_ITEM_*_TAG, 256-byte item slots); values below;
 *   SCMD32   the kernel ring frames (genxml/lg200.xml, Stream Command Opcode); STSCFG is 0x01 and SBMT is 0x03 there;
 *   GSPKT    the vendor 2D/GPU command stream, where 0x89 is DRAW and 0x8a is
 *            VM_BIND (frozen-vendor-refs:include/loonggpu.h:607-611).
 *
 * The names STSCFG and SBMT collide across namespaces; their values do not.
 * Only NOP, WB32, WB64, DBAR and POLL are shared, and the assertions in
 * loonggpu_mcs.c pin exactly that.
 */
#define LOONGGPU_MCS_OP_NOP 0x00u
#define LOONGGPU_MCS_OP_WB32 0x10u
#define LOONGGPU_MCS_OP_WB64 0x11u
#define LOONGGPU_MCS_OP_WBDBAR 0x16u
#define LOONGGPU_MCS_OP_POLL 0x83u
#define LOONGGPU_MCS_OP_SIGNAL 0x86u
#define LOONGGPU_MCS_OP_GROUP 0x87u
#define LOONGGPU_MCS_OP_BAR_VAL 0x88u
#define LOONGGPU_MCS_OP_STSCFG 0x89u
#define LOONGGPU_MCS_OP_SBMT 0x8au
#define LOONGGPU_MCS_OP_CINV 0x8bu
#define LOONGGPU_MCS_OP_SYNC 0x8cu
#define LOONGGPU_MCS_OP_WAIT 0x8du
#define LOONGGPU_MCS_OP_DISPATCH 0x8eu

/*
 * The per-packet MCS slot is 256 bytes, so no single dispatch may exceed it.
 * The stream for an ordinary compute shader is much shorter.
 */
#define LOONGGPU_MCS_MAX_LEN 256u

/*
 * The .kd +0x00 flag dword.  These are the kernel_descriptor_t bits that gate
 * the configuration stscfg commands (en_sgpr_private_buffer ...
 * en_sgpr_group_id_z).  A normal compute shader sets 0x0fac, i.e. bits 2, 3,
 * 5, 7 and 8.
 */
#define LOONGGPU_MCS_KD_EN_SGPR_PRIVATE_BUFFER (1u << 2)
#define LOONGGPU_MCS_KD_EN_SGPR_DISPATCH_PTR (1u << 3)
#define LOONGGPU_MCS_KD_EN_SGPR_QUEUE_PTR (1u << 4)
#define LOONGGPU_MCS_KD_EN_SGPR_KERNARG_PTR (1u << 5)
#define LOONGGPU_MCS_KD_EN_SGPR_DISPATCH_ID (1u << 6)
#define LOONGGPU_MCS_KD_EN_SGPR_FLAT_PRIVATE_INIT (1u << 7)
#define LOONGGPU_MCS_KD_EN_SGPR_PRIVATE_SIZE (1u << 8)
#define LOONGGPU_MCS_KD_EN_SGPR_GROUP_ID_X (1u << 9)
#define LOONGGPU_MCS_KD_EN_SGPR_GROUP_ID_Y (1u << 10)
#define LOONGGPU_MCS_KD_EN_SGPR_GROUP_ID_Z (1u << 11)

/* The id the config block starts from, and the step each command advances it
 * by: the first command advances with OR 0x10 and every later one adds 8. */
#define LOONGGPU_MCS_CFG_FIRST_ID 0x40u

struct loonggpu_mcs_dispatch {
   /* .kd +0x00.  Gates which configuration commands are emitted, and supplies
    * the group command's three enable bits (bits 9/10/11). */
   uint32_t kd_flags;
   /* GPU VA of the 96-byte .kd record (the AQL kernel_object). */
   uint64_t kernel_object;
   /* GPU VA of the first instruction - the .kd's own +0x20 word.  This must be
    * the same value the descriptor carries so the implicit block and the .kd
    * cannot disagree. */
   uint64_t entry;
   /* GPU VA of the implicit-argument block. */
   uint64_t kernarg_address;
   /* GPU VA of the 64-bit signal the device increments once per completed
    * packet; the AQL completion_signal. */
   uint64_t completion_signal;
   /* Register counts from the compiler.  They are packed exactly as the .kd's
    * +0x30 word, by loonggpu_kd_granulated(), so the two cannot drift. */
   uint32_t num_sgprs;
   uint32_t num_vgprs;
   /* Declared shared-memory bytes, which land in granulated_shm_size. */
   uint32_t shared_segment_size;
   /* Native compute capabilities negotiated with the kernel. */
   uint64_t drm_features;
   /* Local size (the shader's workgroup size).  The aperture command's first
    * payload dword is the PACKED workgroup size derived from this - see
    * shape_workgroup_size() in loonggpu_mcs.c - so it is deliberately not a
    * caller field: every dispatch must carry it or the hardware runs one
    * lane. */
   uint16_t group_size[3];
   /* AQL grid_size: the GLOBAL size in work-items, NOT the workgroup count.
    * The group command divides this by group_size to obtain the count, so a
    * caller holding a workgroup count must multiply by group_size first. */
   uint32_t grid_size[3];
   /* Configuration words taken from the queue and scratch state.  They stay
    * zero when a dispatch has no private segment. */
   uint32_t group_aperture_hi;
   uint32_t private_aperture_hi;
   uint32_t scratch_resource_descriptor[4];
   uint32_t scratch_backing_lo;
   uint32_t scratch_backing_hi;
   /* The .kd +0x18 private_segment_size, used when bit 0x100 selects it. */
   uint32_t private_segment_size;
   /* The "queue has a scratch region" branch: when true, bit 0x100 of kd_flags
    * carries a slot-size log2 instead of the private size.  This driver uses
    * one whole segment per dispatch, so it is always false. */
   bool has_scratch;
   uint32_t scratch_slot_size_log2;
   /*
    * rsrc1 bits 14:21 - the dispatch's floating-point execution mode.  Taken
    * from the shader's SPIR-V float-control execution modes (see
    * loonggpu_denorm_mode_for_nir).  LOONGGPU_KD_FLOAT_MODE_UNSET makes the
    * builder substitute LOONGGPU_KD_FLOAT_MODE_DEFAULT, which is FLUSH_NONE in
    * both denorm fields; any other value is used as given.
    */
   uint32_t float_mode;
   /*
    * Emit a full CINV(0xf, 0) after the state-configuration block and before
    * the group command, so every cache is invalidated before the waves read
    * their descriptors, textures and SSBOs.  The CPU-side upload path has no
    * cache-maintenance entry point (see loonggpu_memory_wait_gpu), so a
    * device-side write can leave a valid stale line behind.  The dispatch
    * already carries a CINV at its tail; this only adds one at the head, so no
    * new command shape reaches the firmware.  Default false.
    */
   bool pre_cinv;
};

/*
 * Build the MCS stream for one kernel dispatch into @out.
 *
 * @out must have room for LOONGGPU_MCS_MAX_LEN bytes.  On success @out_len
 * receives the emitted length, already padded to a 64-byte multiple so the byte
 * write pointer it publishes stays 64-byte aligned, which is what the kernel's
 * DOORBELL validation (IS_ALIGNED(wptr, 64)) requires.  MCS is a
 * self-delimiting dword stream, so extra NOP padding is always legal.
 *
 * Returns false on a missing argument, a short buffer, a bad kd_flags word, a
 * zero group dimension, or a dispatch whose natural length would exceed
 * LOONGGPU_MCS_MAX_LEN - i.e. anything that would otherwise reach the ring as a
 * silently malformed stream.
 */
bool loonggpu_mcs_build_dispatch(uint8_t *out, size_t out_size,
                                const struct loonggpu_mcs_dispatch *d,
                                size_t *out_len);

/*
 * Whether @shared_bytes fits physical LDS and can be named by
 * granulated_shm_size (rsrc0 bits 20:10, a 128-byte granule). The descriptor
 * field can encode more than the chip physically owns, so both bounds apply.
 */
bool loonggpu_mcs_lds_representable(uint32_t shared_bytes);


/*
 * Patch the per-dispatch fields of the 96-byte .kd record at @kd.
 *
 * The record is not frozen at its creation values: every dispatch writes the
 * AQL packet's workgroup size, grid size, shared size and kernarg address into
 * it and recomputes the two resource words.  The firmware reads those words
 * when it launches the waves, so a record that keeps creation-time zeros
 * describes a different launch than the one asked for - in particular an
 * unshaped rsrc1 does not carry the wave geometry.
 *
 * The resource words are byte-identical to the ones
 * loonggpu_mcs_build_dispatch() puts in the id-0x20 configuration command,
 * because both call the same two shaping helpers, so the descriptor and the
 * stream cannot drift apart.
 *
 * Returns false for a missing argument, a short buffer, or a zero group
 * dimension (which the group command would divide by).
 */
bool loonggpu_mcs_patch_kd(uint8_t *kd, size_t kd_size,
                          const struct loonggpu_mcs_dispatch *d);

/*
 * Choose the ring byte offset for the next MCS stream.
 *
 * The ring is circular and the driver publishes the END of the stream as the
 * byte write pointer, which the kernel's DOORBELL path rejects with -EINVAL
 * unless it is 64-byte aligned and strictly below the ring size.  A stream may
 * occupy up to LOONGGPU_MCS_MAX_LEN bytes, so a candidate offset @slot is usable
 * only when
 *
 *     slot + LOONGGPU_MCS_MAX_LEN < LOONGGPU_CS_RING_SIZE
 *
 * i.e. the worst-case stream has to fit, not just the current one.  Testing
 * `slot + MAX_LEN <= ring_size` would leave the exact boundary slot
 * ring_size - MAX_LEN admissible: a maximal stream started there would end at
 * ring_size and the doorbell would be refused.  The stream is not wrapped by
 * copying across the end, because the firmware's read index is a byte counter
 * and a straddling stream is not expressible; a fresh stream starts at @first
 * instead.  Because MCS is a self-delimiting dword stream, skipping the tail is
 * always legal.
 *
 * Returns @slot unchanged when it fits, else @first.  @slot itself must already
 * be 64-byte aligned and below the ring size, which the caller maintains.
 */
static inline uint32_t
loonggpu_mcs_ring_offset(uint32_t slot, uint32_t ring_size, uint32_t first)
{
   if (slot >= ring_size ||
       (uint64_t)slot + LOONGGPU_MCS_MAX_LEN >= ring_size)
      return first;
   return slot;
}

/*
 * The byte offset just past the 64-byte-aligned span a stream of @len bytes (as
 * returned by loonggpu_mcs_build_dispatch) occupies.  @len must be non-zero and
 * no greater than LOONGGPU_MCS_MAX_LEN.
 */
static inline uint32_t
loonggpu_mcs_next_offset(uint32_t slot, size_t len)
{
   return slot + (uint32_t)((len + 63u) & ~(size_t)63u);
}

#endif /* LOONGGPU_MCS_H */
