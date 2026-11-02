/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

/*
 * Compute dispatch entrypoints for LoongVK.
 *
 * Why this file exists: the generated device dispatch table names
 * loongvk_CmdDispatch / loongvk_CmdDispatchBase / loongvk_CmdDispatchIndirect
 * as weak-undefined symbols, and the shared Vulkan runtime provides no
 * implementation of its own - vk_common_CmdDispatch forwards straight to
 * disp->CmdDispatchBase (vk_command_buffer.c:212), and no vk_common_CmdDispatchBase
 * exists anywhere in src/vulkan/.  So before this file the table slot held
 * NULL and a single vkCmdDispatch() call dereferenced it.
 *
 * The recorded dispatch is emitted here as an AQL kernel-dispatch packet on a
 * CPIPE user queue.  Execution is no longer a stub, but it is also not yet a
 * working compute path: the packet protocol is measured and implemented, while
 * the compiler side still refuses shared memory and barriers, and LDS sizing is
 * unpropagated.  See docs/kcd/09-compute-abi-and-design.md.
 */

#include "lco_debug.h"
#include "loongvk_private.h"
#include "loong_descriptor.h"
#include "loongvk_errors.h"

#include "loongvk_aql.h"
#include "loongvk_cs_kernarg.h"
#include "loongvk_cs_scratch.h"
#include "loongvk_kd.h"
#include "loongvk_mcs.h"
#include "loongvk_entrypoints.h"

#include "util/os_time.h"
#include "util/u_memory.h"
#include "vk_command_buffer.h"

#include <inttypes.h>

_Static_assert((LOONGVK_KD_FLAGS &
                (LOONGVK_MCS_KD_EN_SGPR_FLAT_PRIVATE_INIT |
                 LOONGVK_MCS_KD_EN_SGPR_PRIVATE_SIZE)) ==
                  (LOONGVK_MCS_KD_EN_SGPR_FLAT_PRIVATE_INIT |
                   LOONGVK_MCS_KD_EN_SGPR_PRIVATE_SIZE),
               "compute .kd flags must stage the private base and segment size");

/* Ring geometry.  The kernel requires a power of two, 64-byte aligned, within
 * [4096, 1 MiB] (lg_userq_size_valid).  The storage allocation is rounded to
 * the active 4 KiB or 16 KiB GPU page size, and 64 KiB of command space leaves
 * room for a burst of packets. */
/* Attempts for a doorbell the kernel refused before publishing it.  Bounded like
 * the submit path's, and for the same reason: a client's dispatch must not become
 * a spin loop. */
#define LOONGVK_CS_DOORBELL_RETRIES 4u

#define LOONGVK_CS_RING_SIZE (64u * 1024u)
#define LOONGVK_CS_RING_INDEX_SIZE 64u

#define LOONGVK_CS_FIRST_SLOT 0u

/*
 * The MQD points the firmware's rd_ptr/wr_ptr at a separate 64-byte index
 * block immediately before the ring.  The vendor layout puts the write
 * counter first and the consumed counter second.
 */
#define LOONGVK_CS_WIDX_OFF 0u
#define LOONGVK_CS_RIDX_OFF 8u

/*
 * One dispatch's staging.  The kernarg base is also the descriptor resource
 * root, because the compiler reads both from s[6:7] (see loongvk_cs_kernarg.h):
 *
 *   +0x00  descriptor set-pointer table     (LOONGVK_CS_ROOT_POINTER_SIZE)
 *   +0x50  implicit-argument (geometry) block
 *   +0x90  push-constant window             (LOONGVK_MAX_PUSH_CONSTANTS)
 *   +0x190 driver-hidden scratch segment address (LCO_ABI_CS_HIDDEN_SIZE)
 *   +0x1a0 64-bit completion signal
 *   +0x1c0 packed descriptor slots (LOONGVK_CS_MAX_SLOTS x 0x40, filling the
 *           rest of the 16 KiB page)
 *
 * Everything shares the one resident staging allocation, so the per-dispatch
 * descriptor root needs no extra BO and no separate residency handling.  The
 * MCS stream names the kernarg and the signal by GPU VA.
 */
#define LOONGVK_CS_ROOT_OFF 0u
#define LOONGVK_CS_KERNARG_OFF LOONGVK_CS_IMPLICIT_ARG_OFFSET
/* The staged push-constant window sits between the geometry block and the
 * completion signal.  Keeping the signal and the descriptor slots where they
 * were would have put the push constants on top of the signal, so the signal is
 * placed after the window instead. */
/* C1's driver-hidden compute window (the scratch segment address) follows the
 * public push-constant window at exactly the relative position the compiler
 * looks for it (LCO_ABI_CS_HIDDEN_OFFSET), so the completion signal moves past
 * both. */
#define LOONGVK_CS_SIGNAL_OFF                                                \
   ((LOONGVK_CS_PUSH_CONSTANT_OFFSET + LOONGVK_MAX_PUSH_CONSTANTS +         \
     LCO_ABI_CS_HIDDEN_SIZE + 7u) & ~7u)
/* Descriptor slots are 64 bytes and the graphics path keeps them 64-byte
 * aligned, so this offset is too. */
#define LOONGVK_CS_SLOTS_OFF \
   ((LOONGVK_CS_SIGNAL_OFF + 8u + 63u) & ~63u)
/*
 * Descriptor slots live after the signal.  One page holds 64 slots of 64 bytes
 * (see LOONGVK_DESCRIPTOR_SLOT_SIZE), which is far more than a compute
 * pipeline's fixed binding count: a Vulkan compute layout has no variable
 * descriptor arrays in this driver's contract, and the graphics path's own
 * per-set windows are of the same order.  A dispatch that needs more is
 * rejected before it can read an unpacked slot.
 */
#define LOONGVK_CS_SLOTS_SIZE (16384u - LOONGVK_CS_SLOTS_OFF)
#define LOONGVK_CS_MAX_SLOTS (LOONGVK_CS_SLOTS_SIZE / 64u)
/*
 * Inline uniform blocks are staged in a second page after the slot page, one
 * set-sized window per set (the same stride the graphics resource root uses).
 * A slot packs a plain buffer descriptor pointing at that window, which is the
 * handle the compiler already reads for a UBO.
 */
#define LOONGVK_CS_INLINE_OFF 16384u
#define LOONGVK_CS_INLINE_SIZE \
   (LOONGVK_INLINE_UNIFORM_SET_STRIDE * LOONGVK_MAX_DESCRIPTOR_SETS)

/* Bytes actually used (root table + block + signal + slots + inline data). */
#define LOONGVK_CS_STAGE_USED \
   (LOONGVK_CS_INLINE_OFF + LOONGVK_CS_INLINE_SIZE)
/* Bytes to allocate.  The kernel requires a GPU-page multiple; 16 KiB is a
 * multiple of both supported 4 KiB and 16 KiB page configurations. */
#define LOONGVK_CS_STAGE_SIZE ((LOONGVK_CS_STAGE_USED + 16383u) & ~16383u)

/*
 * The ring's first slot has to leave room for a maximal MCS stream, or
 * loongvk_mcs_ring_offset() would "wrap" to a slot that does not fit and every
 * subsequent dispatch would publish a write pointer the kernel refuses.  Pin it
 * at compile time so shrinking the ring or growing the maximum cannot turn that
 * into a silent runtime condition.
 */
_Static_assert(LOONGVK_CS_FIRST_SLOT + LOONGVK_MCS_MAX_LEN < LOONGVK_CS_RING_SIZE,
               "the first ring slot must hold a maximal MCS stream");
_Static_assert(LOONGVK_CS_FIRST_SLOT % 64u == 0u,
               "the first ring slot must satisfy the 64-byte wptr alignment");
_Static_assert(LOONGVK_MCS_MAX_LEN % 4u == 0u,
               "SubmitMCS requires a stream length that is a multiple of 4");

/* Timeout for a single dispatch.  The vendor runtime's own constants are in
 * unknown units and must not be copied; this is the driver's policy - long
 * enough for a slow dispatch, short enough that a wedged engine surfaces as an
 * error rather than a freeze. */
#define LOONGVK_CS_TIMEOUT_NS (5ull * 1000ull * 1000ull * 1000ull)

/*
 * Evidence for the most recent submitted stream.
 *
 * A submit that wedges CPIPE never returns from the completion wait, and the
 * ring mapping - the only other copy of the stream - is dropped BEFORE the
 * doorbell, so without this record a hang costs a reboot and leaves nothing to
 * diagnose.  Measured: a compute dispatch (16x16 local, 8x8 groups) wedged the
 * CP in round 1372 and the entire symptom was one "compute completion wait
 * timed out" line; the stream that caused it was gone.
 *
 * The record is filled for every submit (bounded by LOONGVK_MCS_MAX_LEN bytes)
 * and printed only when the wait fails, so a wedge documents itself.
 */
struct loongvk_cs_submit_record {
   bool valid;
   uint32_t queue_id;
   uint32_t slot;
   uint32_t mcs_len;
   uint32_t packet_words;
   uint32_t grid[3];
   uint32_t group[3];
   uint32_t groups[3];
   uint32_t sgprs;
   uint32_t vgprs;
   uint32_t lds;
   uint32_t scratch_bytes;
   uint64_t root;
   uint64_t kernel_object;
   uint64_t entry;
   uint64_t signal;
   uint64_t scratch;
   uint64_t wptr;
   uint32_t packet[LOONGVK_MCS_MAX_LEN / 4u];
};

struct loongvk_cs_queue {
   bool created;
   bool teardown_failed;
   uint32_t queue_id;
   /*
    * The winsys that owns this queue's BOs and the DRM file it was created on.
    * It is the PHYSICAL device's winsys, not a logical device's, because the
    * queue lives for the instance (K16, see loongvk_cs_queue_finish()).
    */
   struct loong_winsys *owner_ws;

   struct loong_bo *ring_bo;
   struct loong_va *ring_va;
   uint64_t ring_address;
   uint64_t ring_storage_size;

   struct loong_bo *stage_bo;
   struct loong_va *stage_va;
   uint64_t stage_address;

   /* Next stream slot, in bytes from the ring base; 64-byte aligned. */
   uint32_t slot;

   /* The last submit, kept so a timeout can print what wedged the CP. */
   struct loongvk_cs_submit_record last;
};

static bool
cs_queue_destroy(struct loongvk_cs_queue *q)
{
   if (!q)
      return true;
   /* The ring/staging BOs are the physical device's (see cs_queue_ensure). */
   struct loong_winsys *ws = q->owner_ws;
   if (!ws)
      return false;
   if (q->teardown_failed)
      return false;
   if (q->created) {
      if (!ws->userq_free) {
         q->teardown_failed = true;
         return false;
      }
      const int ret = ws->userq_free(ws, q->queue_id);
      if (ret) {
         /* The kernel's FREE is fence-backed.  If it still fails, releasing
          * the VM mapping would let CPIPE dereference a recycled VA.  Keep
          * the allocation quarantined until the DRM fd teardown handles the
          * failed queue, and make the failure visible to the caller. */
         fprintf(stderr,
                 "loongvk: refusing to release compute ring after queue "
                 "teardown failure (%d)\n",
                 ret);
         q->teardown_failed = true;
         return false;
      }
      q->created = false;
   }
   if (q->ring_bo) {
      if (q->ring_va) {
         if (ws->bo_va_unmap(q->ring_bo, 0, q->ring_storage_size,
                             q->ring_va)) {
            q->teardown_failed = true;
            return false;
         }
         if (ws->va_free(q->ring_va)) {
            q->teardown_failed = true;
            return false;
         }
         q->ring_va = NULL;
      }
      ws->bo_destroy(q->ring_bo);
      q->ring_bo = NULL;
   }
   if (q->stage_bo) {
      if (q->stage_va) {
         if (ws->bo_va_unmap(q->stage_bo, 0, LOONGVK_CS_STAGE_SIZE,
                             q->stage_va)) {
            q->teardown_failed = true;
            return false;
         }
         if (ws->va_free(q->stage_va)) {
            q->teardown_failed = true;
            return false;
         }
         q->stage_va = NULL;
      }
      ws->bo_destroy(q->stage_bo);
      q->stage_bo = NULL;
   }
   FREE(q);
   return true;
}

bool
loongvk_cs_queue_finish(struct loongvk_device *device)
{
   if (!device->cs_queue)
      return true;

   struct loongvk_cs_queue *q = device->cs_queue;
   struct loongvk_physical_device *pdev = loongvk_device_physical(device);
   device->cs_queue = NULL;

   simple_mtx_lock(&pdev->cs_queue_lock);
   if (pdev->cs_queue != q) {
      /* Never published (a creation that failed): this device owns it. */
      simple_mtx_unlock(&pdev->cs_queue_lock);
      return cs_queue_destroy(q);
   }
   if (pdev->cs_queue_refs > 0)
      pdev->cs_queue_refs--;
   /*
    * K16: the queue deliberately SURVIVES the last logical device.  It is
    * owned by the physical device and is torn down by
    * loongvk_cs_queue_finish_physical() when the instance goes away.
    *
    * Measured, and this is the fix: CTS builds and drops a VkDevice per test
    * case, so tying the queue to the logical-device refcount made one DRM file
    * create/destroy the CPIPE queue -- and with it reserve and release a
    * dedicated VMID and re-emit the PASID/VMID binding the firmware translates
    * the ring with -- once per case.  Kernel logs from a criterion run: 92
    * "userq: created compute queue", every one "pasid=0x800d", and 92 "vmid:
    * reserved DRM vmid 1 for pasid 0x800d".  The wedge then hit on one of
    * those cycles at the *ring* address under vmid 4, which the kernel already
    * names K16: "a DRM queue executed in vmid 4 with nothing mapped at its
    * ring address".  Keeping one queue for the whole instance removes all of
    * that churn: one create, one VMID reservation, one binding.
    */
   simple_mtx_unlock(&pdev->cs_queue_lock);
   return true;
}

/*
 * Tear the compute queue down once, at the end of the physical device's life.
 * Only called from loongvk_physical_device_destroy(), before its winsys is
 * destroyed, because the queue's BOs belong to that winsys.
 */
void
loongvk_cs_queue_finish_physical(struct loongvk_physical_device *pdev)
{
   struct loongvk_cs_queue *q;

   simple_mtx_lock(&pdev->cs_queue_lock);
   q = pdev->cs_queue;
   pdev->cs_queue = NULL;
   pdev->cs_queue_refs = 0;
   simple_mtx_unlock(&pdev->cs_queue_lock);

   cs_queue_destroy(q);
}

/*
 * Allocate a BO plus a VA and map the BO into it.  On any failure everything
 * allocated so far is released, so the caller has one thing to check.
 */
static bool
cs_alloc_mapped(struct loong_winsys *ws, uint64_t size, uint64_t alignment,
                struct loong_bo **bo_out, struct loong_va **va_out,
                uint64_t *address_out)
{
   struct loong_bo *bo = NULL;
   struct loong_va *va = NULL;
   uint64_t address = 0;

   if (ws->bo_create(ws, size, alignment, LOONG_BO_DOMAIN_GTT,
                     LOONG_BO_CPU_ACCESS, &bo))
      return false;
   if (ws->va_alloc(ws, size, alignment, &va, &address)) {
      ws->bo_destroy(bo);
      return false;
   }
   if (ws->bo_va_map(bo, 0, size, va, LOONG_VA_READ | LOONG_VA_WRITE)) {
      ws->va_free(va);
      ws->bo_destroy(bo);
      return false;
   }
   *bo_out = bo;
   *va_out = va;
   *address_out = address;
   return true;
}

/* Release a scratch segment that is no longer referenced (K26). */
static void
cs_scratch_release(struct loongvk_device *device, struct loong_bo *bo,
                   struct loong_va *va, bool mapped, uint64_t size)
{
   struct loong_winsys *ws = device->ws;

   if (mapped && bo && va)
      ws->bo_va_unmap(bo, 0, size, va);
   if (va)
      ws->va_free(va);
   if (bo)
      ws->bo_destroy(bo);
}

bool
loongvk_cs_scratch_finish(struct loongvk_device *device)
{
   struct loong_winsys *ws = device->ws;

   while (device->retired_scratch_count) {
      device->retired_scratch_count--;
      cs_scratch_release(device, device->retired_scratch[device->retired_scratch_count].bo,
                         device->retired_scratch[device->retired_scratch_count].va, true,
                         device->retired_scratch[device->retired_scratch_count].size);
   }

   if (device->scratch_mapped) {
      if (!device->scratch_bo || !device->scratch_va ||
          ws->bo_va_unmap(device->scratch_bo, 0, device->scratch_size,
                          device->scratch_va))
         return false;
      device->scratch_mapped = false;
   }

   if (device->scratch_va) {
      if (ws->va_free(device->scratch_va))
         return false;
      device->scratch_va = NULL;
   }
   if (device->scratch_bo) {
      ws->bo_destroy(device->scratch_bo);
      device->scratch_bo = NULL;
   }

   device->scratch_address = 0;
   device->scratch_size = 0;
   return true;
}

/*
 * Scratch (private) memory for a dispatch.  One BO, grown on demand and
 * reused, mirroring the kernarg staging.  Returns the address to describe, or
 * zero when nothing could be allocated.  Reallocating is safe because a
 * dispatch is copied into the ring and submitted before the next one, exactly
 * like the staging it sits next to.
 */
/*
 * K41: push a generation onto the retired list instead of freeing it.  When the
 * list is full the oldest entry is released - bounded memory, and the oldest is
 * by definition the least likely to still be read.
 */
static void
cs_scratch_retire(struct loongvk_device *device, struct loong_bo *bo,
                  struct loong_va *va, uint64_t size)
{
   if (!bo && !va)
      return;
   if (device->retired_scratch_count == LOONGVK_CS_MAX_RETIRED_SCRATCH) {
      cs_scratch_release(device, device->retired_scratch[0].bo,
                         device->retired_scratch[0].va, true,
                         device->retired_scratch[0].size);
      memmove(&device->retired_scratch[0], &device->retired_scratch[1],
              sizeof(device->retired_scratch[0]) *
                 (LOONGVK_CS_MAX_RETIRED_SCRATCH - 1));
      device->retired_scratch_count--;
   }
   device->retired_scratch[device->retired_scratch_count].bo = bo;
   device->retired_scratch[device->retired_scratch_count].va = va;
   device->retired_scratch[device->retired_scratch_count].size = size;
   device->retired_scratch_count++;
}

static uint64_t
cs_scratch_ensure(struct loongvk_device *device, uint64_t bytes)
{
   if (!bytes)
      return 0;
   if (device->scratch_bo && device->scratch_mapped &&
       device->scratch_size >= bytes)
      return device->scratch_address;

   /*
    * Retire the old segment instead of releasing it here: the firmware may
    * still be reading it for a dispatch that is in flight, and the comment
    * that used to justify an immediate release only ever argued about the CPU
    * ("a dispatch is copied into the ring and submitted before the next one").
    * The generation it is kept for is released by the next grow, or by
    * loongvk_cs_scratch_finish().  K26 in analysis/all-review.md.
    */
   cs_scratch_retire(device, device->scratch_bo, device->scratch_va,
                     device->scratch_size);
   device->scratch_bo = NULL;
   device->scratch_va = NULL;
   device->scratch_mapped = false;
   device->scratch_address = 0;
   device->scratch_size = 0;

   /*
    * K52: round the segment up to the GPU page size before asking for it.
    *
    * Measured with the winsys VA trace on a failing memory-model case:
    *
    *   map gem=16 va=100124000 size=246016 access=1 ret=-22   (-EINVAL)
    *   map gem=16 va=100164000 size=246016 access=1 ret=-22
    *   map gem=16 va=1001a4000 size=81920  access=3 ret=0     <- then faulted
    *
    * 246016 = 15 * 16384 + 256: not a GPU-page multiple, so the kernel was
    * right to refuse it (the stage size above rounds with exactly this
    * pattern).  The fallback segment was then used for a dispatch whose
    * scratch needs that many bytes, the firmware read past the mapping, and
    * the result is the whole observed signature - an unresolvable fault at a
    * client VA, wrong values in the case, flakiness (only sizes that land on
    * a non-multiple trigger it) and, once the pipe wedges, the desktop going
    * with it.  Every earlier fix in this campaign chased the segment's
    * *lifetime*; the defect was its *extent*.
    */
   const uint64_t rounded = (bytes + 16383u) & ~(uint64_t)16383u;

   if (!cs_alloc_mapped(device->ws, rounded, 4096, &device->scratch_bo,
                        &device->scratch_va, &device->scratch_address))
      return 0;
   device->scratch_size = rounded;
   device->scratch_mapped = true;
   if (getenv("LCO_DUMP_SCRATCH"))
      fprintf(stderr, "loongvk: scratch BO %" PRIu64 " bytes at 0x%" PRIx64 "\n",
              bytes, device->scratch_address);
   return device->scratch_address;
}

uint64_t
loongvk_graphics_scratch_ensure(struct loongvk_device *device, uint64_t bytes)
{
   /* One segment serves both stages: the growth, page rounding and retirement
    * policy above is exactly what a per-draw vertex scratch needs, and the
    * reservation is reference-counted by "the largest request so far wins",
    * which is the same rule the dispatch path already relies on. */
   return cs_scratch_ensure(device, bytes);
}

/*
 * Create the ring, the kernarg staging and the kernel queue.  Idempotent: the
 * first dispatch pays for it and every later one reuses it.
 */
static VkResult
cs_queue_ensure(struct loongvk_device *device)
{
   if (device->cs_queue) {
      if (device->cs_queue->teardown_failed)
         return vk_error(device, VK_ERROR_DEVICE_LOST);
      return VK_SUCCESS;
   }

   /*
    * K16: allocate the queue from the PHYSICAL device's winsys, not this
    * logical device's.  The queue outlives every logical device (see
    * loongvk_cs_queue_finish()), and its ring/staging BOs and VA must be owned
    * by a winsys that lives as long -- a VA and its BO are only bindable when
    * they come from the same winsys (loong_drm_binding_valid()).
    */
   struct loongvk_physical_device *pdev = loongvk_device_physical(device);
   struct loong_winsys *ws = pdev->ws;
   const struct loong_winsys_info *info = ws->get_info(ws);
   if (!info->has_drm_compute_queue || !ws->userq_create ||
       !ws->userq_free || !ws->userq_doorbell)
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);

   simple_mtx_lock(&pdev->cs_queue_lock);

   /*
    * Another logical device of this physical device may already have created
    * the queue: the kernel allows exactly ONE user queue per DRM file and all
    * of them share that file, so the second VkDevice must reuse it rather than
    * ask for a second one (which the kernel refuses with -EBUSY; measured
    * round 1364, backlog M21).
    */
   if (pdev->cs_queue) {
      if (pdev->cs_queue->teardown_failed) {
         simple_mtx_unlock(&pdev->cs_queue_lock);
         return vk_error(device, VK_ERROR_DEVICE_LOST);
      }
      device->cs_queue = pdev->cs_queue;
      pdev->cs_queue_refs++;
      simple_mtx_unlock(&pdev->cs_queue_lock);
      return VK_SUCCESS;
   }

   struct loongvk_cs_queue *q = CALLOC_STRUCT(loongvk_cs_queue);
   if (!q) {
      simple_mtx_unlock(&pdev->cs_queue_lock);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   q->owner_ws = ws;

   /* The kernel can be built with either 4 KiB or 16 KiB GPU pages. */
   const uint64_t alignment = MAX2(loongvk_resource_alignment(device),
                                   UINT64_C(4096));
   const uint64_t ring_storage_size =
      ALIGN_POT(LOONGVK_CS_RING_SIZE + LOONGVK_CS_RING_INDEX_SIZE, alignment);
   q->ring_storage_size = ring_storage_size;

   uint64_t ring_storage_address = 0;
   const bool ring_ok =
      cs_alloc_mapped(ws, ring_storage_size, alignment, &q->ring_bo,
                      &q->ring_va, &ring_storage_address);
   const bool stage_ok =
      ring_ok &&
      cs_alloc_mapped(ws, LOONGVK_CS_STAGE_SIZE, alignment, &q->stage_bo,
                      &q->stage_va, &q->stage_address);
   if (!ring_ok || !stage_ok) {
      if (getenv("LOONGVK_ERR_SITE"))
         fprintf(stderr,
                 "loongvk: FN@cs_queue_ensure ring_ok=%d stage_ok=%d"
                 " ring_storage=%llu stage=%llu\n",
                 (int)ring_ok, (int)stage_ok,
                 (unsigned long long)ring_storage_size,
                 (unsigned long long)LOONGVK_CS_STAGE_SIZE);
      cs_queue_destroy(q);
      simple_mtx_unlock(&pdev->cs_queue_lock);
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }
   q->ring_address = ring_storage_address + LOONGVK_CS_RING_INDEX_SIZE;

   /*
    * Zero the ring BEFORE the queue exists, so the firmware can never read it
    * uninitialized.
    *
    * The kernel MQD points rd_ptr/wr_ptr at the separate index block before
    * this ring (kcd_userq_build_mqd).  A GTT BO is not guaranteed zeroed -
    * the kernel's own VRAM_CLEARED flag only covers
    * VRAM (loonggpu_object.c:491), and this allocation is GTT - so without
    * this the queue starts with an arbitrary read index, which can make the
    * firmware believe the queue is already drained.  The vendor does exactly
    * this: at queue init it memsets the whole ring and its 0xc0-byte index
    * block (analysis/lacm/vdd-full.c:63449-63450), then sets
    * cached_commit_index_ = 0.
    *
    * Zeroing is also benign for unused ring bytes: MCS opcode 0 is NOP, so
    * they read as padding when the firmware wraps through them.
    */
   {
      uint8_t *ring = NULL;
      if (ws->bo_map(q->ring_bo, (void **)&ring) || !ring) {
         cs_queue_destroy(q);
         simple_mtx_unlock(&pdev->cs_queue_lock);
         return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }
      memset(ring, 0, ring_storage_size);
      ws->bo_unmap(q->ring_bo);
   }

   const int create_ret =
      ws->userq_create(ws, LOONG_CS_IP_COMPUTE, q->ring_address,
                       LOONGVK_CS_RING_SIZE, &q->queue_id);
   if (create_ret) {
      if (getenv("LOONGVK_ERR_SITE"))
         fprintf(stderr,
                 "loongvk: FN@userq_create ret=%d ring_addr=0x%llx ring=0x%llx\n",
                 create_ret,
                 (unsigned long long)q->ring_address,
                 (unsigned long long)LOONGVK_CS_RING_SIZE);
      /* The kernel never took ownership of the queue, so the ring and the
       * staging BO are still ours to release. */
      cs_queue_destroy(q);
      simple_mtx_unlock(&pdev->cs_queue_lock);
      /*
       * Report what the kernel said, through the one errno table, instead of
       * calling every refusal an allocation failure.
       *
       * The table is what decides this, not a two-way split: -ENODEV/-EIO/
       * -ECANCELED are a parked ring or a reset context, i.e. a lost device,
       * and they latch the loss (vk_device_set_lost() inside
       * loongvk_device_lost()).  Latching matters here because this function is
       * entered from every dispatch: without it each submit would allocate a
       * ring, be refused, tear the ring down and ask again on a device that
       * cannot answer.  radv reaches the same conclusion from the same place -
       * radv_queue.c's fail: path sets the device lost "to ensure the clients
       * do not attempt to submit the same job again to this device".
       *
       * The rest keep their own answer rather than being folded into the loss:
       * -EAGAIN (refused before publication) and -ENOMEM stay
       * OUT_OF_DEVICE_MEMORY, and -ETIMEDOUT stays VK_TIMEOUT.  Taking the
       * device down because one queue creation timed out is exactly the mistake
       * loongvk_errors.h's table exists to prevent, and it is also what keeps a
       * client's retry from becoming a permanently dead device.
       */
      const VkResult create_result =
         loongvk_error_result(create_ret, LOONGVK_ERROR_DEVICE_ALLOCATION);
      if (create_result == VK_ERROR_DEVICE_LOST)
         return loongvk_device_lost(device, create_ret,
                                    "compute queue create failed");
      return vk_error(device, create_result);
   }
   q->created = true;
   q->slot = LOONGVK_CS_FIRST_SLOT;

   /* Publish to the physical device and take this device's reference. */
   pdev->cs_queue = q;
   pdev->cs_queue_refs = 1;
   device->cs_queue = q;
   simple_mtx_unlock(&pdev->cs_queue_lock);

   return VK_SUCCESS;
}

/*
 * Stage the compute descriptor root and the geometry block into the staging
 * buffer.
 *
 * The compiler resolves an indirect descriptor handle as
 *
 *    set_ptr = load_s_flat_w4(s[6:7] + set * LCO_ABI_VK_DESCRIPTOR_POINTER_STRIDE)
 *    desc    = load_s_flat_w4(set_ptr + offset)
 *
 * and for compute s[6:7] is the kernarg pointer, so the kernarg base IS the
 * resource root: a table of per-set base addresses at +0, with the geometry
 * block after it (see loongvk_cs_kernarg.h).  The descriptor slots live after
 * the geometry block in the same staging allocation, so a dispatch needs no
 * second BO and no extra residency handling for the root itself.
 *
 * Returns false when a bound set does not fit the slot region or holds a
 * descriptor type this path cannot pack, so an unpacked slot is refused rather
 * than dereferenced by the shader.
 */
/* The border-colour entry the hardware sampler reads is a per-VM table slot
 * (LOONG_BORDER_COLOR_POINTER) that a submission must write before it is
 * queued.  The graphics paths do that (loongvk_batch_emit_draw /
 * loongvk_execute_draw_once); the compute path used to pack the sampler's
 * border pointer without ever writing the entry, so a compute-only
 * CLAMP_TO_BORDER sampler read whatever the zero-filled table (or the last
 * graphics submission) happened to hold: transparent black worked by
 * accident and every other standard colour failed, format-independently
 * (dEQP-VK.pipeline.monolithic.sampler.*.address_modes.uvw_mode_*_compute
 * with a border on u or v).  Collect the colour here exactly as the graphics
 * packer does and let the caller write it before queueing the dispatch. */
static void
cs_collect_border_color(
   const struct loongvk_descriptor *descriptor,
   const struct loongvk_descriptor_set_binding_layout *layout,
   float pending_border[4], bool *has_pending_border,
   uint8_t *pending_border_data_format, uint8_t *pending_border_number_format)
{
   const struct loongvk_sampler_state *sampler = NULL;
   if (!descriptor || !pending_border || !has_pending_border)
      return;
   if (descriptor->image.sampler_valid)
      sampler = &descriptor->image.sampler;
   else if (layout && layout->immutable_samplers)
      sampler = &layout->immutable_samplers[0];
   if (!sampler ||
       (sampler->address_mode_u != VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER &&
        sampler->address_mode_v != VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER &&
        sampler->address_mode_w != VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER))
      return;
   float value[4];
   if (loongvk_border_color_value(sampler->border_color, value) &&
       (value[0] != 0.0f || value[1] != 0.0f || value[2] != 0.0f ||
        value[3] != 0.0f)) {
      memcpy(pending_border, value, sizeof(value));
      /* The table entry holds the sampled texel in the image format the
       * sampler reads (the carrier for a cpu-decompressed view).  A bare
       * SAMPLER binding has no image here; its formats stay zero and the
       * packer keeps its historical 8-bit UNORM texel. */
      if (pending_border_data_format && pending_border_number_format)
         loongvk_border_image_format(descriptor, pending_border_data_format,
                                     pending_border_number_format);
      *has_pending_border = true;
   }
}

static bool
cs_build_descriptor_root(struct loongvk_device *device,
                         const struct loongvk_dispatch_command *dispatch,
                         uint8_t *stage, uint64_t stage_address,
                         const struct loongvk_shader *shader,
                         float pending_border[4],
                         bool *has_pending_border,
                         uint8_t *pending_border_data_format,
                         uint8_t *pending_border_number_format)
{
   /* Round 9: cap the packed sampler LOD clamp at the largest constant LOD
    * this shader asks for; -1 means "no cap".  See
    * struct loongvk_shader.lod_const_valid. */
   const float lod_cap = (shader && shader->lod_const_valid &&
                          !lco_env_flag("LOONGVK_NO_LOD_CONST_CAP"))
                            ? (float)shader->lod_const_max
                            : -1.0f;
   uint64_t set_offsets[LOONGVK_MAX_DESCRIPTOR_SETS];
   uint64_t offset = 0;
   /* The set whose lock is held, so the fail path can release it. */
   struct loongvk_descriptor_set *locked_set = NULL;

   for (uint32_t set_index = 0; set_index < LOONGVK_MAX_DESCRIPTOR_SETS;
        set_index++)
      set_offsets[set_index] = UINT64_MAX;

   for (uint32_t set_index = 0; set_index < LOONGVK_MAX_DESCRIPTOR_SETS;
        set_index++) {
      const struct loongvk_descriptor_set *set =
         dispatch->descriptors.sets[set_index];
      if (!set)
         continue;
      const uint32_t count = loongvk_descriptor_set_physical_count(set);
      if ((uint64_t)count * LOONGVK_DESCRIPTOR_SLOT_SIZE >
          LOONGVK_CS_SLOTS_SIZE - offset)
         return false;
      set_offsets[set_index] = offset;
      offset += (uint64_t)count * LOONGVK_DESCRIPTOR_SLOT_SIZE;
      offset = (offset + 15u) & ~15u;
   }

   /* The pointer table: each bound set's slot base, as a GPU VA. */
   for (uint32_t set_index = 0; set_index < LOONGVK_MAX_DESCRIPTOR_SETS;
        set_index++) {
      if (set_offsets[set_index] == UINT64_MAX)
         continue;
      const uint64_t address =
         stage_address + LOONGVK_CS_SLOTS_OFF + set_offsets[set_index];
      memcpy(stage + LOONGVK_CS_ROOT_OFF +
                set_index * LOONGVK_CS_ROOT_POINTER_STRIDE,
             &address, sizeof(address));
   }

   for (uint32_t set_index = 0; set_index < LOONGVK_MAX_DESCRIPTOR_SETS;
        set_index++) {
      struct loongvk_descriptor_set *set =
         dispatch->descriptors.sets[set_index];
      if (!set)
         continue;
      /* Pack under the set lock for the same reason the graphics path does:
       * the application may call vkUpdateDescriptorSets between recording this
       * dispatch and submitting it, and an unlocked read could copy half of the
       * old descriptor and half of the new one into the slot. */
      loongvk_descriptor_set_lock(set);
      locked_set = set;
      uint8_t *slots = stage + LOONGVK_CS_SLOTS_OFF + set_offsets[set_index];
      for (uint32_t binding = 0; binding < set->layout->binding_count;
           binding++) {
         const struct loongvk_descriptor_set_binding_layout *layout =
            &set->layout->binding[binding];
         const uint32_t array_size =
            loongvk_descriptor_set_binding_array_size(set, binding);
         for (uint32_t element = 0; element < array_size; element++) {
            for (uint32_t plane = 0; plane < layout->descriptor_stride;
                 plane++) {
               const uint32_t index = layout->descriptor_index +
                  element * layout->descriptor_stride + plane;
               if (index >= loongvk_descriptor_set_physical_count(set))
                  goto fail;
               uint8_t *slot = slots +
                  (uint64_t)index * LOONGVK_DESCRIPTOR_SLOT_SIZE;
               uint32_t dynamic_offset = 0;
               if (vk_descriptor_type_is_dynamic(layout->type)) {
                  const uint32_t dynamic_index =
                     layout->dynamic_offset_index + element;
                  if (dynamic_index >=
                      dispatch->descriptors.dynamic_offset_count[set_index])
                     goto fail;
                  dynamic_offset =
                     dispatch->descriptors.dynamic_offsets[set_index]
                                                         [dynamic_index];
               }
               switch (layout->type) {
               case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
               case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
               case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
               case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
                  if (!loongvk_pack_buffer_descriptor(
                         (uint32_t *)slot, &set->descriptors[index],
                         dynamic_offset, device->null_scratch_address,
                         (uint32_t)device->null_scratch_size))
                     goto fail;
                  break;
               case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: {
                  /*
                   * A storage image occupies the whole 64-byte slot as one
                   * four-descriptor tuple (backing store, width, height, row
                   * pitch); the three extra descriptor indices the binding
                   * layout reserves (descriptor_stride is 4) are padding, so
                   * pack once at plane zero exactly as the graphics path does.
                   *
                   * Without this case the switch fell to the refusal below,
                   * which is why every compute storage-image dispatch died at
                   * vkQueueSubmit with VK_ERROR_FEATURE_NOT_PRESENT even though
                   * the storage-image shader itself compiled.
                   */
                  if (plane != 0)
                     continue;
                  if (!loongvk_pack_storage_image_descriptors(
                         (uint32_t *)slot, &set->descriptors[index], NULL))
                     goto fail;
                  break;
               }
               case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
               case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
                  /* The compute tex lowering reads the same root slot the
                   * graphics path packs, so reuse the one packer. */
                  if (!loongvk_pack_image_descriptor(
                         (uint32_t *)slot, &set->descriptors[index], 0,
                         device->null_scratch_address))
                     goto fail;
                  break;
               case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
                  if (!loongvk_pack_image_descriptor(
                         (uint32_t *)slot, &set->descriptors[index], 0,
                         device->null_scratch_address) ||
                      !loongvk_pack_sampler_descriptor_capped(
                         (uint32_t *)(slot + LOONGVK_DESCRIPTOR_SAMPLER_OFFSET),
                         &set->descriptors[index],
                         loongvk_device_physical(device)->border_address != 0,
                         lod_cap))
                     goto fail;
                  cs_collect_border_color(&set->descriptors[index], layout,
                                          pending_border, has_pending_border,
                                          pending_border_data_format,
                                          pending_border_number_format);
                  break;
               case VK_DESCRIPTOR_TYPE_SAMPLER:
                  if (!loongvk_pack_sampler_descriptor_capped(
                         (uint32_t *)(slot + LOONGVK_DESCRIPTOR_SAMPLER_OFFSET),
                         &set->descriptors[index],
                         loongvk_device_physical(device)->border_address != 0,
                         lod_cap))
                     goto fail;
                  cs_collect_border_color(&set->descriptors[index], layout,
                                          pending_border, has_pending_border,
                                          pending_border_data_format,
                                          pending_border_number_format);
                  break;
               case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
               case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
                  if (!loongvk_pack_texel_buffer_descriptor(
                         device, (uint32_t *)slot, &set->descriptors[index],
                         NULL))
                     goto fail;
                  break;
               case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK: {
                  const uint32_t inline_size =
                     loongvk_descriptor_set_binding_inline_uniform_size(set,
                                                                        binding);
                  if (!inline_size ||
                      layout->inline_uniform_offset + inline_size >
                         LOONGVK_INLINE_UNIFORM_SET_STRIDE)
                     goto fail;
                  const uint64_t inline_offset =
                     LOONGVK_CS_INLINE_OFF +
                     (uint64_t)set_index * LOONGVK_INLINE_UNIFORM_SET_STRIDE +
                     layout->inline_uniform_offset;
                  if (inline_offset + inline_size > LOONGVK_CS_STAGE_USED)
                     goto fail;
                  memcpy(stage + inline_offset,
                         loongvk_descriptor_set_inline_uniform_data_const(set) +
                            layout->inline_uniform_offset,
                         inline_size);
                  const struct loong_buffer_descriptor values = {
                     .address = stage_address + inline_offset,
                     .size = inline_size,
                     .swizzle = {
                        LOONG_DESCRIPTOR_CHANNEL_X,
                        LOONG_DESCRIPTOR_CHANNEL_Y,
                        LOONG_DESCRIPTOR_CHANNEL_Z,
                        LOONG_DESCRIPTOR_CHANNEL_W,
                     },
                     .number_format = 7,
                     .data_format = 4,
                  };
                  if (!loong_pack_buffer_descriptor((uint32_t *)slot, &values))
                     goto fail;
                  break;
               }
               default:
                  /* Not yet staged for compute: refuse the dispatch instead of
                   * leaving a slot the shader would read as an address. */
                  goto fail;
               }
            }
         }
      }
      loongvk_descriptor_set_unlock(set);
      locked_set = NULL;
   }
   return true;

fail:
   if (locked_set)
      loongvk_descriptor_set_unlock(locked_set);
   return false;
}

/*
 * Poll the completion signal until it reaches zero or the timeout expires.
 *
 * The HSA completion signal is DECREMENTED by the packet when it retires, not
 * incremented and not assigned: the driver stores the number of outstanding
 * packets and waits for zero.  This is measured, not assumed - with the signal
 * cleared to 0 before the doorbell, the device left 0xFFFFFFFFFFFFFFFF behind
 * (i.e. 0 - 1) on a dispatch that had completed.
 *
 * That also means a "< want" test is wrong: an unsigned decrement past zero
 * wraps to a huge value, which no longer compares below the threshold, so the
 * wait would return success the instant the packet retired and the caller
 * would read results that were still in flight.  Wait for equality with zero
 * instead, and store the count before the doorbell.
 *
 * The signal lives in GTT memory the CPU can read, but the read must not be
 * hoisted above the device's write, so it is a volatile load.  Polling rather
 * than waiting on the CPIPE interrupt keeps this independent of the still-open
 * interrupt-attribution question.
 */
static void
cs_dump_last_submit(struct loongvk_cs_queue *q)
{
   if (!q || !q->last.valid)
      return;
   const struct loongvk_cs_submit_record *l = &q->last;
   fprintf(stderr,
           "loongvk: WEDGE RECORD queue=%u slot=%u len=%u packet_words=%u"
           " grid=%u,%u,%u group=%u,%u,%u groups=%u,%u,%u sgprs=%u vgprs=%u"
           " lds=%u\n",
           (unsigned)l->queue_id, (unsigned)l->slot, (unsigned)l->mcs_len,
           (unsigned)l->packet_words, (unsigned)l->grid[0],
           (unsigned)l->grid[1], (unsigned)l->grid[2], (unsigned)l->group[0],
           (unsigned)l->group[1], (unsigned)l->group[2], (unsigned)l->groups[0],
           (unsigned)l->groups[1], (unsigned)l->groups[2], (unsigned)l->sgprs,
           (unsigned)l->vgprs, (unsigned)l->lds);
   fprintf(stderr,
           "loongvk: WEDGE RECORD va root=0x%" PRIx64 " kd=0x%" PRIx64
           " code=0x%" PRIx64 " signal=0x%" PRIx64 " scratch=0x%" PRIx64
           " scratch_bytes=%u wptr=%" PRIu64 "\n",
           l->root, l->kernel_object, l->entry, l->signal, l->scratch,
           (unsigned)l->scratch_bytes, l->wptr);
   for (uint32_t i = 0; i < l->packet_words; i += 8) {
      fprintf(stderr, "loongvk: WEDGE RECORD mcs+%03x:", i * 4);
      for (uint32_t j = i; j < i + 8 && j < l->packet_words; ++j)
         fprintf(stderr, " %08x", l->packet[j]);
      fprintf(stderr, "\n");
   }
   /* The record is only useful if it outlives the process: a wedged client is
    * usually killed (or its harness kills it) before anyone reads its stderr,
    * which is how the 2026-10-19 wedge lost the dispatch that did it.  Write
    * the parameters next to the binary dump so the next occurrence can be
    * analysed from the filesystem. */
   const char *path = getenv("LOONGVK_WEDGE_DUMP");
   if (!path || !path[0])
      path = "/tmp/loongvk-wedge.bin";
   FILE *sink = fopen(path, "wb");
   if (sink) {
      fwrite(l->packet, sizeof(uint32_t), l->packet_words, sink);
      fclose(sink);
   }
   char text_path[256];
   if (strlen(path) + 5 < sizeof(text_path)) {
      snprintf(text_path, sizeof(text_path), "%s.txt", path);
      FILE *text = fopen(text_path, "w");
      if (text) {
         fprintf(text,
                 "queue=%u slot=%u len=%u packet_words=%u"
                 " grid=%u,%u,%u group=%u,%u,%u groups=%u,%u,%u"
                 " sgprs=%u vgprs=%u lds=%u\n"
                 "root=0x%" PRIx64 " kd=0x%" PRIx64 " code=0x%" PRIx64
                 " signal=0x%" PRIx64 " scratch=0x%" PRIx64
                 " scratch_bytes=%u wptr=%" PRIu64 "\n",
                 (unsigned)l->queue_id, (unsigned)l->slot,
                 (unsigned)l->mcs_len, (unsigned)l->packet_words,
                 (unsigned)l->grid[0], (unsigned)l->grid[1],
                 (unsigned)l->grid[2], (unsigned)l->group[0],
                 (unsigned)l->group[1], (unsigned)l->group[2],
                 (unsigned)l->groups[0], (unsigned)l->groups[1],
                 (unsigned)l->groups[2], (unsigned)l->sgprs,
                 (unsigned)l->vgprs, (unsigned)l->lds, l->root,
                 l->kernel_object, l->entry, l->signal, l->scratch,
                 (unsigned)l->scratch_bytes, l->wptr);
         fclose(text);
      }
   }
}

static VkResult
cs_wait_signal(struct loongvk_device *device, volatile uint64_t *signal)
{
   const uint64_t deadline =
      os_time_get_absolute_timeout(LOONGVK_CS_TIMEOUT_NS);
   while (*signal != 0) {
      if (os_time_get_nano() >= deadline) {
         uint32_t reset_state = 0, hangs = 0;
         device->ws->cs_context_query_reset(device->cs_context, &reset_state,
                                            &hangs);
         fprintf(stderr,
                 "loongvk: compute completion wait timed out"
                 " (signal=%" PRIu64 " reset=%u/%u)\n",
                 (uint64_t)*signal, reset_state, hangs);
         /* Hand the caller (and the next debugger) the stream that did it. */
         cs_dump_last_submit(device->cs_queue);
         return vk_error(device, VK_ERROR_DEVICE_LOST);
      }
   }
   return VK_SUCCESS;
}

/*
 * The cube lowering's seamless path reads the bound cube sampler's filter
 * state from the draw-parameter dwords that follow the public push-constant
 * window: flags in dword 8 (bit0 = mipmap LINEAR, bit1 = min filter LINEAR,
 * bit2 = mag filter LINEAR) and minLod/maxLod in dwords 9/10.  A graphics
 * stage has those staged by the draw frontend (loongvk_get_draw_params);
 * compute has no draw-parameter block, so build the same three dwords here
 * from the compute shader's cube sampler binding.  Without them the seamless
 * path would treat every compute cube sample as nearest-filtered and lose
 * the bound sampler's filtering, even though the scalar density/LOD clamp
 * reads resolve against the same window.
 *
 * No sampler is bound (or the shader has no cube tap): leave the defaults the
 * caller cleared the window to plus the same no-op LOD range the graphics
 * path uses, so the clamp cannot select a wrong level.
 */
static void
cs_stage_cube_sampler_params(
   const struct loongvk_dispatch_command *dispatch, uint8_t *stage)
{
   /* The draw-parameter window sits immediately after the public window, at
    * the root-relative offset the compiler names LCO_ABI_CS_HIDDEN_OFFSET
    * (numerically LCO_ABI_DRAW_PARAMS_OFFSET - LCO_ABI_PUSH_CONSTANT_OFFSET,
    * so both names address the same dwords). */
   uint32_t *params = (uint32_t *)(stage + LOONGVK_CS_PUSH_CONSTANT_OFFSET +
                                   LCO_ABI_CS_HIDDEN_OFFSET);
   const struct loongvk_shader *cs = dispatch->borrow_shader;
   const float lod_min_default = -1000.0f;
   const float lod_max_default = 1000.0f;

   memcpy(&params[9], &lod_min_default, sizeof(lod_min_default));
   memcpy(&params[10], &lod_max_default, sizeof(lod_max_default));

   if (!cs || cs->code.cube_sampler_binding < 0)
      return;
   const int16_t set_idx = cs->code.cube_sampler_set;
   const int16_t bind_idx = cs->code.cube_sampler_binding;
   if (set_idx < 0 || set_idx >= LOONGVK_MAX_DESCRIPTOR_SETS)
      return;
   const struct loongvk_descriptor_set *set =
      dispatch->descriptors.sets[set_idx];
   if (!set || bind_idx >= (int16_t)set->layout->binding_count)
      return;
   const struct loongvk_descriptor_set_binding_layout *layout =
      &set->layout->binding[bind_idx];
   const struct loongvk_sampler_state *sampler = NULL;
   if (layout->type == VK_DESCRIPTOR_TYPE_SAMPLER ||
       layout->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
      const uint32_t index = layout->descriptor_index;
      if (index < loongvk_descriptor_set_physical_count(set)) {
         const struct loongvk_descriptor *descriptor =
            &set->descriptors[index];
         if (descriptor->image.sampler_valid)
            sampler = &descriptor->image.sampler;
         else if (layout->immutable_samplers)
            sampler = &layout->immutable_samplers[0];
      }
   }
   if (!sampler)
      return;

   uint32_t flags = 0;
   if (sampler->mipmap_mode == VK_SAMPLER_MIPMAP_MODE_LINEAR)
      flags |= 1u;
   if (sampler->min_filter == VK_FILTER_LINEAR)
      flags |= 2u;
   if (sampler->mag_filter == VK_FILTER_LINEAR)
      flags |= 4u;
   params[8] = flags;
   memcpy(&params[9], &sampler->min_lod, sizeof(sampler->min_lod));
   memcpy(&params[10], &sampler->max_lod, sizeof(sampler->max_lod));
   if (getenv("LOONGVK_DEBUG_CUBE_FILTER"))
      fprintf(stderr,
              "loongvk: compute cube filter flags=%u (mip %d min %d mag %d)"
              " lod=[%g,%g]\n",
              flags, (int)sampler->mipmap_mode, (int)sampler->min_filter,
              (int)sampler->mag_filter, (double)sampler->min_lod,
              (double)sampler->max_lod);
}

/* Diagnostic FNV-1a, see cs_hash_bound_images(). */
static uint64_t
cs_hash_bytes(const void *p, uint64_t n)
{
   const uint8_t *b = (const uint8_t *)p;
   uint64_t h = 1469598103934665603ull;
   for (uint64_t i = 0; i < n; ++i) {
      h ^= b[i];
      h *= 1099511628211ull;
   }
   return h;
}

/*
 * LOONGVK_HASH_TEXTURE (never set in production) hashes every image a dispatch
 * binds, once before the doorbell and once after the completion signal.  The
 * two readings separate the two explanations for a wrong pixel: equal hashes
 * mean the memory the device read was correct, so the device saw something
 * else (a cache/coherence gap); different hashes mean the memory itself changed
 * while the dispatch was in flight (an external write landed on it).
 */
static void
cs_hash_bound_images(struct loongvk_device *device, const char *tag,
                     const struct loongvk_dispatch_command *dispatch)
{
   if (!lco_env_flag("LOONGVK_HASH_TEXTURE"))
      return;
   for (unsigned s = 0; s < LOONGVK_MAX_DESCRIPTOR_SETS; ++s) {
      const struct loongvk_descriptor_set *set =
         dispatch->descriptors.sets[s];
      if (!set)
         continue;
      const uint32_t count = loongvk_descriptor_set_physical_count(set);
      for (uint32_t i = 0; i < count; ++i) {
         const struct loongvk_descriptor *d = &set->descriptors[i];
         const struct loongvk_resource_binding *binding = NULL;
         char kind = '?';
         int fmt = -1;
         if (d->type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
             d->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
             d->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
             d->type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) {
            if (!d->image.view || !loongvk_image_view_is_live(d->image.view))
               continue;
            const struct loongvk_image *img =
               container_of(d->image.view->vk.image, struct loongvk_image, vk);
            if (!img)
               continue;
            binding = &img->binding;
            kind = 'i';
            fmt = (int)img->vk.format;
         } else if (d->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
                    d->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
                    d->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC ||
                    d->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) {
            if (!d->buffer.buffer)
               continue;
            binding = &d->buffer.buffer->binding;
            kind = 'b';
            fmt = (int)d->type;
         } else {
            continue;
         }
         if (!binding || !binding->bo)
            continue;
         struct loongvk_cpu_map map = {0};
         if (loongvk_resource_map(device, binding, &map) != VK_SUCCESS ||
             !map.base)
            continue;
         const uint64_t cap = 1ull << 20;
         const uint64_t sz = binding->size < cap ? binding->size : cap;
         const uint8_t *base =
            (const uint8_t *)map.base + binding->memory_offset;
         fprintf(stderr,
                 "loongvk: texhash %s %c set=%u slot=%u fmt=%d size=%llu"
                 " hash=%016llx\n",
                 tag, kind, s, i, fmt,
                 (unsigned long long)binding->size,
                 (unsigned long long)cs_hash_bytes(base, sz));
         /*
          * LOONGVK_DUMP_INPUTS=<dir> (diagnostic, never set in production)
          * writes the raw bytes of every bound image/buffer at the pre-doorbell
          * point, so a failing run's actual inputs can be replayed offline and
          * the wrong output explained instead of only observed.
          */
         const char *dump_dir = getenv("LOONGVK_DUMP_INPUTS");
         if (dump_dir && dump_dir[0] && tag[0] == 'p') {
            static unsigned dump_seq;
            char path[512];
            snprintf(path, sizeof(path), "%s/pre-%u-%c-s%u-i%u-f%d.bin",
                     dump_dir, dump_seq++, kind, s, i, fmt);
            FILE *dump = fopen(path, "wb");
            if (dump) {
               fwrite(base, 1, (size_t)sz, dump);
               fclose(dump);
            }
         }
         loongvk_resource_unmap(device, binding, &map);
      }
   }
}

/*
 * Emit one AQL kernel-dispatch packet and wait for it to retire.
 */
static VkResult
cs_emit_dispatch_locked(struct loongvk_device *device,
                        const struct loongvk_dispatch_command *dispatch)
{
   struct loongvk_shader *shader = dispatch->borrow_shader;
   if (!shader)
      return vk_error(device, VK_ERROR_UNKNOWN);

   /* The descriptor is built at shader creation; without it the packet has
    * nothing to name, so this is a driver-state error, not a hardware one. */
   if (!shader->kd_upload.bo || !shader->kd_upload.gpu_address)
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);

   VkResult result = cs_queue_ensure(device);
   if (result != VK_SUCCESS)
      return result;

   struct loongvk_cs_queue *q = device->cs_queue;
   struct loong_winsys *ws = device->ws;

   uint8_t *ring_storage = NULL;
   uint8_t *stage = NULL;
   if (ws->bo_map(q->ring_bo, (void **)&ring_storage) || !ring_storage)
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   uint8_t *ring = ring_storage + LOONGVK_CS_RING_INDEX_SIZE;
   if (ws->bo_map(q->stage_bo, (void **)&stage) || !stage) {
      ws->bo_unmap(q->ring_bo);
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }

   /* --- the implicit-argument block, at the kernarg base --- */
   const struct loongvk_cs_kernarg kernarg = {
      .block_count = { dispatch->group_count_x, dispatch->group_count_y,
                       dispatch->group_count_z },
      .group_size = { shader->cs_local_size[0], shader->cs_local_size[1],
                      shader->cs_local_size[2] },
      .global_offset = { dispatch->base_group_x, dispatch->base_group_y,
                         dispatch->base_group_z },
   };
   if (!loongvk_cs_kernarg_build(stage + LOONGVK_CS_KERNARG_OFF,
                                 LOONGVK_CS_KERNARG_SIZE, &kernarg)) {
      ws->bo_unmap(q->stage_bo);
      ws->bo_unmap(q->ring_bo);
      return vk_error(device, VK_ERROR_UNKNOWN);
   }

   /* The application push-constant window.  Compute reaches it through the
    * kernarg pointer rather than a constant root, so it is staged next to the
    * geometry block; the compiler is told the distance via
    * lco_compile_options::cs_push_constant_offset.  The command snapshot
    * already holds exactly the bytes the recording vkCmdPushConstants wrote,
    * so a set that changes between record and submit cannot leak in. */
   memcpy(stage + LOONGVK_CS_PUSH_CONSTANT_OFFSET, dispatch->push_constants,
          LOONGVK_MAX_PUSH_CONSTANTS);

   /*
    * Compute has no draw-parameter block, but the compiler resolves
    * LCO_ABI_DRAW_PARAMS_OFFSET against the same push-constant root for every
    * stage, so a shader that reads a draw parameter - the cube lowering's
    * viewport scales, sampler filter flags and LOD clamp all live in that
    * window - would otherwise read the bytes between the driver-hidden window
    * and the first descriptor slot, which nothing initialises.  Clear the
    * window so those reads yield the documented "no draw parameters" defaults
    * (zero) instead of a stale dispatch's leftovers.  The hidden window and
    * the completion signal live inside this span and are written below.
    */
   memset(stage + LOONGVK_CS_PUSH_CONSTANT_OFFSET + LCO_ABI_PUSH_CONSTANT_MAX,
          0, LCO_ABI_DRAW_PARAMS_SIZE);
   cs_stage_cube_sampler_params(dispatch, stage);

   /*
    * Stage the descriptor root into the same allocation.  The shader resolves
    * every SSBO/UBO handle through it, and because s[6:7] is both the kernarg
    * pointer and the resource root, an unstaged root is not an empty table: it
    * is the geometry block read as an address.  See cs_build_descriptor_root.
    */
   /* Clear the pointer table and the descriptor slots, but NOT the span
    * between them: that is the geometry block loongvk_cs_kernarg_build just
    * wrote.  A null descriptor leaves its slot zeroed on purpose (see
    * loongvk_pack_buffer_descriptor), so the slot region must start clean. */
   memset(stage + LOONGVK_CS_ROOT_OFF, 0, LOONGVK_CS_KERNARG_OFF);
   memset(stage + LOONGVK_CS_SLOTS_OFF, 0, LOONGVK_CS_SLOTS_SIZE);
   float pending_border[4];
   bool has_pending_border = false;
   uint8_t pending_border_data_format = 0;
   uint8_t pending_border_number_format = 0;
   if (!cs_build_descriptor_root(device, dispatch, stage, q->stage_address,
                                 shader, pending_border, &has_pending_border,
                                 &pending_border_data_format,
                                 &pending_border_number_format)) {
      ws->bo_unmap(q->stage_bo);
      ws->bo_unmap(q->ring_bo);
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
   }
   /* The hardware reads a CLAMP_TO_BORDER sampler's colour from the per-VM
    * table, so the entry must be written before this dispatch is queued. */
   if (has_pending_border)
      loongvk_border_table_write_color(device, pending_border_data_format,
                                       pending_border_number_format,
                                       pending_border);

   /* --- the completion signal --- */
   volatile uint64_t *signal =
      (volatile uint64_t *)(void *)(stage + LOONGVK_CS_SIGNAL_OFF);
   /*
    * Arm the signal with ONE packet and wait for it to reach zero, because the
    * device DECREMENTS it rather than setting a flag (see cs_wait_signal) and
    * this queue waits after every dispatch.  Arming with a running total would
    * be wrong for the same reason: the second dispatch would start from
    * `previous total + 1`, retire once, and stop at 1, so the wait would never
    * see zero and every dispatch after the first would time out.  One packet
    * per arm matches the one-packet-per-wait protocol.
    */
   *signal = 1;

   /* --- the MCS command stream ---
    *
    * The ring does not carry the AQL packet: the vendor runtime translates a
    * kernel dispatch into MCS and memcpy's that into the ring, which is why a
    * well-formed AQL packet at the right write pointer was ignored.  The AQL
    * fields are still the source of every MCS argument, so they are gathered
    * here and handed to the MCS builder.  See loongvk_mcs.h. */
   /* Per-invocation scratch (private) memory.  nir->scratch_size is bytes per
    * invocation, so the segment must cover every invocation the dispatch can
    * run - the descriptor is taken to describe exactly what was allocated, and
    * a short segment would be addressed out of range rather than fail. */
   uint32_t scratch_desc[LOONG_BUFFER_DESCRIPTOR_DWORDS] = { 0, 0, 0, 0 };
   uint64_t scratch_address = 0;
   uint64_t scratch_bytes = 0;
   if (shader->scratch_size) {
      const uint32_t base_group[3] = { dispatch->base_group_x,
                                       dispatch->base_group_y,
                                       dispatch->base_group_z };
      const uint32_t group_count[3] = { dispatch->group_count_x,
                                        dispatch->group_count_y,
                                        dispatch->group_count_z };
      const uint32_t local_size[3] = { shader->cs_local_size[0],
                                       shader->cs_local_size[1],
                                       shader->cs_local_size[2] };
      if (!loongvk_cs_scratch_size(shader->scratch_size, base_group,
                                   group_count, local_size, &scratch_bytes)) {
         if (getenv("LOONGVK_ERR_SITE"))
            fprintf(stderr,
                    "loongvk: FN@cs_scratch_size per_inv=%u local=%u,%u,%u"
                    " groups=%u,%u,%u\n",
                    (unsigned)shader->scratch_size, (unsigned)local_size[0],
                    (unsigned)local_size[1], (unsigned)local_size[2],
                    (unsigned)group_count[0], (unsigned)group_count[1],
                    (unsigned)group_count[2]);
         ws->bo_unmap(q->stage_bo);
         ws->bo_unmap(q->ring_bo);
         return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }
      if (scratch_bytes) {
         scratch_address = cs_scratch_ensure(device, scratch_bytes);
         if (!scratch_address) {
            if (getenv("LOONGVK_ERR_SITE"))
               fprintf(stderr,
                       "loongvk: FN@cs_scratch_ensure bytes=%llu per_inv=%u\n",
                       (unsigned long long)scratch_bytes,
                       (unsigned)shader->scratch_size);
            ws->bo_unmap(q->stage_bo);
            ws->bo_unmap(q->ring_bo);
            return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         }
         if (scratch_bytes > UINT32_MAX ||
             !loong_pack_null_buffer_descriptor(scratch_desc, scratch_address,
                                                (uint32_t)scratch_bytes)) {
            if (getenv("LOONGVK_ERR_SITE"))
               fprintf(stderr,
                       "loongvk: FN@scratch_desc_pack bytes=%llu addr=0x%llx\n",
                       (unsigned long long)scratch_bytes,
                       (unsigned long long)scratch_address);
            ws->bo_unmap(q->stage_bo);
            ws->bo_unmap(q->ring_bo);
            return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         }
      }
   }

   /* C1: stage the scratch segment address where the compiler reads it
    * (LCO_ABI_CS_HIDDEN_OFFSET past the push-constant window).  A flat access
    * is absolute, so this address is the whole base an invocation needs; the
    * shader adds its linear index times nir->scratch_size.  Cleared when the
    * shader has no scratch, so a later dispatch cannot inherit a stale
    * segment. */
   {
      uint32_t *hidden = (uint32_t *)(stage + LOONGVK_CS_PUSH_CONSTANT_OFFSET +
                                      LCO_ABI_CS_HIDDEN_OFFSET);
      hidden[0] = (uint32_t)scratch_address;
      hidden[1] = (uint32_t)(scratch_address >> 32);
      for (unsigned i = 2; i < LCO_ABI_CS_HIDDEN_SIZE / 4u; ++i)
         hidden[i] = 0;
   }

   const struct loongvk_mcs_dispatch mcs = {
      .kd_flags = LOONGVK_KD_FLAGS,
      .kernel_object = shader->kd_upload.gpu_address,
      /* The descriptor's own entry word, so the implicit block and the .kd
       * cannot disagree about where the shader starts. */
      .entry = shader->code.upload.gpu_address,
      /*
       * The hardware puts THIS address in s[6:7].  The shader reads the
       * descriptor set-pointer table at +0 through it and the geometry block at
       * +LOONGVK_CS_IMPLICIT_ARG_OFFSET, so it has to be the ROOT base, not the
       * block base: pointing at the block would make the table load read
       * geometry and every descriptor handle resolve to garbage.
       */
      .kernarg_address = q->stage_address + LOONGVK_CS_ROOT_OFF,
      .completion_signal = q->stage_address + LOONGVK_CS_SIGNAL_OFF,
      .num_sgprs = shader->code.binary.info.num_sgprs,
      .num_vgprs = shader->code.binary.info.num_vgprs,
      /* The LDS bytes this shader needs, exactly as the compiler measured them.
       * This must be the real value and not zero: the vendor copies the AQL
       * packet group_segment_size into .kd+0x1c on every dispatch
       * (vdd-full.c:64787), and the firmware sizes the per-workgroup LDS region
       * from it.  Leaving it zero while the shader still addresses LDS makes a
       * MULTI-GROUP dispatch wrong (the groups have no reserved region to be
       * placed in), even though a single-group one appears to work.  The same
       * number reaches rsrc0 granulated-shm through shape_rsrc0. */
      .shared_segment_size = shader->code.binary.info.shared_size,
      .group_size = { shader->cs_local_size[0], shader->cs_local_size[1],
                      shader->cs_local_size[2] },
      /* rsrc1's float_denorm_mode fields, from the shader's SPIR-V float-control
       * execution modes.  A shader that asks for DenormFlushToZero gets the
       * hardware mode that flushes; one that asks for nothing keeps the
       * hardware default (FLUSH_NONE), which is what the vendor capture shows
       * for kernels with no float controls. */
      .float_mode = shader->cs_float_denorm_mode,
      /* Diagnostic probe, never set in production.  See loongvk_mcs.h. */
      .pre_cinv = lco_env_flag("LOONGVK_MCS_PRE_CINV"),
      /*
       * The AQL grid_size is the GLOBAL size in work-items, not the workgroup
       * count: the vendor derives the count as ceil(grid_size /
       * workgroup_size) (its HandleInsufficientScratch does exactly that), and
       * the MCS group command divides the two.  Vulkan hands us a group count,
       * so multiply it out here - passing the count through would divide by
       * the local size a second time and dispatch nothing whenever
       * group_count < local_size.  The implicit-argument block keeps the
       * un-multiplied count, which is what get_num_groups() must return.
       */
      .grid_size = {
         dispatch->group_count_x * shader->cs_local_size[0],
         dispatch->group_count_y * shader->cs_local_size[1],
         dispatch->group_count_z * shader->cs_local_size[2],
      },
      /* The two segment apertures.  These are the kernel driver's own values
       * (lgkcd/kcd_flat_memory.c: MAKE_LDS_APP_BASE_VI() = 0x1 << 48 and
       * MAKE_SCRATCH_APP_BASE_VI() = 0x2 << 48), reduced to the 4 GiB-granule
       * aperture the hardware is programmed with - hence 0x00010000/0x00020000
       * and not 1/2.  They are named constants rather than literals so the
       * derivation, the vendor's queue-time refusal of a zero group aperture
       * ("No group region found.", vdd-full.c:63501) and the LDS-fault
       * arithmetic all live in one place (loongvk_kd.h).
       * The aperture command's FIRST payload dword is NOT here: it is the
       * packed workgroup size, derived inside the builder from group_size so it
       * can never be forgotten. */
      .group_aperture_hi = LOONGVK_LDS_APERTURE_HI,
      .private_aperture_hi = LOONGVK_SCRATCH_APERTURE_HI,
      .scratch_resource_descriptor = { scratch_desc[0], scratch_desc[1],
                                       scratch_desc[2], scratch_desc[3] },
      .scratch_backing_lo = (uint32_t)scratch_address,
      .scratch_backing_hi = (uint32_t)(scratch_address >> 32),
      /* The whole segment, so has_scratch stays false: loongvk_mcs.c picks
       * between private_segment_size and scratch_slot_size_log2 on that flag. */
      .private_segment_size = (uint32_t)scratch_bytes,
      .has_scratch = false,
      .scratch_slot_size_log2 = 0,
   };
   /*
    * Patch the descriptor before the doorbell.  The vendor rewrites the
    * record's geometry, kernarg address and both resource words on every
    * dispatch (analysis/lacm/vdd-full.c:64780-64809); the firmware reads them
    * when it launches the waves, so the creation-time record - which has zero
    * geometry and an unshaped rsrc1 - would describe a different launch.  The
    * resource words come from the same helpers the MCS stream uses, so the two
    * cannot disagree.  See loongvk_mcs.h.
    */
   {
      uint8_t *kd_map = NULL;
      if (ws->bo_map(shader->kd_upload.bo, (void **)&kd_map) || !kd_map) {
         ws->bo_unmap(q->stage_bo);
         ws->bo_unmap(q->ring_bo);
         return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }
      if (!loongvk_mcs_patch_kd(kd_map, LOONGVK_KD_SIZE, &mcs)) {
         ws->bo_unmap(shader->kd_upload.bo);
         ws->bo_unmap(q->stage_bo);
         ws->bo_unmap(q->ring_bo);
         return vk_error(device, VK_ERROR_UNKNOWN);
      }
      if (debug_get_bool_option("LOONGVK_KD_DUMP", false)) {
         const uint32_t *w = (const uint32_t *)kd_map;
         fprintf(stderr,
                 "loongvk: kd@0x%" PRIx64 " flags=0x%08x gs=%u,%u,%u "
                 "grid=%u,%u,%u shared=%u rsrc0=0x%08x rsrc1=0x%08x "
                 "cshared=%u\n",
                 shader->kd_upload.gpu_address, w[0],
                 (unsigned)((const uint16_t *)kd_map)[2],
                 (unsigned)((const uint16_t *)kd_map)[3],
                 (unsigned)((const uint16_t *)kd_map)[4],
                 w[3], w[4], w[5], w[7], w[12], w[13],
                 /* The compiler's own LDS request, printed separately from the
                  * KD's post-patch word so "the compiler asked for nothing" and
                  * "the driver clobbered it" cannot be confused. */
                 shader->code.binary.info.shared_size);
      }
      ws->bo_unmap(shader->kd_upload.bo);
   }

   size_t mcs_len = 0;
   /* The stream is padded to a 64-byte multiple and q->slot is kept 64-byte
    * aligned, so a stream never straddles the end of the ring: the fallback
    * starts a fresh slot instead, which is always legal because MCS is a
    * self-delimiting dword stream.  The test is against the WORST-CASE length,
    * not this stream's, because the published write pointer has to stay below
    * the ring size whatever the stream turns out to be; see
    * loongvk_mcs_ring_offset(). */
   q->slot = loongvk_mcs_ring_offset(q->slot, LOONGVK_CS_RING_SIZE,
                                     LOONGVK_CS_FIRST_SLOT);
   if (!loongvk_mcs_build_dispatch(ring + q->slot, LOONGVK_MCS_MAX_LEN, &mcs,
                                   &mcs_len)) {
      ws->bo_unmap(q->stage_bo);
      ws->bo_unmap(q->ring_bo);
      return vk_error(device, VK_ERROR_UNKNOWN);
   }

   /* Pre-doorbell evidence dump (LOONGVK_DUMP_CS_SUBMIT).  A submit that
    * faults the CPIPE never reaches the post-wait LOONGVK_CS_DUMP block, so the
    * launch parameters, the packet bytes and the descriptor root - the three
    * things a wild device address has to come from - are printed while they are
    * still known good.  The ring's read/write indices let the caller tell "the
    * firmware consumed it" from "the doorbell never rang". */
   if (debug_get_bool_option("LOONGVK_DUMP_CS_SUBMIT", false)) {
      const volatile uint32_t *packet =
         (const volatile uint32_t *)(const void *)(ring + q->slot);
      const volatile uint64_t *indices =
         (const volatile uint64_t *)(const void *)ring_storage;
      const uint32_t *root = (const uint32_t *)(const void *)stage;
      fprintf(stderr,
              "loongvk: cs submit queue=%u slot=%u len=%u grid=%u,%u,%u "
              "group=%u,%u,%u groups=%u,%u,%u sgprs=%u vgprs=%u lds=%u "
              "r_idx=%" PRIu64 " w_idx=%" PRIu64 "\n",
              q->queue_id, q->slot, (unsigned)mcs_len,
              (unsigned)mcs.grid_size[0], (unsigned)mcs.grid_size[1],
              (unsigned)mcs.grid_size[2], (unsigned)mcs.group_size[0],
              (unsigned)mcs.group_size[1], (unsigned)mcs.group_size[2],
              (unsigned)dispatch->group_count_x,
              (unsigned)dispatch->group_count_y,
              (unsigned)dispatch->group_count_z, (unsigned)mcs.num_sgprs,
              (unsigned)mcs.num_vgprs, (unsigned)mcs.shared_segment_size,
              (uint64_t)indices[LOONGVK_CS_RIDX_OFF / 8],
              (uint64_t)indices[LOONGVK_CS_WIDX_OFF / 8]);
      fprintf(stderr,
              "loongvk: cs va root=0x%" PRIx64 " kd=0x%" PRIx64
              " code=0x%" PRIx64 " signal=0x%" PRIx64 " scratch=0x%" PRIx64
              " scratch_bytes=%u\n",
              q->stage_address, (uint64_t)mcs.kernel_object,
              (uint64_t)mcs.entry,
              q->stage_address + LOONGVK_CS_SIGNAL_OFF, scratch_address,
              (unsigned)scratch_bytes);
      for (uint32_t i = 0; i < (uint32_t)mcs_len / 4; i += 8) {
         fprintf(stderr,
                 "loongvk: mcs+%03x: %08x %08x %08x %08x %08x %08x %08x %08x\n",
                 i * 4, packet[i], packet[i + 1], packet[i + 2], packet[i + 3],
                 packet[i + 4], packet[i + 5], packet[i + 6], packet[i + 7]);
      }
      for (uint32_t i = 0; i < LOONGVK_CS_ROOT_POINTER_SIZE / 4; i += 8) {
         fprintf(stderr,
                 "loongvk: root+%03x: %08x %08x %08x %08x %08x %08x %08x %08x\n",
                 i * 4, root[i], root[i + 1], root[i + 2], root[i + 3],
                 root[i + 4], root[i + 5], root[i + 6], root[i + 7]);
      }
      for (uint32_t i = 0; i < 16; i += 8) {
         const uint32_t base = LOONGVK_CS_SLOTS_OFF / 4 + i;
         fprintf(stderr,
                 "loongvk: slot+%03x: %08x %08x %08x %08x %08x %08x %08x %08x\n",
                 i * 4, root[base], root[base + 1], root[base + 2],
                 root[base + 3], root[base + 4], root[base + 5], root[base + 6],
                 root[base + 7]);
      }
   }

   /* Publish the byte write offset BEFORE the doorbell: the firmware's DOORBELL
    * packet carries only (pasid, queue_id), so this store is the only thing that
    * tells it where the new stream ends.  This is the qword the MQD names as
    * wr_ptr.  kcd_userq_build_mqd() points that field at the 64-byte index block
    * that immediately PRECEDES the ring:
    *
    *    wr_ptr = queue_va - LOONGGPU_USERQ_INDEX_SIZE        (this store)
    *    rd_ptr = queue_va - LOONGGPU_USERQ_INDEX_SIZE + 8
    *
    * with queue_va == q->ring_address == ring_storage + 64, so WIDX_OFF is 0 and
    * RIDX_OFF is 8 from the mapped base.  (Earlier revisions of this comment
    * said "wr_ptr = queue_va + 8"; that was the pre-index-block contract and is
    * wrong - changing the offsets to match it wedges the queue.)  The stream is
    * padded to 64 bytes so the value also satisfies the kernel's
    * IS_ALIGNED(wptr, 64) on the ioctl argument.  The barrier makes the stream
    * visible before the index that advertises it.
    *
    * Note the ioctl argument and this store are INDEPENDENT: the kernel's
    * DOORBELL handler validates wptr and stores it into a userq field that
    * nothing ever reads, and notifies the firmware with (pasid, queue_id) only.
    * So the kernel's range check constrains only the argument, never what the
    * device dereferences here.  That matters for the wrap case - see
    * analysis/lacm/lggpu-abi/MCS-ENCODING.md. */
   const uint64_t new_wptr = q->slot + (uint64_t)mcs_len;

   cs_hash_bound_images(device, "pre", dispatch);

   /* Retain this submit before the stream is published: if the device wedges on
    * it, cs_wait_signal has nothing else left to print (the ring mapping goes
    * away below, before the doorbell).  Bounded by LOONGVK_MCS_MAX_LEN. */
   {
      struct loongvk_cs_submit_record *l = &q->last;
      l->valid = true;
      l->queue_id = q->queue_id;
      l->slot = q->slot;
      l->mcs_len = (uint32_t)mcs_len;
      l->packet_words = MIN2((uint32_t)mcs_len, LOONGVK_MCS_MAX_LEN) / 4u;
      for (unsigned i = 0; i < 3; ++i) {
         l->grid[i] = mcs.grid_size[i];
         l->group[i] = mcs.group_size[i];
      }
      l->groups[0] = dispatch->group_count_x;
      l->groups[1] = dispatch->group_count_y;
      l->groups[2] = dispatch->group_count_z;
      l->sgprs = (uint32_t)mcs.num_sgprs;
      l->vgprs = (uint32_t)mcs.num_vgprs;
      l->lds = (uint32_t)mcs.shared_segment_size;
      l->root = q->stage_address;
      l->kernel_object = (uint64_t)mcs.kernel_object;
      l->entry = (uint64_t)mcs.entry;
      l->signal = q->stage_address + LOONGVK_CS_SIGNAL_OFF;
      l->scratch = scratch_address;
      l->scratch_bytes = scratch_bytes;
      l->wptr = new_wptr;
      memcpy(l->packet, ring + q->slot,
             l->packet_words * sizeof(uint32_t));
   }

   *(volatile uint64_t *)(void *)(ring_storage + LOONGVK_CS_WIDX_OFF) = new_wptr;
   __sync_synchronize();

   /* The ring mapping is done with here.  The staging stays mapped until after
    * the wait, because the completion signal is read from it. */
   if (ws->bo_unmap(q->ring_bo)) {
      ws->bo_unmap(q->stage_bo);
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }

   /* --- ring the doorbell ---
    *
    * -EAGAIN is the one errno this driver may re-issue: the kernel answered before
    * anything reached the ring, because the preparation went stale between its
    * prepare and its publish (a TLB flush, or an admission epoch change - the
    * kernel says so in its own log).  Reporting DEVICE_LOST here, which this path
    * used to do for every nonzero return, turned that guard into a dead context
    * for a doorbell the kernel had merely asked us to repeat. */
   int doorbell = -EAGAIN;
   for (unsigned attempt = 0; attempt < LOONGVK_CS_DOORBELL_RETRIES; ++attempt) {
      doorbell = q->owner_ws->userq_doorbell(q->owner_ws, q->queue_id, new_wptr);
      if (!loongvk_error_retryable_unpublished(doorbell))
         break;
      os_time_sleep(1000);
   }
   if (doorbell) {
      ws->bo_unmap(q->stage_bo);
      const VkResult result =
         loongvk_error_result(doorbell, LOONGVK_ERROR_SUBMISSION);
      if (result == VK_ERROR_DEVICE_LOST)
         return loongvk_device_lost(device, doorbell, "userq doorbell");
      return vk_errorf(device, result, "userq doorbell failed: %s",
                       strerror(-doorbell));
   }

   /* --- wait for completion, then release the staging --- */
   result = cs_wait_signal(device, signal);
   cs_hash_bound_images(device, "post", dispatch);
   /*
    * Diagnostic probe, never set in production: hold the submitting thread for
    * LOONGVK_CS_POST_DELAY_MS milliseconds after the completion signal has
    * retired.  If the signal retires before the stream's WBDBAR has made the
    * dispatch's writes readable, a delay here absorbs the difference; if the
    * signal already covers the whole stream, the delay changes nothing.  This
    * is the compute-side end of the bracket whose other end is
    * LOONGVK_READBACK_DELAY_MS (loongvk_memory.c).
    */
   {
      const char *post_ms = getenv("LOONGVK_CS_POST_DELAY_MS");
      if (post_ms && post_ms[0]) {
         long ms = strtol(post_ms, NULL, 10);
         if (ms > 0)
            os_time_sleep((int64_t)ms * 1000);
      }
   }
   if (debug_get_bool_option("LOONGVK_CS_DUMP", false)) {
      /* Did the firmware consume the stream at all?  The read index is what
       * the device advances when it takes a stream; an unchanged read index
       * means the stream was never seen. */
      uint8_t *again = NULL;
      if (!ws->bo_map(q->ring_bo, (void **)&again) && again) {
         const volatile uint64_t *indices =
            (const volatile uint64_t *)(const void *)again;
         const volatile uint32_t *d =
            (const volatile uint32_t *)(void *)(again +
                                                LOONGVK_CS_RING_INDEX_SIZE +
                                                q->slot);
         fprintf(stderr,
                 "loongvk: cs ring after wait: r_idx=%" PRIu64 " w_idx=%" PRIu64
                 " (published=%" PRIu64 " slot=%u) pkt[0]=0x%08x signal=%" PRIu64
                 "\n",
                 (uint64_t)indices[LOONGVK_CS_RIDX_OFF / 8],
                 (uint64_t)indices[LOONGVK_CS_WIDX_OFF / 8], new_wptr, q->slot, d[0],
                 (uint64_t)*signal);
         /* The whole stream, so it can be diffed against the documented
          * 144-byte vendor ground truth in analysis/lacm/lggpu-abi/. */
         for (uint32_t i = 0; i < mcs_len / 4; i += 4) {
            fprintf(stderr, "loongvk: mcs+%03x: %08x %08x %08x %08x\n", i * 4,
                    d[i], d[i + 1], d[i + 2], d[i + 3]);
         }
         ws->bo_unmap(q->ring_bo);
      }
   }
   if (ws->bo_unmap(q->stage_bo))
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   if (result != VK_SUCCESS)
      return result;

   /* The stream is consumed once the signal has advanced, so step past the
    * 64-byte-aligned span it occupied and wrap without ever landing on the
    * firmware's pointers. */
   q->slot = loongvk_mcs_next_offset(q->slot, mcs_len);
   q->slot = loongvk_mcs_ring_offset(q->slot, LOONGVK_CS_RING_SIZE,
                                     LOONGVK_CS_FIRST_SLOT);

   return VK_SUCCESS;
}

/*
 * Take the device-wide compute lock around one dispatch.
 *
 * The lock is held across the doorbell AND the completion wait, because the
 * wait is what makes the single staging buffer (kernarg block + descriptor
 * root + push constants + completion signal for the dispatch in flight)
 * reusable by the next dispatch.  Releasing before the wait would let a second
 * submit overwrite the signal the first one is still polling, which is exactly
 * the corruption the lock exists to prevent.  A wrapper rather than a locked
 * body keeps every existing return path in cs_emit_dispatch_locked unchanged.
 */
static VkResult
cs_emit_dispatch(struct loongvk_device *device,
                 const struct loongvk_dispatch_command *dispatch)
{
   simple_mtx_t *lock = &loongvk_device_physical(device)->cs_submit_lock;
   simple_mtx_lock(lock);
   VkResult result = cs_emit_dispatch_locked(device, dispatch);
   simple_mtx_unlock(lock);
   return result;
}

/*
 * Execute a recorded pipeline barrier (R3-6).
 *
 * Deliberately emits NOTHING, and this is a measured decision, not a
 * simplification.  Three standalone-stream shapes were tried on hardware
 * (recorded in analysis/kcd_review3.md §R3-6):
 *
 *   1. SYNC(flush_l2) + CINV(0xf,eop=1) + SBMT(signal) + WBDBAR, waited:
 *      the signal never retired.
 *   2. SYNC + CINV + WBDBAR without a signal, relying on ring FIFO order:
 *      the NEXT dispatch never retired - the queue was wedged.
 *   3. The captured vendor dispatch tail VERBATIM (WAIT + CINV(0xf,0) +
 *      SBMT(signal) + WBDBAR), waited: the signal never retired either.
 *
 * The firmware therefore retires a signal only for a stream that contains a
 * dispatch (a group command), and consumes nothing else as a standalone
 * stream.  Until a barrier stream the vendor's own runtime actually emits is
 * captured, any further shape would be a guess, and guessing is what wedges
 * the queue above.
 *
 * Visibility between submissions is nevertheless carried today, by machinery
 * this driver already runs: every dispatch stream ends with CINV(0xf) +
 * WBDBAR after its WAIT (the vendor's own tail), and dispatches are
 * synchronous, so between any two submissions there is always a full cache
 * invalidate + write-back barrier.  What remains uncovered is only the
 * finer-grained scope language of VK_KHR_vulkan_memory_model.  That extension is
 * a gated, non-conformance row (loongvk_capabilities.c, CAPABILITIES.md): it is
 * not advertised by default, and LOONGVK_ENABLE_VULKAN_MEMORY_MODEL exposes it
 * for a measurement run only - DXVK needs it, the model itself is not
 * implemented, and T30 removed the unconditional advertisement that used to
 * hide that difference.
 */
static VkResult
cs_emit_barrier_locked(struct loongvk_device *device,
                       const struct loongvk_pipeline_barrier_command *barrier)
{
   (void)device;
   (void)barrier;
   return VK_SUCCESS;
}

VkResult
loongvk_execute_pipeline_barrier(
   struct loongvk_device *device,
   const struct loongvk_pipeline_barrier_command *barrier)
{
   simple_mtx_t *lock = &loongvk_device_physical(device)->cs_submit_lock;
   simple_mtx_lock(lock);
   VkResult result = cs_emit_barrier_locked(device, barrier);
   simple_mtx_unlock(lock);
   return result;
}

static void
loongvk_record_dispatch(struct loongvk_cmd_buffer *cmd,
                        uint32_t base_group_x, uint32_t base_group_y,
                        uint32_t base_group_z,
                        uint32_t group_count_x, uint32_t group_count_y,
                        uint32_t group_count_z)
{
   /* A zero-count dimension dispatches nothing (Vulkan allows it). */
   if (!group_count_x || !group_count_y || !group_count_z)
      return;

   struct loongvk_command *command =
      loongvk_cmd_alloc(cmd, LOONGVK_COMMAND_DISPATCH);
   if (!command) {
      /* loongvk_cmd_alloc already raised the error on the command buffer. */
      return;
   }

   struct loongvk_dispatch_command *dispatch = &command->dispatch;
   dispatch->group_count_x = group_count_x;
   dispatch->group_count_y = group_count_y;
   dispatch->group_count_z = group_count_z;
   dispatch->base_group_x = base_group_x;
   dispatch->base_group_y = base_group_y;
   dispatch->base_group_z = base_group_z;
   /* The descriptor bindings and push constants in effect NOW, not at submit:
    * binding a different set between record and submit is legal and must not
    * change what this recorded dispatch reads. */
   dispatch->descriptors = cmd->state.descriptors;
   memcpy(dispatch->push_constants, cmd->state.push_constants,
          sizeof(dispatch->push_constants));

   /* Hold the bound compute shader.  Destroying the pipeline between record
    * and submit is legal and common, so the pending command must not dangle -
    * the same borrow discipline the draw path uses. */
   struct loongvk_shader *shader = cmd->shaders[MESA_SHADER_COMPUTE];
   dispatch->borrow_shader = shader;
   if (shader)
      shader->refcnt++;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdDispatchBase(VkCommandBuffer commandBuffer,
                        uint32_t baseGroupX, uint32_t baseGroupY,
                        uint32_t baseGroupZ,
                        uint32_t groupCountX, uint32_t groupCountY,
                        uint32_t groupCountZ)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);

   loongvk_record_dispatch(cmd, baseGroupX, baseGroupY, baseGroupZ,
                           groupCountX, groupCountY, groupCountZ);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdDispatch(VkCommandBuffer commandBuffer,
                    uint32_t groupCountX, uint32_t groupCountY,
                    uint32_t groupCountZ)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);

   loongvk_record_dispatch(cmd, 0, 0, 0,
                           groupCountX, groupCountY, groupCountZ);
}

/*
 * vkCmdDispatchIndirect / vkCmdDispatchIndirect2KHR.
 *
 * These MUST exist.  vk_common_CmdDispatchIndirect() forwards to
 * disp->CmdDispatchIndirect2KHR (src/vulkan/runtime/vk_command_buffer.c) and the
 * shared runtime defines no vk_common_CmdDispatchIndirect2KHR, so with this
 * symbol missing the generated table slot is NULL and a single
 * vkCmdDispatchIndirect() dereferences it - the same defect class as
 * vkCmdDispatch before the entrypoints above existed.
 *
 * Indirect counts live in device memory, so they are not recorded as values.
 * The AQL/MCS packet the execute path builds still needs them as numbers, so
 * the legacy entrypoint - which has the VkBuffer - is implemented directly and
 * resolves the buffer the address range falls in: the execute path then reads
 * the 3 x u32 triple through that buffer's binding, exactly as the indirect
 * draw path snapshots its commands.  The 2KHR form carries only a device
 * address, so it resolves the containing buffer from the device-address
 * registry when it can and otherwise stays a hard refusal (see
 * loongvk_execute_dispatch_indirect).
 */

/* Fill in the borrowed buffer and the offset of the group-count triple for a
 * recorded indirect dispatch.  Returns false when the address range does not
 * fall inside the buffer, which the execute path turns into a refusal. */
static bool
loongvk_indirect_dispatch_resolve(struct loongvk_cmd_buffer *cmd,
                                  struct loongvk_dispatch_indirect_command *d,
                                  struct loongvk_buffer *buffer, uint64_t offset)
{
   (void)cmd;
   if (!buffer || !buffer->binding.bo || !buffer->binding.address)
      return false;
   /* The address range must lie inside the buffer's binding, and the triple
    * (3 x u32) must fit before its end.  The caller passes the offset inside
    * the buffer, so this also rejects an out-of-range fast path. */
   if (offset > buffer->vk.size || buffer->vk.size - offset < 12u)
      return false;

   d->borrow_buffer = buffer;
   d->buffer_offset = offset;
   buffer->refcnt++;
   if (buffer->binding.memory)
      buffer->binding.memory->refcnt++;
   /* The address the hardware-side record keeps, for the 2KHR report and any
    * future device-side read. */
   d->indirect_addr = buffer->binding.address + offset;
   d->indirect_size = buffer->vk.size - offset;
   return true;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdDispatchIndirect(VkCommandBuffer commandBuffer, VkBuffer buffer_handle,
                            VkDeviceSize offset)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loongvk_buffer, buffer, buffer_handle);

   if (!buffer)
      return;

   struct loongvk_command *command =
      loongvk_cmd_alloc(cmd, LOONGVK_COMMAND_DISPATCH_INDIRECT);
   if (!command)
      return;

   struct loongvk_dispatch_indirect_command *d = &command->dispatch_indirect;
   *d = (struct loongvk_dispatch_indirect_command){0};
   if (!loongvk_indirect_dispatch_resolve(cmd, d, buffer, offset)) {
      /* Leave the command recorded but unresolvable: execution reports it
       * rather than silently dispatching nothing.  loongvk_cmd_alloc owns the
       * list node, so the command still has to be released normally. */
      d->buffer_offset = UINT64_MAX;
   }

   d->base_group_x = 0;
   d->base_group_y = 0;
   d->base_group_z = 0;
   d->descriptors = cmd->state.descriptors;
   memcpy(d->push_constants, cmd->state.push_constants,
          sizeof(d->push_constants));

   struct loongvk_shader *shader = cmd->shaders[MESA_SHADER_COMPUTE];
   d->borrow_shader = shader;
   if (shader)
      shader->refcnt++;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdDispatchIndirect2KHR(VkCommandBuffer commandBuffer,
                                const VkDispatchIndirect2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   struct loongvk_device *device =
      container_of(cmd->vk.base.device, struct loongvk_device, vk);
   struct loongvk_buffer *buffer = NULL;
   uint64_t offset = 0;

   /* C10: the 2KHR form carries only an address; the VA->buffer registry
    * resolves it to the same borrowed-buffer record the buffer form builds
    * (the triple is then read through that binding at execute time). */
   if (!pInfo || !pInfo->addressRange.address ||
       !loongvk_buffer_from_device_address(device,
                                           pInfo->addressRange.address,
                                           &buffer, &offset) ||
       offset > buffer->vk.size || buffer->vk.size - offset < 12u) {
      (LOONGVK_UNSUPPORTED_MARK(), vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT));
      return;
   }

   struct loongvk_command *command =
      loongvk_cmd_alloc(cmd, LOONGVK_COMMAND_DISPATCH_INDIRECT);
   if (!command)
      return;

   struct loongvk_dispatch_indirect_command *d = &command->dispatch_indirect;
   *d = (struct loongvk_dispatch_indirect_command){0};
   d->indirect_addr = pInfo->addressRange.address;
   d->indirect_size = pInfo->addressRange.size;
   if (!loongvk_indirect_dispatch_resolve(cmd, d, buffer, offset)) {
      d->buffer_offset = UINT64_MAX;
   }
   d->base_group_x = 0;
   d->base_group_y = 0;
   d->base_group_z = 0;
   d->descriptors = cmd->state.descriptors;
   memcpy(d->push_constants, cmd->state.push_constants,
          sizeof(d->push_constants));

   struct loongvk_shader *shader = cmd->shaders[MESA_SHADER_COMPUTE];
   d->borrow_shader = shader;
   if (shader)
      shader->refcnt++;
}

/*
 * Report the un-emittable dispatch at execution time.
 *
 * Reached from loongvk_execute_commands().  Returning a driver-side rejection
 * (rather than losing the device) keeps the failure contained: submit returns
 * VK_ERROR_FEATURE_NOT_PRESENT and the device stays usable, which is what the
 * submit path already does for every other unimplemented path.
 */
/* C14: a pipeline-statistics query counts compute shader invocations on the
 * CPU, exactly as the draw helper counts vertices and primitives.  The query
 * is threaded in from loongvk_execute_commands so a dispatch inside an active
 * query range contributes workgroups * local size and consumes one of the
 * range's remaining submissions. */
VkResult
loongvk_execute_dispatch(struct loongvk_device *device,
                         const struct loongvk_dispatch_command *dispatch,
                         struct loongvk_query_execution *query)
{
   if (query && (!query->pool || !query->remaining_submissions))
      return vk_error(device, VK_ERROR_UNKNOWN);

   /* LG200's launch geometry and the kernel descriptor carry a maximum
    * representable workgroup count of 65535 in each dimension.  The Vulkan
    * command itself is a 32-bit count, and CTS legitimately exercises one
    * extra group while checking large-grid behavior.  Passing 65536 through
    * to MCS wraps the hardware geometry and can turn an otherwise valid
    * dispatch into a VM fault.  Split only the X dimension, which preserves
    * the Y/Z workgroup coordinates and keeps the shader's global offset
    * continuous. */
   enum { LOONGVK_MAX_HW_GROUP_COUNT = UINT16_MAX };
   uint32_t remaining = dispatch->group_count_x;
   uint32_t base_x = dispatch->base_group_x;
   const uint32_t chunks =
      remaining / LOONGVK_MAX_HW_GROUP_COUNT +
      (remaining % LOONGVK_MAX_HW_GROUP_COUNT != 0);
   if (chunks > 1u && base_x > UINT32_MAX - remaining)
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);

   /* Query execution reserves one submission for the recorded dispatch.  Add
    * the extra split submissions before the first one consumes that budget. */
   if (query && chunks > 1u) {
      if (query->remaining_submissions > UINT64_MAX - (chunks - 1u))
         return vk_error(device, VK_ERROR_UNKNOWN);
      query->remaining_submissions += chunks - 1u;
   }

   while (remaining) {
      const uint32_t count = MIN2(remaining, LOONGVK_MAX_HW_GROUP_COUNT);
      struct loongvk_dispatch_command chunk = *dispatch;
      chunk.group_count_x = count;
      chunk.base_group_x = base_x;
      VkResult result = cs_emit_dispatch(device, &chunk);
      if (result != VK_SUCCESS)
         return result;

      if (query) {
         loongvk_query_add_dispatch_stats(query, &chunk);
         query->remaining_submissions--;
      }
      remaining -= count;
      base_x += count;
   }
   return VK_SUCCESS;
}

VkResult
loongvk_execute_dispatch_indirect(
   struct loongvk_device *device,
   const struct loongvk_dispatch_indirect_command *dispatch,
   struct loongvk_query_execution *query)
{
   struct loongvk_buffer *buffer = dispatch->borrow_buffer;
   if (!buffer || dispatch->buffer_offset == UINT64_MAX || !buffer->binding.bo)
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
   if (buffer->vk.size < sizeof(uint32_t) * 3 ||
       dispatch->buffer_offset > buffer->vk.size - sizeof(uint32_t) * 3)
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);

   /*
    * Read the 3 x u32 group-count triple.
    *
    * The buffer is host-visible in the CTS upload_buffer shape (see
    * vktComputeIndirectComputeDispatchTests.cpp), and loongvk_resource_map
    * accepts any buffer whose memory is mapped or whose BO can be mapped, so
    * this covers both the host-uploaded and the GPU-written cases.  A
    * GPU-written triple is ordered by the pipeline barrier CTS records
    * (SHADER_WRITE -> INDIRECT_COMMAND_READ) before the dispatch, and the
    * barrier's destination stage makes the earlier compute dispatch retire
    * before this read.
    */
   struct loongvk_cpu_map map = {0};
   VkResult result = loongvk_resource_map(device, &buffer->binding, &map);
   if (result != VK_SUCCESS)
      return result;

   uint32_t counts[3];
   memcpy(counts,
          (const uint8_t *)map.base + buffer->binding.memory_offset +
             dispatch->buffer_offset,
          sizeof(counts));
   loongvk_resource_unmap(device, &buffer->binding, &map);

   /* A zero group count makes the whole dispatch a Vulkan no-op in any
    * dimension (the same rule the direct path applies at record time).  An
    * active query still has to consume the command - its contribution to the
    * invocation counter is zero - or the range never completes. */
   if (!counts[0] || !counts[1] || !counts[2]) {
      if (query) {
         if (!query->pool || !query->remaining_submissions)
            return vk_error(device, VK_ERROR_UNKNOWN);
         query->remaining_submissions--;
      }
      return VK_SUCCESS;
   }

   struct loongvk_dispatch_command direct = {
      .borrow_shader = dispatch->borrow_shader,
      .group_count_x = counts[0],
      .group_count_y = counts[1],
      .group_count_z = counts[2],
      .base_group_x = dispatch->base_group_x,
      .base_group_y = dispatch->base_group_y,
      .base_group_z = dispatch->base_group_z,
      .descriptors = dispatch->descriptors,
   };
   memcpy(direct.push_constants, dispatch->push_constants,
          sizeof(direct.push_constants));
   return loongvk_execute_dispatch(device, &direct, query);
}
