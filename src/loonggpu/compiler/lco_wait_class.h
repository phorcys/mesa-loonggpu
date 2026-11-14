/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_WAIT_CLASS_H
#define LCO_WAIT_CLASS_H

#include "lco_opcodes.h"

#include <stdbool.h>
#include <stdint.h>

/* Wait-producer class: bit 0 scalar/kernel, bit 1 vector load, bit 2 vector
 * store, bit 3 shared.  0 means the class is not established. */
uint8_t lco_check_class_for_format(enum lco_format format);

/* An atomic publishes its memory update in the same CHECK domain as its
 * result (LG200 ISA, Atomic operations, Ordering). A flat/buffer read may
 * alias either an ordinary vector store (VS) or an atomic update (VM). */
static inline uint8_t
lco_prior_write_domains(const struct lco_opcode_info *info)
{
   if (!(info->mem_kind & LCO_MEM_READ))
      return 0;
   switch (lco_check_class_for_format(info->format)) {
   case 1: /* scalar read of a buffer or flat address */
   case 2: /* vector memory */
      return 2 | 4;
   case 8:
      return 8;
   default:
      return 0;
   }
}

/* LG200 control/Ordering specifies LO[3:0]. The IR uses zero for an
 * unassigned CHECK. Its default is a full drain, with LOONG_CHECK_DOMAIN
 * supplying a raw override for probes. An encoded zero is UNRESOLVED. */
uint32_t lco_check_domain(void);

static inline uint8_t
lco_effective_check_domain(uint8_t domain)
{
   return domain ? domain : lco_check_domain();
}

/* Direction of a memory access: which way does this instruction go?
 *
 * Every pass that reorders work around memory asks this - may a wait be moved
 * past this operation, may a load be hoisted over it, does a later operation
 * observe what this one left in flight - and the *format* is the wrong key for
 * it.  LCO_FORMAT_SM_MEM spells both the LDS load and the LDS store, so a
 * format-based answer says "reads and writes" for a plain load_sm_b32; a pass
 * that trusts it reads every LDS load as a store, and then refuses to merge or
 * move anything around it.  That is exactly what happened twice: the wait
 * placement kept 143 checks for the 133 LDS loads of pressure_block.comp and
 * waited for each load on its own (WP-02e, "moved 1 checks, dropped 0"), and
 * the post-RA load hoist never treated an LDS load as a load at all (WP-22a).
 *
 * The opcode table answers the direction directly: it derives mem_kind from
 * the format *plus the mnemonic* (lco_opcodes.py, "the memory effect belongs to
 * the instruction set"), so load_sm_b32 is READ and store_sm_b32 is WRITE.
 *
 * A wait-class op whose mem_kind is NONE reaches no memory but orders like a
 * store (v_emit, sioexport, siowrrot) - the one case the mnemonic does not
 * cover - and answers "writes".  Plain work has neither direction.
 *
 * This lives next to the producer-class classifier so every reordering pass
 * reads the same answer from one place. */
static inline void
lco_memory_direction(const struct lco_opcode_info *info, bool *reads,
                     bool *writes)
{
   if (info->mem_kind != LCO_MEM_NONE) {
      *reads = (info->mem_kind & LCO_MEM_READ) != 0;
      *writes = (info->mem_kind & LCO_MEM_WRITE) != 0;
      return;
   }
   *reads = false;
   *writes = info->wait_class != LCO_WAIT_NONE;
}

#endif
