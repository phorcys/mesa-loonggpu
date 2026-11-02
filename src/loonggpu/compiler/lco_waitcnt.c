/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Wait placement.
 *
 * The selector emits a full-domain 'check' immediately after every memory
 * operation.  That is correct but exposes the whole latency: nothing between
 * the check and the result's first consumer can issue, because the check waits
 * for every pending class (lco_pack.c).  This pass moves a check down over a
 * run of instructions that provably cannot observe the wait:
 *
 *   - only lane-ALU rows (lco_format_is_lane_alu) are crossed, so no memory
 *     access, side effect, control flow or sampler/emit is reordered with the
 *     pending operations;
 *   - an instruction that reads a temporary defined by a pending wait-class
 *     producer is a consumer and stops the move;
 *   - an instruction that redefines a pending temporary stops the move too,
 *     which keeps the analysis free of redefinition subtleties.
 *
 * The check still dominates every consumer of the pending results, so
 * lco_verify_hazard_waits() still accepts the program, and the wait now
 * overlaps with independent ALU work.
 *
 * The pass also drops a check that a previous check in the same block has
 * already satisfied: once a check has drained every class and no wait-class
 * producer has run since, a later check waits for nothing.  Block-entry
 * checks are kept because a predecessor may have left work pending.
 *
 * Both transformations are on by default; LCO_LEGACY_CHECKS restores the
 * full-domain check after every memory operation. */

#include "lco_cfg.h"
#include "lco_flags.h"
#include "lco_wait_class.h"
#include "lco_passes.h"

#include <stdlib.h>
#include <string.h>

/* What a block does to the pending wait classes, independent of how the block
 * is entered: its last wait-relevant event decides.  Redundant-check removal
 * and the narrowing of a check's domain ask the same question, so both read
 * this classification instead of scanning the block with their own rules. */
enum lco_wait_block_tail {
   LCO_WAIT_TAIL_IN = 0, /* no event: the block passes its input through */
   LCO_WAIT_TAIL_SET,    /* the last event is a producer */
   LCO_WAIT_TAIL_CLEAR,  /* the last event is a check */
};

struct lco_wait_block_effect {
   enum lco_wait_block_tail tail;
   /* Classes produced since the last check, the tail's payload. */
   uint8_t classes;
   /* True when the block contains a check, i.e. when the block's own pending
    * classes come from after that check and not from its entry. */
   bool has_check;
   /* False when a producer's wait class is not established. */
   bool known;
};

static struct lco_wait_block_effect
lco_wait_block_effect(const struct lco_block *block)
{
   struct lco_wait_block_effect effect = {
      .tail = LCO_WAIT_TAIL_IN,
      .classes = 0,
      .known = true,
   };
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const struct lco_instr *instr = block->instructions[i];
      if (instr->opcode == LCO_OPCODE_CHECK) {
         effect.tail = LCO_WAIT_TAIL_CLEAR;
         effect.classes = 0;
         effect.has_check = true;
         effect.known = true;
         continue;
      }
      const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
      if (info->wait_class == 0)
         continue;
      effect.tail = LCO_WAIT_TAIL_SET;
      const uint8_t produced = lco_check_class_for_format(info->format);
      if (produced)
         effect.classes |= produced;
      else
         effect.known = false;
   }
   return effect;
}

/* Cross-block redundant check removal.
 *
 * A check only waits for what a previous wait-class producer left pending, so
 * a check that sees an empty pending set waits for nothing and can go.  The
 * pending set is a must-analysis over the CFG: a block is entered pending when
 * any predecessor leaves it pending, a wait-class producer sets it and a check
 * clears it.  Removing a check that saw an empty set cannot change the
 * analysis, because such a check was a no-op on the state. */
static bool
lco_coalesce_checks_cfg(struct lco_program *program)
{
   struct lco_cfg cfg;
   if (!lco_cfg_build(program, &cfg)) {
      /* An empty program has no checks to coalesce, but any other build
       * failure is an allocation failure; reporting success would compile a
       * shader with the checks this pass was meant to remove. */
      if (!program || !program->block_count)
         return true;
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return false;
   }

   bool *pending_in = calloc(cfg.block_count ? cfg.block_count : 1,
                             sizeof(*pending_in));
   bool *pending_out = calloc(cfg.block_count ? cfg.block_count : 1,
                              sizeof(*pending_out));
   if (!pending_in || !pending_out) {
      free(pending_in);
      free(pending_out);
      lco_cfg_finish(&cfg);
      return false;
   }

   /* A block's transfer function depends only on its last wait-relevant
    * event, so classify each block once and propagate the resulting boolean
    * system without rescanning the instruction lists. */
   struct lco_wait_block_effect *effects =
      calloc(cfg.block_count ? cfg.block_count : 1, sizeof(*effects));
   if (!effects) {
      free(pending_in);
      free(pending_out);
      lco_cfg_finish(&cfg);
      return false;
   }
   for (size_t b = 0; b < cfg.block_count; ++b)
      effects[b] = lco_wait_block_effect(program->blocks[b]);

   bool changed = true;
   while (changed) {
      changed = false;
      for (size_t b = 0; b < cfg.block_count; ++b) {
         bool pending = b == 0;
         for (size_t p = cfg.pred_start[b]; p < cfg.pred_start[b + 1]; ++p) {
            if (pending_out[cfg.preds[p]]) {
               pending = true;
               break;
            }
         }
         if (pending != pending_in[b]) {
            pending_in[b] = pending;
            changed = true;
         }
         const bool out = effects[b].tail == LCO_WAIT_TAIL_SET   ? true
                          : effects[b].tail == LCO_WAIT_TAIL_CLEAR ? false
                                                                   : pending;
         if (out != pending_out[b]) {
            pending_out[b] = out;
            changed = true;
         }
      }
   }
   free(effects);

   for (size_t b = 0; b < cfg.block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      bool pending = pending_in[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         if (instr->opcode == LCO_OPCODE_CHECK) {
            if (!pending) {
               memmove(&block->instructions[i], &block->instructions[i + 1],
                       (block->instruction_count - i - 1) *
                          sizeof(*block->instructions));
               --block->instruction_count;
               free(instr);
               if (i)
                  --i;
               else
                  i = (size_t)-1;
            } else {
               pending = false;
            }
         } else if (lco_opcode_infos[instr->opcode].wait_class != 0) {
            pending = true;
         }
      }
   }

   free(pending_in);
   free(pending_out);
   lco_cfg_finish(&cfg);
   return true;
}

/* The wait classes a block can be entered with, a must-analysis over the same
 * block effects: every predecessor's outgoing classes are unioned, and a block
 * counts as known only when every way into it is known.  A check has to drain
 * this set as well as what the block itself produces - narrowing a check to
 * the block's own classes alone leaves a predecessor's work pending while the
 * check reports it drained. */
static bool
lco_wait_classes_in(const struct lco_program *program, struct lco_cfg *cfg,
                    const struct lco_wait_block_effect *effects,
                    uint8_t **classes_out, bool **known_out)
{
   const size_t count = cfg->block_count;
   uint8_t *classes = calloc(count ? count : 1, sizeof(*classes));
   uint8_t *classes_after = calloc(count ? count : 1, sizeof(*classes_after));
   bool *known = calloc(count ? count : 1, sizeof(*known));
   bool *known_after = calloc(count ? count : 1, sizeof(*known_after));
   bool ok = classes && classes_after && known && known_after;
   if (ok) {
      bool changed = true;
      unsigned rounds = 0;
      while (changed && rounds++ <= count + 2) {
         changed = false;
         for (size_t b = 0; b < count; ++b) {
            uint8_t incoming = 0;
            bool incoming_known = true;
            bool has_predecessor = false;
            for (size_t p = cfg->pred_start[b]; p < cfg->pred_start[b + 1];
                 ++p) {
               has_predecessor = true;
               incoming |= classes_after[cfg->preds[p]];
               incoming_known &= known_after[cfg->preds[p]];
            }
            /* The entry block starts empty; a block no edge reaches proves
             * nothing, so it must not narrow anything. */
            if (!has_predecessor)
               incoming_known = b == 0;
            if (b == 0)
               incoming_known = true;
            if (incoming != classes[b] || incoming_known != known[b]) {
               classes[b] = incoming;
               known[b] = incoming_known;
               changed = true;
            }

            const struct lco_wait_block_effect *effect = &effects[b];
            uint8_t outgoing;
            bool outgoing_known;
            switch (effect->tail) {
            case LCO_WAIT_TAIL_IN:
               outgoing = incoming;
               outgoing_known = incoming_known;
               break;
            case LCO_WAIT_TAIL_CLEAR:
               outgoing = 0;
               outgoing_known = true;
               break;
            default: /* LCO_WAIT_TAIL_SET */
               outgoing = effect->classes;
               outgoing_known = effect->known;
               if (!effect->has_check) {
                  outgoing |= incoming;
                  outgoing_known &= incoming_known;
               }
               break;
            }
            if (outgoing != classes_after[b] ||
                outgoing_known != known_after[b]) {
               classes_after[b] = outgoing;
               known_after[b] = outgoing_known;
               changed = true;
            }
         }
      }
      if (changed)
         ok = false; /* did not converge: treat as unknown everywhere */
   }
   free(classes_after);
   free(known_after);
   if (!ok) {
      free(classes);
      free(known);
      *classes_out = NULL;
      *known_out = NULL;
      return true;
   }
   *classes_out = classes;
   *known_out = known;
   (void)program;
   return true;
}

/* A row a check can move across: ALU with no memory access, no side effect
 * and no control flow.  lco_format_is_lane_alu() covers the vector ALU rows;
 * the scalar ALU rows are just as transparent to a wait, so they join it.
 * The scheduler needs the same predicate ("may a load pass this instruction?"),
 * so it is exported rather than duplicated. */
bool
lco_format_is_wait_transparent(enum lco_format format)
{
   switch (format) {
   case LCO_FORMAT_SOP1:
   case LCO_FORMAT_SOP2:
   case LCO_FORMAT_SOP3:
   case LCO_FORMAT_SOP_IMM_B32:
   case LCO_FORMAT_SOP_IMM_BINARY:
   case LCO_FORMAT_SOP_IMM_COMPARE:
      return true;
   default:
      return lco_format_is_lane_alu(format);
   }
}

/* The check domain class a wait producer belongs to: bit 0 k = scalar/kernel
 * memory, bit 1 vm = vector memory, bit 2 vs = vector store, bit 3 sm =
 * shared memory.  0 means the class is not established, so the check keeps
 * the full-domain default instead of guessing. */
uint8_t
lco_check_class_for_format(enum lco_format format)
{
   switch (format) {
   case LCO_FORMAT_LOAD_S_FLAT_W4:
   case LCO_FORMAT_LOAD_S_FLAT_W8:
   case LCO_FORMAT_LOAD_S_BUFF:
      return 1u << 0;
   case LCO_FORMAT_LOAD_V_BUFF:
   case LCO_FORMAT_LOAD_V_BUFF_SUBWORD:
   case LCO_FORMAT_LOAD_V_BUFF_FMTDESC:
   case LCO_FORMAT_LOAD_V_FLAT:
   case LCO_FORMAT_ATOMIC_V_BUFF:
   case LCO_FORMAT_ATOMIC_V_BUFF_CMPSWAP:
   case LCO_FORMAT_ATOMIC_V_BUFF_WIDE:
   case LCO_FORMAT_ATOMIC_V_BUFF_CMPSWAP_WIDE:
   case LCO_FORMAT_ATOMIC_V_FLAT:
   case LCO_FORMAT_ATOMIC_V_FLAT_CMPSWAP:
   case LCO_FORMAT_ATOMIC_V_FLAT_WIDE:
   case LCO_FORMAT_ATOMIC_V_FLAT_CMPSWAP_WIDE:
   /* Samplers and texture reads are the vector-memory class: a texture load
    * is drained by check vm(2). */
   case LCO_FORMAT_SAMP:
   case LCO_FORMAT_SAMP_B:
   case LCO_FORMAT_SAMP_C:
   case LCO_FORMAT_SAMP_D:
   case LCO_FORMAT_SAMP_L:
   case LCO_FORMAT_GATHER:
   case LCO_FORMAT_LOAD_V_TEX_MIP:
      return 1u << 1;
   case LCO_FORMAT_STORE_V_FLAT:
   case LCO_FORMAT_STORE_V_BUFF:
   case LCO_FORMAT_STORE_V_BUFF_BL:
   case LCO_FORMAT_STORE_V_BUFF_SUBWORD:
      return 1u << 2;
   case LCO_FORMAT_LOAD_SM_INTERP:
   case LCO_FORMAT_SM_PERM:
   case LCO_FORMAT_SM_MEM:
   case LCO_FORMAT_SM_ATOMIC:
   case LCO_FORMAT_SM_ATOMIC_CMPSWAP:
      return 1u << 3;
   default:
      return 0;
   }
}

/* The three scans below track "what is still in flight" per *value location*.
 * A temporary keeps its number; a fixed register gets an id of its own
 * (lco_index_value_slot), because the register allocator rewrites every
 * operand into a fixed register and one register then carries several values
 * over time.  Two consequences the temporary-only form could not express:
 *
 *  - a fixed-register producer (the descriptor quad, a predicate) is tracked
 *    like any other, and
 *  - an ordinary definition *kills* the location: the value the earlier wait
 *    covered no longer lives there, so the pending fact must not survive it.
 *
 * Together they are what lets the pass run after allocation, where the code it
 * sees is the code the hardware runs. */
static void
lco_note_definitions(const struct lco_instr *instr,
                     const struct lco_opcode_info *info, bool *pending,
                     unsigned temp_count)
{
   const bool waited = info->wait_class != LCO_WAIT_NONE;
   for (unsigned d = 0; d < instr->num_defs; ++d) {
      const int slot = lco_index_value_slot(instr->defs[d], temp_count);
      if (slot >= 0)
         pending[slot] = waited;
   }
}

static bool
lco_reads_pending(const struct lco_instr *instr, const bool *pending,
                  unsigned temp_count)
{
   for (unsigned s = 0; s < instr->num_srcs; ++s) {
      const int slot = lco_index_value_slot(instr->srcs[s], temp_count);
      if (slot >= 0 && pending[slot])
         return true;
   }
   return false;
}

/* A pending memory operation reads its operand registers when it issues, so an
 * instruction that *writes* one of them cannot be crossed by the wait: the
 * operation would then read the new value.  Before allocation a temporary is
 * never rewritten, but the allocator reuses one address register for several
 * loads, so the case exists as soon as the pass runs on allocated code. */
static void
lco_note_pending_operands(const struct lco_instr *instr,
                          const struct lco_opcode_info *info, bool *operands,
                          unsigned temp_count)
{
   if (info->wait_class == LCO_WAIT_NONE)
      return;
   for (unsigned s = 0; s < instr->num_srcs; ++s) {
      const int slot = lco_index_value_slot(instr->srcs[s], temp_count);
      if (slot >= 0)
         operands[slot] = true;
   }
}

static bool
lco_clobbers_pending_operand(const struct lco_instr *instr,
                             const bool *operands, unsigned temp_count)
{
   for (unsigned d = 0; d < instr->num_defs; ++d) {
      const int slot = lco_index_value_slot(instr->defs[d], temp_count);
      if (slot >= 0 && operands[slot])
         return true;
   }
   return false;
}

static bool
lco_instr_is_deferrable(const struct lco_instr *instr, const bool *pending,
                        const bool *operands, unsigned temp_count)
{
   const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
   if (!lco_format_is_wait_transparent(info->format))
      return false;

   if (lco_reads_pending(instr, pending, temp_count))
      return false;
   if (lco_clobbers_pending_operand(instr, operands, temp_count))
      return false;
   for (unsigned d = 0; d < instr->num_defs; ++d) {
      const int slot = lco_index_value_slot(instr->defs[d], temp_count);
      if (slot >= 0 && pending[slot])
         return false;
   }
   return true;
}

/* Memory classification for the wait-deletion pass below: whether a format
 * reads a memory space, writes one, or both.  Ordering matters only when at
 * least one side writes, so two reads of the same space may be reordered -
 * which is what makes a run of permutation gathers share one wait.  Formats
 * that cover both directions (the shared-memory word form) and the side-
 * effecting stream writes stay conservative.
 *
 * This answers "what must a wait wait for", which is not the same question
 * as "does this opcode touch memory": an atomic is one write here (it must
 * drain before a dependent read), while lco_mem_kind says READ_WRITE; the
 * stream writes (siowrrot, sioexport, v_emit) order like stores but reach no
 * memory, and lco_mem_kind says NONE.  The two classifications are
 * cross-checked in the opcode model test so the difference stays deliberate. */
void
lco_format_memory_access(enum lco_format format, bool *reads, bool *writes)
{
   *reads = false;
   *writes = false;
   switch (format) {
   case LCO_FORMAT_LOAD_S_FLAT_W4:
   case LCO_FORMAT_LOAD_S_FLAT_W8:
   case LCO_FORMAT_LOAD_S_BUFF:
   case LCO_FORMAT_LOAD_V_BUFF:
   case LCO_FORMAT_LOAD_V_BUFF_SUBWORD:
   case LCO_FORMAT_LOAD_V_BUFF_FMTDESC:
   case LCO_FORMAT_LOAD_V_FLAT:
   case LCO_FORMAT_LOAD_V_TEX_MIP:
   case LCO_FORMAT_SAMP:
   case LCO_FORMAT_SAMP_B:
   case LCO_FORMAT_SAMP_C:
   case LCO_FORMAT_SAMP_D:
   case LCO_FORMAT_SAMP_L:
   case LCO_FORMAT_GATHER:
   case LCO_FORMAT_LOAD_SM_INTERP:
   case LCO_FORMAT_SM_PERM:
      *reads = true;
      return;
   case LCO_FORMAT_SM_MEM:
      /* One format spells the shared-memory load and store rows. */
      *reads = true;
      *writes = true;
      return;
   case LCO_FORMAT_STORE_V_FLAT:
   case LCO_FORMAT_STORE_V_BUFF:
   case LCO_FORMAT_STORE_V_BUFF_BL:
   case LCO_FORMAT_STORE_V_BUFF_SUBWORD:
   case LCO_FORMAT_SM_ATOMIC:
   case LCO_FORMAT_SM_ATOMIC_CMPSWAP:
   case LCO_FORMAT_ATOMIC_V_BUFF:
   case LCO_FORMAT_ATOMIC_V_BUFF_CMPSWAP:
   case LCO_FORMAT_ATOMIC_V_BUFF_WIDE:
   case LCO_FORMAT_ATOMIC_V_BUFF_CMPSWAP_WIDE:
   case LCO_FORMAT_ATOMIC_V_FLAT:
   case LCO_FORMAT_ATOMIC_V_FLAT_CMPSWAP:
   case LCO_FORMAT_ATOMIC_V_FLAT_WIDE:
   case LCO_FORMAT_ATOMIC_V_FLAT_CMPSWAP_WIDE:
   /* The stream writes are side effects with the same ordering rule. */
   case LCO_FORMAT_SIOWRROT_IMM:
   case LCO_FORMAT_SIOWRROT_IMM_C4:
   case LCO_FORMAT_SIOEXPORT:
   case LCO_FORMAT_SIORDROT_ID_C4:
   case LCO_FORMAT_SIOWRROT:
   case LCO_FORMAT_V_EMIT2:
   case LCO_FORMAT_V_EMIT3:
      *writes = true;
      return;
   default:
      return;
   }
}

/* Does this instruction define a location that still holds an in-flight
 * memory operation's result? */
static bool
lco_defs_alias_pending(const struct lco_instr *instr, const bool *pending,
                       unsigned temp_count)
{
   for (unsigned d = 0; d < instr->num_defs; ++d) {
      const int slot = lco_index_value_slot(instr->defs[d], temp_count);
      if (slot >= 0 && pending[slot])
         return true;
   }
   return false;
}

/* Two memory operations that write the same registers cannot both be in
 * flight: each writes its result into the register when it completes, and the
 * hardware does not complete them in the order they were issued.
 *
 * Before allocation this cannot happen - every definition has a temporary of
 * its own - but the allocator reuses a dead load's destination for the next
 * one, so the shape appears as soon as the placement runs on allocated code.
 *
 * The drain goes before the second operation: it waits for everything in
 * flight, which is more than this rule needs but is always correct, and the
 * placement's own coalescing then decides whether it can be narrowed. */
static bool
lco_insert_alias_drains(struct lco_program *program, unsigned *inserted)
{
   const unsigned temp_count = program->next_temp;
   const unsigned value_slots = lco_program_value_slots(program);
   bool *pending = calloc(value_slots, sizeof(*pending));
   if (!pending)
      return false;

   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      memset(pending, 0, value_slots * sizeof(*pending));
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         if (instr->opcode == LCO_OPCODE_CHECK) {
            memset(pending, 0, value_slots * sizeof(*pending));
            continue;
         }
         if (info->wait_class != LCO_WAIT_NONE &&
             lco_defs_alias_pending(instr, pending, temp_count)) {
            struct lco_instr *check = lco_instr_create(LCO_OPCODE_CHECK);
            if (!check || !lco_block_insert_instr_at(block, i, check)) {
               free(check);
               free(pending);
               return false;
            }
            memset(pending, 0, value_slots * sizeof(*pending));
            /* The check is now at i and the operation moved to i + 1; resume
             * at the operation so its definitions are recorded below. */
            ++i;
            if (inserted)
               ++*inserted;
            instr = block->instructions[i];
            info = &lco_opcode_infos[instr->opcode];
         }
         lco_note_definitions(instr, info, pending, temp_count);
      }
   }

   free(pending);
   return true;
}

/* Drop a wait that the same block reaches another wait after, before anything
 * observes it: every reader of a pending value comes after the later wait, and
 * nothing between them needs the memory ordering the earlier wait would have
 * given.  Only a wait that a later wait in the same block covers is removed,
 * so the result never depends on a successor block's state. */
static bool
lco_drop_unobserved_checks(struct lco_program *program, unsigned *dropped)
{
   const unsigned temp_count = program->next_temp;
   const unsigned value_slots = lco_program_value_slots(program);
   bool *pending = calloc(value_slots, sizeof(*pending));
   if (!pending)
      return false;

   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      bool pending_read = false;
      bool pending_write = false;
      bool pending_stream = false;
      memset(pending, 0, value_slots * sizeof(*pending));

      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];

         if (instr->opcode != LCO_OPCODE_CHECK) {
            if (info->wait_class) {
               bool reads, writes;
               lco_format_memory_access(info->format, &reads, &writes);
               pending_read |= reads;
               pending_write |= writes;
               if (info->wait_class == LCO_WAIT_SIO_EMIT)
                  pending_stream = true;
            }
            lco_note_definitions(instr, info, pending, temp_count);
            continue;
         }

         bool observed = false;
         bool covered = false;
         /* The stream path keeps its own rule: an SIO slot has to drain
          * before the next write, so a wait behind one is never redundant. */
         if (!pending_stream) {
            for (size_t k = i + 1; k < block->instruction_count && !observed;
                 ++k) {
               struct lco_instr *next = block->instructions[k];
               const struct lco_opcode_info *next_info =
                  &lco_opcode_infos[next->opcode];
               if (next->opcode == LCO_OPCODE_CHECK) {
                  covered = true;
                  break;
               }
               bool reads, writes;
               lco_format_memory_access(next_info->format, &reads, &writes);
               if ((reads || writes) &&
                   (pending_write || (pending_read && writes))) {
                  observed = true;
                  break;
               }
               if (lco_reads_pending(next, pending, temp_count))
                  observed = true;
               /* A later memory operation writing a register that still holds
                * an in-flight result needs the drain in between (see
                * lco_insert_alias_drains): the check is not redundant even
                * though nothing reads the value. */
               if (next_info->wait_class != LCO_WAIT_NONE &&
                   lco_defs_alias_pending(next, pending, temp_count))
                  observed = true;
            }
         }

         if (!observed && covered) {
            memmove(&block->instructions[i], &block->instructions[i + 1],
                    (block->instruction_count - i - 1) *
                       sizeof(*block->instructions));
            --block->instruction_count;
            free(instr);
            if (dropped)
               ++*dropped;
            if (i)
               --i;
            else
               i = (size_t)-1;
            continue;
         }

         memset(pending, 0, value_slots * sizeof(*pending));
         pending_read = false;
         pending_write = false;
         pending_stream = false;
      }
   }

   free(pending);
   return true;
}


/* A wait placed where the producer was written is paid by every
 * instruction between it and the first reader, none of which needs the value.
 * Moving it down to the reader keeps the ordering the hardware requires and
 * gives the scheduler the window instead of the stall.
 *
 * The move is bounded: it stops at the first instruction that reads any value
 * the wait covers, at another wait (which already orders everything the first
 * one did), at a pseudo instruction (edge copies / phis belong to the CFG), at
 * a terminator, and at any instruction that reads a fixed register - a producer
 * of a descriptor quad or a predicate cannot be matched against the temporary
 * numbering, so nothing moves across it. */
/* The wait bands, as bits, so a move can tell whether a later producer is one
 * this wait already covers. */
static unsigned
band_of(enum lco_wait_class wait_class)
{
   switch (wait_class) {
   case LCO_WAIT_VECTOR_MEMORY:
      return 1u;
   case LCO_WAIT_SCALAR_MEMORY:
      return 2u;
   case LCO_WAIT_SIO_EMIT:
      return 4u;
   default:
      return 0;
   }
}

static bool
lco_move_checks_later(struct lco_program *program, unsigned *moved)
{
   const unsigned temp_count = program->next_temp;
   const unsigned value_slots = lco_program_value_slots(program);
   bool *pending = calloc(value_slots, sizeof(*pending));
   bool *operands = calloc(value_slots, sizeof(*operands));
   if (!pending || !operands) {
      free(operands);
      free(pending);
      return false;
   }

   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      memset(pending, 0, value_slots * sizeof(*pending));
      memset(operands, 0, value_slots * sizeof(*operands));
      /* Only a read is moved.  Ordering a store or a stream write against
       * whatever follows is not visible in the code the wait is next to, and
       * the export tests pin those layouts; loads are where the deferral pays
       * for itself. */
      unsigned pending_value_reads = 0;
      unsigned pending_value_writes = 0;
      unsigned pending_bands = 0;
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         if (instr->opcode != LCO_OPCODE_CHECK) {
            if (info->wait_class) {
               bool reads = false, writes = false;
               lco_format_memory_access(info->format, &reads, &writes);
               pending_value_reads += reads ? 1 : 0;
               pending_value_writes += writes ? 1 : 0;
               pending_bands |= band_of(info->wait_class);
            }
            lco_note_definitions(instr, info, pending, temp_count);
            lco_note_pending_operands(instr, info, operands, temp_count);
            continue;
         }
         if (pending_value_writes || !pending_value_reads)
            continue;

         size_t target = (size_t)-1;
         for (size_t k = i + 1; k < block->instruction_count; ++k) {
            struct lco_instr *next = block->instructions[k];
            const struct lco_opcode_info *next_info =
               &lco_opcode_infos[next->opcode];
            if (next->opcode == LCO_OPCODE_CHECK || next_info->is_pseudo ||
                next_info->is_terminator) {
               target = k;
               break;
            }
            /* A reader of a value the wait covers is where the wait belongs.
             * Fixed registers are tracked like temporaries: after allocation
             * every operand is fixed. */
            if (lco_reads_pending(next, pending, temp_count) ||
                lco_clobbers_pending_operand(next, operands, temp_count)) {
               target = k;
               break;
            }
            if (next_info->wait_class) {
               /* A later memory operation of a band this wait covers is a
                * barrier: waiting after it would reorder the wait against that
                * operation, which the hazard model does not allow.  A producer
                * of a *different* band is not: it neither observes the pending
                * values nor is observed by them, so the wait can pass it and
                * the band it covers is joined to this wait. */
               if (band_of(next_info->wait_class) & pending_bands) {
                  target = k;
                  break;
               }
               pending_bands |= band_of(next_info->wait_class);
               lco_note_definitions(next, next_info, pending, temp_count);
               lco_note_pending_operands(next, next_info, operands, temp_count);
            }
         }
         if (target == (size_t)-1 || target <= i + 1)
            continue;

         struct lco_instr *check = instr;
         lco_block_remove_instr_at(block, i);
         if (!lco_block_insert_instr_at(block, target - 1, check)) {
            /* Put the check back: dropping it would leave the memory
             * operations it orders unordered. */
            lco_block_insert_instr_at(block, i, check);
            free(pending);
            free(operands);
            return false;
         }
         ++*moved;
         /* The instruction that was at i is now the one that was at i + 1, and
          * the check sits just before the observation. */
         --i;
      }
   }

   free(operands);
   free(pending);
   return true;
}


/* How far a check sits from the producer it waits for.
 *
 * A check is worth what it does not stall, and a check placed at the producer
 * stalls everything between it and the reader.  This reports the distance the
 * pass left behind: for every check, the number of instructions since the most
 * recent producer of each band it waits on.  It is a proxy, not a cycle
 * count. */
static void
report_wait_distance(const struct lco_program *program)
{
   unsigned long total = 0;
   unsigned samples = 0;
   enum { BANDS = 3 };
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      long last[BANDS];
      for (unsigned k = 0; k < BANDS; ++k)
         last[k] = -1;
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         if (instr->opcode == LCO_OPCODE_CHECK) {
            for (unsigned k = 0; k < BANDS; ++k) {
               if (last[k] < 0)
                  continue;
               total += (unsigned long)((long)i - last[k]);
               ++samples;
               last[k] = -1;
            }
            continue;
         }
         if (!info->wait_class)
            continue;
         unsigned band = 0;
         if (info->wait_class == LCO_WAIT_SCALAR_MEMORY)
            band = 1;
         else if (info->wait_class == LCO_WAIT_SIO_EMIT)
            band = 2;
         last[band] = (long)i;
      }
   }
   if (samples)
      fprintf(stderr, "wait-distance: avg=%.1f over %u wait(s)%c",
              (double)total / (double)samples, samples, 10);
}

static bool
lco_defer_checks_impl(struct lco_program *program, bool repair_only)
{
   if (!program)
      return true;
   if (!repair_only && !lco_coalesce_checks_cfg(program))
      return false;
   /* After allocation two memory operations can write the same register (the
    * allocator reuses a dead load's destination); the drain between them is a
    * correctness requirement, not a placement preference. */
   unsigned alias_drains = 0;
   if (!lco_insert_alias_drains(program, &alias_drains))
      return false;
   unsigned dropped_unobserved = 0;
   /* LCO_WAITCNT_NO_DROP=1 keeps every wait whose redundancy needs the
    * "a later wait covers it" argument. */
   if (!repair_only && !lco_flag_enabled(LCO_FLAG_WAITCNT_NO_DROP) &&
       !lco_drop_unobserved_checks(program, &dropped_unobserved))
      return false;
   unsigned moved = 0;
   /* LCO_WAITCNT_NO_MOVE=1 keeps every wait where the producer left it. */
   if (!lco_flag_enabled(LCO_FLAG_WAITCNT_NO_MOVE) &&
       !lco_move_checks_later(program, &moved))
      return false;
   if (lco_flag_value(LCO_FLAG_WAITCNT_STATS)) {
      if (moved)
         fprintf(stderr, "waitcnt: moved %u checks, dropped %u%c", moved,
                 dropped_unobserved, 10);
      /* How often the allocator handed two memory operations the same
       * destination: each one costs a drain that the allocation could have
       * avoided by keeping the first destination busy until its wait. */
      if (alias_drains)
         fprintf(stderr, "waitcnt: %u alias drain(s)%c", alias_drains, 10);
      report_wait_distance(program);
   }
   const unsigned temp_count = program->next_temp;
   const unsigned value_slots = lco_program_value_slots(program);
   bool *pending = calloc(value_slots, sizeof(*pending));
   bool *operands = calloc(value_slots, sizeof(*operands));
   if (!pending || !operands) {
      free(operands);
      free(pending);
      return false;
   }

   /* Which classes a block can be entered with.  Without it a check would be
    * narrowed to what its own block produced and leave a predecessor's work in
    * flight.  A failure here only costs the narrowing: the check keeps its
    * full domain, which is always correct. */
   uint8_t *classes_in = NULL;
   bool *classes_known_in = NULL;
   struct lco_cfg wait_cfg;
   if (lco_cfg_build(program, &wait_cfg)) {
      const size_t count = wait_cfg.block_count ? wait_cfg.block_count : 1;
      struct lco_wait_block_effect *effects = calloc(count, sizeof(*effects));
      if (effects) {
         for (size_t b = 0; b < wait_cfg.block_count; ++b)
            effects[b] = lco_wait_block_effect(program->blocks[b]);
         if (!lco_wait_classes_in(program, &wait_cfg, effects, &classes_in,
                                  &classes_known_in)) {
            free(effects);
            lco_cfg_finish(&wait_cfg);
            free(operands);
            free(pending);
            free(operands);
            return false;
         }
         free(effects);
      }
      lco_cfg_finish(&wait_cfg);
   }
   /* LCO_WAITCNT_STATS=1: what the checks that survive are actually waiting
    * for.  This counts the producers that set the state, by class. */
   const bool stats = lco_flag_value(LCO_FLAG_WAITCNT_STATS) != NULL;
   unsigned checks_in = 0, checks_dropped = 0, producers = 0;
   unsigned by_class[4] = {0};

   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      memset(pending, 0, value_slots * sizeof(*pending));
      memset(operands, 0, value_slots * sizeof(*operands));
      bool drained = false;
      /* Start from what the predecessors left pending; the block's own
       * producers add to it as the scan walks forward. */
      uint8_t classes = classes_in ? classes_in[b] : 0;
      bool classes_known = classes_known_in ? classes_known_in[b] : false;
      /* True when the most recent wait-class producer was an SIO write or an
       * emit.  Those are not "wait for a value some ALU later reads": the SIO
       * slot has to drain before the next SIO write, so the check that follows
       * a producer stays where it is. */
      bool sio_pending = false;

      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];

         if (instr->opcode == LCO_OPCODE_CHECK) {
            ++checks_in;
            if (drained) {
               ++checks_dropped;
               /* A check earlier in this block already drained every class
                * and no wait-class producer has run since, so this one waits
                * for nothing.  Drop it and revisit the slot it left. */
               memmove(&block->instructions[i], &block->instructions[i + 1],
                       (block->instruction_count - i - 1) *
                          sizeof(*block->instructions));
               --block->instruction_count;
               free(instr);
               if (i)
                  --i;
               else
                  i = (size_t)-1;
               continue;
            }

            size_t stop = i + 1;
            while (stop < block->instruction_count && !sio_pending &&
                   lco_instr_is_deferrable(block->instructions[stop], pending,
                                           operands, temp_count))
               ++stop;

            if (stop > i + 1) {
               /* Rotate the check to the end of the crossable run: the run
                * shifts one slot up and the check follows it.  Resume after
                * the moved check.  The crossed rows are lane ALU, so none of
                * them has a wait class and skipping them cannot miss a
                * producer; revisiting them would let this same check run
                * again with an empty pending set and walk past its
                * consumers. */
               struct lco_instr *check = instr;
               memmove(&block->instructions[i], &block->instructions[i + 1],
                       (stop - 1 - i) * sizeof(*block->instructions));
               block->instructions[stop - 1] = check;
               i = stop - 1;
            }
            /* Recompute the domain on every invocation.  A late repair may
             * see a stream producer before a check previously narrowed to
             * scalar memory; keeping that old domain would leave the stream
             * pending.  Unknown classes require the full-domain default. */
            instr->check_domain = classes_known && classes ? classes : 0;
            classes = 0;
            classes_known = true;
            /* The check drains every class, so nothing is pending after it. */
            memset(pending, 0, value_slots * sizeof(*pending));
            memset(operands, 0, value_slots * sizeof(*operands));
            drained = true;
            sio_pending = false;
            continue;
         }

         if (info->wait_class == 0)
            continue;
         ++producers;
         if (info->wait_class < 4)
            ++by_class[info->wait_class];
         drained = false;
         if (info->wait_class == LCO_WAIT_SIO_EMIT)
            sio_pending = true;
         lco_note_definitions(instr, info, pending, temp_count);
         lco_note_pending_operands(instr, info, operands, temp_count);
         const uint8_t producer_class =
            lco_check_class_for_format(info->format);
         if (producer_class)
            classes |= producer_class;
         else
            classes_known = false;
      }
   }

   if (stats)
      fprintf(stderr,
              "waitcnt: checks_seen=%u dropped=%u unobserved=%u producers=%u "
              "(vm=%u sm=%u sio=%u)%c",
              checks_in, checks_dropped, dropped_unobserved, producers,
              by_class[1], by_class[2], by_class[3], 10);
   free(classes_in);
   free(classes_known_in);
   free(operands);
   free(pending);
   return true;
}

bool
lco_defer_checks(struct lco_program *program)
{
   return lco_defer_checks_impl(program, false);
}

bool
lco_defer_checks_repair(struct lco_program *program)
{
   return lco_defer_checks_impl(program, true);
}
