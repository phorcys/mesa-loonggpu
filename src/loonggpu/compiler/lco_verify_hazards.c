/* Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */
#include "lco_cfg.h"
#include "lco_effects.h"
#include "lco_passes.h"
#include "lco_ra_internal.h"
#include "lco_wait_class.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lco_alloc_override.h"

static void
lco_hazard_domain_name(char *buffer, size_t size, uint8_t domain)
{
   static const char *const names[] = { "scalar", "vector-memory",
                                        "vector-store", "shared" };
   size_t used = 0;
   buffer[0] = '\0';
   for (unsigned bit = 0; bit < 4 && used + 1 < size; ++bit) {
      if (!(domain & (1u << bit)))
         continue;
      const int written = snprintf(buffer + used, size - used, "%s%s",
                                   used ? "+" : "", names[bit]);
      if (written <= 0)
         break;
      used += (size_t)written;
   }
   if (buffer[0] == '\0')
      snprintf(buffer, size, "unknown");
}

/* Name an operand for a hazard report.  After allocation every operand is a
 * fixed register, and "t%u" would name the wrong thing there. */
static void
lco_hazard_name(char *buffer, size_t size, struct lco_index index)
{
   const char *prefix = index.reg_class == LCO_REG_VGPR   ? "v"
                        : index.reg_class == LCO_REG_SGPR ? "s"
                                                          : "p";
   if (index.kind == LCO_INDEX_TEMP)
      snprintf(buffer, size, "t%u", index.value);
   else if (index.reg_class == LCO_REG_LANE_MASK)
      snprintf(buffer, size, "m%u", index.value);
   else
      snprintf(buffer, size, "%s%u", prefix, index.value);
}

/* Each byte records the domains with an outstanding write (low nibble)
 * or read (high nibble) of one resource. Only a CHECK retires either.
 * Resource zero also serves as the sentinel in the register-to-slot map. */
enum hazard_slot {
   OUTSTANDING,
   DEVICE_MEMORY,
   STAGE_IO,
   FIRST_LDS_REGION,
   FIRST_LDS_BYTE = FIRST_LDS_REGION + 64,
   FIRST_REGISTER = FIRST_LDS_BYTE + 16
};

struct register_access {
   struct lco_index first;
   unsigned width;
};

struct register_accesses {
   /* Implicit gate, carry input, carry output and SCC clobber. */
   struct register_access items[LCO_MAX_SRCS + LCO_MAX_DEFS + 4];
   unsigned reads, count;
};

static void
add_register(struct register_accesses *list, struct lco_index first, unsigned width)
{
   if (first.kind == LCO_INDEX_TEMP || first.kind == LCO_INDEX_FIXED)
      list->items[list->count++] = (struct register_access){first, width};
}

static void
register_accesses(const struct lco_instr *instr, struct register_accesses *list)
{
   list->count = 0;
   for (unsigned s = 0; s < instr->num_srcs; ++s)
      add_register(list, lco_instr_read_operand(instr, s), MAX2(1, lco_descriptor_width(instr, s)));
   if (lco_instr_accepts_gate(instr)) {
      const struct lco_index gate = instr->gate.kind == LCO_INDEX_UNDEF ? lco_predicate(0) : instr->gate;
      add_register(list, gate, 1);
   }
   if (lco_instr_reads_carry_implicitly(instr))
      add_register(list, lco_scc(), 1);
   list->reads = list->count;
   for (unsigned d = 0; d < lco_instr_write_count(instr); ++d)
      add_register(list, lco_instr_write_operand(instr, d), 1);
   if (lco_opcode_infos[instr->opcode].scc_clobber)
      add_register(list, lco_scc(), 1);
}

static int
register_slot(struct lco_index reg, unsigned temps)
{
   /* Predicate and SCC selectors alias their numeric scalar spelling. */
   if (reg.kind == LCO_INDEX_FIXED && reg.reg_class != LCO_REG_VGPR)
      reg.reg_class = LCO_REG_SGPR;
   return lco_index_value_slot(reg, temps);
}

static unsigned
conflicting_domains(uint8_t pending, unsigned kind)
{
   unsigned domains = pending & 0xf;
   if (kind & LCO_MEM_WRITE)
      domains |= pending >> 4;
   return domains;
}

static uint8_t
issued_access(unsigned domain, unsigned kind)
{
   unsigned reads = kind & LCO_MEM_READ ? domain : 0;
   unsigned writes = kind & LCO_MEM_WRITE ? domain : 0;
   return (reads << 4) | writes;
}

static bool
verify_memory_slot(uint8_t *pending, unsigned kind, unsigned domain, const char *name,
                   const char *space, size_t b, size_t i, char *error, size_t error_size)
{
   unsigned conflict = conflicting_domains(*pending, kind);
   if (conflict) {
      if (error && error_size) {
         char classes[48];
         lco_hazard_domain_name(classes, sizeof(classes), conflict);
         snprintf(error, error_size, "A5 hazard: %s at block %zu instr %zu before outstanding "
                  "%s %s drained (%s)", name, b, i, space, *pending & 0xf ? "write" : "read", classes);
      }
      return false;
   }
   *pending |= issued_access(domain, kind);
   return true;
}

static bool
verify_memory(const struct lco_instr *instr, unsigned lds_shift, unsigned domain, uint8_t *pending,
              size_t b, size_t i, char *error, size_t error_size)
{
   const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
   if (info->wait_class == LCO_WAIT_SIO_EMIT)
      return verify_memory_slot(&pending[STAGE_IO], LCO_MEM_WRITE, domain, info->name,
                                "stage I/O", b, i, error, error_size);
   if (!info->mem_kind || lco_instr_reads_private_record(instr))
      return true;
   if (info->mem_space != LCO_MEM_SPACE_LDS &&
       !verify_memory_slot(&pending[DEVICE_MEMORY], info->mem_kind, domain, info->name,
                           "memory", b, i, error, error_size))
      return false;
   if (info->mem_space == LCO_MEM_SPACE_LDS || info->aliases_shared) {
      const uint64_t regions = info->aliases_shared ? UINT64_MAX : lco_lds_regions(instr, lds_shift);
      const unsigned bytes = !info->aliases_shared && instr->lds_byte_mask
                                ? instr->lds_byte_mask : UINT16_MAX;
      uint8_t pending_regions = 0, pending_bytes = 0;
      for (uint64_t r = regions; r;)
         pending_regions |= pending[FIRST_LDS_REGION + u_bit_scan64(&r)];
      for (unsigned m = bytes; m;)
         pending_bytes |= pending[FIRST_LDS_BYTE + u_bit_scan(&m)];
      uint8_t overlap = pending_regions & pending_bytes;
      if (!verify_memory_slot(&overlap, info->mem_kind, domain, info->name,
                              "shared memory", b, i, error, error_size))
         return false;
      const uint8_t issued = issued_access(domain, info->mem_kind);
      for (uint64_t r = regions; r;)
         pending[FIRST_LDS_REGION + u_bit_scan64(&r)] |= issued;
      for (unsigned m = bytes; m;)
         pending[FIRST_LDS_BYTE + u_bit_scan(&m)] |= issued;
   }
   return true;
}

static bool
lco_hazard_run_block(const struct lco_program *program, size_t b,
                     const unsigned *tracked, size_t count, uint8_t *pending,
                     char *error, size_t error_size)
{
   const unsigned lds_shift = lco_lds_region_shift(program->shared_size);
   const struct lco_block *block = program->blocks[b];
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const struct lco_instr *instr = block->instructions[i];
      const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
      if (instr->opcode == LCO_OPCODE_CHECK) {
         const uint8_t domain = lco_effective_check_domain(instr->check_domain);
         if (domain == 0xf)
            memset(pending, 0, count);
         else
            for (size_t j = 0; j < count; ++j)
               pending[j] &= ~(domain | (domain << 4));
         continue;
      }

      unsigned domain = 0;
      if (info->wait_class) {
         domain = lco_check_class_for_format(info->format);
         if (!domain)
            domain = 0xf;
      }
      if (!pending[OUTSTANDING] && !domain)
         continue;
      if ((instr->is_memory_fence || instr->opcode == LCO_OPCODE_BARRIER ||
           instr->opcode == LCO_OPCODE_EXIT) && pending[OUTSTANDING]) {
         if (error && error_size) {
            char classes[48];
            lco_hazard_domain_name(classes, sizeof(classes), pending[OUTSTANDING]);
            snprintf(error, error_size, "A5 hazard: %s at block %zu instr %zu before %s drained",
                     instr->is_memory_fence ? "memory fence" : info->name,
                     b, i, classes);
         }
         return false;
      }
      if (!verify_memory(instr, lds_shift, domain, pending, b, i, error, error_size))
         return false;

      struct register_accesses access;
      register_accesses(instr, &access);
      /* Check against the incoming state before issuing any part of this
       * instruction. An atomic can read and write the same physical word. */
      for (unsigned a = 0; a < access.count; ++a) {
         struct lco_index reg = access.items[a].first;
         bool read = a < access.reads;
         for (unsigned w = 0; w < access.items[a].width; ++w, ++reg.value) {
            int slot = register_slot(reg, program->next_temp);
            if (slot < 0 || !tracked[slot])
               continue;
            unsigned conflict = conflicting_domains(pending[tracked[slot]], read ? LCO_MEM_READ : LCO_MEM_WRITE);
            if (!conflict)
               continue;
            if (error && error_size) {
               char name[16], classes[48];
               lco_hazard_name(name, sizeof(name), reg);
               lco_hazard_domain_name(classes, sizeof(classes), conflict);
               snprintf(error, error_size, "A5 hazard: %s at block %zu instr %zu %s %s before its %s wait",
                        info->name, b, i, read ? "reads" : "overwrites pending", name, classes);
            }
            return false;
         }
      }
      if (!domain)
         continue;
      pending[OUTSTANDING] |= domain;
      for (unsigned a = 0; a < access.count; ++a) {
         struct lco_index reg = access.items[a].first;
         uint8_t issued = issued_access(domain, a < access.reads ? LCO_MEM_READ : LCO_MEM_WRITE);
         for (unsigned w = 0; w < access.items[a].width; ++w, ++reg.value) {
            int slot = register_slot(reg, program->next_temp);
            if (slot >= 0)
               pending[tracked[slot]] |= issued;
         }
      }
   }
   return true;
}

bool
lco_verify_hazard_waits(struct lco_program *program, char *error,
                        size_t error_size)
{
   if (!program || !program->block_count)
      return true;

   /* Only registers participating in asynchronous work need a state byte. */
   unsigned *tracked = NULL;
   size_t count = FIRST_REGISTER;
   const size_t blocks = program->block_count;
   for (size_t b = 0; b < blocks; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (instr->opcode == LCO_OPCODE_CHECK && instr->gate.kind != LCO_INDEX_UNDEF) {
            if (error && error_size)
               snprintf(error, error_size, "check at block %zu instr %zu cannot have a gate", b, i);
            free(tracked);
            return false;
         }
         if (lco_opcode_infos[instr->opcode].wait_class == LCO_WAIT_NONE)
            continue;
         if (!tracked) {
            tracked = calloc(lco_program_value_slots(program), sizeof(*tracked));
            if (!tracked) {
               program->failure = LCO_FAILURE_OUT_OF_MEMORY;
               if (error && error_size)
                  snprintf(error, error_size, "out of memory verifying hazard waits");
               return false;
            }
         }
         struct register_accesses access;
         register_accesses(instr, &access);
         for (unsigned a = 0; a < access.count; ++a) {
            struct lco_index reg = access.items[a].first;
            for (unsigned w = 0; w < access.items[a].width; ++w, ++reg.value) {
               int slot = register_slot(reg, program->next_temp);
               if (slot >= 0 && !tracked[slot])
                  tracked[slot] = count++;
            }
         }
      }
   }
   if (!tracked)
      return true;

   uint8_t *pending = malloc(count);
   uint8_t *entry = calloc(blocks, count);
   uint32_t *work = calloc(blocks, sizeof(*work));
   bool *queued = calloc(blocks, sizeof(*queued));
   struct lco_cfg cfg = {0};
   bool valid = false;
   if (!pending || !entry || !work || !queued || !lco_cfg_build(program, &cfg)) {
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      if (error && error_size)
         snprintf(error, error_size, "out of memory verifying hazard waits");
      goto finish;
   }
   if (!cfg.resolvable) {
      if (error && error_size)
         snprintf(error, error_size, "unresolvable CFG verifying hazard waits");
      goto finish;
   }

   /* Start every block once for local checks. Propagate along reachable edges.
    * Every subsequent visit adds a domain bit to some entry. A producer or a
    * kill affects the outgoing state only, so the worklist is monotone. */
   size_t todo = blocks;
   for (size_t b = 0; b < blocks; ++b) {
      work[blocks - 1 - b] = b;
      queued[b] = true;
   }
   while (todo) {
      const uint32_t b = work[--todo];
      queued[b] = false;
      memcpy(pending, entry + b * count, count);
      if (!lco_hazard_run_block(program, b, tracked, count, pending, error, error_size))
         goto finish;
      if (!cfg.reachable[b])
         continue;
      for (unsigned e = 0; e < 2; ++e) {
         const uint32_t succ = cfg.succ[e][b];
         if (succ == UINT32_MAX)
            continue;
         uint8_t *next = entry + succ * count;
         bool changed = false;
         for (size_t j = 0; j < count; ++j) {
            if (pending[j] & ~next[j]) {
               next[j] |= pending[j];
               changed = true;
            }
         }
         if (changed && !queued[succ]) {
            work[todo++] = succ;
            queued[succ] = true;
         }
      }
   }
   valid = true;

finish:
   lco_cfg_finish(&cfg);
   free(queued);
   free(work);
   free(entry);
   free(pending);
   free(tracked);
   return valid;
}
