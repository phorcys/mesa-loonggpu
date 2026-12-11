/* Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */
#include "lco_exec_verify.h"
#include "lco_effects.h"
#include "lco_stats.h"

#include <stdlib.h>
#include <string.h>
#include "lco_alloc_override.h"

/* Search backwards for one enabled source lane that has never been written.
 * Each write to its VGPR requires the gate bit to be clear to continue the
 * search. Substitution at scalar writes interprets the bits at that program
 * point, so a loop-carried register need not mean the same thing on the next
 * iteration. Repeated states are a fixed point, not an unwind limit. */
struct lane_path {
   uint32_t block;
   size_t before;
   size_t next_in_block;
   uint32_t lanes; /* possible indices of the witness lane */
   bool skips_phi_write; /* Pending until the incoming edge marker. */
   bool dropped_literal;
   uint8_t count;
   uint64_t literals[16]; /* sorted (storage key, required bit) */
};

struct lane_search {
   const struct lco_program *program;
   struct lco_cfg cfg;
   struct lane_path *paths;
   size_t count, capacity;
   struct { bool has_phi; size_t marker_end, path_head, path_search; } *blocks;
   size_t search_id, state_limit;
   bool dropped_literal;
   bool whole_quad_writes;
   enum lco_failure_reason failure;
};

static uint64_t
word_key(struct lco_index operand)
{
   /* Fixed mask and scalar names alias the same hardware word. */
   unsigned predicate = lco_fixed_predicate_bit(operand);
   if (predicate)
      operand = lco_predicate(u_bit_scan(&predicate));
   enum lco_reg_class cls = lco_storage_class(operand);
   return (((uint64_t)operand.kind << 40) | ((uint64_t)cls << 32) | operand.value) << 2;
}

static void
require_literal(struct lane_path *p, uint64_t key, bool bit)
{
   bool quad = key & 2;
   /* A set lane implies a nonempty quad. */
   for (unsigned j = 0; j < p->count; ++j)
      if ((p->literals[j] >> 2) == (key >> 2) &&
          ((quad && !bit && (p->literals[j] & 3) == 1) ||
           (!quad && bit && (p->literals[j] & 3) == 2)))
         p->lanes = 0;
   unsigned i = 0;
   while (i < p->count && (p->literals[i] | 1) < key)
      ++i;
   if (i < p->count && (p->literals[i] & ~UINT64_C(1)) == key) {
      if ((p->literals[i] & 1) != bit)
         p->lanes = 0;
   } else if (p->count < ARRAY_SIZE(p->literals)) {
      memmove(p->literals + i + 1, p->literals + i, (p->count - i) * sizeof(key));
      p->literals[i] = key | bit;
      ++p->count;
   } else {
      p->dropped_literal = true;
   }
   /* Dropping a requirement at capacity widens the search. It can cause an
    * unproved read, never a successful proof from a missing constraint. */
}

static void
require_word(struct lane_path *p, struct lco_index word, bool bit, bool quad)
{
   if (word.modifiers)
      return;
   if (word.kind == LCO_INDEX_CONSTANT) {
      uint32_t mask = word.value;
      if (quad) {
         uint32_t low = (mask | (mask >> 1) | (mask >> 2) | (mask >> 3)) & 0x11111111u;
         mask = low * 15;
      }
      p->lanes &= bit ? mask : ~mask;
      return;
   }
   if (word.kind != LCO_INDEX_FIXED && word.kind != LCO_INDEX_TEMP)
      return;
   if (word.reg_class == LCO_REG_SCC || word.reg_class == LCO_REG_VGPR)
      return;
   uint64_t key = word_key(word) | (quad ? 2 : 0);
   require_literal(p, key, bit);
}

static void
require_bit(struct lane_path *p, struct lco_index word, bool bit)
{
   require_word(p, word, bit, false);
}

static int
take_bit(struct lane_path *p, struct lco_index word, bool quad)
{
   uint64_t key = word_key(word) | (quad ? 2 : 0);
   for (unsigned i = 0; i < p->count; ++i) {
      if ((p->literals[i] & ~UINT64_C(1)) != key)
         continue;
      int bit = p->literals[i] & 1;
      --p->count;
      memmove(p->literals + i, p->literals + i + 1, (p->count - i) * sizeof(key));
      return bit;
   }
   return -1;
}

static void
enqueue(struct lane_search *s, const struct lane_path *path)
{
   if (!path->lanes || s->failure)
      return;
   size_t b = path->block;
   if (s->blocks[b].path_search != s->search_id) {
      s->blocks[b].path_search = s->search_id;
      s->blocks[b].path_head = 0;
   }
   for (size_t i = s->blocks[b].path_head; i; i = s->paths[i - 1].next_in_block) {
      const struct lane_path *old = &s->paths[i - 1];
      if (old->before != path->before ||
          old->skips_phi_write != path->skips_phi_write ||
          old->count > path->count || (path->lanes & ~old->lanes))
         continue;
      /* A weaker conjunction already explores every witness in this one. */
      unsigned matched = 0;
      for (unsigned j = 0; j < path->count && matched < old->count; ++j)
         matched += path->literals[j] == old->literals[matched];
      if (matched == old->count)
         return;
   }
   if (s->count == s->capacity) {
      if (s->capacity >= s->state_limit) {
         s->failure = LCO_FAILURE_ATTEMPT_LIMIT;
         return;
      }
      size_t cap = MIN2(s->state_limit, MAX2(16, s->capacity * 2));
      void *paths = realloc(s->paths, cap * sizeof(*s->paths));
      if (!paths) {
         s->failure = LCO_FAILURE_OUT_OF_MEMORY;
         return;
      }
      s->paths = paths;
      s->capacity = cap;
   }
   s->paths[s->count] = *path;
   s->paths[s->count].next_in_block = s->blocks[b].path_head;
   s->blocks[b].path_head = ++s->count;
}

static struct lco_index
write_gate(const struct lco_instr *instr)
{
   return instr->gate.kind == LCO_INDEX_UNDEF ? lco_predicate(0) : instr->gate;
}

/* Follow a gate to its last definition along a unique predecessor chain. */
static const struct lco_instr *
quad_definition(const struct lane_search *s, uint32_t *b, size_t *before, struct lco_index gate)
{
   if (gate.kind != LCO_INDEX_TEMP || gate.modifiers)
      return NULL;
   for (size_t n = 0; n < s->cfg.block_count; ++n) {
      const struct lco_block *block = s->program->blocks[*b];
      while (*before) {
         const struct lco_instr *ins = block->instructions[--*before];
         for (unsigned d = 0; d < lco_instr_write_count(ins); ++d) {
            if (word_key(lco_instr_write_operand(ins, d)) == word_key(gate))
               return ins->opcode == LCO_OPCODE_S_WQM_B32 ? ins : NULL;
         }
      }
      if (!*b || s->cfg.pred_start[*b + 1] - s->cfg.pred_start[*b] != 1)
         break;
      *b = s->cfg.preds[s->cfg.pred_start[*b]];
      *before = s->program->blocks[*b]->instruction_count;
   }
   return NULL;
}

static bool
compare_writes_enabled_lanes(const struct lco_instr *instr)
{
   enum lco_format format = lco_opcode_infos[instr->opcode].format;
   return format == LCO_FORMAT_VOP2_COMPARE || format == LCO_FORMAT_VOP_IMM_COMPARE ||
          format == LCO_FORMAT_VOP2_WIDE_COMPARE;
}

/* Q(0) is empty and Q(x) is unchanged by idempotent bitwise operations. */
static bool
substitute_identical_inputs(struct lane_path *path, const struct lco_instr *instr,
                            bool bit, bool quad)
{
   struct lco_index a = instr->srcs[0], b = instr->srcs[1];
   /* Identical unmodified inputs denote the same bit at this instruction,
    * including when the destination overwrites the input. */
   if (!a.modifiers && !b.modifiers && a.kind == b.kind && a.value == b.value &&
       a.reg_class == b.reg_class && (a.kind == LCO_INDEX_TEMP || a.kind == LCO_INDEX_FIXED)) {
      switch (instr->opcode) {
      case LCO_OPCODE_S_XOR_B32:
      case LCO_OPCODE_S_ANDN2_B32:
         if (bit)
            path->lanes = 0;
         return true;
      case LCO_OPCODE_S_AND_B32:
      case LCO_OPCODE_S_OR_B32:
         require_word(path, a, bit, quad);
         return true;
      default:
         break;
      }
   }
   return false;
}

/* The counterexample must satisfy the requested result bit. Both arms of a
 * disjunction continue before this instruction. Other computations produce a
 * fresh unconstrained bit on each dynamic execution. */
static void
substitute(struct lane_search *s, struct lane_path *path, const struct lco_instr *instr,
           bool bit)
{
   struct lco_index a = instr->srcs[0], b = instr->srcs[1];
   if (substitute_identical_inputs(path, instr, bit, false))
      return;
   bool invert_b = false;
   switch (instr->opcode) {
   case LCO_OPCODE_S_MOV_B32:
   case LCO_OPCODE_S_MOV_IMM_B32:
      require_bit(path, a, bit);
      return;
   case LCO_OPCODE_S_WQM_B32:
      require_word(path, a, bit, true);
      return;
   case LCO_OPCODE_S_ANDN2_B32:
   case LCO_OPCODE_S_ANDN2_IMM_B32:
      invert_b = true;
      /* fall through */
   case LCO_OPCODE_S_AND_B32:
   case LCO_OPCODE_S_AND_IMM_B32:
   case LCO_OPCODE_S_OR_B32:
   case LCO_OPCODE_S_OR_IMM_B32: {
      bool is_and = instr->opcode != LCO_OPCODE_S_OR_B32 && instr->opcode != LCO_OPCODE_S_OR_IMM_B32;
      if (bit == is_and) {
         require_bit(path, a, bit);
      } else {
         struct lane_path alternative = *path;
         require_bit(&alternative, a, bit);
         enqueue(s, &alternative);
      }
      require_bit(path, b, bit ^ invert_b);
      return;
   }
   case LCO_OPCODE_S_XOR_B32:
   case LCO_OPCODE_S_XOR_IMM_B32: {
      struct lane_path alternative = *path;
      require_bit(&alternative, a, true);
      require_bit(&alternative, b, !bit);
      enqueue(s, &alternative);
      require_bit(path, a, false);
      require_bit(path, b, bit);
      return;
   }
   default: {
      if (bit && compare_writes_enabled_lanes(instr))
         require_bit(path, write_gate(instr), true);
   }
   }
}

/* A quad requirement is an existential over four lanes. Intersection may
 * be empty even when both source quads are nonempty. Use only implications
 * that hold for all four-bit configurations. */
static void
substitute_quad(struct lane_path *path, const struct lco_instr *instr, bool bit)
{
   if (substitute_identical_inputs(path, instr, bit, true))
      return;
   switch (instr->opcode) {
   case LCO_OPCODE_S_MOV_B32:
   case LCO_OPCODE_S_MOV_IMM_B32:
   case LCO_OPCODE_S_WQM_B32:
      require_word(path, instr->srcs[0], bit, true);
      break;
   case LCO_OPCODE_S_AND_B32:
   case LCO_OPCODE_S_AND_IMM_B32:
      if (bit)
         require_word(path, instr->srcs[1], true, true);
      /* fall through */
   case LCO_OPCODE_S_ANDN2_B32:
   case LCO_OPCODE_S_ANDN2_IMM_B32:
      if (bit)
         require_word(path, instr->srcs[0], true, true);
      break;
   case LCO_OPCODE_S_OR_B32:
   case LCO_OPCODE_S_OR_IMM_B32:
      if (!bit) {
         require_word(path, instr->srcs[0], false, true);
         require_word(path, instr->srcs[1], false, true);
      }
      break;
   default:
      if (bit && compare_writes_enabled_lanes(instr))
         require_word(path, write_gate(instr), true, true);
      break;
   }
}

static void
rewind_instr(struct lane_search *s, struct lane_path *path, const struct lco_instr *instr,
             uint32_t temp)
{
   int required[LCO_MAX_DEFS + 1], quad[LCO_MAX_DEFS + 1];
   bool writes_data = false;
   unsigned count = lco_instr_write_count(instr);
   for (unsigned d = 0; d < count; ++d) {
      struct lco_index def = lco_instr_write_operand(instr, d);
      writes_data |= def.kind == LCO_INDEX_TEMP && def.reg_class == LCO_REG_VGPR && def.value == temp;
      required[d] = take_bit(path, def, false);
      quad[d] = take_bit(path, def, true);
      if (quad[d] == 0)
         required[d] = 0;
   }
   /* Read all postconditions before reintroducing sources of a parallel
    * copy or a tied operand. Only bitwise single-result opcodes fork here. */
   /* Single-lane transfers and indexed scatters need destination indices to
    * prove a write. Earlier writes still supply their preserved lanes. */
   if (writes_data && instr->opcode != LCO_OPCODE_V_S2V_B32 &&
       instr->opcode != LCO_OPCODE_V_PERM_SM_B32) {
      size_t before = path->before;
      uint32_t b = path->block;
      if (!s->whole_quad_writes ||
          quad_definition(s, &b, &before, write_gate(instr)))
         require_bit(path, write_gate(instr), false);
   }
   for (unsigned d = 0; d < count; ++d) {
      if (quad[d] >= 0) {
         if (lco_opcode_infos[instr->opcode].is_value_copy && d < instr->num_srcs)
            require_word(path, instr->srcs[d], quad[d], true);
         else if (count == 1)
            substitute_quad(path, instr, quad[d]);
      }
      if (required[d] < 0)
         continue;
      if (lco_opcode_infos[instr->opcode].is_value_copy && d < instr->num_srcs)
         require_bit(path, instr->srcs[d], required[d]);
      else if (count == 1)
         substitute(s, path, instr, required[d]);
   }
}

/* Phi assignments are simultaneous on the incoming edge. Remove all
 * post-join literals for phi results before introducing predecessor words.
 * A vector phi writes only lanes enabled at the predecessor exit. */
static void
rewind_phis(struct lane_search *s, struct lane_path *path, const struct lco_block *block,
            const struct lco_block *pred, unsigned argument, uint32_t temp)
{
   const struct lane_path after = *path;
   path->count = 0;
   for (unsigned j = 0; j < after.count; ++j) {
      uint64_t literal = after.literals[j];
      bool bound = false;
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *phi = block->instructions[i];
         if (lco_opcode_infos[phi->opcode].is_phi &&
             word_key(phi->defs[0]) == (literal & ~UINT64_C(3))) {
            require_word(path, lco_phi_input(phi, pred, argument), literal & 1, literal & 2);
            bound = true;
            break;
         }
      }
      if (!bound)
         require_literal(path, literal & ~UINT64_C(1), literal & 1);
   }
   if (s->whole_quad_writes)
      return;
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const struct lco_instr *phi = block->instructions[i];
      if (lco_opcode_infos[phi->opcode].is_phi &&
          phi->defs[0].kind == LCO_INDEX_TEMP && phi->defs[0].reg_class == LCO_REG_VGPR &&
          phi->defs[0].value == temp) {
         struct lco_index src = lco_phi_input(phi, pred, argument);
         if (src.kind != LCO_INDEX_TEMP || src.reg_class != LCO_REG_VGPR || src.value != temp) {
            if (s->blocks[pred->index].marker_end) {
               path->skips_phi_write = true;
               continue;
            }
            require_bit(path, pred->exit_gate.kind == LCO_INDEX_UNDEF ?
                        lco_predicate(0) : pred->exit_gate, false);
         }
      }
   }
}

static void
enter_predecessor(struct lane_search *s, struct lane_path *path, uint32_t join,
                  uint32_t pred, size_t argument)
{
   const struct lco_block *previous = s->program->blocks[pred];
   path->block = pred;
   path->before = previous->instruction_count;
   if (!path->before)
      return;
   const struct lco_instr *branch = previous->instructions[path->before - 1];
   unsigned arm = s->cfg.succ[0][pred] == join && s->cfg.argument[pred][0] == argument ? 0 : 1;
   if ((arm == 0 && branch->opcode == LCO_OPCODE_CZB) ||
       (arm == 1 && branch->opcode == LCO_OPCODE_CB))
      require_word(path, branch->srcs[0], false, true);
}

static bool
covered(struct lane_search *s, struct lane_path start, uint32_t temp)
{
   s->count = 0;
   ++s->search_id;
   enqueue(s, &start);
   for (size_t next = 0; next < s->count && !s->failure; ++next) {
      struct lane_path path = s->paths[next];
      const struct lco_block *block = s->program->blocks[path.block];
      while (path.lanes && path.before) {
         const struct lco_instr *instr = block->instructions[--path.before];
         if (path.skips_phi_write && instr->opcode == LCO_OPCODE_P_PHI_GATE) {
            require_bit(&path, write_gate(instr), false);
            path.skips_phi_write = false;
         }
         if (!lco_opcode_infos[instr->opcode].is_phi)
            rewind_instr(s, &path, instr, temp);
      }
      if (!path.lanes)
         continue;
      if (!path.block) {
         s->dropped_literal = path.dropped_literal;
         return false;
      }
      for (size_t e = s->cfg.pred_start[path.block]; e < s->cfg.pred_start[path.block + 1]; ++e) {
         uint32_t pred = s->cfg.preds[e];
         if (!s->cfg.reachable[pred])
            continue;
         const struct lco_block *previous = s->program->blocks[pred];
         struct lane_path incoming = path;
         size_t argument = e - s->cfg.pred_start[path.block];
         if (s->blocks[path.block].has_phi)
            rewind_phis(s, &incoming, block, previous, argument, temp);
         enter_predecessor(s, &incoming, path.block, pred, argument);
         enqueue(s, &incoming);
      }
   }
   return !s->failure;
}

/* If each exact member of a WQM read already has a whole-quad write,
 * every helper lane read with it is covered by that same dynamic write.
 * Ignore partial writes when proving this sufficient condition. */
static bool
covered_quad(struct lane_search *s, const struct lco_block *block, size_t before,
             struct lco_index gate, uint32_t temp)
{
   uint32_t b = block->index;
   const struct lco_instr *expand = quad_definition(s, &b, &before, gate);
   if (!expand || s->failure)
      return false;
   struct lane_path use = {.block = b, .before = before, .lanes = UINT32_MAX};
   require_bit(&use, expand->srcs[0], true);
   s->whole_quad_writes = true;
   bool ok = covered(s, use, temp);
   s->whole_quad_writes = false;
   return ok;
}

/* Replay a full entry wave along unconditional edges. Unknown gates can
 * only enlarge the set of written lanes or shrink the set of read lanes. */
static uint32_t
entry_mask(const struct lane_search *s, uint32_t b, size_t before, struct lco_index gate, bool writing)
{
   if (gate.modifiers)
      return writing ? UINT32_MAX : 0;
   if (gate.kind == LCO_INDEX_CONSTANT)
      return gate.value;
   for (size_t n = 0; n < s->cfg.block_count; ++n) {
      const struct lco_block *block = s->program->blocks[b];
      while (before) {
         const struct lco_instr *ins = block->instructions[--before];
         for (unsigned d = 0; d < lco_instr_write_count(ins); ++d) {
            if (word_key(lco_instr_write_operand(ins, d)) != word_key(gate))
               continue;
            if (ins->opcode == LCO_OPCODE_S_MOV_IMM_B32 &&
                ins->srcs[0].kind == LCO_INDEX_CONSTANT && !ins->srcs[0].modifiers)
               return ins->srcs[0].value;
            return writing ? UINT32_MAX : 0;
         }
      }
      if (!b) {
         if (word_key(gate) == word_key(lco_predicate(0)))
            return UINT32_MAX;
         break;
      }
      if (s->cfg.pred_start[b + 1] - s->cfg.pred_start[b] != 1)
         break;
      b = s->cfg.preds[s->cfg.pred_start[b]];
      before = s->program->blocks[b]->instruction_count;
   }
   return writing ? UINT32_MAX : 0;
}

static uint32_t
unwritten_entry_lanes(const struct lane_search *s, uint32_t b, size_t at, uint32_t temp)
{
   const struct lco_instr *use = s->program->blocks[b]->instructions[at];
   if (use->opcode != LCO_OPCODE_V_MOV_B32)
      return 0;
   uint32_t lanes = entry_mask(s, b, at, write_gate(use), false);
   for (size_t n = 0; lanes && n < s->cfg.block_count; ++n) {
      const struct lco_block *block = s->program->blocks[b];
      while (at) {
         const struct lco_instr *ins = block->instructions[--at];
         if (lco_opcode_infos[ins->opcode].is_terminator &&
             !(ins->opcode == LCO_OPCODE_B && at + 1 == block->instruction_count && n > 0))
            return 0;
         for (unsigned d = 0; d < lco_instr_write_count(ins); ++d) {
            struct lco_index dst = lco_instr_write_operand(ins, d);
            if (dst.kind != LCO_INDEX_TEMP || dst.reg_class != LCO_REG_VGPR || dst.value != temp)
               continue;
            if (ins->opcode != LCO_OPCODE_V_MOV_B32 && ins->opcode != LCO_OPCODE_V_MOV_IMM_B32)
               return 0;
            lanes &= ~entry_mask(s, b, at, write_gate(ins), true);
         }
      }
      if (!b)
         return lanes;
      if (s->cfg.pred_start[b + 1] - s->cfg.pred_start[b] != 1)
         break;
      b = s->cfg.preds[s->cfg.pred_start[b]];
      if (s->cfg.succ[1][b] != UINT32_MAX)
         break;
      at = s->program->blocks[b]->instruction_count;
   }
   return 0;
}

enum lco_failure_reason
lco_verify_lane_coverage(const struct lco_program *program, char *error, size_t error_size)
{
   struct lane_search search = {.program = program};
   bool oom = false;
   bool witness_found = false, literal_limit = false;
   if (!lco_cfg_build_checked(program, &search.cfg, &oom, error, error_size)) {
      search.failure = oom ? LCO_FAILURE_OUT_OF_MEMORY : LCO_FAILURE_INVALID_IR;
      goto done;
   }
   /* Large CFGs can need several states per block even with small lane
    * masks. Bound the search per use and compare states within each block. */
   search.state_limit = CLAMP(program->block_count, 128, 2048) * 32;

   search.blocks = calloc(program->block_count, sizeof(*search.blocks));
   if (!search.blocks) {
      if (error && error_size)
         snprintf(error, error_size, "lane coverage: out of memory indexing phi blocks");
      search.failure = LCO_FAILURE_OUT_OF_MEMORY;
   }
   for (size_t b = 0; b < program->block_count && !search.failure; ++b) {
      const struct lco_block *block = program->blocks[b];
      size_t edges = search.cfg.pred_start[b + 1] - search.cfg.pred_start[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *phi = block->instructions[i];
         if (phi->opcode == LCO_OPCODE_P_PHI_GATE)
            search.blocks[b].marker_end = i + 1;
         if (!lco_opcode_infos[phi->opcode].is_phi)
            continue;
         search.blocks[b].has_phi = true;
         if (!lco_phi_has_inputs(phi, edges)) {
            if (error && error_size)
               snprintf(error, error_size, "lane coverage: malformed phi at bb%zu instruction %zu", b, i);
            search.failure = LCO_FAILURE_INVALID_IR;
            break;
         }
      }
   }

   for (size_t b = 0; b < program->block_count && !search.failure; ++b) {
      if (!search.cfg.reachable[b])
         continue;
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count && !search.failure; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (program->exec_ssa_sealed && lco_instr_accepts_gate(instr) && instr->gate.kind == LCO_INDEX_UNDEF) {
            if (error && error_size)
               snprintf(error, error_size, "bb%zu instruction %zu (%s): missing gate after execution SSA sealing",
                        b, i, lco_opcode_infos[instr->opcode].name);
            search.failure = LCO_FAILURE_INVALID_IR;
            break;
         }
         for (unsigned k = 0; k < instr->num_srcs; ++k) {
            struct lco_index src = instr->srcs[k];
            if (src.kind != LCO_INDEX_TEMP || src.reg_class != LCO_REG_VGPR)
               continue;
            struct lane_path use = {.block = b, .before = i, .lanes = UINT32_MAX};
            struct lco_index gate = write_gate(instr);
            bool same_lanes = lco_instr_accepts_gate(instr) &&
                              lco_opcode_infos[instr->opcode].format != LCO_FORMAT_SM_PERM;
            /* For a subgroup shuffle every defined result reads data from a
             * participating lane. The address is read in the requesting lane.
             * Raw BPERM allows an address outside that set. */
            /* Compute quad operations have defined results only when their
             * source invocation participates. Fragment operations can also
             * read a helper lane supplied by whole-quad execution. */
            if (instr->opcode == LCO_OPCODE_SUBGROUP_SHUFFLE ||
                (instr->opcode == LCO_OPCODE_P_QUAD_PERM &&
                 program->stage == MESA_SHADER_COMPUTE) ||
                (instr->opcode == LCO_OPCODE_V_BPERM_SM_B32 && k == 1))
               require_bit(&use, gate, true);
            else if (lco_opcode_infos[instr->opcode].is_phi) {
               uint32_t pred = search.cfg.preds[search.cfg.pred_start[b] + k];
               if (!search.cfg.reachable[pred])
                  continue;
               const struct lco_block *previous = program->blocks[pred];
               struct lco_index edge_gate = previous->exit_gate;
               if (search.blocks[pred].marker_end) {
                  /* Transfer reads both its input and gate at the marker. */
                  use.block = pred;
                  use.before = search.blocks[pred].marker_end - 1;
                  edge_gate = previous->instructions[use.before]->gate;
               } else {
                  enter_predecessor(&search, &use, b, pred, k);
               }
               require_bit(&use, edge_gate.kind == LCO_INDEX_UNDEF ? lco_predicate(0) : edge_gate, true);
            } else if (instr->opcode == LCO_OPCODE_P_QUAD_PERM ||
                       (instr->opcode == LCO_OPCODE_P_QUAD_SUB && k == 0))
               require_word(&use, gate, true, true);
            else if (same_lanes && instr->opcode != LCO_OPCODE_V_S2V_B32)
               require_bit(&use, gate, true);
            if (instr->opcode == LCO_OPCODE_V_SELECT_B32 && k < 2)
               require_bit(&use, instr->srcs[2], k == 0);
            if (!covered(&search, use, src.value) &&
                !(same_lanes && !lco_opcode_infos[instr->opcode].is_phi &&
                  instr->opcode != LCO_OPCODE_V_S2V_B32 &&
                  covered_quad(&search, block, i, gate, src.value))) {
               const char *reason = "cannot prove a write on every enabled lane";
               char witness[96];
               if (search.failure == LCO_FAILURE_ATTEMPT_LIMIT) {
                  snprintf(witness, sizeof(witness), "%zu search states exhausted",
                           search.state_limit);
                  reason = witness;
               } else if (search.failure == LCO_FAILURE_OUT_OF_MEMORY)
                  reason = "out of memory growing lane search";
               if (!search.failure) {
                  uint32_t lanes = unwritten_entry_lanes(&search, b, i, src.value);
                  if (lanes) {
                     snprintf(witness, sizeof(witness), "entry replay: lane %u reads before its first write",
                              u_bit_scan(&lanes));
                     reason = witness;
                     witness_found = true;
                     search.failure = LCO_FAILURE_INVALID_IR;
                  } else if (search.dropped_literal) {
                     literal_limit = true;
                     reason = "16 lane literals exhausted on a possible uncovered path";
                     search.failure = LCO_FAILURE_ATTEMPT_LIMIT;
                  } else {
                     search.failure = LCO_FAILURE_LANE_COVERAGE_UNPROVEN;
                  }
               }
               if (error && error_size)
                  snprintf(error, error_size, "lane coverage: bb%zu instruction %zu (%s) source %u t%u: %s",
                           b, i, lco_opcode_infos[instr->opcode].name, k, src.value, reason);
               break;
            }
         }
      }
   }

done:
   if (program && program->stats) {
      struct lco_compile_stats *stats = program->stats;
      switch (search.failure) {
      case LCO_FAILURE_NONE: ++stats->lane_coverage.passed; break;
      case LCO_FAILURE_OUT_OF_MEMORY: ++stats->lane_coverage.oom; break;
      case LCO_FAILURE_ATTEMPT_LIMIT:
         if (literal_limit)
            ++stats->lane_coverage.literal_limit;
         else
            ++stats->lane_coverage.state_limit;
         break;
      case LCO_FAILURE_LANE_COVERAGE_UNPROVEN: ++stats->lane_coverage.unproven; break;
      default:
         if (witness_found)
            ++stats->lane_coverage.witness;
         else
            ++stats->lane_coverage.invalid_ir;
         break;
      }
   }
   free(search.blocks);
   free(search.paths);
   lco_cfg_finish(&search.cfg);
   return search.failure;
}
