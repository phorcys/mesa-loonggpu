/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_ir.h"
#include "lco_debug.h"
#include "lco_effects.h"

#include "lg200_isa.h"

static const char *
lco_print_reg_prefix(enum lco_reg_class reg_class)
{
   switch (reg_class) {
   case LCO_REG_SGPR: return "s";
   case LCO_REG_VGPR: return "v";
   case LCO_REG_LANE_MASK: return "p";
   case LCO_REG_SCC: return "scc";
   default: return "?";
   }
}

static void
lco_print_index(FILE *fp, struct lco_index index)
{
   const char *prefix = lco_print_reg_prefix(index.reg_class);

   if (index.modifiers & LCO_SRC_MOD_NEG)
      fputc('-', fp);
   if (index.modifiers & LCO_SRC_MOD_ABS)
      fputc('|', fp);

   switch (index.kind) {
   case LCO_INDEX_TEMP:
      fprintf(fp, "%%%u:%s", index.value, prefix);
      break;
   case LCO_INDEX_FIXED:
      fprintf(fp, "%s%u", prefix, index.value);
      break;
   case LCO_INDEX_CONSTANT:
      fprintf(fp, "0x%08x", index.value);
      break;
   default:
      fputs("undef", fp);
      break;
   }

   if (index.modifiers & LCO_SRC_MOD_ABS)
      fputc('|', fp);
}

void
lco_print_program(const struct lco_program *program, FILE *fp)
{
   if (!program || !fp)
      return;

   const bool trace_origins = lco_debug_enabled(LCO_DEBUG_DIVIF);
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      if (trace_origins && block->selection_origin)
         fprintf(fp, "; BB%u selected from NIR b%u\n", block->index, block->selection_origin - 1);
      fprintf(fp, "BB%u:\n", block->index);

      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         fputs("   ", fp);
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            if (d)
               fputs(", ", fp);
            lco_print_index(fp, instr->defs[d]);
         }
         if (instr->num_defs)
            fputs(" = ", fp);
         fputs((unsigned)instr->opcode < LCO_OPCODE_COUNT
                  ? lco_opcode_infos[instr->opcode].name
                  : "<invalid opcode>",
               fp);
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            fputs(s ? ", " : " ", fp);
            lco_print_index(fp, instr->srcs[s]);
         }
         if (instr->unnormalized_coords)
            fputs(", un", fp);
         if (instr->result_scale)
            fprintf(fp, " mod(%u)", instr->result_scale);
         if (instr->clamp_result)
            fputs(" clmp(1)", fp);
         if (instr->gate.kind == LCO_INDEX_TEMP) {
            fputs(", gate:", fp);
            lco_print_index(fp, instr->gate);
         } else if (lco_gate_selector(instr))
            fprintf(fp, ", pj2:p%u", lco_gate_selector(instr));
         if ((unsigned)instr->opcode < LCO_OPCODE_COUNT &&
             lco_opcode_infos[instr->opcode].format == LCO_FORMAT_GATHER)
            fprintf(fp, ", dmask:%04x", instr->dmask & 0xf);
         /* An unassigned domain is resolved during packing, including any
          * diagnostic override. Keep it distinct from an encoded zero. */
         if ((unsigned)instr->opcode < LCO_OPCODE_COUNT &&
             lco_opcode_infos[instr->opcode].format == LCO_FORMAT_CHECK) {
            if (instr->check_domain)
               fprintf(fp, ", wait:0x%x", instr->check_domain & 0xf);
            else
               fputs(", wait:default", fp);
         }
         /* Mark the instruction the after-RA validator treats as the entry
          * capture, so a dump shows why a program passed or failed the
          * entry-shape rules. */
         if (instr->is_coverage_phi)
            fputs(" [coverage-phi]", fp);
         if (instr->merge_form == LCO_MERGE_UPDATE)
            fputs(" [merge-update]", fp);
         if (instr->merge_form == LCO_MERGE_ARM)
            fputs(" [merge-arm]", fp);
         if (instr->merge_form == LCO_MERGE_SELECT)
            fputs(" [merge-select]", fp);
         if (instr->is_phi_transfer)
            fputs(" [phi-transfer]", fp);
         if (instr->is_gate_fill)
            fputs(" [gate-fill]", fp);
         if (lco_is_independent_edge_copy(instr))
            fputs(" [phi-copy]", fp);
         if (instr->is_memory_fence)
            fputs(" [memory fence]", fp);
         if (instr->is_entry_capture)
            fputs(" [entry-capture]", fp);
         fputc('\n', fp);
      }
   }
}

/* LCO_DUMP_PJ2: the selector every instruction will encode, one section per
 * block in final emission order because the mask model works per block.  A
 * format that cannot carry a selector prints "-" instead of p0. */
void
lco_dump_pj2(const struct lco_program *program, FILE *fp)
{
   if (!program || !fp)
      return;

   size_t total = 0;
   for (size_t b = 0; b < program->block_count; ++b)
      total += program->blocks[b]->instruction_count;
   fprintf(fp, "--- lco pj2 (%zu blocks, %zu instructions) ---\n",
           program->block_count, total);

   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      fprintf(fp, "BB%u:\n", block->index);
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const char *name = (unsigned)instr->opcode < LCO_OPCODE_COUNT
                               ? lco_opcode_infos[instr->opcode].name
                               : "<invalid opcode>";
         /* A format without the field cannot be gated at all; printing p0 for
          * it would suggest the instruction runs under the current mask, which
          * is exactly the assumption the mask model must not make. */
         struct lg200_instruction probe = {0};
         const bool gateable =
            (unsigned)instr->opcode < LCO_OPCODE_COUNT &&
            lco_opcode_infos[instr->opcode].machine_opcode !=
               LG200_OPCODE_INVALID &&
            lg200_insert_field(lco_opcode_infos[instr->opcode].machine_opcode,
                               LG200_FIELD_PJ2, 0, &probe);
         fprintf(fp, "  %4zu  %-32s pj2=", i, name);
         if (gateable)
            fprintf(fp, "p%u", lco_gate_selector(instr));
         else
            fputc('-', fp);
         if (lco_debug_enabled(LCO_DEBUG_DIVIF)) {
            /* Final physical words, including RD8 read/write and implicit
             * SCC. A scalar bitmap may be printed as either sN or pN. */
            fputs(" writes=", fp);
            for (unsigned d = 0; d < lco_instr_write_count(instr); ++d) {
               const struct lco_index dst = lco_instr_write_operand(instr, d);
               if (dst.reg_class == LCO_REG_LANE_MASK || dst.reg_class == LCO_REG_SGPR)
                  fprintf(fp, "%u,", dst.value);
            }
            if (lco_instr_defines_scc(instr))
               fputs("scc,", fp);
         }
         fputc('\n', fp);
      }
   }
}
