/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include "lco_stats.h"
#include "lco_alloc.h"
#include "lco_compile.h"
#include "lco_flags.h"
#include "lco_pack.h"
#include "lco_liveness.h"
#include "lco_wait_class.h"
#include "compiler/nir/nir_serialize.h"
#include "util/mesa-blake3.h"
#include "util/os_time.h"
#include <inttypes.h>

static void
count_transfers(struct lco_transfer_stats *counts, const struct lco_instr *instr)
{
   counts->vector_selects += instr->opcode == LCO_OPCODE_V_SELECT_B32;
   counts->entry_captures += instr->is_entry_capture;
   counts->gate_fill_moves += instr->is_gate_fill;
   if (instr->is_phi_transfer)
      counts->phi_transfer_words += instr->num_defs;
   /* A physical predicate copied into scalar storage, excluding the launch
    * capture. Scalar ALU definitions that compute a bitmap cost no move. */
   if (instr->opcode == LCO_OPCODE_S_MOV_B32 && !instr->is_entry_capture) {
      struct lco_index src = instr->srcs[0], dst = instr->defs[0];
      if (src.kind == LCO_INDEX_FIXED && (src.reg_class == LCO_REG_SGPR ||
          src.reg_class == LCO_REG_LANE_MASK) && src.value >= LCO_PREDICATE_BASE &&
          src.value < LCO_PREDICATE_END && lco_storage_class(dst) == LCO_REG_SGPR &&
          (dst.kind != LCO_INDEX_FIXED || dst.value < LCO_ABI_ORDINARY_SGPR_COUNT))
         ++counts->predicate_saves;
   }
}

static void
write_mask_stats(FILE *stream, const struct lco_transfer_stats *counts,
                 const struct lco_gate_stats *gates)
{
   fprintf(stream, ",\"vector_selects\":%zu,\"entry_captures\":%zu,\"phi_transfer_words\":%zu,"
                   "\"gate_fill_moves\":%zu,\"predicate_saves\":%zu",
           counts->vector_selects, counts->entry_captures, counts->phi_transfer_words,
           counts->gate_fill_moves, counts->predicate_saves);
   fprintf(stream, ",\"gate_values\":%u,\"gate_fills\":%u,\"gate_spills\":%u,\"mask_peak_live\":%u",
           gates->values, gates->fills, gates->spills, gates->peak_live);
}

void
lco_measure_packed_program(const struct lco_program *program,
                           struct lco_packed_stats *packed)
{
   *packed = (struct lco_packed_stats){.gates = program->gate_stats};
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      size_t last[4] = {0};
      uint8_t pending = 0;
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         count_transfers(&packed->transfers, instr);
         if (instr->is_spill_access) {
            if (instr->num_defs)
               ++packed->ir_spill_loads;
            else
               ++packed->ir_spill_stores;
         }
         if (info->format == LCO_FORMAT_CHECK) {
            ++packed->checks;
            const uint8_t domain = lco_effective_check_domain(instr->check_domain);
            if (domain >= ARRAY_SIZE(packed->checks_by_domain))
               continue;
            ++packed->checks_by_domain[domain];
            const uint8_t drain = pending & domain;
            u_foreach_bit(bit, drain) {
               packed->wait_gap_instructions += i - last[bit];
               ++packed->wait_gap_samples;
               packed->gap_instructions_by_class[bit] += i - last[bit];
               ++packed->gap_samples_by_class[bit];
            }
            pending &= ~drain;
         } else if (info->wait_class) {
            const uint8_t classes = lco_check_class_for_format(info->format);
            u_foreach_bit(bit, classes)
               last[bit] = i;
            pending |= classes;
         }
      }
   }
}

struct lco_attempt
lco_attempt_begin(struct lco_program *program)
{
   struct lco_attempt a = {0};
   if (program && program->stats) {
      struct lco_compile_stats *stats = program->stats;
      a.id = ++stats->next_id;
      a.parent = stats->parent;
      stats->parent = a.id;
      a.stage = program->stage;
      for (size_t b = 0; b < program->block_count; ++b)
         a.instructions += program->blocks[b]->instruction_count;
      a.started_ns = os_time_get_nano();
   }
   return a;
}

static void
write_ra_demand(FILE *stream, const struct lco_ra_demand *d)
{
   if (d->valid)
      fprintf(stream,
              ",\"ra_demand\":{\"class\":%u,\"required\":%u,\"available\":%u,"
              "\"largest_run\":%u,\"fragmented\":%s}",
              (unsigned)d->reg_class, d->required, d->available, d->largest_run,
              d->fragmented ? "true" : "false");
}

void
lco_attempt_end(struct lco_program *program, struct lco_attempt a,
                const char *name, bool engine, bool ok, unsigned failure)
{
   if (!a.id)
      return;
   struct lco_compile_stats *stats = program->stats;
   stats->parent = a.parent;
   stats->engine_attempts += engine;
   if (!stats->stream)
      return;
   fprintf(stats->stream,
           "{\"event\":\"attempt\",\"name\":\"%s\",\"stage\":%u,"
           "\"id\":%u,\"parent\":%u,\"engine\":%s,\"instructions_in\":%zu,"
           "\"ns\":%" PRIu64 ",\"ok\":%s,\"failure\":%u",
           name, a.stage, a.id, a.parent, engine ? "true" : "false",
           a.instructions, (uint64_t)os_time_get_nano() - a.started_ns,
           ok ? "true" : "false", failure);
   if (!ok)
      write_ra_demand(stats->stream, &program->ra.demand);
   fputs("}\n", stats->stream);
}

/* Entrypoint names come from the frontend and can contain quotes and controls. */
static void
write_json_string(FILE *stream, const char *text)
{
   fputc('"', stream);
   for (const unsigned char *p = (const unsigned char *)text; *p; ++p) {
      if (*p < 0x20)
         fprintf(stream, "\\u%04x", (unsigned)*p);
      else {
         if (*p == '"' || *p == '\\')
            fputc('\\', stream);
         fputc(*p, stream);
      }
   }
   fputc('"', stream);
}

void
lco_stats_begin(struct lco_compile_stats *stats, struct lco_alloc_scope *allocations)
{
   if (!stats)
      return;
   *stats = (struct lco_compile_stats){
      .stream = stats->stream, .measure_allocations = stats->measure_allocations,
      .collect_coverage = stats->collect_coverage,
      .observe_packed = stats->observe_packed, .observer_data = stats->observer_data,
   };
   stats->started_ns = os_time_get_nano();
   if (stats->measure_allocations)
      lco_alloc_scope_begin(allocations);
}

void
lco_stats_nir_input(struct lco_compile_stats *stats, const nir_shader *nir,
                    const struct lco_compile_options *options)
{
   if (!stats || !stats->stream || !nir)
      return;
   struct blob input;
   blob_init(&input);
   nir_serialize(&input, nir, true);
   char hash[BLAKE3_HEX_LEN] = "";
   if (!input.out_of_memory) {
      blake3_hash digest;
      _mesa_blake3_compute(input.data, input.size, digest);
      _mesa_blake3_format(hash, digest);
   }
   blob_finish(&input);
   nir_function_impl *entry = nir_shader_get_entrypoint(nir);
   struct lco_target_id target = options->target;
   if (lco_target_request_supported(target))
      target = (struct lco_target_id)LCO_LG200_TARGET_INIT;
   fprintf(stats->stream,
           "{\"event\":\"request\",\"stage\":%u,\"nir_blake3\":\"%s\","
           "\"generation\":%u,\"revision\":%u,\"isa_schema\":%u,\"abi_version\":%u,"
           "\"codegen_fingerprint\":%u,\"scratch_bytes_budget\":%u,"
           "\"scratch_spill_budget\":%u,\"entry\":",
           (unsigned)nir->info.stage, hash, target.generation, target.revision,
           target.isa_schema, target.abi_version, lco_codegen_fingerprint(),
           options->scratch_bytes_budget, options->scratch_spill_budget);
   if (entry && entry->function->name)
      write_json_string(stats->stream, entry->function->name);
   else
      fputs("null", stats->stream);
   fputs("}\n", stats->stream);
}

void
lco_stats_end(struct lco_compile_stats *stats, struct lco_alloc_scope *allocations,
              unsigned stage, const struct lco_binary *binary)
{
   if (!stats)
      return;
   if (stats->measure_allocations) {
      lco_alloc_scope_end(allocations);
      stats->wrapper_allocations = allocations->allocations;
      stats->wrapper_peak_bytes = allocations->peak_bytes;
   }
   if (!stats->stream)
      return;
   char code_hash[BLAKE3_HEX_LEN] = "";
   if (binary->status == LCO_SUCCESS && binary->code && binary->code_size) {
      blake3_hash digest;
      _mesa_blake3_compute(binary->code, binary->code_size, digest);
      _mesa_blake3_format(code_hash, digest);
   }
   const struct lco_packed_stats packed =
      binary->status == LCO_SUCCESS ? stats->packed : (struct lco_packed_stats){0};
   if (binary->status != LCO_SUCCESS) {
      fprintf(stats->stream, "{\"event\":\"diagnostic\",\"stage\":%u,\"compile_stage\":%u,"
                             "\"failure\":%u,\"message\":", stage, binary->completed_stage, binary->failure);
      write_json_string(stats->stream, binary->error);
      write_ra_demand(stats->stream, &binary->ra_demand);
      fputs("}\n", stats->stream);
   }
   if (stats->measure_allocations)
      fprintf(stats->stream,
              "{\"event\":\"allocation\",\"stage\":%u,\"wrapper_allocations\":%zu,"
              "\"wrapper_peak_bytes\":%zu}\n", stage, stats->wrapper_allocations,
              stats->wrapper_peak_bytes);
   fprintf(stats->stream,
           "{\"event\":\"result\",\"stage\":%u,\"status\":%u,\"compile_stage\":%u,"
           "\"failure\":%u,\"work_units\":%u,\"engine_attempts\":%u,\"machine_attempts\":%u,"
           "\"rescues_attempted\":%u,\"rescues_succeeded\":%u,\"clones\":%zu,"
           "\"clone_bytes\":%" PRIu64 ",\"ns\":%" PRIu64 ","
           "\"failure_name\":\"%s\",\"code_blake3\":\"%s\",\"instructions\":%zu,\"code_size\":%zu,\"sgpr\":%u,\"vgpr\":%u,"
           "\"checks\":%zu,\"ir_spill_loads\":%zu,\"ir_spill_stores\":%zu,"
           "\"wait_gap_instructions\":%" PRIu64 ",\"wait_gap_samples\":%" PRIu64 ","
           "\"shared_bytes\":%u,\"scratch_bytes_per_invocation\":%u",
           stage, binary->status, binary->completed_stage, binary->failure, stats->work_units,
           stats->engine_attempts, stats->machine_attempts, binary->rescues_attempted,
           binary->rescues_succeeded, stats->clones, stats->clone_bytes,
           (uint64_t)os_time_get_nano() - stats->started_ns,
           lco_failure_reason_name(binary->failure), code_hash,
           binary->instruction_count, binary->code_size, binary->info.num_sgprs,
           binary->info.num_vgprs, packed.checks, packed.ir_spill_loads, packed.ir_spill_stores,
           packed.wait_gap_instructions, packed.wait_gap_samples, binary->info.shared_size,
           binary->info.scratch_size);
   fprintf(stats->stream, ",\"fast_validations\":%u,\"full_validations\":%u,\"dominance_validations\":%u",
           stats->fast_validations, stats->full_validations, stats->dominance_validations);
   fprintf(stats->stream, ",\"lane_coverage\":{\"passed\":%u,\"invalid_ir\":%u,\"witness\":%u,"
           "\"unproven\":%u,\"literal_limit\":%u,\"state_limit\":%u,\"oom\":%u}",
           stats->lane_coverage.passed, stats->lane_coverage.invalid_ir, stats->lane_coverage.witness,
           stats->lane_coverage.unproven, stats->lane_coverage.literal_limit,
           stats->lane_coverage.state_limit, stats->lane_coverage.oom);
   write_mask_stats(stats->stream, &packed.transfers, &packed.gates);
   fputs(",\"checks_by_domain\":[", stats->stream);
   for (unsigned i = 0; i < ARRAY_SIZE(packed.checks_by_domain); ++i)
      fprintf(stats->stream, "%s%zu", i ? "," : "", packed.checks_by_domain[i]);
   fputs("],\"wait_gap_scope\":\"block\",\"wait_gap_by_class\":{", stats->stream);
   static const char *const names[] = {"k", "vm", "vs", "sm"};
   for (unsigned i = 0; i < ARRAY_SIZE(names); ++i) {
      fprintf(stats->stream, "%s\"%s\":{\"instructions\":%" PRIu64 ",\"samples\":%" PRIu64 "}",
              i ? "," : "", names[i], packed.gap_instructions_by_class[i],
              packed.gap_samples_by_class[i]);
   }
   fputs("}}\n", stats->stream);
}

/* Allocation pressure is a property of virtual values after edge lowering.
 * A phi input belongs to a predecessor and cannot be measured as an ordinary
 * use in the join. Physical operands have a separate launch-resource count. */
void
lco_stats_phase(const struct lco_program *program, const char *phase,
                unsigned round, bool after_ra, unsigned status)
{
   struct lco_compile_stats *stats = program->stats;
   if (!stats || !stats->collect_coverage || !stats->stream)
      return;
   FILE *stream = stats->stream;
   fprintf(stream, "{\"event\":\"phase\",\"stage\":%u,\"attempt\":%u,"
                   "\"phase\":\"%s\",\"round\":%u,\"status\":%u",
           program->stage, stats->parent, phase, round, status);
   if (status == LCO_SUCCESS) {
      struct lco_transfer_stats transfers = {0};
      size_t instructions = 0, phis = 0, copy_words = 0;
      for (size_t b = 0; b < program->block_count; ++b) {
         const struct lco_block *block = program->blocks[b];
         instructions += block->instruction_count;
         for (size_t i = 0; i < block->instruction_count; ++i) {
            const struct lco_instr *instr = block->instructions[i];
            const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
            count_transfers(&transfers, instr);
            phis += info->is_phi;
            if (info->is_value_copy || info->is_ssa_parallel_copy)
               copy_words += instr->num_defs;
         }
      }
      write_mask_stats(stream, &transfers, &program->gate_stats);
      fprintf(stream, ",\"instructions\":%zu,\"phis\":%zu,\"copy_words\":%zu,"
                      "\"temp_peak\":", instructions, phis, copy_words);
      struct lco_live_pressure pressure = {0};
      if (!after_ra && !phis && lco_live_pressure_build(program, &pressure) &&
          pressure.resolvable) {
         unsigned peak[LCO_REG_CLASS_COUNT] = {0};
         for (size_t b = 0; pressure.block_peak && b < pressure.block_count; ++b)
            for (unsigned c = 0; c < LCO_REG_CLASS_COUNT; ++c)
               peak[c] = MAX2(peak[c], pressure.block_peak[b * LCO_REG_CLASS_COUNT + c]);
         fprintf(stream, "{\"sgpr\":%u,\"vgpr\":%u,\"mask\":%u,\"scc\":%u}",
                 peak[LCO_REG_SGPR], peak[LCO_REG_VGPR], peak[LCO_REG_LANE_MASK],
                 peak[LCO_REG_SCC]);
      } else {
         fputs("null", stream);
      }
      lco_live_pressure_finish(&pressure);
   }
   fputs("}\n", stream);
}

/* Observe the operand shapes accepted or refused at the per-instruction NIR
 * selector. Control flow and phi bundles have separate selection paths. */
void
lco_stats_selection(FILE *stream, unsigned stage, nir_instr *instr, unsigned status)
{
   const char *kind, *name;
   unsigned count, controls = 0;
   nir_alu_type result_type;
   nir_alu_instr *alu = NULL;
   nir_intrinsic_instr *intr = NULL;
   nir_tex_instr *tex = NULL;
   char texture_name[24];
   if (instr->type == nir_instr_type_alu) {
      alu = nir_instr_as_alu(instr);
      kind = "alu";
      name = nir_op_infos[alu->op].name;
      count = nir_op_infos[alu->op].num_inputs;
      controls = alu->fp_math_ctrl;
      result_type = nir_op_infos[alu->op].output_type;
   } else if (instr->type == nir_instr_type_intrinsic) {
      intr = nir_instr_as_intrinsic(instr);
      kind = "intrinsic";
      name = nir_intrinsic_infos[intr->intrinsic].name;
      count = nir_intrinsic_infos[intr->intrinsic].num_srcs;
      result_type = nir_intrinsic_instr_dest_type(intr);
      if (nir_intrinsic_has_access(intr))
         controls = nir_intrinsic_access(intr);
   } else if (instr->type == nir_instr_type_tex) {
      tex = nir_instr_as_tex(instr);
      kind = "texture";
      snprintf(texture_name, sizeof(texture_name), "texop_%u", tex->op);
      name = texture_name;
      count = tex->num_srcs;
      result_type = tex->dest_type;
   } else {
      return;
   }
   nir_def *def = nir_instr_def(instr);
   fprintf(stream,
           "{\"event\":\"selection\",\"stage\":%u,\"kind\":\"%s\",\"op\":\"%s\","
           "\"result\":[%u,%u,%u],\"controls\":%u,",
           stage, kind, name, def ? def->bit_size : 0, def ? def->num_components : 0,
           result_type, controls);
   if (tex)
      fprintf(stream, "\"dim\":%u,\"array\":%u,\"shadow\":%u,\"sparse\":%u,",
              tex->sampler_dim, tex->is_array, tex->is_shadow, tex->is_sparse);
   fputs("\"sources\":[", stream);
   for (unsigned i = 0; i < count; ++i) {
      nir_src src;
      nir_alu_type type;
      if (alu) {
         src = alu->src[i].src;
         type = nir_op_infos[alu->op].input_types[i];
      } else if (intr) {
         src = intr->src[i];
         type = nir_intrinsic_instr_src_type(intr, i);
      } else {
         src = tex->src[i].src;
         type = nir_tex_instr_src_type(tex, i);
      }
      fprintf(stream, "%s[%u,%u,%u,%s", i ? "," : "", src.ssa->bit_size,
              src.ssa->num_components, type, nir_src_is_const(src) ? "true" : "false");
      if (tex)
         fprintf(stream, ",%u", tex->src[i].src_type);
      fputc(']', stream);
   }
   fprintf(stream, "],\"status\":%u}\n", status);
}

void
lco_stats_program(FILE *stream, const struct lco_program *program,
                  const struct lco_binary *packed)
{
   size_t pc = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i, ++pc) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         fprintf(stream, "{\"event\":\"%s\",\"stage\":%u,\"op\":\"%s\"",
                 packed ? "packed" : "selected", program->stage, info->name);
         if (packed) {
            const struct lg200_opcode_info *row = &lg200_opcode_infos[info->machine_opcode];
            fprintf(stream, ",\"row\":\"%s\",\"format\":%u,\"pc\":%zu,"
                            "\"lo\":%u,\"hi\":%u", row->name, row->format, pc,
                    packed->code[pc * LCO_INSTRUCTION_DWORDS],
                    packed->code[pc * LCO_INSTRUCTION_DWORDS + 1]);
         }
         fputs("}\n", stream);
      }
   }
}
