#!/usr/bin/env python3
# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT

import sys

sys.dont_write_bytecode = True

from lco_opcodes import OPCODES


print("""/* Generated file, do not edit. */
#ifndef LCO_BUILDER_H
#define LCO_BUILDER_H

#include "lco_ir.h"

enum lco_builder_error {
   LCO_BUILDER_SUCCESS,
   /* The program is malformed: a block from another program, an unknown
    * opcode, an operand count that does not match the opcode, a definition
    * that is a constant rather than a writable register, or an instruction
    * placed after a terminator.  Retrying cannot help; the selector has a
    * bug or the IR was built wrong. */
   LCO_BUILDER_INVALID_IR,
   /* The instruction is well formed but this opcode's format cannot express
    * one of its operands: a register class the format does not take (a lane
    * mask where SOP1 wants an SGPR, say) or a source modifier the format has
    * no field for.  Distinct from INVALID_IR because it is a statement about
    * the encoding, and distinct from OUT_OF_MEMORY because the driver must
    * not turn it into a retryable allocation answer. */
   LCO_BUILDER_UNENCODABLE,
   LCO_BUILDER_OUT_OF_MEMORY,
};

struct lco_builder {
   struct lco_program *program;
   struct lco_block *block;
   struct lco_index gate; /* Applied to gated instructions emitted by this builder. */
   enum lco_builder_error error;
};

struct lco_builder lco_builder_init(struct lco_program *program,
                                    struct lco_block *block);
struct lco_instr *lco_builder_insert(struct lco_builder *builder,
                                     enum lco_opcode opcode,
                                     unsigned num_defs,
                                     const struct lco_index *defs,
                                     unsigned num_srcs,
                                     const struct lco_index *srcs);
struct lco_instr *lco_builder_insert_at(struct lco_builder *builder, size_t at,
                                        enum lco_opcode opcode,
                                        unsigned num_defs, const struct lco_index *defs,
                                        unsigned num_srcs, const struct lco_index *srcs);
""")

for opcode in OPCODES:
    function = opcode.enum_name.lower()
    parameters = ["struct lco_builder *builder"]
    parameters += [f"struct lco_index def{i}"
                   for i in range(len(opcode.defs))]
    parameters += [f"struct lco_index src{i}"
                   for i in range(len(opcode.srcs))]

    print("static inline struct lco_instr *")
    print(f"lco_build_{function}({', '.join(parameters)})")
    print("{")
    if opcode.defs:
        values = ", ".join(f"def{i}" for i in range(len(opcode.defs)))
        print(f"   const struct lco_index defs[] = {{{values}}};")
    if opcode.srcs:
        values = ", ".join(f"src{i}" for i in range(len(opcode.srcs)))
        print(f"   const struct lco_index srcs[] = {{{values}}};")

    defs = "defs" if opcode.defs else "NULL"
    srcs = "srcs" if opcode.srcs else "NULL"
    print(f"   return lco_builder_insert(builder, "
          f"LCO_OPCODE_{opcode.enum_name}, {len(opcode.defs)}, {defs}, "
          f"{len(opcode.srcs)}, {srcs});")
    print("}\n")

print("#endif")
