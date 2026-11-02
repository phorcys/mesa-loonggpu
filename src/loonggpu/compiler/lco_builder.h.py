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
   LCO_BUILDER_INVALID_IR,
   LCO_BUILDER_OUT_OF_MEMORY,
};

struct lco_builder {
   struct lco_program *program;
   struct lco_block *block;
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
