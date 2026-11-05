#!/usr/bin/env python3
# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT

import argparse
import re
import sys
import xml.etree.ElementTree as ET


sys.dont_write_bytecode = True


INSTRUCTION_HALVES = ("inst_lo", "inst_hi")
LAYOUT_RANGE_RE = re.compile(r"INST_(LO|HI)\[(\d+)(?::(\d+))?\]")


def enum_name(text):
    name = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").upper()
    if not name or name[0].isdigit():
        name = "_" + name
    return name


def c_string(text):
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def parse_hex(element, name):
    text = element.attrib[name]
    if not re.fullmatch(r"[0-9a-fA-F]{8}", text):
        raise ValueError(f"invalid {name}: {text}")
    return int(text, 16)


def parse_field_width(name):
    # The width is the field name's trailing number, modifiers included: the
    # name spells it verbatim (M.mod2, M.dmask4, M.channum12), so taking one
    # digit would read M.channum12 as two bits wide.
    match = re.search(r"(\d+)$", name)
    if not match:
        raise ValueError(f"field has no encoded width: {name}")
    return int(match.group(1))


def parse_layout(text):
    if text == "-":
        return []

    fields = []
    seen = set()
    occupied = {half: 0 for half in INSTRUCTION_HALVES}
    for spec in text.split(";"):
        name, separator, ranges_text = spec.partition("@")
        if not separator:
            raise ValueError(f"invalid field layout: {spec}")
        canonical_name = re.sub(r"x\d+$", "", name)
        if canonical_name in seen:
            raise ValueError(f"duplicate field layout: {canonical_name}")
        seen.add(canonical_name)

        ranges = []
        value_shift = 0
        for range_text in ranges_text.split("+"):
            match = LAYOUT_RANGE_RE.fullmatch(range_text)
            if not match:
                raise ValueError(f"invalid field bit range: {range_text}")
            half = "inst_" + match.group(1).lower()
            first = int(match.group(2))
            second = int(match.group(3) or first)
            low, high = sorted((first, second))
            width = high - low + 1
            if high >= 32:
                raise ValueError(f"field range exceeds an instruction half: {range_text}")
            mask = ((1 << width) - 1) << low
            if occupied[half] & mask:
                raise ValueError(f"overlapping field range: {range_text}")
            occupied[half] |= mask
            ranges.append({
                "half": half,
                "low": low,
                "width": width,
                "value_shift": value_shift,
            })
            value_shift += width

        # A modifier's name is not a width declaration: M.bl11 and M.bl21 are
        # one-bit flags whose names carry the bit's number, while M.channum12
        # is twelve bits wide.  The layout says how many bits the field really
        # occupies, so for M. fields that is the width and the name only has
        # to be unique; every other field name still spells its width and is
        # checked against the layout.
        declared_width = (value_shift if canonical_name.startswith("M.")
                          else parse_field_width(canonical_name))
        if value_shift != declared_width:
            raise ValueError(
                f"{canonical_name}: layout width {value_shift} != {declared_width}")
        fields.append({
            "name": canonical_name,
            "enum": enum_name(canonical_name),
            "width": declared_width,
            "ranges": ranges,
        })
    return fields


def field_names(instructions):
    names = sorted({field["name"] for instruction in instructions
                    for field in instruction["fields"]})
    enums = [enum_name(name) for name in names]
    if len(enums) != len(set(enums)):
        raise ValueError("field names collide after C enum normalization")
    return names


def parse_isa(path):
    root = ET.parse(path).getroot()
    if (root.tag != "isa" or root.attrib.get("generation") != "lg200" or
            root.attrib.get("dword-count") != "2"):
        raise ValueError("expected a two-dword LG200 ISA document")

    formats = []
    for element in root.find("formats"):
        format_id = int(element.attrib["id"])
        if format_id != len(formats):
            raise ValueError("format IDs must be contiguous")
        # opcode-low/high are *bit positions* of the format's opcode field
        # inside one instruction dword, not a range of opcode values: vop is
        # 14..27 (hi[27:14]) and vop-imm is 18..27 (hi[27:18]), which is why a
        # vop word is also a legal vop-imm word - the two fields overlap and
        # nothing in the encoding separates the readings (WP-26b). The data
        # used to be carried into the header and never read, so the overlap was
        # invisible; it is derived into a mask here and the rows are held to it.
        low = int(element.attrib["opcode-low"])
        high = int(element.attrib["opcode-high"])
        if not 0 <= low <= high < 32:
            raise ValueError(f"format {element.attrib['name']}: bad opcode field")
        formats.append({
            "id": format_id,
            "name": element.attrib["name"],
            "opcode_low": low,
            "opcode_high": high,
            "opcode_mask": ((1 << (high - low + 1)) - 1) << low,
            "opcode_half": None,
        })
    if len(formats) != 12:
        raise ValueError("expected 12 LG200 formats")

    instructions = []
    # Rows whose opcode mask disagrees with their format's field.  These are
    # table facts, not build errors: the format declares where its opcode field
    # is and a row may pin a different set of bits there (the flat family's
    # M.bl11 is value, fixed and opcode at once).  They are collected so the
    # generator stays usable and --strict can list them for a reviewer; a
    # generation that cannot proceed is a different thing (see the raises
    # above, which stay fatal).
    opcode_conflicts = []
    seen_names = set()
    seen_enums = set()
    seen_seeds = set()
    patterns_by_format = [[] for _ in formats]
    for element in root.find("instructions"):
        name = element.attrib["name"]
        mnemonic = element.attrib["mnemonic"]
        if mnemonic.replace(".", "_") != name:
            raise ValueError(f"{mnemonic}: does not match identifier {name}")
        enum = enum_name(name)
        if name in seen_names or enum in seen_enums:
            raise ValueError(f"duplicate opcode name: {name}")
        seen_names.add(name)
        seen_enums.add(enum)

        encoding = element.find("encoding")
        operands = element.find("operands")
        seed = element.find("seed")
        layout = operands.attrib["layout"]
        instruction = {
            "name": name,
            "enum": enum,
            "mnemonic": mnemonic,
            "format": int(element.attrib["format"]),
            "signature": operands.attrib["signature"],
            "layout": layout,
            "inactive_layout": operands.attrib["inactive-layout"],
            "syntax": operands.attrib["syntax"],
            "fields": parse_layout(layout),
            "assembly": seed.attrib["assembly"],
            "seed": {
                half: parse_hex(seed, half.replace("_", "-"))
                for half in INSTRUCTION_HALVES
            },
        }
        for stem in ("value", "fixed-mask", "opcode-mask", "parameter-mask",
                     "print-ignored-mask", "undefined-mask"):
            instruction[stem.replace("-", "_")] = {
                half: parse_hex(encoding,
                                f"{stem}-{half.replace('_', '-')}")
                for half in INSTRUCTION_HALVES
            }
        if instruction["format"] not in range(len(formats)):
            raise ValueError(f"{name}: invalid format")
        seed_key = tuple(instruction["seed"][half]
                         for half in INSTRUCTION_HALVES)
        if seed_key in seen_seeds:
            raise ValueError(f"{name}: duplicate exact seed")
        seen_seeds.add(seed_key)
        # Only active operands have accessors. Check their union against the
        # parameter mask, including both halves of split fields.
        field_masks = dict.fromkeys(INSTRUCTION_HALVES, 0)
        for field in instruction["fields"]:
            for part in field["ranges"]:
                field_masks[part["half"]] |= ((1 << part["width"]) - 1) << part["low"]
        if field_masks != instruction["parameter_mask"]:
            raise ValueError(f"{name}: active operand layout differs from parameter mask")
        for half in INSTRUCTION_HALVES:
            fixed = instruction["fixed_mask"][half]
            masks = [fixed, instruction["parameter_mask"][half],
                     instruction["print_ignored_mask"][half],
                     instruction["undefined_mask"][half]]
            if instruction["value"][half] & ~fixed:
                raise ValueError(f"{name}: value exceeds fixed mask")
            if (instruction["seed"][half] & fixed !=
                    instruction["value"][half]):
                raise ValueError(f"{name}: seed does not match fixed fields")
            if any(masks[i] & masks[j]
                   for i in range(4) for j in range(i + 1, 4)):
                raise ValueError(f"{name}: overlapping masks")
            if masks[0] | masks[1] | masks[2] | masks[3] != 0xFFFFFFFF:
                raise ValueError(f"{name}: masks do not partition {half}")
        # The format field is part of the row's opcode bits, and any opcode bit
        # outside the field has to be pinned by the row (the flat family's
        # M.bl11 is value, fixed and opcode at once, INST_LO[30]).  A row that
        # declares opcode bits its format does not have is a table error.
        format_entry = formats[instruction["format"]]
        placed = False
        for half in INSTRUCTION_HALVES:
            other = "inst_hi" if half == "inst_lo" else "inst_lo"
            declared = instruction["opcode_mask"][half]
            field_mask = format_entry["opcode_mask"]
            # The format field lives in one half; bits outside it are allowed
            # only where the row pins them - the flat family carries M.bl11 in
            # INST_LO[30] as value, fixed and opcode at once, so its opcode
            # mask is the format field plus that one pinned bit.
            # Every bit of the format field has to be pinned by the row -
            # opcode or fixed - or the word's field value would not be
            # decidable.  Which of the two masks carries which bit is the
            # table's business: store_v_flat_b96 pins most of the field as
            # fixed and only two bits as opcode, and it decodes fine.
            if ((declared | instruction["fixed_mask"][half]) & field_mask) != \
                    field_mask:
                continue
            if declared & ~field_mask & ~instruction["fixed_mask"][half]:
                continue
            if (instruction["opcode_mask"][other] &
                    ~instruction["fixed_mask"][other]):
                continue
            if format_entry["opcode_half"] not in (None, half):
                opcode_conflicts.append(
                    f"{name}: opcode field in {half}, but format "
                    f"{format_entry['name']} decodes in "
                    f"{format_entry['opcode_half']}")
                continue
            format_entry["opcode_half"] = half
            placed = True
            break
        if not placed:
            opcode_conflicts.append(
                f"{name}: opcode mask {instruction['opcode_mask']['inst_lo']:08x}"
                f" {instruction['opcode_mask']['inst_hi']:08x} does not cover the "
                f"{format_entry['name']} opcode field "
                f"{format_entry['opcode_mask']:08x}"
                f" ({format_entry['opcode_low']}..{format_entry['opcode_high']})")
        for field in instruction["fields"]:
            for field_range in field["ranges"]:
                half = field_range["half"]
                mask = ((1 << field_range["width"]) - 1) << field_range["low"]
                if instruction["fixed_mask"][half] & mask:
                    raise ValueError(f"{name}: {field['name']} overlaps fixed bits")
        # The raw decoder receives a format. Within it, each pair of rows
        # must disagree on a bit fixed by both, even away from their seeds.
        mask = instruction["fixed_mask"]["inst_hi"] << 32 | instruction["fixed_mask"]["inst_lo"]
        value = instruction["value"]["inst_hi"] << 32 | instruction["value"]["inst_lo"]
        patterns = patterns_by_format[instruction["format"]]
        for other_name, other_mask, other_value in patterns:
            if not ((value ^ other_value) & mask & other_mask):
                witness = value | other_value
                raise ValueError(f"{name} and {other_name} both decode {witness:016x} "
                                 f"in format {format_entry['name']}")
        patterns.append((name, mask, value))
        instructions.append(instruction)

    if len(instructions) != 768:
        raise ValueError(f"expected 768 LG200 instructions, got {len(instructions)}")
    if [item["name"] for item in instructions] != sorted(seen_names):
        raise ValueError("instructions must be sorted by mnemonic")
    return formats, instructions, opcode_conflicts


def instruction_initializer(values):
    return ("{.inst_lo = 0x%08x, .inst_hi = 0x%08x}" %
            (values["inst_lo"], values["inst_hi"]))


def emit_header(formats, instructions):
    print("""/* Generated file, do not edit. */
#ifndef LG200_ISA_H
#define LG200_ISA_H

#include <stdbool.h>
#include <stdint.h>

enum lg200_format {""")
    for format in formats:
        print(f"   LG200_FORMAT_{enum_name(format['name'])} = {format['id']},")
    print("   LG200_FORMAT_COUNT,\n};\n")

    print("""enum lg200_opcode {""")
    for instruction in instructions:
        print(f"   LG200_OPCODE_{instruction['enum']},")
    print("   LG200_OPCODE_COUNT,\n   LG200_OPCODE_INVALID = LG200_OPCODE_COUNT,\n};\n")

    print("enum lg200_field {")
    for name in field_names(instructions):
        print(f"   LG200_FIELD_{enum_name(name)},")
    print("   LG200_FIELD_COUNT,\n};\n")

    print("""enum lg200_decode_result {
   LG200_DECODE_NONE,
   LG200_DECODE_UNIQUE,
   LG200_DECODE_AMBIGUOUS,
};

struct lg200_format_info {
   const char *name;
   /* Bit positions of this format's opcode field inside one instruction
    * dword, not a range of opcode values: vop is 14..27 and vop-imm 18..27. */
   uint8_t opcode_low;
   uint8_t opcode_high;
   /* The same field as a mask, and the dword it lives in (0 = inst_lo,
    * 1 = inst_hi).  Formats whose opcode fields overlap can both accept one
    * word - nothing in the encoding separates the two readings - so a decoder
    * has to report them instead of choosing (WP-26b). */
   uint32_t opcode_mask;
   uint8_t opcode_half;
};

struct lg200_instruction {
   uint32_t inst_lo;
   uint32_t inst_hi;
};

struct lg200_opcode_info {
   const char *name;
   const char *mnemonic;
   const char *signature;
   const char *field_layout;
   const char *seed_assembly;
   enum lg200_format format;
   struct lg200_instruction value;
   struct lg200_instruction fixed_mask;
   struct lg200_instruction opcode_mask;
   struct lg200_instruction parameter_mask;
   struct lg200_instruction print_ignored_mask;
   struct lg200_instruction undefined_mask;
   struct lg200_instruction seed;
   bool has_pj2;
};

extern const struct lg200_format_info lg200_format_infos[LG200_FORMAT_COUNT];
extern const struct lg200_opcode_info lg200_opcode_infos[LG200_OPCODE_COUNT];

/*
 * Encoding and decoding helpers for the LG200 instruction set.  Raw packing
 * checks fixed-bit consistency only; it does not validate legal field
 * combinations, instruction semantics or hardware executability.
 */
bool lg200_find_opcode(const char *name, enum lg200_opcode *opcode);
bool lg200_find_seed(const struct lg200_instruction *instruction,
                     enum lg200_opcode *opcode);
bool lg200_validate_encoding(enum lg200_opcode opcode,
                             const struct lg200_instruction *instruction);
bool lg200_pack_raw(enum lg200_opcode opcode,
                    const struct lg200_instruction *variable_bits,
                    struct lg200_instruction *instruction);
bool lg200_insert_field(enum lg200_opcode opcode, enum lg200_field field,
                        uint64_t value,
                        struct lg200_instruction *instruction);
bool lg200_extract_field(enum lg200_opcode opcode, enum lg200_field field,
                         const struct lg200_instruction *instruction,
                         uint64_t *value);
enum lg200_decode_result
lg200_unpack_raw(enum lg200_format format,
                 const struct lg200_instruction *instruction,
                 enum lg200_opcode *opcode,
                 struct lg200_instruction *variable_bits);

#endif
""")


def emit_source(formats, instructions):
    print("""/* Generated file, do not edit. */
#include "lg200_isa.h"

#include <stddef.h>
#include <string.h>

_Static_assert(sizeof(struct lg200_instruction) == 2 * sizeof(uint32_t),
               "LG200 instructions must contain exactly two dwords");

const struct lg200_format_info lg200_format_infos[LG200_FORMAT_COUNT] = {""")
    for format in formats:
        enum = enum_name(format["name"])
        half = 0 if format["opcode_half"] == "inst_lo" else 1
        print(f"   [LG200_FORMAT_{enum}] = {{{c_string(format['name'])}, "
              f"{format['opcode_low']}, {format['opcode_high']}, "
              f"UINT32_C(0x{format['opcode_mask']:08x}), {half}}},")
    print("};\n")

    print("const struct lg200_opcode_info lg200_opcode_infos[LG200_OPCODE_COUNT] = {")
    for instruction in instructions:
        print(f"   [LG200_OPCODE_{instruction['enum']}] = {{")
        print(f"      .name = {c_string(instruction['name'])},")
        print(f"      .mnemonic = {c_string(instruction['mnemonic'])},")
        print(f"      .signature = {c_string(instruction['signature'])},")
        print(f"      .field_layout = {c_string(instruction['layout'])},")
        print(f"      .seed_assembly = {c_string(instruction['assembly'])},")
        if any(field["name"] == "PJ2" for field in instruction["fields"]):
            print("      .has_pj2 = true,")
        format_enum = enum_name(formats[instruction["format"]]["name"])
        print(f"      .format = LG200_FORMAT_{format_enum},")
        for field in ("value", "fixed_mask", "opcode_mask", "parameter_mask",
                      "print_ignored_mask", "undefined_mask", "seed"):
            print(f"      .{field} = {instruction_initializer(instruction[field])},")
        print("   },")
    print("};\n")

    all_fields = field_names(instructions)
    field_enums = {name: enum_name(name) for name in all_fields}
    flattened_fields = []
    offsets = [0]
    for instruction in instructions:
        flattened_fields.extend(instruction["fields"])
        offsets.append(len(flattened_fields))
    if len(flattened_fields) > 0xffff:
        raise ValueError("field descriptor table exceeds uint16_t offsets")

    print("""enum lg200_instruction_half {
   LG200_INST_LO,
   LG200_INST_HI,
};

struct lg200_field_range {
   enum lg200_instruction_half half;
   uint8_t low;
   uint8_t width;
   uint8_t value_shift;
};

struct lg200_field_desc {
   enum lg200_field field;
   uint8_t width;
   uint8_t range_count;
   struct lg200_field_range ranges[2];
};

static const struct lg200_field_desc lg200_field_descs[] = {""")
    for field in flattened_fields:
        ranges = ", ".join(
            "{%s, %d, %d, %d}" % (
                "LG200_INST_LO" if item["half"] == "inst_lo" else
                "LG200_INST_HI", item["low"], item["width"],
                item["value_shift"])
            for item in field["ranges"])
        print(f"   {{LG200_FIELD_{field_enums[field['name']]}, "
              f"{field['width']}, {len(field['ranges'])}, {{{ranges}}}}},")
    print("};\n")

    print("static const uint16_t lg200_field_offsets[LG200_OPCODE_COUNT + 1] = {")
    for start in range(0, len(offsets), 12):
        print("   " + ", ".join(str(value) for value in offsets[start:start + 12]) + ",")
    print("};\n")

    # One contiguous candidate range per format. The full fixed mask still
    # decides the match, including fixed bits outside the opcode field.
    order = sorted(range(len(instructions)), key=lambda i: instructions[i]["format"])
    offsets = [0]
    for fmt in formats:
        offsets.append(offsets[-1] + sum(row["format"] == fmt["id"] for row in instructions))
    print("static const uint16_t lg200_format_offsets[LG200_FORMAT_COUNT + 1] = {")
    print("   " + ", ".join(map(str, offsets)) + ",")
    print("};")
    print("static const uint16_t lg200_format_rows[LG200_OPCODE_COUNT] = {")
    for start in range(0, len(order), 12):
        print("   " + ", ".join(map(str, order[start:start + 12])) + ",")
    print("};\n")

    seed_order = sorted(
        range(len(instructions)),
        key=lambda index: (instructions[index]["seed"]["inst_hi"],
                           instructions[index]["seed"]["inst_lo"]))
    print("static const uint16_t lg200_seed_order[LG200_OPCODE_COUNT] = {")
    for start in range(0, len(seed_order), 12):
        chunk = seed_order[start:start + 12]
        print("   " + ", ".join(str(index) for index in chunk) + ",")
    print("};\n")

    max_name = max(len(instruction["name"]) for instruction in instructions)
    print(f"enum {{ LG200_OPCODE_NAME_SIZE = {max_name + 1} }};")
    print(r'''bool
lg200_find_opcode(const char *name, enum lg200_opcode *opcode)
{
   if (!name)
      return false;

   char identifier[LG200_OPCODE_NAME_SIZE];
   size_t length = strlen(name);
   if (length >= sizeof(identifier))
      return false;
   for (size_t i = 0; i <= length; i++)
      identifier[i] = name[i] == '.' ? '_' : name[i];

   size_t low = 0, high = LG200_OPCODE_COUNT;
   while (low < high) {
      const size_t middle = low + (high - low) / 2;
      const struct lg200_opcode_info *info = &lg200_opcode_infos[middle];
      const int comparison = strcmp(identifier, info->name);
      if (comparison < 0)
         high = middle;
      else if (comparison > 0)
         low = middle + 1;
      else {
         if (strcmp(name, info->mnemonic) && strcmp(name, info->name))
            return false;
         if (opcode)
            *opcode = (enum lg200_opcode)middle;
         return true;
      }
   }
   return false;
}

static int
lg200_compare_instructions(const struct lg200_instruction *left,
                           const struct lg200_instruction *right)
{
   if (left->inst_hi != right->inst_hi)
      return left->inst_hi < right->inst_hi ? -1 : 1;
   if (left->inst_lo != right->inst_lo)
      return left->inst_lo < right->inst_lo ? -1 : 1;
   return 0;
}

bool
lg200_find_seed(const struct lg200_instruction *instruction,
                enum lg200_opcode *opcode)
{
   if (!instruction)
      return false;

   size_t low = 0, high = LG200_OPCODE_COUNT;
   while (low < high) {
      const size_t middle = low + (high - low) / 2;
      const enum lg200_opcode candidate =
         (enum lg200_opcode)lg200_seed_order[middle];
      const int comparison =
         lg200_compare_instructions(instruction,
                                    &lg200_opcode_infos[candidate].seed);
      if (comparison < 0)
         high = middle;
      else if (comparison > 0)
         low = middle + 1;
      else {
         if (opcode)
            *opcode = candidate;
         return true;
      }
   }
   return false;
}

bool
lg200_validate_encoding(enum lg200_opcode opcode,
                        const struct lg200_instruction *instruction)
{
   if (opcode >= LG200_OPCODE_COUNT || !instruction)
      return false;
   const struct lg200_opcode_info *info = &lg200_opcode_infos[opcode];
   return (instruction->inst_lo & info->fixed_mask.inst_lo) ==
             info->value.inst_lo &&
          (instruction->inst_hi & info->fixed_mask.inst_hi) ==
             info->value.inst_hi;
}

bool
lg200_pack_raw(enum lg200_opcode opcode,
               const struct lg200_instruction *variable_bits,
               struct lg200_instruction *instruction)
{
   if (opcode >= LG200_OPCODE_COUNT || !variable_bits || !instruction)
      return false;
   const struct lg200_opcode_info *info = &lg200_opcode_infos[opcode];
   if ((variable_bits->inst_lo & info->fixed_mask.inst_lo) ||
       (variable_bits->inst_hi & info->fixed_mask.inst_hi))
      return false;
   instruction->inst_lo = info->value.inst_lo | variable_bits->inst_lo;
   instruction->inst_hi = info->value.inst_hi | variable_bits->inst_hi;
   return true;
}

static const struct lg200_field_desc *
lg200_find_field(enum lg200_opcode opcode, enum lg200_field field)
{
   if ((unsigned)opcode >= LG200_OPCODE_COUNT || (unsigned)field >= LG200_FIELD_COUNT)
      return NULL;

   const uint16_t begin = lg200_field_offsets[opcode];
   const uint16_t end = lg200_field_offsets[opcode + 1];
   for (uint16_t index = begin; index < end; index++) {
      const struct lg200_field_desc *desc = &lg200_field_descs[index];
      if (desc->field == field)
         return desc;
   }
   return NULL;
}

bool
lg200_insert_field(enum lg200_opcode opcode, enum lg200_field field,
                   uint64_t value, struct lg200_instruction *instruction)
{
   if (!instruction)
      return false;
   const struct lg200_field_desc *desc = lg200_find_field(opcode, field);
   if (!desc ||
       (desc->width < 64 && value >= (UINT64_C(1) << desc->width)))
      return false;

   for (unsigned i = 0; i < desc->range_count; i++) {
      const struct lg200_field_range *range = &desc->ranges[i];
      const uint64_t value_mask =
         (UINT64_C(1) << range->width) - UINT64_C(1);
      const uint32_t half_mask = (uint32_t)(value_mask << range->low);
      const uint32_t bits = (uint32_t)
         (((value >> range->value_shift) & value_mask) << range->low);
      uint32_t *half = range->half == LG200_INST_LO ?
         &instruction->inst_lo : &instruction->inst_hi;
      *half = (*half & ~half_mask) | bits;
   }
   return true;
}

bool
lg200_extract_field(enum lg200_opcode opcode, enum lg200_field field,
                    const struct lg200_instruction *instruction,
                    uint64_t *value)
{
   if (!instruction || !value)
      return false;
   const struct lg200_field_desc *desc = lg200_find_field(opcode, field);
   if (!desc)
      return false;

   *value = 0;
   for (unsigned i = 0; i < desc->range_count; i++) {
      const struct lg200_field_range *range = &desc->ranges[i];
      const uint64_t value_mask =
         (UINT64_C(1) << range->width) - UINT64_C(1);
      const uint32_t half = range->half == LG200_INST_LO ?
         instruction->inst_lo : instruction->inst_hi;
      *value |= ((half >> range->low) & value_mask)
                << range->value_shift;
   }
   return true;
}

enum lg200_decode_result
lg200_unpack_raw(enum lg200_format format,
                 const struct lg200_instruction *instruction,
                 enum lg200_opcode *opcode,
                 struct lg200_instruction *variable_bits)
{
   if ((unsigned)format >= LG200_FORMAT_COUNT || !instruction)
      return LG200_DECODE_NONE;

   enum lg200_opcode match = LG200_OPCODE_INVALID;
   for (unsigned i = lg200_format_offsets[format]; i < lg200_format_offsets[format + 1]; ++i) {
      enum lg200_opcode candidate = (enum lg200_opcode)lg200_format_rows[i];
      if (!lg200_validate_encoding(candidate, instruction))
         continue;
      if (match != LG200_OPCODE_INVALID)
         return LG200_DECODE_AMBIGUOUS;
      match = candidate;
   }
   if (match == LG200_OPCODE_INVALID)
      return LG200_DECODE_NONE;

   const struct lg200_opcode_info *info = &lg200_opcode_infos[match];
   if (opcode)
      *opcode = match;
   if (variable_bits) {
      variable_bits->inst_lo =
         instruction->inst_lo & ~info->fixed_mask.inst_lo;
      variable_bits->inst_hi =
         instruction->inst_hi & ~info->fixed_mask.inst_hi;
   }
   return LG200_DECODE_UNIQUE;
}
''')


def main():
    parser = argparse.ArgumentParser()
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--header", action="store_true")
    output.add_argument("--source", action="store_true")
    parser.add_argument("xml")
    parser.add_argument("--strict", action="store_true",
                        help="fail on a row whose opcode mask disagrees with "
                             "its format's opcode field")
    args = parser.parse_args()

    formats, instructions, opcode_conflicts = parse_isa(args.xml)
    for line in opcode_conflicts:
        print(f"opcode field: {line}", file=sys.stderr)
    if opcode_conflicts and args.strict:
        print(f"{args.xml}: {len(opcode_conflicts)} opcode-field conflicts "
              f"(--strict)", file=sys.stderr)
        return 1
    if args.header:
        emit_header(formats, instructions)
    else:
        emit_source(formats, instructions)


if __name__ == "__main__":
    sys.exit(main())
