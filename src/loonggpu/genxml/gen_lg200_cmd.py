#!/usr/bin/env python3

# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT

import re
import sys
import xml.etree.ElementTree as ET


def cname(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").upper()


def member_name(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()


def ctype(field_type, bits, enum_types):
    if field_type == "bool":
        if bits != 1:
            raise ValueError("bool fields must be one bit")
        return "bool"
    if field_type in enum_types:
        return f"enum {enum_types[field_type]['name']}"
    if field_type not in ("uint", "hex", "address"):
        raise ValueError(f"unsupported field type: {field_type}")
    return "uint64_t" if bits > 32 or field_type == "address" else "uint32_t"


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: gen_lg200_cmd.py lg200.xml pack_header.h")

    root = ET.parse(sys.argv[1]).getroot()
    header = open(sys.argv[2], encoding="utf-8").read()
    print(header)

    enum_types = {}
    for enum_node in root.findall("enum"):
        label = enum_node.attrib["name"]
        name = "LG200_" + cname(label)
        if label in enum_types:
            raise ValueError(f"duplicate enum: {label}")

        values = []
        value_names = set()
        for value_node in enum_node.findall("value"):
            value_label = value_node.attrib["name"]
            value_name = name + "_" + cname(value_label)
            value = int(value_node.attrib["value"], 0)
            if value < 0 or value > 0x7fffffff:
                raise ValueError(f"{label}: enum value is outside the C enum range")
            if value_name in value_names:
                raise ValueError(f"{label}: duplicate enum value name {value_label}")
            value_names.add(value_name)
            values.append((value_name, value))
        if not values:
            raise ValueError(f"{label}: enum must contain at least one value")
        enum_types[label] = {"name": name, "values": values}

    for enum_type in enum_types.values():
        print(f"enum {enum_type['name']} {{")
        for value_name, value in enum_type["values"]:
            print(f"   {value_name} = {value},")
        print("};\n")

    for struct in root.findall("struct"):
        label = struct.attrib["name"]
        name = "LG200_" + cname(label)
        length = int(struct.attrib["size"], 0)
        if length <= 0:
            raise ValueError(f"{label}: size must be positive")
        word_count = (length + 3) // 4

        fields = []
        occupied = set()
        for element in struct.findall("field"):
            start = int(element.attrib["start"], 0)
            bits = int(element.attrib["size"], 0)
            if bits <= 0 or bits > 64 or start < 0 or start + bits > length * 8:
                raise ValueError(f"{label}: invalid field {element.attrib['name']}")
            for bit in range(start, start + bits):
                if bit in occupied:
                    raise ValueError(f"{label}: overlapping field at bit {bit}")
                occupied.add(bit)
            exact = element.attrib.get("exact")
            if exact is not None:
                exact = int(exact, 0)
                if bits < 64 and exact >= (1 << bits):
                    raise ValueError(f"{label}: exact value does not fit")
            field_type = element.attrib["type"]
            if field_type in enum_types:
                for _, value in enum_types[field_type]["values"]:
                    if bits < 64 and value >= (1 << bits):
                        raise ValueError(
                            f"{label}: {field_type} value does not fit field"
                        )
            fields.append(
                {
                    "name": member_name(element.attrib["name"]),
                    "start": start,
                    "bits": bits,
                    "type": field_type,
                    "exact": exact,
                }
            )

        dynamic = [field for field in fields if field["exact"] is None]
        print(f"#define {name}_LENGTH {length}")
        print(f"#define {name}_WORDS {word_count}")
        print(f"struct {name} {{")
        if dynamic:
            for field in dynamic:
                print(
                    f"   {ctype(field['type'], field['bits'], enum_types)} "
                    f"{field['name']};"
                )
        else:
            print("   uint8_t _unused;")
        print("};\n")

        print("static inline bool")
        print(f"{name}_pack(uint32_t *words, const struct {name} *values)")
        print("{")
        print("   if (!words || !values)")
        print("      return false;")
        print(f"   memset(words, 0, {name}_WORDS * sizeof(*words));")
        for field in fields:
            value = (
                f"UINT64_C({field['exact']})"
                if field["exact"] is not None
                else f"values->{field['name']}"
            )
            print(
                f"   if (!lg200_cmd_insert(words, {name}_WORDS, "
                f"{field['start']}, {field['bits']}, {value}))"
            )
            print("      return false;")
        print("   return true;")
        print("}\n")

        print("static inline bool")
        print(
            f"{name}_unpack(const uint32_t *words, struct {name} *values)"
        )
        print("{")
        print("   if (!words || !values)")
        print("      return false;")
        for field in fields:
            expression = (
                f"lg200_cmd_extract(words, {name}_WORDS, "
                f"{field['start']}, {field['bits']})"
            )
            if field["exact"] is not None:
                print(f"   if ({expression} != UINT64_C({field['exact']}))")
                print("      return false;")
            else:
                cast = ctype(field["type"], field["bits"], enum_types)
                print(f"   values->{field['name']} = ({cast}){expression};")
        print("   return true;")
        print("}\n")


if __name__ == "__main__":
    main()
