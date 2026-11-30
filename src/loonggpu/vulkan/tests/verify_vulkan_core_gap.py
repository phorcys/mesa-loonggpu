#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Recompute the Vulkan core command gap and check the documented claim.

The ICD declares an apiVersion; the driver implements some core commands
directly and receives others from the Vulkan runtime's generic vk_common_*
entrypoints.  This test derives the real gap from the registry and both sources,
compares it with src/loonggpu/VULKAN-CORE-GAP.md, and requires the document to
declare a deviation exactly when the claimed version still has missing commands.
"""
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve()
MESA = HERE.parents[4]
DRIVER = HERE.parents[2]
DOC = DRIVER / "VULKAN-CORE-GAP.md"
XML = MESA / "src/vulkan/registry/vk.xml"


def core_commands():
    tree = ET.parse(XML).getroot()
    groups = {}
    for feature in tree.findall("feature"):
        match = re.match(r"VK_(?:BASE|COMPUTE|GRAPHICS)_VERSION_(\d+)_(\d+)$",
                         feature.get("name") or "")
        if not match:
            continue
        version = "%s.%s" % match.groups()
        commands = set()
        for require in feature.findall("require"):
            if require.get("api") not in (None, "vulkan"):
                continue
            for command in require.findall("command"):
                commands.add(command.get("name")[2:])
        groups.setdefault(version, set()).update(commands)
    return groups


def implemented_commands():
    symbols = set()
    for source in (DRIVER / "vulkan").glob("*.c"):
        symbols.update(re.findall(r"\bloonggpu_([A-Z][A-Za-z0-9_]+)\(", source.read_text()))
    for source in (MESA / "src/vulkan/runtime").glob("*.c"):
        symbols.update(re.findall(r"\bvk_common_([A-Z][A-Za-z0-9_]+)\(", source.read_text()))
    return symbols


groups = core_commands()
assert groups, "no core version features found in vk.xml"
implemented = implemented_commands()

computed = {}
cumulative = set()
for version in ("1.0", "1.1", "1.2", "1.3"):
    cumulative |= groups.get(version, set())
    computed[version] = sorted(c for c in cumulative if c not in implemented)

# --- documented table -------------------------------------------------------
documented = {}
for line in DOC.read_text().splitlines():
    match = re.match(r"\| (\d\.\d) \| (\d+) \| (.*) \|$", line)
    if not match:
        continue
    version, count, names = match.groups()
    listed = [n.strip() for n in names.split(",") if n.strip()]
    documented[version] = (int(count), listed)

for version, missing in computed.items():
    assert version in documented, "documented gap table is missing version " + version
    count, listed = documented[version]
    assert count == len(missing), "%s: doc says %d, code has %d missing" % (
        version, count, len(missing))
    assert listed == missing, "%s: documented commands differ from the code:\n  doc: %s\n  code: %s" % (
        version, listed, missing)

# --- declared version -------------------------------------------------------
instance = (DRIVER / "vulkan/loonggpu_instance.c").read_text()
made = re.search(r"VK_MAKE_API_VERSION\(0, (\d+), (\d+), (\d+)\)", instance)
assert made, "cannot find LOONGGPU_API_VERSION"
declared = "%s.%s" % (made.group(1), made.group(2))
declared_full = ".".join(made.groups())
meson = (DRIVER / "vulkan/meson.build").read_text()
manifest_versions = re.findall(r"--api-version', '(\d+\.\d+\.\d+)'", meson)
assert manifest_versions == [declared_full, declared_full], (
    "installed and development manifest versions %s disagree with driver %s"
    % (manifest_versions, declared_full))

text = DOC.read_text()
claims_deviation = "DEVIATION" in text
has_gap = bool(computed.get(declared))
assert claims_deviation == has_gap, (
    "declared apiVersion %s has %d missing core commands but the document %s" % (
        declared, len(computed.get(declared, [])), "claims a deviation" if claims_deviation
        else "does not declare a deviation"))
assert declared in text, "document does not name the declared version"

print("PASS: core gap matches the document (declared %s: %d missing, deviation %s)" % (
    declared, len(computed.get(declared, [])), "declared" if claims_deviation else "none"))
