#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check the ICD error-contract inventory against the code it documents.

VUID-ERRORS.md lists every condition the driver actively rejects, with the error
it returns, the function that enforces it and the host test that pins it.  This
test keeps the document honest:

  * row ids are sequential, every row has the seven documented columns and names
    a VK_ERROR_* code;
  * the implementation column names a file that exists and contains the named
    function;
  * the test column names a host test file that exists and mentions that
    function (or "-" when only the code location pins the row today);
  * every literal VUID- token in the document also appears in a driver source,
    so a VUID cannot be invented by editing the document alone.
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
DRIVER = HERE.parents[2]                 # src/loonggpu
ICD = DRIVER / "vulkan"
DOC = ICD / "VUID-ERRORS.md"

text = DOC.read_text()
rows = [line for line in text.splitlines() if line.startswith("| VE-")]
assert rows, "VUID-ERRORS.md has no inventory rows"

with_test = 0
for index, line in enumerate(rows, 1):
    columns = [c.strip() for c in line.strip().strip("|").split("|")]
    assert len(columns) == 7, "row %d must have seven columns: %s" % (index, line)
    row_id, entry, condition, error, implementation, test, vuid = columns

    assert row_id == "VE-%03d" % index, "row ids must run VE-001.. in order: " + row_id
    assert entry.startswith("vk"), row_id + ": entry point must be a vk* call"
    assert condition, row_id + ": a rejected condition must be stated"
    assert error.startswith("VK_ERROR_"), row_id + ": must name a VK_ERROR_* code"

    impl_file, _, impl_func = implementation.partition(":")
    impl_path = ICD / impl_file
    assert impl_func, row_id + ": implementation must be file.c:function"
    assert impl_path.is_file(), row_id + ": missing implementation file " + impl_file
    assert impl_func in impl_path.read_text(), (
        "%s: %s does not contain %s" % (row_id, impl_file, impl_func))

    if test == "-":
        pass
    else:
        test_path = ICD / "tests" / test
        assert test_path.is_file(), row_id + ": missing host test " + test
        assert impl_func + '(' in test_path.read_text(), (
            "%s: %s does not mention %s" % (row_id, test, impl_func))
        with_test += 1

    assert vuid == "UNRESOLVED" or vuid.startswith("VUID-"), (
        row_id + ": VUID column must be a literal VUID or UNRESOLVED")

cited = sorted(set(re.findall(r"VUID-[A-Za-z0-9_-]+", text)))
sources = list(ICD.glob("*.c"))
for token in cited:
    assert any(token in source.read_text() for source in sources), (
        "documented VUID is not cited by any driver source: " + token)

assert len(rows) >= 60, "inventory should cover every API boundary, got %d" % len(rows)
assert with_test >= 40, "only %d rows are pinned by a host test" % with_test
assert cited, "the document must cite the VUID(s) already present in the code"

print("PASS: %d documented error contracts (%d with a host test), %d cited VUID(s); "
      "implementation files, functions and tests all resolve" % (
          len(rows), with_test, len(cited)))
