# SPDX-License-Identifier: MIT
"""Keep real GPU submissions opt-in when running the offline test suite."""
import os
import sys

if os.environ.get("LG200_SPARSE_TESTS") != "1":
    sys.exit(77)

os.execv(sys.argv[1], sys.argv[1:])
