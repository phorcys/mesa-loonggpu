#!/bin/sh
# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT
#
# Fixed gate for the two loonggpu test suites.
#
#   tools/run-loonggpu-suites.sh [-C BUILD_DIR]
#
# Bounded parallelism is deliberate: several cases model concurrency with real
# threads and eventfds, and an unbounded -j makes them exceed their own alarms
# under load instead of failing (see WORKLOG.md).  Exit status is meson's.
set -eu

build=build
while [ $# -gt 0 ]; do
	case $1 in
	-C) build=$2; shift 2 ;;
	*) echo "usage: $0 [-C BUILD_DIR]" >&2; exit 2 ;;
	esac
done

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
exec meson test -C "$root/$build" --suite loonggpu --suite loonggpu-offline \
	--num-processes 2 --print-errorlogs
