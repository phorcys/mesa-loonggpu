#!/bin/sh
# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT
#
# Hardware gate for the LoongGPU Gallium driver.  Unlike tools/run-loonggpu-suites.sh
# this needs a real render node and is never part of an automatic host gate.
#
#   tools/run-loonggpu-hw.sh [-C BUILD_DIR] [-n RENDER_NODE]
#
# RENDER_NODE defaults to $LOONG_RENDER_NODE or /dev/dri/renderD128.  Exit 77 (the
# Meson skip code) means the node is missing, so CI without a device stays green.
set -eu

build=build
node=${LOONG_RENDER_NODE:-/dev/dri/renderD128}
while [ $# -gt 0 ]; do
	case $1 in
	-C) build=$2; shift 2 ;;
	-n) node=$2; shift 2 ;;
	*) echo "usage: $0 [-C BUILD_DIR] [-n RENDER_NODE]" >&2; exit 2 ;;
	esac
done

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
if [ ! -e "$node" ]; then
	echo "$0: no render node at $node (skipping)" >&2
	exit 77
fi

# The shader cache would serve binaries from another build; the smoke tests have to
# exercise this tree's compiler against the kernel that is actually running.
ninja -C "$root/$build" loong_drm_smoke loong_render_smoke loong_texture_smoke loong_state_smoke >/dev/null 2>&1 || true

run() {
	env MESA_SHADER_CACHE_DISABLE=true LOONG_RENDER_NODE="$node" \
		"$root/$build/src/gallium/drivers/loong/$1"
}

echo '== Gallium device, buffer and dma-buf probe'
run loong_drm_smoke
echo '== Gallium render smoke (clear, triangle draw, readback)'
run loong_render_smoke
echo '== Gallium texture sampling (2x2 texture, nearest sampler, readback)'
run loong_texture_smoke
echo '== Gallium depth test and alpha blending (Z32 depth buffer, four draws)'
run loong_state_smoke
