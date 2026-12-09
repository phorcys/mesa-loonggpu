#!/bin/sh
# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT
#
# Build and run the Vulkan hardware probes against the in-tree ICD.  Needs a real
# render node; never part of an automatic host gate.
#
#   tools/run-loonggpu-vk-hw.sh [-C BUILD_DIR] [-n RENDER_NODE] [-o OUT_DIR]
#
# The compute probes run when the selected ICD reports a compute queue.
# A graphics-only device skips that probe with exit 77.
set -eu

build=build
node=${LOONG_RENDER_NODE:-/dev/dri/renderD128}
out=${TMPDIR:-/tmp}/lg200-vk-hw
while [ $# -gt 0 ]; do
	case $1 in
	-C) build=$2; shift 2 ;;
	-n) node=$2; shift 2 ;;
	-o) out=$2; shift 2 ;;
	*) echo "usage: $0 [-C BUILD_DIR] [-n RENDER_NODE] [-o OUT_DIR]" >&2; exit 2 ;;
	esac
done

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
src=$root/src/loonggpu/icd/hardware
manifest=$root/$build/src/loonggpu/icd/loonggpu_devenv_icd.loongarch64.json
[ -e "$node" ] || { echo "$0: no render node at $node (skipping)" >&2; exit 77; }
[ -f "$manifest" ] || { echo "$0: no $manifest; build the icd first" >&2; exit 2; }

mkdir -p "$out"
cc -O2 -Wall -Wextra -Werror -o "$out/lg200_vk_probe" "$src/lg200_vk_probe.c" -lvulkan
cc -O2 -Wall -Wextra -Werror -o "$out/lg200_vk_dispatch" \
	"$src/lg200_vk_dispatch.c" -lvulkan
glslangValidator -V --target-env vulkan1.0 -o "$out/lg200_subgroup_dispatch.spv" \
	"$src/shaders/subgroup_dispatch.comp"
spirv-val --target-env vulkan1.0 "$out/lg200_subgroup_dispatch.spv"
xxd -i -n lg200_subgroup_dispatch_spv "$out/lg200_subgroup_dispatch.spv" \
	| sed '1s/^/_Alignas(4) /' > "$out/lg200_subgroup_dispatch_spv.h"
cc -O2 -Wall -Wextra -Werror -DLG200_SUBGROUP_PROBE -I"$out" \
	-o "$out/lg200_vk_subgroup_dispatch" "$src/lg200_vk_dispatch.c" -lvulkan
glslangValidator -V --target-env vulkan1.0 -o "$out/lg200_cross_engine.spv" \
	"$src/shaders/cross_engine.comp"
spirv-val --target-env vulkan1.0 "$out/lg200_cross_engine.spv"
xxd -i -n lg200_cross_engine_spv "$out/lg200_cross_engine.spv" \
	| sed '1s/^/_Alignas(4) /' > "$out/lg200_cross_engine_spv.h"
cc -O2 -Wall -Wextra -Werror -DLG200_CROSS_ENGINE_PROBE -I"$out" \
	-o "$out/lg200_vk_cross_engine" "$src/lg200_vk_dispatch.c" -lvulkan
cc -O2 -Wall -Wextra -Werror -o "$out/lg200_wsi_probe" "$src/lg200_wsi_probe.c" -lvulkan
cc -O2 -Wall -Wextra -Werror -o "$out/lg200_wsi_semantics" \
	"$src/lg200_wsi_semantics_probe.c" -lvulkan
cc -O2 -Wall -Wextra -Werror -I"$src" -o "$out/lg200_vk_triangle" \
	"$src/lg200_vk_triangle_probe.c" -lvulkan
for shader in cross_pipe_write.frag cross_pipe_read.frag cross_pipe.comp; do
	base=${shader%.*}
	glslangValidator -V --target-env vulkan1.0 \
		-o "$out/$base.spv" "$src/shaders/$shader"
	spirv-val --target-env vulkan1.0 "$out/$base.spv"
done
xxd -i -n cross_pipe_write_frag_spv "$out/cross_pipe_write.spv" \
	| sed '1s/^/_Alignas(4) /' > "$out/lg200_cross_pipe_write_frag_spv.h"
xxd -i -n cross_pipe_read_frag_spv "$out/cross_pipe_read.spv" \
	| sed '1s/^/_Alignas(4) /' > "$out/lg200_cross_pipe_read_frag_spv.h"
xxd -i -n cross_pipe_spv "$out/cross_pipe.spv" \
	| sed '1s/^/_Alignas(4) /' > "$out/lg200_cross_pipe_spv.h"
cc -O2 -Wall -Wextra -Werror -DLG200_CROSS_PIPE_PROBE -I"$out" -I"$src" \
	-o "$out/lg200_vk_cross_pipe" "$src/lg200_vk_triangle_probe.c" -lvulkan
cc -O2 -Wall -Wextra -Werror -I"$src" -o "$out/lg200_vk_query" \
	"$src/lg200_vk_query_probe.c" -lvulkan
cc -O2 -Wall -Wextra -Werror -I"$src" -o "$out/lg200_vk_textured" \
	"$src/lg200_vk_textured_probe.c" -lvulkan
cc -O2 -Wall -Wextra -Werror -I"$src" -o "$out/lg200_vk_blend" \
	"$src/lg200_vk_blend_depth_probe.c" -lvulkan
cc -O2 -Wall -Wextra -Werror -I"$src" -o "$out/lg200_vk_dynamic" \
	"$src/lg200_vk_dynamic_render_probe.c" -lvulkan
cc -O2 -Wall -Wextra -Werror -I"$src" -o "$out/lg200_vk_mrt" \
	"$src/lg200_vk_mrt_probe.c" -lvulkan
cc -O2 -Wall -Wextra -Werror -I"$src" -o "$out/lg200_vk_transfer" \
	"$src/lg200_vk_transfer_probe.c" -lvulkan
cc -O2 -Wall -Wextra -Werror -I"$src" -o "$out/lg200_vk_cache" "$src/lg200_vk_cache_probe.c" -lvulkan
# The KMS inventory needs libdrm headers; without them the probe is skipped.
if [ -e /usr/include/libdrm/drm.h ] || [ -e /usr/include/drm/drm.h ]; then
	cc -O2 -Wall -Wextra -I/usr/include/libdrm -o "$out/lg200_kms_probe" \
		"$src/lg200_kms_probe.c" -ldrm || rm -f "$out/lg200_kms_probe"
fi

# The shader cache would otherwise serve binaries from another build, and both
# variables have to name the same manifest.
MESA_SHADER_CACHE_DISABLE=true
VK_ICD_FILENAMES=$manifest
VK_DRIVER_FILES=$manifest
export MESA_SHADER_CACHE_DISABLE VK_ICD_FILENAMES VK_DRIVER_FILES

echo '== device/queue/memory/submit probe'
"$out/lg200_vk_probe"

echo '== compute dispatch probe'
run_optional_probe() {
	name=$1
	program=$2
	if "$program"; then
		return 0
	else
		status=$?
	fi
	case $status in
	77) echo "$name skipped: selected Vulkan device does not meet this probe's requirements" ;;
	*) echo "$name FAILED" >&2; exit 1 ;;
	esac
}
run_optional_probe 'dispatch probe' "$out/lg200_vk_dispatch"
echo '== subgroup ballot, vote, lane masks and gather probe'
run_optional_probe 'subgroup probe' "$out/lg200_vk_subgroup_dispatch"
echo '== cross-engine visibility probe (XDMA -> CPIPE -> XDMA -> host)'
run_optional_probe 'cross-engine probe' "$out/lg200_vk_cross_engine"

echo '== graphics probe (render pass, pipeline, triangle draw, readback)'
"$out/lg200_vk_triangle"
echo '== graphics/compute visibility probe (GPIPE -> CPIPE -> GPIPE)'
run_optional_probe 'graphics/compute visibility probe' "$out/lg200_vk_cross_pipe"

echo '== transfer probe (buffer update/fill/copy, image clear/blit)'
"$out/lg200_vk_transfer"

echo '== multiple render target probe (two colour attachments from one shader)'
"$out/lg200_vk_mrt"

echo '== dynamic rendering probe (no render pass, KHR entry points)'
run_optional_probe 'dynamic rendering probe' "$out/lg200_vk_dynamic"

echo '== depth and blend probe (depth test, three draws, alpha blending)'
"$out/lg200_vk_blend"

echo '== textured draw probe (image upload, sampler, descriptor set, sampling)'
"$out/lg200_vk_textured"

echo '== occlusion query probe (pool, begin/end around a triangle, results, reset)'
"$out/lg200_vk_query"
"$out/lg200_vk_query" --mixed-samples

echo '== headless WSI probe'
"$out/lg200_wsi_probe"

echo '== WSI semantics probe (acquire fence/semaphore, present wait, recreation)'
"$out/lg200_wsi_semantics"

echo '== pipeline cache probe (LOONGGPU_DEBUG shows hit/miss)'
LOONGGPU_DEBUG=1 "$out/lg200_vk_cache"

if [ -x "$out/lg200_kms_probe" ]; then
	echo '== KMS inventory and scanout check (TEST_ONLY, never commits)'
	"$out/lg200_kms_probe" "${KMS_NODE:-/dev/dri/card0}" --scanout || true
fi
