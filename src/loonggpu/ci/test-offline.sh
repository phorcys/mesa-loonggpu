#!/bin/sh
# SPDX-License-Identifier: MIT
set -eu

build=$(cd "${1:?expected the Meson build directory}" && pwd)
mode=${2:-suite}

case "$mode" in
   suite) meson compile -C "$build" ;;
   quick) meson compile -C "$build" lco_tests lco_fp_semantics_tests lco_encoding_check \
             lco_glsl_compile loonggpu_dev_icd ;;
   thread) meson compile -C "$build" lco_tests loonggpu_dev_icd ;;
   *) exit 2 ;;
esac

set -- "$build"/src/loonggpu/vulkan/loonggpu_devenv_icd.*.json
test "$#" -eq 1
export VK_DRIVER_FILES="$1" VK_ICD_FILENAMES="$1" MESA_SHADER_CACHE_DISABLE=true
python3 - "$1" <<'PY'
import json
import sys

with open(sys.argv[1]) as manifest:
    version = json.load(manifest)["ICD"]["api_version"]
if version != "1.3.0":
    sys.exit(f"unexpected LoongGPU development ICD version {version}")
PY

coverage() {
   compiler="$build/src/loonggpu/compiler/lco_glsl_compile"
   output="$build/meson-logs/$1"
   set -- "$compiler" "$output"
   if [ -n "${LCO_COVERAGE_BASELINE:-}" ]; then
      set -- "$@" --compare "$LCO_COVERAGE_BASELINE" --instruction-budget "${LCO_INSTRUCTION_BUDGET:-0}"
   fi
   python3 "$(dirname "$0")/../compiler/tests/lco_coverage.py" "$@"
}

unset LCO_DAG_SCHEDULE
if [ "$mode" = quick ]; then
   compiler="$build/src/loonggpu/compiler"
   # Each runner reports a missing case or a wrong result independently.
   status=0
   for name in test_loop_header_exit_values test_early_exit_phi_sources \
               test_divergent_break_values test_two_exit_loop test_mask_emit_parallel_swap \
               test_fragment_derivative_contract test_fragment_terminate_lane_stores \
               test_int64_add_rd8_carry test_int64_subtract test_compute_shared_exchange; do
      if "$compiler/lco_tests" "${name}()"; then
         echo "PASS $name"
      else
         rc=$?
         echo "FAIL $name (exit $rc)" >&2
         status=1
      fi
   done
   "$compiler/lco_encoding_check" || status=1
   "$compiler/lco_fp_semantics_tests" || status=1
   python3 "$(dirname "$0")/../compiler/tests/m0_diff.py" --mixed --quick \
      "$compiler/lco_glsl_compile" --json "$build/meson-logs/lco-quick-shapes.json" || status=1
   coverage lco-quick-coverage.json || status=1
   exit "$status"
fi

if [ "$mode" = thread ]; then
   log="$build/meson-logs/lco-thread.txt"
   if "$build/src/loonggpu/compiler/lco_tests" 'test_compiler_concurrent_compiles()' >"$log" 2>&1; then
      cat "$log"
   else
      cat "$log" >&2
      if grep -q 'WARNING: ThreadSanitizer: data race' "$log"; then
         echo "ThreadSanitizer reported a data race" >&2
      elif grep -q 'FATAL: ThreadSanitizer:' "$log"; then
         echo "ThreadSanitizer runtime failed to start or execute the test" >&2
      fi
      exit 1
   fi
   exit 0
fi

run_suites() {
   meson test -C "$build" --no-rebuild --print-errorlogs --logbase "$1" \
      --suite loonggpu --suite loonggpu-offline
}
run_suites lco-default
coverage lco-coverage.json
