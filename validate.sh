#!/usr/bin/env bash
set -euo pipefail

# Correctness validation.
#
#   Test 0: unit tests (kernel orientation, edge/interior split vs a textbook
#           reference, clipping, argument validation)
#   Test 1: identity kernel -> output must equal input, every -O level / thread count
#   Test 2: arbitrary kernel -> every -O level / thread count must agree bit-for-bit
#   Test 3: GPU vs CPU -> must agree within 1 LSB (double vs float accumulation)
#
# Override the sweep with env vars, e.g.:
#   SAMPLE_SIZES="1000 100000" THREAD_COUNTS="1 8" ./validate.sh

source "$(dirname "$0")/scripts/common.sh"

read -r -a SAMPLE_SIZES  <<< "${SAMPLE_SIZES:-1000 1033 10000 100000 1000000 10000000}"
read -r -a OPT_LEVELS    <<< "${OPT_LEVELS:-0 1 2 3}"
read -r -a THREAD_COUNTS <<< "${THREAD_COUNTS:-1 2 4 8 12}"

KERNEL_IDENTITY="1.0"
# Deliberately asymmetric: a symmetric kernel cannot detect a reversed kernel.
KERNEL_ARBITRARY="0.05,0.1,0.2,0.35,0.2,0.1"
# CPU accumulates in double, the GPU in float, so exact equality is not expected.
GPU_TOLERANCE=1

echo "==================================="
echo "  Convolution Validation Suite"
echo "==================================="
echo ""

detect_toolchain
echo "Building..."
for LEVEL in "${OPT_LEVELS[@]}"; do
  build_cpu "$LEVEL" "${BUILD_DIR}/Convolution_O${LEVEL}"
done

WAV_COMPARE="${BUILD_DIR}/wav_compare"
build_tool "${SRC_DIR}/src/utilities/wav_compare.cpp" "$WAV_COMPARE"
build_tool "${SRC_DIR}/src/utilities/wav_generator.cpp" "${BUILD_DIR}/wav_generator"

UNIT_TEST="${BUILD_DIR}/convolution_test"
if needs_rebuild "$UNIT_TEST" "${SRC_DIR}/src/utilities/convolution_test.cpp" \
                 "${SRC_DIR}/src/convolution.cpp" "${SRC_DIR}/src/convolution.hpp"; then
  echo "  Building convolution_test"
  "$CXX" -std=c++23 -O2 ${ARCH_FLAGS[@]+"${ARCH_FLAGS[@]}"} -I"${SRC_DIR}/src" \
    "${SRC_DIR}/src/utilities/convolution_test.cpp" "${SRC_DIR}/src/convolution.cpp" \
    ${OMP_FLAGS[@]+"${OMP_FLAGS[@]}"} -o "$UNIT_TEST"
fi

GPU_BINARY="${BUILD_DIR}/Convolution_GPU"
GPU_AVAILABLE=true
build_gpu "$GPU_BINARY" || GPU_AVAILABLE=false

echo "✓ All binaries ready"
echo ""

OVERALL_PASS=true
SCRATCH="$(mktemp -d)"
trap 'rm -rf "$SCRATCH"' EXIT

# ============================================================
# TEST 0: unit tests
# ============================================================
echo "========================================="
echo "  TEST 0: Unit tests"
echo "========================================="
if "$UNIT_TEST"; then
  echo "✓ TEST 0 PASSED"
else
  echo "✗ TEST 0 FAILED"
  OVERALL_PASS=false
fi
echo ""

for N in "${SAMPLE_SIZES[@]}"; do
  if ! INPUT="$(ensure_input "$N")"; then
    echo "!! could not prepare input for N=$N" >&2
    OVERALL_PASS=false
    continue
  fi

  echo "========================================="
  echo "  Testing N=$N"
  echo "========================================="
  echo ""

  # --- TEST 1: identity kernel -----------------------------------------
  echo "TEST 1: Identity Kernel (${KERNEL_IDENTITY})"
  echo "-----------------------------------"
  TEST1_PASS=true
  for LEVEL in "${OPT_LEVELS[@]}"; do
    for THREADS in "${THREAD_COUNTS[@]}"; do
      OUTPUT="${SCRATCH}/identity_O${LEVEL}_T${THREADS}.wav"
      if ! "${BUILD_DIR}/Convolution_O${LEVEL}" -i "$INPUT" -o "$OUTPUT" \
             --kernel "$KERNEL_IDENTITY" --threads "$THREADS" >/dev/null 2>&1; then
        echo "  ✗ O${LEVEL} T${THREADS}: run failed"
        TEST1_PASS=false; OVERALL_PASS=false; continue
      fi
      if RESULT="$("$WAV_COMPARE" "$INPUT" "$OUTPUT")" && [[ "$RESULT" == IDENTICAL* ]]; then
        echo "  ✓ O${LEVEL} T${THREADS}: PASS"
      else
        echo "  ✗ O${LEVEL} T${THREADS}: FAIL - ${RESULT:-comparison failed}"
        TEST1_PASS=false; OVERALL_PASS=false
      fi
      rm -f "$OUTPUT"
    done
  done
  $TEST1_PASS && echo "✓ TEST 1 PASSED for N=$N" || echo "✗ TEST 1 FAILED for N=$N"
  echo ""

  # --- TEST 2: arbitrary kernel, all configs must agree ----------------
  echo "TEST 2: Arbitrary Kernel (${KERNEL_ARBITRARY})"
  echo "-----------------------------------"
  TEST2_PASS=true
  REFERENCE="${SCRATCH}/arbitrary_reference.wav"
  "${BUILD_DIR}/Convolution_O0" -i "$INPUT" -o "$REFERENCE" \
    --kernel "$KERNEL_ARBITRARY" --threads 1 >/dev/null 2>&1

  for LEVEL in "${OPT_LEVELS[@]}"; do
    for THREADS in "${THREAD_COUNTS[@]}"; do
      [[ "$LEVEL" -eq 0 && "$THREADS" -eq 1 ]] && continue
      OUTPUT="${SCRATCH}/arbitrary_O${LEVEL}_T${THREADS}.wav"
      if ! "${BUILD_DIR}/Convolution_O${LEVEL}" -i "$INPUT" -o "$OUTPUT" \
             --kernel "$KERNEL_ARBITRARY" --threads "$THREADS" >/dev/null 2>&1; then
        echo "  ✗ O${LEVEL} T${THREADS}: run failed"
        TEST2_PASS=false; OVERALL_PASS=false; continue
      fi
      if RESULT="$("$WAV_COMPARE" "$REFERENCE" "$OUTPUT")" && [[ "$RESULT" == IDENTICAL* ]]; then
        echo "  ✓ O${LEVEL} T${THREADS}: PASS"
      else
        echo "  ✗ O${LEVEL} T${THREADS}: FAIL - ${RESULT:-comparison failed}"
        TEST2_PASS=false; OVERALL_PASS=false
      fi
      rm -f "$OUTPUT"
    done
  done
  $TEST2_PASS && echo "✓ TEST 2 PASSED for N=$N" || echo "✗ TEST 2 FAILED for N=$N"
  echo ""

  # --- TEST 3: GPU vs CPU ----------------------------------------------
  echo "TEST 3: GPU vs CPU (tolerance ${GPU_TOLERANCE} LSB)"
  echo "-----------------------------------"
  if $GPU_AVAILABLE; then
    GPU_OUTPUT="${SCRATCH}/gpu.wav"
    if ! "$GPU_BINARY" -i "$INPUT" -o "$GPU_OUTPUT" \
           --kernel "$KERNEL_ARBITRARY" >/dev/null 2>&1; then
      echo "  ✗ GPU run failed"
      OVERALL_PASS=false
    elif RESULT="$("$WAV_COMPARE" "$REFERENCE" "$GPU_OUTPUT" "$GPU_TOLERANCE")"; then
      echo "  ✓ GPU: PASS - $RESULT"
      echo "✓ TEST 3 PASSED for N=$N"
    else
      echo "  ✗ GPU: FAIL - $RESULT"
      OVERALL_PASS=false
      echo "✗ TEST 3 FAILED for N=$N"
    fi
    rm -f "$GPU_OUTPUT"
  else
    echo "  - skipped (no Metal toolchain)"
  fi
  rm -f "$REFERENCE"
  echo ""
done

echo "========================================="
echo "  VALIDATION SUMMARY"
echo "========================================="
if $OVERALL_PASS; then
  echo "✓ ALL TESTS PASSED"
  exit 0
fi
echo "✗ SOME TESTS FAILED - see details above."
exit 1
