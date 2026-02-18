#!/usr/bin/env bash
set -euo pipefail

# Validation script to verify all algorithm variants produce correct results
# Tests all sample sizes and optimization levels
# Test 1: Identity kernel (1.0) - outputs must match input exactly
# Test 2: Arbitrary kernel - all outputs must be identical to each other

SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${SRC_DIR}/build"
mkdir -p "$BUILD_DIR"

AUDIO_INPUT="${SRC_DIR}/audio/input"
AUDIO_OUTPUT="${SRC_DIR}/audio/output"
mkdir -p "$AUDIO_INPUT"
mkdir -p "$AUDIO_OUTPUT"

# Sample sizes to test (same as benchmark)
SAMPLE_SIZES=(1000 10000 100000 1000000 10000000 100000000)
OPT_LEVELS=(0 1 2 3)
THREAD_COUNTS=(1 2 4 8 12)

echo "==================================="
echo "  Convolution Validation Suite"
echo "==================================="
echo ""

# Build all optimization levels
echo "Building all optimization variants..."
for LEVEL in "${OPT_LEVELS[@]}"; do
  BINARY="${BUILD_DIR}/Convolution_O${LEVEL}"
  if [[ ! -f "$BINARY" ]]; then
    echo "  Building -O${LEVEL}..."
    g++-15 -std=c++23 -O${LEVEL} \
      -march=native \
      -fopenmp \
      -I"${SRC_DIR}/src" \
      "${SRC_DIR}/main.cpp" \
      "${SRC_DIR}/src/wav.cpp" \
      "${SRC_DIR}/src/convolution.cpp" \
      "${SRC_DIR}/src/cli.cpp" \
      -o "$BINARY"
  fi
done

# Build WAV comparison tool
WAV_COMPARE="${BUILD_DIR}/wav_compare"
if [[ ! -f "$WAV_COMPARE" ]]; then
  echo "  Building wav_compare tool..."
  g++-15 -std=c++23 -O2 \
    -I"${SRC_DIR}/src" \
    "${SRC_DIR}/src/utilities/wav_compare.cpp" \
    "${SRC_DIR}/src/wav.cpp" \
    -o "$WAV_COMPARE"
fi

echo "✓ All binaries ready"
echo ""

# Build generator
GENERATOR="${BUILD_DIR}/wav_generator"
if [[ ! -f "$GENERATOR" ]]; then
  echo "Building wav_generator..."
  g++-15 -std=c++23 -O2 \
    -I"${SRC_DIR}/src" \
    "${SRC_DIR}/src/utilities/wav_generator.cpp" \
    "${SRC_DIR}/src/wav.cpp" \
    -o "$GENERATOR"
fi

echo "✓ Generator ready"
echo ""

# ============================================================
# Main validation loop over all sample sizes
# ============================================================
OVERALL_PASS=true

for N in "${SAMPLE_SIZES[@]}"; do
  INPUT="${AUDIO_INPUT}/input_${N}.wav"
  
  # Generate input file if it doesn't exist
  if [[ ! -f "$INPUT" ]]; then
    echo "Generating input with N=$N samples..."
    "$GENERATOR" "$N" "$INPUT" sine
  fi
  
  echo ""
  echo "========================================="
  echo "  Testing N=$N"
  echo "========================================="
  echo ""

# ============================================================
# TEST 1: Identity kernel (output should equal input)
# ============================================================
echo "TEST 1: Identity Kernel (1.0)"
echo "-----------------------------------"
KERNEL_IDENTITY="1.0"
TEST1_PASS=true

for LEVEL in "${OPT_LEVELS[@]}"; do
  for THREADS in "${THREAD_COUNTS[@]}"; do
    BINARY="${BUILD_DIR}/Convolution_O${LEVEL}"
    OUTPUT="${AUDIO_OUTPUT}/identity_O${LEVEL}_T${THREADS}.wav"
    
    # Run convolution
    "$BINARY" -i "$INPUT" -o "$OUTPUT" --kernel "$KERNEL_IDENTITY" --threads "$THREADS" > /dev/null 2>&1
    
    # Compare samples using wav_compare tool
    if "$WAV_COMPARE" "$INPUT" "$OUTPUT" | grep -q "IDENTICAL"; then
      echo "  ✓ O${LEVEL} T${THREADS}: PASS"
    else
      echo "  ✗ O${LEVEL} T${THREADS}: FAIL"
      TEST1_PASS=false
      OVERALL_PASS=false
    fi
  done
done

if $TEST1_PASS; then
  echo "✓ TEST 1 PASSED for N=$N"
else
  echo "✗ TEST 1 FAILED for N=$N"
fi
echo ""

# ============================================================
# TEST 2: Arbitrary kernel (all outputs must be identical)
# ============================================================
echo "TEST 2: Arbitrary Kernel"
echo "-----------------------------------"
KERNEL_ARBITRARY="0.2,0.6,0.2"
TEST2_PASS=true

# Generate reference output (O0 with 1 thread)
REFERENCE_OUTPUT="${AUDIO_OUTPUT}/arbitrary_reference.wav"
"${BUILD_DIR}/Convolution_O0" -i "$INPUT" -o "$REFERENCE_OUTPUT" --kernel "$KERNEL_ARBITRARY" --threads 1 > /dev/null 2>&1

for LEVEL in "${OPT_LEVELS[@]}"; do
  for THREADS in "${THREAD_COUNTS[@]}"; do
    # Skip reference
    if [[ "$LEVEL" -eq 0 && "$THREADS" -eq 1 ]]; then
      continue
    fi
    
    BINARY="${BUILD_DIR}/Convolution_O${LEVEL}"
    OUTPUT="${AUDIO_OUTPUT}/arbitrary_O${LEVEL}_T${THREADS}.wav"
    
    # Run convolution
    "$BINARY" -i "$INPUT" -o "$OUTPUT" --kernel "$KERNEL_ARBITRARY" --threads "$THREADS" > /dev/null 2>&1
    
    # Compare with reference using wav_compare tool
    if "$WAV_COMPARE" "$REFERENCE_OUTPUT" "$OUTPUT" | grep -q "IDENTICAL"; then
      echo "  ✓ O${LEVEL} T${THREADS}: PASS"
    else
      echo "  ✗ O${LEVEL} T${THREADS}: FAIL"
      TEST2_PASS=false
      OVERALL_PASS=false
    fi
  done
done

if $TEST2_PASS; then
  echo "✓ TEST 2 PASSED for N=$N"
else
  echo "✗ TEST 2 FAILED for N=$N"
fi
echo ""

done

# ============================================================
# SUMMARY
# ============================================================
echo "========================================="
echo "  VALIDATION SUMMARY"
echo "========================================="
if $OVERALL_PASS; then
  echo "✓ ALL TESTS PASSED"
  echo "All optimization levels and thread counts produce correct results"
  echo "across all sample sizes."
  exit 0
else
  echo "✗ SOME TESTS FAILED"
  echo "See details above for which N/O/T combinations failed."
  exit 1
fi
