#!/usr/bin/env bash
set -eo pipefail

# GPU Benchmark: Run Metal-based GPU convolution for all N sizes

SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${SRC_DIR}/build"
mkdir -p "$BUILD_DIR"

KERNEL="${1:-0.15,0.2,0.3,0.3,0.2,0.15}"
SAMPLE_SIZES=(1000 10000 100000 1000000 10000000 100000000 1000000000 10000000000)

echo "========================================="
echo "  GPU Benchmark (Metal, 1 GPU core)"
echo "========================================="
echo "Kernel: $KERNEL"
echo "SAMPLE_SIZES: ${SAMPLE_SIZES[@]}"
echo ""

# Build GPU binary
GPU_BINARY="${BUILD_DIR}/Convolution_GPU"
echo "GPU_BINARY will be: $GPU_BINARY"
if [[ ! -f "$GPU_BINARY" ]]; then
  echo "Building GPU variant..."
  
  # First compile Metal shader
  METAL_LIB="${BUILD_DIR}/default.metallib"
  if [[ ! -f "$METAL_LIB" ]]; then
    echo "  Compiling Metal shader..."
    xcrun -sdk macosx metal \
      -c "${SRC_DIR}/gpgpu/convolve_gpu_heavy.metal" \
      -o "${BUILD_DIR}/convolve.air" 2>&1 || { echo "Metal compilation failed!"; exit 1; }
    
    xcrun -sdk macosx metallib \
      "${BUILD_DIR}/convolve.air" \
      -o "$METAL_LIB" 2>&1 || { echo "Metallib creation failed!"; exit 1; }
  fi
  
  # Compile C++ with Metal frameworks
  clang++ -std=c++23 -O3 \
    -fPIC \
    -fobjc-arc \
    -framework Metal \
    -framework Foundation \
    -I"${SRC_DIR}/src" \
    "${SRC_DIR}/gpgpu/main.mm" \
    "${SRC_DIR}/src/wav.cpp" \
    "${SRC_DIR}/src/cli.cpp" \
    -o "$GPU_BINARY" 2>&1 || { echo "Build failed!"; exit 1; }
fi

# Build generator
GENERATOR="${BUILD_DIR}/wav_generator"
if [[ ! -f "$GENERATOR" ]]; then
  echo "Building wav_generator..."
  g++-15 -std=c++23 -O2 \
    -I"${SRC_DIR}/src" \
    "${SRC_DIR}/src/utilities/wav_generator.cpp" \
    "${SRC_DIR}/src/wav.cpp" \
    -o "$GENERATOR" 2>&1 || { echo "Generator build failed!"; exit 1; }
fi

echo "✓ Binaries ready"
echo ""

AUDIO_INPUT="${SRC_DIR}/audio/input"
AUDIO_OUTPUT="${SRC_DIR}/audio/output"
mkdir -p "$AUDIO_INPUT"
mkdir -p "$AUDIO_OUTPUT"

echo "N          | GPU Time (ms)"
echo "-----------|---------------"

for N in "${SAMPLE_SIZES[@]}"; do
  INPUT="${AUDIO_INPUT}/input_${N}.wav"
  OUTPUT="${AUDIO_OUTPUT}/output_gpu_${N}.wav"
  
  # Generate input if needed
  if [[ ! -f "$INPUT" ]]; then
    echo "Generating input with N=$N..." >&2
    "$GENERATOR" "$N" "$INPUT" sine > /dev/null 2>&1
  fi
  
  if [[ ! -f "$INPUT" ]]; then
    continue
  fi
  
  # Run GPU convolution
  TIME_MS=$("$GPU_BINARY" -i "$INPUT" -o "$OUTPUT" --kernel "$KERNEL" 2>&1)
  
  # Clean up output
  rm -f "$OUTPUT"
  
  # Print result
  printf "%-10s | %s\n" "$N" "$TIME_MS"
done

echo ""
echo "✓ GPU Benchmark complete"
