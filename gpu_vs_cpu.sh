#!/usr/bin/env bash
set -eo pipefail

# GPU vs CPU Comparison: Run convolution on both GPU and optimized CPU
# GPU: Metal 30 cores
# CPU: -O3 optimization with 12 threads

SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${SRC_DIR}/build"
mkdir -p "$BUILD_DIR"

KERNEL="${1:-0.15,0.2,0.3,0.3,0.2,0.15}"
SAMPLE_SIZES=(1000 10000 100000 1000000 10000000 100000000 1000000000 10000000000)

echo "========================================="
echo "  GPU vs Optimized CPU Comparison"
echo "========================================="
echo "Kernel: $KERNEL"
echo "GPU: Metal (30 cores)"
echo "CPU: -O3, 12 threads"
echo ""

# Build GPU binary
GPU_BINARY="${BUILD_DIR}/Convolution_GPU"
if [[ ! -f "$GPU_BINARY" ]]; then
  echo "Building GPU variant..."
  
  # Compile Metal shader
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
  
  clang++ -std=c++23 -O3 \
    -fPIC \
    -fobjc-arc \
    -framework Metal \
    -framework Foundation \
    -I"${SRC_DIR}/src" \
    "${SRC_DIR}/gpgpu/main.mm" \
    "${SRC_DIR}/src/wav.cpp" \
    "${SRC_DIR}/src/cli.cpp" \
    -o "$GPU_BINARY" 2>&1 || { echo "GPU build failed!"; exit 1; }
fi

# Build optimized CPU binary (O3, 12 threads)
CPU_BINARY="${BUILD_DIR}/Convolution_O3_12T"
if [[ ! -f "$CPU_BINARY" ]]; then
  echo "Building optimized CPU variant..."
  g++-15 -std=c++23 -O3 \
    -march=native \
    -fopenmp \
    -I"${SRC_DIR}/src" \
    "${SRC_DIR}/main.cpp" \
    "${SRC_DIR}/src/wav.cpp" \
    "${SRC_DIR}/src/convolution.cpp" \
    "${SRC_DIR}/src/cli.cpp" \
    -o "$CPU_BINARY" 2>&1 || { echo "CPU build failed!"; exit 1; }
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

echo "✓ All binaries ready"
echo ""

AUDIO_INPUT="${SRC_DIR}/audio/input"
AUDIO_OUTPUT="${SRC_DIR}/audio/output"
mkdir -p "$AUDIO_INPUT"
mkdir -p "$AUDIO_OUTPUT"

echo "N          | GPU Time (ms) | CPU Time (ms) | Speedup"
echo "-----------|---------------|---------------|--------"

for N in "${SAMPLE_SIZES[@]}"; do
  INPUT="${AUDIO_INPUT}/input_${N}.wav"
  OUTPUT_GPU="${AUDIO_OUTPUT}/output_gpu_${N}.wav"
  OUTPUT_CPU="${AUDIO_OUTPUT}/output_cpu_${N}.wav"
  
  # Generate input if needed
  if [[ ! -f "$INPUT" ]]; then
    echo "Generating input with N=$N..." >&2
    "$GENERATOR" "$N" "$INPUT" sine > /dev/null 2>&1
  fi
  
  if [[ ! -f "$INPUT" ]]; then
    continue
  fi
  
  # Run GPU convolution (with detailed error output)
  GPU_TIME=$("$GPU_BINARY" -i "$INPUT" -o "$OUTPUT_GPU" --kernel "$KERNEL" 2>&1)
  GPU_EXIT_CODE=$?
  
  if [[ $GPU_EXIT_CODE -ne 0 ]]; then
    echo "GPU FAILED with exit code $GPU_EXIT_CODE:" >&2
    echo "$GPU_TIME" >&2
    GPU_TIME="ERROR"
  fi
  
  # Run CPU convolution with 12 threads
  CPU_TIME=$(OMP_NUM_THREADS=12 "$CPU_BINARY" -i "$INPUT" -o "$OUTPUT_CPU" --kernel "$KERNEL" --threads 12 2>&1 || echo "ERROR")
  
  # Calculate speedup
  if [[ "$GPU_TIME" != "ERROR" ]] && [[ "$CPU_TIME" != "ERROR" ]]; then
    # Extract only the last line and strip 'ms' suffix
    GPU_NUM=$(echo "$GPU_TIME" | tail -1 | sed 's/ms//g' | tr -d ' \n')
    CPU_NUM=$(echo "$CPU_TIME" | tail -1 | sed 's/ms//g' | tr -d ' \n')
    
    # Check if we got valid numbers
    if [[ "$GPU_NUM" =~ ^[0-9]+\.?[0-9]*$ ]] && [[ "$CPU_NUM" =~ ^[0-9]+\.?[0-9]*$ ]]; then
      SPEEDUP=$(echo "scale=2; $CPU_NUM / $GPU_NUM" | bc -l)
      printf "%-10s | %-13s | %-13s | %.2fx\n" "$N" "${GPU_NUM}ms" "${CPU_NUM}ms" "$SPEEDUP"
    else
      printf "%-10s | PARSE_ERROR (GPU:'%s' CPU:'%s')\n" "$N" "$GPU_NUM" "$CPU_NUM"
    fi
  else
    printf "%-10s | %-13s | %-13s | ERROR\n" "$N" "$GPU_TIME" "$CPU_TIME"
  fi
  
  # Clean up outputs
  rm -f "$OUTPUT_GPU" "$OUTPUT_CPU"
done

echo ""
echo "✓ Comparison complete"
