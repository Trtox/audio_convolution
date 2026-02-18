#!/usr/bin/env bash
set -euo pipefail

# Comprehensive benchmark script testing different input sizes (N)
# Tests N ∈ {10^3, 10^4, 10^5, 10^6, 10^7, 10^8, 10^9}

SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
KERNEL="${1:-0.15,0.2,0.3,0.3,0.2,0.15}"
RUNS="${2:-5}"

BUILD_DIR="${SRC_DIR}/build"
mkdir -p "$BUILD_DIR"

AUDIO_INPUT="${SRC_DIR}/audio/input"
AUDIO_OUTPUT="${SRC_DIR}/audio/output"
mkdir -p "$AUDIO_INPUT"
mkdir -p "$AUDIO_OUTPUT"

RESULTS_ROOT="${SRC_DIR}/results"
mkdir -p "$RESULTS_ROOT"

# Sample sizes to test
SAMPLE_SIZES=(1000 10000 100000 1000000 10000000 100000000 1000000000)
OPT_LEVELS=(0 1 2 3)
THREAD_COUNTS=(1 2 4 8 12)

echo "==================================="
echo "  Full Benchmark Suite"
echo "==================================="
echo "Kernel: $KERNEL"
echo "Runs per config: $RUNS"
echo "Sample sizes: ${SAMPLE_SIZES[@]}"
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
echo "✓ All binaries ready"
echo ""

# Main benchmark loop
for N in "${SAMPLE_SIZES[@]}"; do
  RESULTS_DIR="${RESULTS_ROOT}/Audio_${N}"
  mkdir -p "$RESULTS_DIR"
  
  # Save kernel info
  echo "$KERNEL" > "${RESULTS_DIR}/kernel.txt"
  
  # Initialize results CSV for this N
  RESULTS_CSV="${RESULTS_DIR}/results.csv"
  echo "OptLevel,Threads,Run,TimeMs" > "$RESULTS_CSV"
  
  SUMMARY_CSV="${RESULTS_DIR}/summary.csv"
  echo "OptLevel,Threads,AvgMs,VarianceMs2" > "$SUMMARY_CSV"
  
  INPUT_WAV="${AUDIO_INPUT}/input_${N}.wav"
  OUTPUT_WAV="${AUDIO_OUTPUT}/output_${N}.wav"
  
  # Generate input file if it doesn't exist
  if [[ ! -f "$INPUT_WAV" ]]; then
    echo "Generating input with N=$N samples..."
    "$GENERATOR" "$N" "$INPUT_WAV" sine
  else
    echo "Using existing input: $INPUT_WAV"
  fi
  
  for LEVEL in "${OPT_LEVELS[@]}"; do
    BINARY="${BUILD_DIR}/Convolution_O${LEVEL}"
    
    for THREADS in "${THREAD_COUNTS[@]}"; do
      echo "=== N=$N, O${LEVEL}, T=${THREADS} ==="
      
      times=()
      for ((run=1; run<=RUNS; run++)); do
        TIME_MS=$("$BINARY" -i "$INPUT_WAV" -o "$OUTPUT_WAV" --kernel "$KERNEL" --threads "$THREADS" 2>/dev/null || echo "ERROR")
        
        if [[ "$TIME_MS" == "ERROR" ]]; then
          echo "  Run ${run}/${RUNS}: FAILED"
          continue
        fi
        
        echo "O${LEVEL},${THREADS},${run},${TIME_MS}" >> "$RESULTS_CSV"
        echo "  Run ${run}/${RUNS}: ${TIME_MS}"
        
        # Strip 'ms' suffix
        TIME_NUM="${TIME_MS//ms/}"
        times+=("$TIME_NUM")
        
        # Clean up output
        rm -f "$OUTPUT_WAV"
      done
      
      # Calculate stats if we have data
      if [[ ${#times[@]} -gt 0 ]]; then
        sum=0
        for t in "${times[@]}"; do
          sum=$(echo "$sum + $t" | bc -l)
        done
        avg=$(echo "scale=6; $sum / ${#times[@]}" | bc -l)
        
        sum_sq_diff=0
        for t in "${times[@]}"; do
          diff=$(echo "$t - $avg" | bc -l)
          sq_diff=$(echo "$diff * $diff" | bc -l)
          sum_sq_diff=$(echo "$sum_sq_diff + $sq_diff" | bc -l)
        done
        variance=$(echo "scale=6; $sum_sq_diff / ${#times[@]}" | bc -l)
        
        echo "O${LEVEL},${THREADS},${avg},${variance}" >> "$SUMMARY_CSV"
        echo "  Average: ${avg} ms, Variance: ${variance} ms^2"
      fi
      
      echo ""
    done
  done
  
  echo "✓ Completed N=$N, results saved in ${RESULTS_DIR}"
  echo ""
done

echo ""
echo "==================================="
echo "  CPU Benchmark Complete"
echo "==================================="
echo "All results saved in: $RESULTS_ROOT"
echo "Structure: results/Audio_{N}/results.csv, summary.csv, kernel.txt"
echo ""

# GPU Benchmark
echo ""
echo "==================================="
echo "  GPU Benchmark (Metal)"
echo "==================================="

# Build GPU binary
GPU_BINARY="${BUILD_DIR}/Convolution_GPU"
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
    -o "$GPU_BINARY" 2>&1 || { echo "GPU build failed!"; exit 1; }
fi

echo "✓ GPU Binary ready"
echo ""

# GPU benchmarking loop
GPU_RESULTS_DIR="${RESULTS_ROOT}/GPU_Results"
mkdir -p "$GPU_RESULTS_DIR"

GPU_RESULTS_CSV="${GPU_RESULTS_DIR}/results.csv"
echo "N,TimeMs" > "$GPU_RESULTS_CSV"

echo "N          | GPU Time (ms)"
echo "-----------|---------------"

for N in "${SAMPLE_SIZES[@]}"; do
  INPUT="${AUDIO_INPUT}/input_${N}.wav"
  OUTPUT="${AUDIO_OUTPUT}/output_gpu_${N}.wav"
  
  if [[ ! -f "$INPUT" ]]; then
    echo "Input N=$N not found, skipping"
    continue
  fi
  
  # Run GPU convolution
  TIME_MS=$("$GPU_BINARY" -i "$INPUT" -o "$OUTPUT" --kernel "$KERNEL" 2>&1)
  
  # Clean up output
  rm -f "$OUTPUT"
  
  # Save result
  echo "$N,$TIME_MS" >> "$GPU_RESULTS_CSV"
  
  # Print result
  printf "%-10s | %s\n" "$N" "$TIME_MS"
done

echo ""
echo "✓ GPU Benchmark complete"
echo "GPU results saved to: $GPU_RESULTS_CSV"
echo ""
echo "==================================="
echo "  Full Benchmark Complete"
echo "==================================="
echo "CPU results saved in: $RESULTS_ROOT"
echo "GPU results saved in: $GPU_RESULTS_DIR"
echo ""
echo "To generate plots for each N:"
echo "  for dir in results/Audio_*/; do"
echo "    python3 plot_results.py \"\${dir}/summary.csv\""
echo "  done"
