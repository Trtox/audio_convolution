#!/usr/bin/env bash
set -euo pipefail

# Comprehensive benchmark across input sizes, optimization levels and threads.
# Usage: ./run_bench_full.sh [kernel] [runs]

source "$(dirname "$0")/scripts/common.sh"

KERNEL="${1:-0.15,0.2,0.3,0.3,0.2,0.15}"
RUNS="${2:-5}"
WARMUP="${WARMUP:-1}"

# Overridable so a trial run does not overwrite a previous set of results.
RESULTS_ROOT="${RESULTS_ROOT:-${SRC_DIR}/results}"
mkdir -p "$RESULTS_ROOT"

# 10^9 samples is a 2 GB WAV; keep it opt-in via SAMPLE_SIZES rather than
# spending hours on it (and silently recording nothing) by default.
read -r -a SAMPLE_SIZES <<< "${SAMPLE_SIZES:-1000 10000 100000 1000000 10000000 100000000}"
read -r -a OPT_LEVELS   <<< "${OPT_LEVELS:-0 1 2 3}"
read -r -a THREAD_COUNTS <<< "${THREAD_COUNTS:-1 2 4 8 12}"

echo "==================================="
echo "  Full Benchmark Suite"
echo "==================================="
echo "Kernel:        $KERNEL"
echo "Runs/config:   $RUNS  (plus $WARMUP warmup)"
echo "Sample sizes:  ${SAMPLE_SIZES[*]}"
echo ""

detect_toolchain
echo "Building optimization variants..."
for LEVEL in "${OPT_LEVELS[@]}"; do
  build_cpu "$LEVEL" "${BUILD_DIR}/Convolution_O${LEVEL}"
done
echo "✓ All binaries ready"
echo ""

FAILURES=0

for N in "${SAMPLE_SIZES[@]}"; do
  RESULTS_DIR="${RESULTS_ROOT}/Audio_${N}"
  mkdir -p "$RESULTS_DIR"
  echo "$KERNEL" > "${RESULTS_DIR}/kernel.txt"

  RESULTS_CSV="${RESULTS_DIR}/results.csv"
  SUMMARY_CSV="${RESULTS_DIR}/summary.csv"
  echo "OptLevel,Threads,Run,TimeMs" > "$RESULTS_CSV"
  echo "OptLevel,Threads,AvgMs,VarianceMs2" > "$SUMMARY_CSV"

  if ! INPUT_WAV="$(ensure_input "$N")"; then
    echo "!! Could not generate input for N=$N, skipping" >&2
    FAILURES=$((FAILURES + 1))
    continue
  fi
  OUTPUT_WAV="${AUDIO_OUTPUT}/output_${N}.wav"

  for LEVEL in "${OPT_LEVELS[@]}"; do
    BINARY="${BUILD_DIR}/Convolution_O${LEVEL}"

    for THREADS in "${THREAD_COUNTS[@]}"; do
      echo "=== N=$N, O${LEVEL}, T=${THREADS} ==="

      # One process launch, RUNS measured iterations after WARMUP unmeasured
      # ones: the OpenMP thread team and page cache are warm for every
      # recorded number, and per-run WAV I/O is no longer in the way.
      if ! RAW="$("$BINARY" -i "$INPUT_WAV" -o "$OUTPUT_WAV" \
                    --kernel "$KERNEL" --threads "$THREADS" \
                    --warmup "$WARMUP" --runs "$RUNS" 2>&1)"; then
        echo "  FAILED: $RAW" >&2
        FAILURES=$((FAILURES + 1))
        rm -f "$OUTPUT_WAV"
        continue
      fi

      times=()
      run=0
      while IFS= read -r line; do
        [[ "$line" == *ms ]] || continue
        run=$((run + 1))
        t="${line%ms}"
        times+=("$t")
        echo "O${LEVEL},${THREADS},${run},${t}" >> "$RESULTS_CSV"
        echo "  Run ${run}/${RUNS}: ${t} ms"
      done <<< "$RAW"

      rm -f "$OUTPUT_WAV"

      if [[ ${#times[@]} -gt 0 ]]; then
        read -r avg variance <<< "$(mean_variance "${times[@]}")"
        echo "O${LEVEL},${THREADS},${avg},${variance}" >> "$SUMMARY_CSV"
        echo "  Average: ${avg} ms, Variance: ${variance} ms^2"
      else
        echo "  No timings parsed" >&2
        FAILURES=$((FAILURES + 1))
      fi
      echo ""
    done
  done

  echo "✓ Completed N=$N -> ${RESULTS_DIR}"
  echo ""
done

echo "==================================="
echo "  GPU Benchmark (Metal)"
echo "==================================="

GPU_BINARY="${BUILD_DIR}/Convolution_GPU"
if build_gpu "$GPU_BINARY"; then
  GPU_RESULTS_DIR="${RESULTS_ROOT}/GPU_Results"
  mkdir -p "$GPU_RESULTS_DIR"
  GPU_RESULTS_CSV="${GPU_RESULTS_DIR}/results.csv"
  echo "N,Run,TimeMs" > "$GPU_RESULTS_CSV"
  GPU_SUMMARY_CSV="${GPU_RESULTS_DIR}/summary.csv"
  echo "N,AvgMs,VarianceMs2" > "$GPU_SUMMARY_CSV"

  echo "N          | GPU Time (ms)"
  echo "-----------|---------------"

  for N in "${SAMPLE_SIZES[@]}"; do
    INPUT="${AUDIO_INPUT}/input_${N}.wav"
    OUTPUT="${AUDIO_OUTPUT}/output_gpu_${N}.wav"
    [[ -f "$INPUT" ]] || continue

    if ! RAW="$("$GPU_BINARY" -i "$INPUT" -o "$OUTPUT" --kernel "$KERNEL" \
                  --warmup "$WARMUP" --runs "$RUNS" 2>&1)"; then
      echo "!! GPU failed at N=$N: $RAW" >&2
      FAILURES=$((FAILURES + 1))
      rm -f "$OUTPUT"
      continue
    fi
    rm -f "$OUTPUT"

    times=()
    run=0
    while IFS= read -r line; do
      [[ "$line" == *ms ]] || continue
      run=$((run + 1))
      t="${line%ms}"
      times+=("$t")
      echo "${N},${run},${t}" >> "$GPU_RESULTS_CSV"
    done <<< "$RAW"

    if [[ ${#times[@]} -gt 0 ]]; then
      read -r avg variance <<< "$(mean_variance "${times[@]}")"
      echo "${N},${avg},${variance}" >> "$GPU_SUMMARY_CSV"
      printf "%-10s | %s\n" "$N" "$avg"
    fi
  done
  echo ""
  echo "✓ GPU results -> $GPU_RESULTS_DIR"
else
  echo "GPU build unavailable; skipping GPU benchmark." >&2
fi

echo ""
echo "==================================="
echo "  Full Benchmark Complete"
echo "==================================="
echo "Results in: $RESULTS_ROOT"
if [[ $FAILURES -gt 0 ]]; then
  echo "!! $FAILURES configuration(s) failed - see messages above." >&2
  exit 1
fi
echo "Generate plots with:  python3 plot_results.py"
