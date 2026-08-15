#!/usr/bin/env bash
set -euo pipefail

# Benchmark one input file across optimization levels and thread counts.
# Usage: ./run_bench.sh <input.wav> <kernel> [runs]
# Example: ./run_bench.sh input.wav "0.2,0.6,0.2" 10

source "$(dirname "$0")/scripts/common.sh"

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <input.wav> <kernel> [runs]" >&2
  exit 1
fi

INPUT="$1"
KERNEL="$2"
RUNS="${3:-10}"
WARMUP="${WARMUP:-1}"

if [[ ! -f "$INPUT" ]]; then
  echo "Error: input file not found: $INPUT" >&2
  exit 1
fi

RESULTS_CSV="${SRC_DIR}/benchmark_results.csv"
SUMMARY_CSV="${SRC_DIR}/benchmark_summary.csv"
echo "OptLevel,Threads,Run,TimeMs" > "$RESULTS_CSV"
echo "OptLevel,Threads,AvgMs,VarianceMs2" > "$SUMMARY_CSV"

read -r -a OPT_LEVELS    <<< "${OPT_LEVELS:-0 1 2 3}"
read -r -a THREAD_COUNTS <<< "${THREAD_COUNTS:-1 2 4 8 12}"

# Single scratch output reused by every run and removed at exit; the previous
# version kept one WAV per (level, thread, run) and never cleaned up.
OUTPUT="$(mktemp "${AUDIO_OUTPUT}/bench_XXXXXX.wav")"
trap 'rm -f "$OUTPUT"' EXIT

detect_toolchain
for LEVEL in "${OPT_LEVELS[@]}"; do
  build_cpu "$LEVEL" "${BUILD_DIR}/Convolution_O${LEVEL}"
done
echo ""

for LEVEL in "${OPT_LEVELS[@]}"; do
  BINARY="${BUILD_DIR}/Convolution_O${LEVEL}"

  for THREADS in "${THREAD_COUNTS[@]}"; do
    echo "=== -O${LEVEL}, ${THREADS} thread(s) ==="

    RAW="$("$BINARY" -i "$INPUT" -o "$OUTPUT" --kernel "$KERNEL" \
             --threads "$THREADS" --warmup "$WARMUP" --runs "$RUNS")"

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

    read -r avg variance <<< "$(mean_variance "${times[@]}")"
    echo "O${LEVEL},${THREADS},${avg},${variance}" >> "$SUMMARY_CSV"
    echo "  Average: ${avg} ms, Variance: ${variance} ms^2"
    echo ""
  done
done

echo "=== Benchmark Complete ==="
echo "Results saved to: $RESULTS_CSV"
echo "Summary saved to: $SUMMARY_CSV"
