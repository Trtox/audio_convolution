#!/usr/bin/env bash
set -euo pipefail

# GPU-only benchmark across input sizes.
# Usage: ./gpu_bench.sh [kernel]

source "$(dirname "$0")/scripts/common.sh"

KERNEL="${1:-0.15,0.2,0.3,0.3,0.2,0.15}"
RUNS="${RUNS:-5}"
WARMUP="${WARMUP:-2}"

# 10^10 samples would be a 20 GB WAV and overflows the 32-bit RIFF size field.
read -r -a SAMPLE_SIZES <<< "${SAMPLE_SIZES:-1000 10000 100000 1000000 10000000 100000000}"

echo "========================================="
echo "  GPU Benchmark (Metal)"
echo "========================================="
echo "Kernel:       $KERNEL"
echo "Sample sizes: ${SAMPLE_SIZES[*]}"
echo "Runs:         $RUNS (plus $WARMUP warmup)"
echo ""

GPU_BINARY="${BUILD_DIR}/Convolution_GPU"
if ! build_gpu "$GPU_BINARY"; then
  echo "Error: GPU build unavailable (needs macOS + Xcode command line tools)." >&2
  exit 1
fi
echo "✓ Binaries ready"
echo ""

RESULTS_DIR="${SRC_DIR}/results/GPU_Results"
mkdir -p "$RESULTS_DIR"
RESULTS_CSV="${RESULTS_DIR}/results.csv"
SUMMARY_CSV="${RESULTS_DIR}/summary.csv"
echo "N,Run,TimeMs" > "$RESULTS_CSV"
echo "N,AvgMs,VarianceMs2" > "$SUMMARY_CSV"

echo "N            | GPU Time (ms)"
echo "-------------|---------------"

FAILURES=0
for N in "${SAMPLE_SIZES[@]}"; do
  if ! INPUT="$(ensure_input "$N")"; then
    echo "!! could not prepare input for N=$N" >&2
    FAILURES=$((FAILURES + 1))
    continue
  fi
  OUTPUT="${AUDIO_OUTPUT}/output_gpu_${N}.wav"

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
    echo "${N},${run},${t}" >> "$RESULTS_CSV"
  done <<< "$RAW"

  if [[ ${#times[@]} -gt 0 ]]; then
    read -r avg variance <<< "$(mean_variance "${times[@]}")"
    echo "${N},${avg},${variance}" >> "$SUMMARY_CSV"
    printf "%-12s | %s\n" "$N" "$avg"
  fi
done

echo ""
echo "✓ GPU Benchmark complete -> $RESULTS_CSV"
[[ $FAILURES -gt 0 ]] && { echo "!! $FAILURES size(s) failed." >&2; exit 1; }
exit 0
