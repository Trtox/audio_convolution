#!/usr/bin/env bash
set -euo pipefail

# Head-to-head: Metal GPU vs the best CPU configuration (-O3, N threads).
# Both sides measure the convolution only: setup, allocation and file I/O are
# outside the timed region, and both use warmup + repeated runs.

source "$(dirname "$0")/scripts/common.sh"

KERNEL="${1:-0.15,0.2,0.3,0.3,0.2,0.15}"
RUNS="${RUNS:-5}"
WARMUP="${WARMUP:-2}"
CPU_THREADS="${CPU_THREADS:-12}"

# 10^10 samples would be a 20 GB WAV and overflows the 32-bit RIFF size field.
read -r -a SAMPLE_SIZES <<< "${SAMPLE_SIZES:-1000 10000 100000 1000000 10000000 100000000}"

echo "========================================="
echo "  GPU vs Optimized CPU Comparison"
echo "========================================="
echo "Kernel:  $KERNEL"
echo "CPU:     -O3, ${CPU_THREADS} threads"
echo "Runs:    $RUNS (plus $WARMUP warmup)"
echo ""

detect_toolchain
CPU_BINARY="${BUILD_DIR}/Convolution_O3"
build_cpu 3 "$CPU_BINARY"

GPU_BINARY="${BUILD_DIR}/Convolution_GPU"
if ! build_gpu "$GPU_BINARY"; then
  echo "Error: GPU build unavailable (needs macOS + Xcode command line tools)." >&2
  exit 1
fi
echo "✓ All binaries ready"
echo ""

RESULTS_CSV="${SRC_DIR}/results/gpu_vs_cpu.csv"
mkdir -p "$(dirname "$RESULTS_CSV")"
echo "N,GpuMs,CpuMs,Speedup" > "$RESULTS_CSV"

# Averages the "<x>ms" lines a binary prints; empty output on failure.
run_mean() {
  local raw
  raw="$("$@" 2>&1)" || { echo ""; return 1; }
  printf '%s\n' "$raw" | sed -n 's/ms$//p' | awk '{s+=$1; n++} END{if(n) printf "%.4f", s/n}'
}

printf "%-12s | %-13s | %-13s | %s\n" "N" "GPU (ms)" "CPU (ms)" "Speedup"
printf -- "-------------|---------------|---------------|--------\n"

for N in "${SAMPLE_SIZES[@]}"; do
  if ! INPUT="$(ensure_input "$N")"; then
    echo "!! could not prepare input for N=$N" >&2
    continue
  fi
  OUT_GPU="${AUDIO_OUTPUT}/output_gpu_${N}.wav"
  OUT_CPU="${AUDIO_OUTPUT}/output_cpu_${N}.wav"

  # `|| true` keeps set -e from aborting the sweep: the previous version's
  # exit-code check was unreachable because set -e fired first.
  GPU_MS="$(run_mean "$GPU_BINARY" -i "$INPUT" -o "$OUT_GPU" \
              --kernel "$KERNEL" --warmup "$WARMUP" --runs "$RUNS" || true)"
  CPU_MS="$(run_mean "$CPU_BINARY" -i "$INPUT" -o "$OUT_CPU" \
              --kernel "$KERNEL" --threads "$CPU_THREADS" \
              --warmup "$WARMUP" --runs "$RUNS" || true)"

  if [[ -n "$GPU_MS" && -n "$CPU_MS" ]]; then
    SPEEDUP="$(awk -v c="$CPU_MS" -v g="$GPU_MS" 'BEGIN{ if (g>0) printf "%.2f", c/g; else printf "n/a" }')"
    printf "%-12s | %-13s | %-13s | %sx\n" "$N" "$GPU_MS" "$CPU_MS" "$SPEEDUP"
    echo "${N},${GPU_MS},${CPU_MS},${SPEEDUP}" >> "$RESULTS_CSV"
  else
    printf "%-12s | %-13s | %-13s | ERROR\n" "$N" "${GPU_MS:-FAILED}" "${CPU_MS:-FAILED}"
  fi

  rm -f "$OUT_GPU" "$OUT_CPU"
done

echo ""
echo "✓ Comparison complete -> $RESULTS_CSV"
