#!/usr/bin/env bash
set -euo pipefail

# Quick baseline: unoptimized (-O0), single-threaded, across input sizes.
# Usage: ./unoptimized.sh [kernel]

source "$(dirname "$0")/scripts/common.sh"

KERNEL="${1:-0.15,0.2,0.3,0.3,0.2,0.15}"
RUNS="${RUNS:-3}"
WARMUP="${WARMUP:-1}"

read -r -a SAMPLE_SIZES <<< "${SAMPLE_SIZES:-1000 10000 100000 1000000 10000000 100000000}"

echo "========================================="
echo "  Quick Benchmark (O0, 1 thread)"
echo "========================================="
echo "Kernel: $KERNEL"
echo ""

detect_toolchain
BINARY="${BUILD_DIR}/Convolution_O0"
build_cpu 0 "$BINARY"
echo "✓ Binaries ready"
echo ""

OUTPUT="$(mktemp "${AUDIO_OUTPUT}/unopt_XXXXXX.wav")"
trap 'rm -f "$OUTPUT"' EXIT

echo "N            | Time (ms)"
echo "-------------|------------"

for N in "${SAMPLE_SIZES[@]}"; do
  if ! INPUT="$(ensure_input "$N")"; then
    printf "%-12s | %s\n" "$N" "INPUT FAILED"
    continue
  fi

  if RAW="$("$BINARY" -i "$INPUT" -o "$OUTPUT" --kernel "$KERNEL" --threads 1 \
              --warmup "$WARMUP" --runs "$RUNS" 2>&1)"; then
    MEAN="$(printf '%s\n' "$RAW" | sed -n 's/ms$//p' | awk '{s+=$1; n++} END{if(n) printf "%.3f", s/n}')"
    printf "%-12s | %s\n" "$N" "$MEAN"
  else
    printf "%-12s | %s\n" "$N" "FAILED"
    echo "$RAW" >&2
  fi
done

echo ""
echo "✓ Benchmark complete"
