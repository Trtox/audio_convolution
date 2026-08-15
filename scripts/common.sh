#!/usr/bin/env bash
# Shared build helpers for the benchmark/validation scripts.
#
# Sourced, not executed. Provides: detect_toolchain, build_cpu, build_gpu,
# build_tool, ensure_input, mean_variance.

set -euo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${SRC_DIR}/build"
AUDIO_INPUT="${SRC_DIR}/audio/input"
AUDIO_OUTPUT="${SRC_DIR}/audio/output"

mkdir -p "$BUILD_DIR" "$AUDIO_INPUT" "$AUDIO_OUTPUT"

CXX=""
OMP_FLAGS=()
ARCH_FLAGS=()

# Picks the first compiler that can actually build an OpenMP program, rather
# than assuming g++-15 exists.
detect_toolchain() {
  [[ -n "$CXX" ]] && return 0

  local probe="${BUILD_DIR}/.omp_probe.cpp"
  cat > "$probe" <<'EOF'
#include <omp.h>
int main() {
    int n = 0;
    #pragma omp parallel for num_threads(2)
    for (int i = 0; i < 2; ++i) { n += i; }
    return n >= 0 ? 0 : 1;
}
EOF

  local candidates=()
  [[ -n "${CXX_OVERRIDE:-}" ]] && candidates+=("$CXX_OVERRIDE")
  candidates+=(g++-15 g++-14 g++-13 g++ clang++)

  local cc
  for cc in "${candidates[@]}"; do
    command -v "$cc" >/dev/null 2>&1 || continue

    # Plain -fopenmp (GCC, and Clang with a bundled runtime).
    if "$cc" -std=c++23 -fopenmp "$probe" -o "${probe}.out" >/dev/null 2>&1; then
      CXX="$cc"; OMP_FLAGS=(-fopenmp); break
    fi

    # Apple Clang needs Homebrew's libomp wired up by hand.
    local libomp
    if libomp="$(brew --prefix libomp 2>/dev/null)" && [[ -d "$libomp" ]]; then
      if "$cc" -std=c++23 -Xpreprocessor -fopenmp -I"${libomp}/include" \
           "$probe" -L"${libomp}/lib" -lomp -o "${probe}.out" >/dev/null 2>&1; then
        CXX="$cc"
        OMP_FLAGS=(-Xpreprocessor -fopenmp -I"${libomp}/include" -L"${libomp}/lib" -lomp)
        break
      fi
    fi
  done

  if [[ -z "$CXX" ]]; then
    echo "Error: no C++ compiler with OpenMP support found." >&2
    echo "  Install one with:  brew install gcc      (or: brew install libomp)" >&2
    echo "  Or set CXX_OVERRIDE=<compiler> to choose explicitly." >&2
    exit 1
  fi

  # -march=native is the x86 spelling; Apple Silicon wants -mcpu=native.
  # Probe with a bare file: the OpenMP probe needs extra flags to compile and
  # would make every architecture flag look unsupported.
  local arch_probe="${BUILD_DIR}/.arch_probe.cpp"
  echo 'int main() { return 0; }' > "$arch_probe"
  local flag
  for flag in -march=native -mcpu=native; do
    if "$CXX" -std=c++23 "$flag" "$arch_probe" -o "${arch_probe}.out" >/dev/null 2>&1; then
      ARCH_FLAGS=("$flag"); break
    fi
  done

  rm -f "$probe" "${probe}.out" "$arch_probe" "${arch_probe}.out"
  echo "Toolchain: $CXX ${ARCH_FLAGS[*]:-} ${OMP_FLAGS[*]}"
}

CPU_SOURCES=()
_init_sources() {
  CPU_SOURCES=(
    "${SRC_DIR}/main.cpp"
    "${SRC_DIR}/src/wav.cpp"
    "${SRC_DIR}/src/convolution.cpp"
    "${SRC_DIR}/src/cli.cpp"
  )
}
_init_sources

# True when the target is missing or older than any of its sources, so editing
# a source file no longer leaves a stale binary in place.
needs_rebuild() {
  local target="$1"; shift
  [[ -f "$target" ]] || return 0
  local src
  for src in "$@"; do
    [[ "$src" -nt "$target" ]] && return 0
  done
  return 1
}

# build_cpu <opt-level> <output-path>
build_cpu() {
  local level="$1" out="$2"
  detect_toolchain
  if needs_rebuild "$out" "${CPU_SOURCES[@]}" "${SRC_DIR}/src/convolution.hpp" \
                   "${SRC_DIR}/src/cli.hpp" "${SRC_DIR}/src/wav.hpp"; then
    echo "  Building -O${level} -> $(basename "$out")"
    # ${arr[@]+"${arr[@]}"} expands to nothing when empty; a bare "${arr[@]}"
    # is an unbound-variable error under `set -u` on bash 3.2 (macOS default).
    "$CXX" -std=c++23 "-O${level}" ${ARCH_FLAGS[@]+"${ARCH_FLAGS[@]}"} \
      -I"${SRC_DIR}/src" "${CPU_SOURCES[@]}" ${OMP_FLAGS[@]+"${OMP_FLAGS[@]}"} -o "$out"
  fi
}

# build_tool <source> <output-path>
build_tool() {
  local src="$1" out="$2"
  detect_toolchain
  if needs_rebuild "$out" "$src" "${SRC_DIR}/src/wav.cpp" "${SRC_DIR}/src/wav.hpp"; then
    echo "  Building $(basename "$out")"
    "$CXX" -std=c++23 -O2 -I"${SRC_DIR}/src" \
      "$src" "${SRC_DIR}/src/wav.cpp" -o "$out"
  fi
}

# build_gpu <output-path>; returns non-zero when Metal is unavailable.
build_gpu() {
  local out="$1"
  local metal_src="${SRC_DIR}/gpgpu/convolve_gpu_heavy.metal"
  local metallib="${BUILD_DIR}/default.metallib"

  command -v xcrun >/dev/null 2>&1 || { echo "  xcrun not found; skipping GPU build" >&2; return 1; }

  if needs_rebuild "$metallib" "$metal_src"; then
    echo "  Compiling Metal shader"
    xcrun -sdk macosx metal -O3 -c "$metal_src" -o "${BUILD_DIR}/convolve.air" || return 1
    xcrun -sdk macosx metallib "${BUILD_DIR}/convolve.air" -o "$metallib" || return 1
  fi

  if needs_rebuild "$out" "${SRC_DIR}/gpgpu/main.mm" "${SRC_DIR}/src/wav.cpp" \
                   "${SRC_DIR}/src/cli.cpp" "$metal_src"; then
    echo "  Building $(basename "$out")"
    clang++ -std=c++23 -O3 -fPIC -fobjc-arc \
      -framework Metal -framework Foundation \
      -I"${SRC_DIR}/src" \
      "${SRC_DIR}/gpgpu/main.mm" "${SRC_DIR}/src/wav.cpp" "${SRC_DIR}/src/cli.cpp" \
      -o "$out" || return 1
  fi
  return 0
}

# ensure_input <N> -> path of a generated sine input of N samples
ensure_input() {
  local n="$1"
  local path="${AUDIO_INPUT}/input_${n}.wav"
  local generator="${BUILD_DIR}/wav_generator"
  build_tool "${SRC_DIR}/src/utilities/wav_generator.cpp" "$generator" >&2
  if [[ ! -f "$path" ]]; then
    echo "  Generating input with N=${n}..." >&2
    "$generator" "$n" "$path" sine >/dev/null || return 1
  fi
  echo "$path"
}

# mean_variance <value>...  -> "mean variance" (population variance, /n)
# Replaces the O(n) bc subprocess chain with a single awk pass.
mean_variance() {
  printf '%s\n' "$@" | awk '
    { v[NR] = $1; s += $1 }
    END {
      if (NR == 0) { print "0 0"; exit }
      m = s / NR
      for (i = 1; i <= NR; ++i) { d = v[i] - m; ss += d * d }
      printf "%.6f %.6f\n", m, ss / NR
    }'
}
