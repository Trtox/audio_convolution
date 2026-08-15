# Audio Convolution - CPU & GPU Performance Analysis

A 1D audio convolution implementation with benchmarking of CPU optimizations
(compiler flags, SIMD, OpenMP) and GPU acceleration via Apple Metal.

## Overview

- **CPU**: optimization levels -O0..-O3 with OpenMP multithreading
- **GPU**: Metal compute shader for Apple Silicon / Intel macOS
- **Benchmarking**: automated sweeps over input size, optimization level and thread count
- **Validation**: unit tests plus cross-configuration and CPU-vs-GPU output comparison
- **Visualization**: Python plots of speedup, efficiency and scaling

## What it computes

True centred convolution with zero padding:

```
y[i] = sum_j  kernel[j] * x[i + center - j],    center = kernel.size() / 2
```

The output has the same length as the input; taps that fall outside the signal
contribute zero. Because the kernel is reversed relative to the input, an
impulse reproduces the kernel **in order** — `--kernel 0.1,0.2,0.3,0.4,0.5`
applied to an impulse yields `0.1, 0.2, 0.3, 0.4, 0.5`.

## Requirements

### CPU
- A C++23 compiler with OpenMP. The scripts probe for `g++-15`, `g++-14`,
  `g++-13`, `g++`, then `clang++`, and automatically wire up Homebrew `libomp`
  when using Apple Clang. Override with `CXX_OVERRIDE=<compiler>`.
- If none is found: `brew install gcc` (or `brew install libomp`).

### GPU
- macOS with the Metal framework and Xcode command-line tools (`xcrun`).

### Python (plots)
- Python 3 with `pandas`, `matplotlib`, `numpy`

## Quick Start

```bash
./validate.sh          # correctness: unit tests, cross-config, CPU vs GPU
./run_bench_full.sh    # CPU sweep + GPU benchmark -> results/
./gpu_vs_cpu.sh        # head-to-head comparison
python3 plot_results.py
```

Every script builds what it needs and rebuilds when sources have changed.

## Usage

```bash
# CPU
./build/Convolution_O3 -i input.wav -o output.wav -k "0.2,0.6,0.2" --threads 4

# GPU
./build/Convolution_GPU -i input.wav -o output.wav -k "0.2,0.6,0.2"
```

**Parameters:**
- `-i, --input <path>` — input WAV (required)
- `-o, --output <path>` — output WAV (required)
- `-k, --kernel <coeffs>` — comma-separated floats (required)
- `-t, --threads <N>` — OpenMP threads, CPU only (default: 1)
- `--warmup <N>` — unmeasured warmup iterations (default: 0)
- `--runs <N>` — measured runs; prints one `<time>ms` line each (default: 1)
- `-h, --help` — usage

Input must be mono 16-bit PCM WAV.

**Example kernels:**
- Low-pass: `"0.25,0.5,0.25"`
- Moving average: `"0.2,0.2,0.2,0.2,0.2"`
- Echo: `"1.0,0.0,0.0,0.5"` (impulse first, delayed copy after)

## Benchmarking

All sweeps are configurable through environment variables:

```bash
SAMPLE_SIZES="1000 100000 10000000" \
OPT_LEVELS="0 3" \
THREAD_COUNTS="1 4 8" \
./run_bench_full.sh "0.15,0.2,0.3,0.3,0.2,0.15" 10
```

| Script | Purpose |
|---|---|
| `run_bench_full.sh [kernel] [runs]` | CPU sweep over N × opt level × threads, then GPU |
| `run_bench.sh <input.wav> <kernel> [runs]` | One input file across opt levels and threads |
| `gpu_bench.sh [kernel]` | GPU only |
| `gpu_vs_cpu.sh [kernel]` | GPU vs best CPU configuration |
| `unoptimized.sh [kernel]` | -O0 single-threaded baseline |
| `validate.sh` | Correctness suite |

Also honoured: `RUNS`, `WARMUP`, `CPU_THREADS`, `RESULTS_ROOT`, `CXX_OVERRIDE`.

`SAMPLE_SIZES` defaults to 10^3..10^8. 10^9 samples is a 2 GB WAV, and anything
at or above 2^31 samples exceeds the 32-bit RIFF size field, so the writer
rejects it rather than emitting a corrupt header.

### Measurement methodology

Only the convolution itself is timed. Excluded from the measured region:

- WAV reading and writing
- output buffer allocation and zeroing
- OpenMP thread-team creation (covered by `--warmup`)
- on the GPU: device setup, shader compilation and buffer allocation

`--runs` repeats inside a single process, so per-run process startup and file
I/O do not pollute the numbers. Summary CSVs report the mean and the
**population** variance (divided by n).

## Validation

`./validate.sh` runs four tests:

- **Test 0** — unit tests (`src/utilities/convolution_test.cpp`): kernel
  orientation via impulse response, the optimized edge/interior split against a
  textbook reference across ~1500 (N, kernel length, thread count) combinations,
  clipping saturation, and rejection of invalid arguments.
- **Test 1** — identity kernel must return the input unchanged, for every
  optimization level and thread count.
- **Test 2** — an asymmetric kernel must give bit-identical output across every
  optimization level and thread count.
- **Test 3** — GPU output must match CPU within 1 LSB.

Test 3 uses a tolerance because the CPU accumulates in `double` and the GPU in
`float`; the results can differ by one least-significant bit after rounding.

## Performance Analysis

```bash
python3 plot_results.py [results-dir]
```

Reads `results/Audio_<N>/summary.csv` and, if present,
`results/GPU_Results/summary.csv`. Writes to `results/plots/`:

- `time_vs_threads_all.png` — time vs threads, one panel per optimization level
- `speedup_vs_threads.png` — speedup relative to the single-threaded baseline
- `efficiency_vs_threads.png` — parallel efficiency (speedup / threads)
- `time_vs_N.png` — scaling with input size
- `opt_level_comparison.png` — optimization levels at the largest N
- `scaling_analysis.png` — speedup and time reduction by input size
- `gpu_vs_cpu.png` — GPU vs CPU time and speedup (only with GPU data)

## Project Structure

```
.
├── main.cpp                        # CPU entry point
├── CMakeLists.txt                  # CMake build (links OpenMP, defaults to Release)
├── src/
│   ├── cli.hpp/cpp                 # Command-line parsing
│   ├── convolution.hpp/cpp         # CPU convolution (OpenMP)
│   ├── wav.hpp/cpp                 # WAV I/O
│   └── utilities/
│       ├── wav_generator.cpp       # Generate test WAV files
│       ├── wav_compare.cpp         # Compare WAVs, optional tolerance
│       └── convolution_test.cpp    # Unit tests
├── gpgpu/
│   ├── main.mm                     # GPU entry point (Metal)
│   └── convolve_gpu_heavy.metal    # Metal compute shader
├── scripts/common.sh               # Shared toolchain detection and build helpers
├── run_bench_full.sh               # Full CPU + GPU benchmark
├── run_bench.sh                    # Single-input benchmark
├── gpu_bench.sh                    # GPU-only benchmark
├── gpu_vs_cpu.sh                   # GPU vs CPU comparison
├── unoptimized.sh                  # -O0 baseline
├── validate.sh                     # Correctness suite
└── plot_results.py                 # Plots
```

## Building with CMake

```bash
cmake -B build-cmake && cmake --build build-cmake
```

Defaults to a Release build with `-march=native` (or `-mcpu=native`) and links
OpenMP. This produces `Convolution`, `wav_generator` and `wav_compare`; the
benchmark scripts build their own per-optimization-level binaries into `build/`.

## Implementation Details

### CPU convolution
- Splits the signal into edge regions (bounds-checked) and an interior region
  where the whole kernel window is in range. The interior inner loop is
  branch-free over a contiguous window, which is what lets it vectorize; the
  edge regions are at most `k-1` samples and are handled serially.
- The kernel is stored reversed once at construction so the inner loop walks
  input and coefficients forward together.
- `#pragma omp parallel for schedule(static)` over the interior, with the thread
  count supplied by the `num_threads` clause (no global OpenMP state is mutated).

### GPU convolution
- Metal compute shader, threadgroup size 256, four output samples per thread.
- The kernel is staged into threadgroup memory with a strided load, so it stays
  correct in the final, possibly smaller, threadgroup of a `dispatchThreads:`
  grid. Kernels longer than 1024 taps are rejected on the host.
- Buffers are created once and reused across runs.

### Precision
- Input/output: 16-bit signed integer
- Kernel: 32-bit float
- Accumulation: **double** on the CPU, **float** on the GPU
- Results are clamped to the int16 range before rounding, so loud material
  saturates instead of wrapping

## License

MIT.

## Author

Computer architecture project demonstrating audio convolution optimization on
CPU vs GPU.
