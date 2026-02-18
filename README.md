# Audio Convolution - CPU & GPU Performance Analysis

A high-performance audio convolution implementation with comprehensive benchmarking of CPU optimizations (compiler flags, SIMD, OpenMP) and GPU acceleration using Apple Metal on macOS.

## Overview

This project implements 1D convolution on audio signals (WAV files) with multiple optimization strategies:
- **CPU**: Various compiler optimization levels (-O0 to -O3) with OpenMP multithreading
- **GPU**: Metal compute shader implementation for Apple Silicon/Intel macOS
- **Benchmarking**: Automated performance testing across different input sizes and thread counts
- **Visualization**: Python scripts for analyzing and plotting performance metrics

## Features

- ✅ WAV file I/O with support for 16-bit PCM audio
- ✅ Customizable convolution kernels (e.g., low-pass, high-pass filters)
- ✅ Multi-threaded CPU implementation using OpenMP
- ✅ GPU acceleration using Apple Metal compute shaders
- ✅ Comprehensive benchmarking suite with statistical analysis
- ✅ Performance visualization (speedup, efficiency, scaling plots)
- ✅ Comparison tools for validating output correctness

## Requirements

### CPU Version
- **Compiler**: g++-15 or later with C++23 support
- **Libraries**: OpenMP
- **OS**: macOS, Linux, or Windows (with appropriate compiler)

### GPU Version
- **OS**: macOS (Metal framework required)
- **Hardware**: Apple Silicon or Intel Mac with Metal support
- **Compiler**: Xcode command-line tools (clang++)

### Python (for plotting)
- Python 3.x
- pandas
- matplotlib
- numpy

## Quick Start

The project includes automated scripts that handle building and benchmarking. Simply run:

```bash
# CPU benchmarking (builds automatically with all optimization levels)
./run_bench_full.sh

# GPU benchmarking (builds GPU executable automatically)
./gpu_bench.sh

# Compare CPU vs GPU performance
./gpu_vs_cpu.sh

# Validate correctness of implementation
./validate.sh
```

These scripts automatically compile the necessary executables with appropriate optimization flags and run comprehensive benchmarks.

## Usage

If you need to run the executables manually (after scripts have built them):

```bash
# CPU version
./Convolution_O3 -i input.wav -o output.wav -k "0.2,0.6,0.2" -t 4

# GPU version
./build/Convolution_GPU -i input.wav -o output.wav -k "0.2,0.6,0.2"
```

**Parameters:**
- `-i, --input`: Input WAV file path
- `-o, --output`: Output WAV file path
- `-k, --kernel`: Convolution kernel (comma-separated floats)
- `-t, --threads`: Number of OpenMP threads (CPU only, default: 1)

**Example Kernels:**
- Low-pass filter: `"0.25,0.5,0.25"`
- Simple averaging: `"0.2,0.2,0.2,0.2,0.2"`
- Echo effect: `"1.0,0.0,0.0,0.5"`

## Benchmarking & Testing

All scripts automatically build necessary executables before running benchmarks.

### Full CPU and GPU Benchmark Suite

```bash
./run_bench_full.sh
```

Runs comprehensive CPU benchmarks across multiple input sizes (1K to 1B samples), optimization levels (O0-O3), and thread counts (1, 2, 4, 8, 12). Results saved to `results/Audio_*/`.

### GPU Benchmark

```bash
./gpu_bench.sh
```

Benchmarks GPU performance across different sample sizes. Automatically builds the Metal executable.

### CPU vs GPU Comparison

```bash
./gpu_vs_cpu.sh
```

Direct head-to-head comparison between best CPU configuration (-O3, 12 threads) and GPU across all sample sizes.

### Validation

```bash
./validate.sh
```

Verifies correctness by generating test audio, running convolution, and comparing outputs.

### Custom Benchmark

For testing specific configurations:

```bash
./run_bench.sh input.wav "0.2,0.6,0.2" 10
```

Runs 10 iterations across all optimization levels and thread counts with a custom input file and kernel.

## Performance Analysis

### Generate Plots

```bash
python3 plot_results.py
```

This reads all benchmark results from `results/Audio_*/` directories and generates:

- **time_vs_threads_all.png**: Execution time vs thread count for all optimization levels
- **speedup_vs_threads.png**: Parallel speedup relative to single-threaded baseline
- **efficiency_vs_threads.png**: Parallel efficiency (speedup/threads)
- **time_vs_samplesize.png**: Scaling behavior with input size
- **gpu_vs_cpu.png**: Direct GPU vs CPU comparison (if GPU data available)

Plots are saved to `results/plots/`.

## Project Structure

```
.
├── main.cpp                    # CPU convolution entry point
├── CMakeLists.txt              # CMake build configuration
├── src/
│   ├── cli.hpp/cpp             # Command-line argument parsing
│   ├── convolution.hpp/cpp     # CPU convolution implementation (OpenMP)
│   ├── wav.hpp/cpp             # WAV file I/O
│   └── utilities/
│       ├── wav_generator.cpp   # Generate test WAV files
│       └── wav_compare.cpp     # Compare WAV files for validation
├── gpgpu/
│   ├── main.mm                 # GPU convolution entry point (Metal)
│   └── convolve_gpu_heavy.metal # Metal compute shader
├── run_bench_full.sh           # Benchmark all sample sizes
├── gpu_bench.sh                # GPU-only benchmark
├── gpu_vs_cpu.sh               # GPU vs CPU comparison
├── validate.sh                 # Correctness validation
└── plot_results.py             # Generate performance plots
```

## Results Structure

Each `results/Audio_N/` directory contains:
- **results.csv**: Raw timing data for all runs
- **summary.csv**: Statistical summary (mean, variance) per configuration
- **kernel.txt**: Kernel used for benchmarks

## Performance Insights

### CPU Optimizations
- **-O3**: Typically 5-10x faster than -O0
- **OpenMP**: Near-linear scaling up to physical core count
- **SIMD (-march=native)**: Automatic vectorization provides significant gains
- **Scaling**: Larger inputs show better parallel efficiency

### GPU Performance
- **Small inputs**: CPU faster due to data transfer overhead
- **Large inputs (>1M samples)**: GPU shows significant advantage
- **Best for**: Very large audio files or real-time processing

### Thread Scaling
- **1-4 threads**: Usually near-linear speedup
- **8+ threads**: Diminishing returns (memory bandwidth, cache contention)
- **Optimal**: Typically matches physical core count

## Example Workflow

```bash
# 1. Run comprehensive CPU benchmarks (builds everything automatically)
./run_bench_full.sh

# 2. Validate correctness
./validate.sh

# 3. Generate performance plots
python3 plot_results.py

# 6. View results
open results/plots/speedup_vs_threads.png
```

## Implementation Details

### CPU Convolution
- Uses OpenMP parallel for with dynamic scheduling
- Processes audio samples in chunks based on thread count
- Handles edge cases at signal boundaries (zero-padding)

### GPU Convolution
- Metal compute shader with configurable threadgroup size (256)
- Each thread computes one output sample
- Efficient memory access patterns for coalesced reads

### Precision
- Input/Output: 16-bit signed integer (int16_t)
- Kernel: 32-bit float
- Accumulation: 32-bit float (converted back to int16_t)


## License

This project is released under MIT license.

## Author

Created as a computer architecture project project demonstrating audio convolution optimization using CPU vs GPU.
