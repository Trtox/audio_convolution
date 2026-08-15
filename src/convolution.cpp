#include "convolution.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

// No <omp.h> needed: the thread count comes from the num_threads clause, so
// this file also compiles (serially) without -fopenmp.

Convolution::Convolution(const std::vector<float> &kernel) : kernel(kernel) {
    if (kernel.empty()) {
        throw std::invalid_argument("Kernel cannot be empty");
    }
    for (const float c : kernel) {
        if (!std::isfinite(c)) {
            throw std::invalid_argument("Kernel coefficients must be finite");
        }
    }

    kernel_rev.assign(kernel.rbegin(), kernel.rend());
}

std::vector<std::int16_t> Convolution::convolve(const std::vector<std::int16_t> &input, int num_threads) const {
    std::vector<std::int16_t> output(input.size());
    convolveInto(input, output, num_threads);
    return output;
}

void Convolution::convolveInto(const std::vector<std::int16_t> &input,
                               std::vector<std::int16_t> &output,
                               int num_threads) const {
    if (num_threads < 1) {
        throw std::invalid_argument("Number of threads must be at least 1");
    }

    output.resize(input.size());
    if (input.empty()) {
        return;
    }

    const std::int64_t n = static_cast<std::int64_t>(input.size());
    const std::int64_t k = static_cast<std::int64_t>(kernel_rev.size());
    const std::int64_t center = k / 2;

    // With the reversed kernel, tap j of output i reads input[i - offset + j].
    const std::int64_t offset = k - 1 - center;

    const float *const __restrict kp = kernel_rev.data();
    const std::int16_t *const __restrict ip = input.data();
    std::int16_t *const __restrict op = output.data();

    // Interior outputs are those whose full window [i - offset, i - offset + k)
    // lies inside the signal; only the two edge regions need bounds checks.
    const std::int64_t lo = std::min(offset, n);
    const std::int64_t hi = std::clamp(n + offset + 1 - k, lo, n);

    // Edge outputs: at most k-1 of them in total, so a serial pass is fine.
    auto convolve_edge = [&](std::int64_t i) {
        double acc = 0.0;
        for (std::int64_t j = 0; j < k; ++j) {
            const std::int64_t idx = i - offset + j;
            if (idx >= 0 && idx < n) {
                acc += static_cast<double>(kp[j]) * ip[idx];
            }
        }
        acc = std::clamp(acc, -32768.0, 32767.0);
        op[i] = static_cast<std::int16_t>(std::round(acc));
    };

    for (std::int64_t i = 0; i < lo; ++i) {
        convolve_edge(i);
    }
    for (std::int64_t i = hi; i < n; ++i) {
        convolve_edge(i);
    }

    // Interior: branch-free contiguous inner loop, so it can be vectorized.
    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (std::int64_t i = lo; i < hi; ++i) {
        const std::int16_t *const window = ip + (i - offset);

        double acc = 0.0;
        for (std::int64_t j = 0; j < k; ++j) {
            acc += static_cast<double>(kp[j]) * window[j];
        }

        acc = std::clamp(acc, -32768.0, 32767.0);
        op[i] = static_cast<std::int16_t>(std::round(acc));
    }
}
