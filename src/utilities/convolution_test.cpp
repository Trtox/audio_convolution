// Self-contained correctness tests for the CPU convolution.
//
// The optimized implementation splits the signal into an edge region (bounds
// checked) and an interior region (branch-free, parallel, vectorizable). These
// tests pin that split against a textbook implementation, and pin the kernel
// orientation so it cannot silently regress to cross-correlation.

#include "convolution.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

// Textbook centred convolution: y[i] = sum_j h[j] * x[i + center - j]
std::vector<std::int16_t> reference(const std::vector<std::int16_t> &x,
                                    const std::vector<float> &h) {
    const std::int64_t n = static_cast<std::int64_t>(x.size());
    const std::int64_t k = static_cast<std::int64_t>(h.size());
    const std::int64_t center = k / 2;

    std::vector<std::int16_t> y(x.size());
    for (std::int64_t i = 0; i < n; ++i) {
        double acc = 0.0;
        for (std::int64_t j = 0; j < k; ++j) {
            const std::int64_t idx = i + center - j;
            if (idx >= 0 && idx < n) {
                acc += static_cast<double>(h[j]) * x[idx];
            }
        }
        acc = std::clamp(acc, -32768.0, 32767.0);
        y[i] = static_cast<std::int16_t>(std::round(acc));
    }
    return y;
}

int failures = 0;

void check(bool condition, const char *what) {
    if (!condition) {
        ++failures;
        std::printf("  FAIL: %s\n", what);
    }
}

// An impulse convolved with h must reproduce h in order. If the kernel were
// applied without reversal (cross-correlation) this comes out backwards.
void test_impulse_response_orientation() {
    std::printf("Kernel orientation (impulse response)\n");

    const std::vector<float> h = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f};
    const std::size_t n = 32, at = 16;
    const std::int16_t amplitude = 10000;

    std::vector<std::int16_t> x(n, 0);
    x[at] = amplitude;

    const std::vector<std::int16_t> y = Convolution(h).convolve(x, 1);

    const std::int64_t center = static_cast<std::int64_t>(h.size()) / 2;
    bool ok = true;
    for (std::size_t j = 0; j < h.size(); ++j) {
        const std::size_t idx = at - center + j;
        const auto expected = static_cast<std::int16_t>(std::round(h[j] * amplitude));
        if (y[idx] != expected) {
            ok = false;
            std::printf("    tap %zu: expected %d at sample %zu, got %d\n",
                        j, expected, idx, y[idx]);
        }
    }
    check(ok, "impulse response must reproduce the kernel in order");
    if (ok) std::printf("  ok\n");
}

// The identity kernel must be a no-op regardless of thread count.
void test_identity_kernel() {
    std::printf("Identity kernel is a no-op\n");

    std::mt19937 gen(7);
    std::uniform_int_distribution<int> sd(-32768, 32767);
    const Convolution conv({1.0f});

    bool ok = true;
    for (std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t{1000}, std::size_t{4097}}) {
        std::vector<std::int16_t> x(n);
        for (auto &v : x) v = static_cast<std::int16_t>(sd(gen));
        for (int threads : {1, 4, 8}) {
            if (conv.convolve(x, threads) != x) {
                ok = false;
                std::printf("    mismatch at n=%zu threads=%d\n", n, threads);
            }
        }
    }
    check(ok, "identity kernel must return the input unchanged");
    if (ok) std::printf("  ok\n");
}

// Sweep sizes and kernel lengths against the reference, including the sizes
// where the interior region is empty and everything is an edge case.
void test_against_reference() {
    std::printf("Optimized path vs textbook reference\n");

    std::mt19937 gen(12345);
    std::uniform_int_distribution<int> sd(-32768, 32767);
    std::uniform_real_distribution<float> kd(-1.5f, 1.5f);

    int configurations = 0;
    bool ok = true;

    for (std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t{2}, std::size_t{3},
                          std::size_t{5}, std::size_t{8}, std::size_t{16}, std::size_t{17},
                          std::size_t{64}, std::size_t{1000}, std::size_t{4097}}) {
        std::vector<std::int16_t> x(n);
        for (auto &v : x) v = static_cast<std::int16_t>(sd(gen));

        for (std::size_t k = 1; k <= 33; ++k) {
            std::vector<float> h(k);
            for (auto &v : h) v = kd(gen);

            const Convolution conv(h);
            const std::vector<std::int16_t> expected = reference(x, h);

            for (int threads : {1, 2, 4, 8}) {
                ++configurations;
                if (conv.convolve(x, threads) != expected) {
                    ok = false;
                    if (failures < 5) {
                        std::printf("    mismatch at n=%zu k=%zu threads=%d\n", n, k, threads);
                    }
                }
            }
        }
    }
    check(ok, "optimized convolution must match the reference exactly");
    if (ok) std::printf("  ok (%d configurations)\n", configurations);
}

// Saturation rather than wraparound at the int16 limits.
void test_clipping() {
    std::printf("Clipping saturates instead of wrapping\n");

    const std::vector<std::int16_t> x(64, 32767);
    const std::vector<std::int16_t> y = Convolution({4.0f, 4.0f, 4.0f}).convolve(x, 2);
    const bool ok = std::all_of(y.begin() + 1, y.end() - 1,
                                [](std::int16_t v) { return v == 32767; });
    check(ok, "large positive sums must clamp to 32767");

    const std::vector<std::int16_t> xn(64, -32768);
    const std::vector<std::int16_t> yn = Convolution({4.0f, 4.0f, 4.0f}).convolve(xn, 2);
    const bool okn = std::all_of(yn.begin() + 1, yn.end() - 1,
                                 [](std::int16_t v) { return v == -32768; });
    check(okn, "large negative sums must clamp to -32768");
    if (ok && okn) std::printf("  ok\n");
}

// Invalid kernels are rejected at construction.
void test_rejects_bad_kernels() {
    std::printf("Invalid kernels are rejected\n");

    bool threw_empty = false;
    try { Convolution({}); } catch (const std::invalid_argument &) { threw_empty = true; }
    check(threw_empty, "empty kernel must throw");

    bool threw_nan = false;
    try {
        Convolution({1.0f, std::nanf(""), 1.0f});
    } catch (const std::invalid_argument &) { threw_nan = true; }
    check(threw_nan, "NaN coefficient must throw");

    bool threw_threads = false;
    try {
        std::vector<std::int16_t> out;
        Convolution({1.0f}).convolveInto(std::vector<std::int16_t>(4), out, 0);
    } catch (const std::invalid_argument &) { threw_threads = true; }
    check(threw_threads, "thread count below 1 must throw");

    if (threw_empty && threw_nan && threw_threads) std::printf("  ok\n");
}

}  // namespace

int main() {
    std::printf("=== Convolution unit tests ===\n");
    test_impulse_response_orientation();
    test_identity_kernel();
    test_against_reference();
    test_clipping();
    test_rejects_bad_kernels();

    if (failures == 0) {
        std::printf("=== ALL TESTS PASSED ===\n");
        return 0;
    }
    std::printf("=== %d TEST(S) FAILED ===\n", failures);
    return 1;
}
