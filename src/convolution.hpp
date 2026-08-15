#pragma once

#include <vector>
#include <cstdint>

// Centred 1D convolution of an int16 signal with a float kernel.
//
// y[i] = sum_j kernel[j] * x[i + center - j],  center = kernel.size() / 2
//
// This is true convolution (the kernel is reversed relative to the input), so
// the impulse response comes out in kernel order. Out-of-range taps are treated
// as zero (zero padding) and the output has the same length as the input.
class Convolution {
public:
    explicit Convolution(const std::vector<float> &kernel);

    // Allocates the result. Convenience wrapper around convolveInto().
    std::vector<std::int16_t> convolve(const std::vector<std::int16_t> &input, int num_threads = 1) const;

    // Writes into a caller-owned buffer. Preferred when timing: allocating and
    // zeroing the destination is not part of the convolution and should not be
    // inside the measured region.
    void convolveInto(const std::vector<std::int16_t> &input,
                      std::vector<std::int16_t> &output,
                      int num_threads = 1) const;

    const std::vector<float> &getKernel() const { return kernel; }
    std::size_t kernelSize() const { return kernel.size(); }

private:
    std::vector<float> kernel;
    // kernel reversed, so the inner loop walks input and coefficients forward
    // together over a contiguous window (vectorizable).
    std::vector<float> kernel_rev;
};
