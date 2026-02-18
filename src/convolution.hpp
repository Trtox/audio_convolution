#pragma once

#include <vector>
#include <cstdint>

class Convolution {
public:
    explicit Convolution(const std::vector<float> &kernel);

    std::vector<std::int16_t> convolve(const std::vector<std::int16_t> &input, int num_threads = 1) const;

    const std::vector<float> &getKernel() const { return kernel; }
    std::size_t kernelSize() const { return kernel.size(); }

private:
    std::vector<float> kernel;
};
