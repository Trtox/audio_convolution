#include "convolution.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include <omp.h>


Convolution::Convolution(const std::vector<float> &kernel) : kernel(kernel) {
    if (kernel.empty()) {
        throw std::invalid_argument("Kernel cannot be empty");
    }
}

std::vector<std::int16_t> Convolution::convolve(const std::vector<std::int16_t> &input, int num_threads) const {
    if (input.empty()) {
        return {};
    }

    const std::size_t n = input.size();
    const std::size_t k = kernel.size();
    const std::int64_t center = static_cast<std::int64_t>(k / 2);

    std::vector<std::int16_t> output(n);


    omp_set_num_threads(num_threads);
    #pragma omp parallel for schedule(static)

    for (std::size_t i = 0; i < n; ++i) {
        double acc = 0.0;

        for (std::size_t j = 0; j < k; ++j) {
            const std::int64_t idx = static_cast<std::int64_t>(i) - center + static_cast<std::int64_t>(j);

            if (idx >= 0 && idx < static_cast<std::int64_t>(n)) {
                acc += kernel[j] * input[static_cast<std::size_t>(idx)];
            }
        }

        acc = std::clamp(acc, -32768.0, 32767.0);
        output[i] = static_cast<std::int16_t>(std::round(acc));
    }

    return output;
}
