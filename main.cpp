#include "src/cli.hpp"
#include "src/convolution.hpp"
#include "src/wav.hpp"

#include <chrono>
#include <iostream>
#include <vector>

int main(int argc, char **argv) {
    try {
        const CLIArgs args = CLIParser::parse(argc, argv);
        const WavFile input_wav = WavIO::read(args.input_path);

        const Convolution conv(args.kernel);

        const auto start = std::chrono::steady_clock::now();
        const std::vector<std::int16_t> output_samples = conv.convolve(input_wav.samples, args.num_threads);
        const auto end = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(end - start).count();

        WavFile output_wav = input_wav;
        output_wav.samples = output_samples;
        WavIO::write(args.output_path, output_wav);

        std::cout << ms << "ms" << "\n";
    } catch (const std::exception &ex) {
        std::cerr << "\nError: " << ex.what() << "\n";
        return 1;
    }

    return 0;
}