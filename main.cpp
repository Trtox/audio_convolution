#include "src/cli.hpp"
#include "src/convolution.hpp"
#include "src/wav.hpp"

#include <chrono>
#include <iostream>
#include <vector>

int main(int argc, char **argv) {
    try {
        const CLIArgs args = CLIParser::parse(argc, argv);
        if (args.help_requested) {
            CLIParser::printUsage(argv[0]);
            return 0;
        }

        const WavFile input_wav = WavIO::read(args.input_path);
        const Convolution conv(args.kernel);

        // Allocated (and zeroed) up front: this is not convolution work and
        // must not land inside the measured region.
        std::vector<std::int16_t> output_samples(input_wav.samples.size());

        // Warmup runs pay for OpenMP thread-team creation and first-touch page
        // faults so the measured runs don't.
        for (int i = 0; i < args.warmup; ++i) {
            conv.convolveInto(input_wav.samples, output_samples, args.num_threads);
        }

        std::cout.precision(6);
        for (int i = 0; i < args.runs; ++i) {
            const auto start = std::chrono::steady_clock::now();
            conv.convolveInto(input_wav.samples, output_samples, args.num_threads);
            const auto end = std::chrono::steady_clock::now();

            const double ms = std::chrono::duration<double, std::milli>(end - start).count();
            std::cout << ms << "ms" << "\n";
        }

        WavFile output_wav = input_wav;
        output_wav.samples = output_samples;
        WavIO::write(args.output_path, output_wav);
    } catch (const std::exception &ex) {
        std::cerr << "\nError: " << ex.what() << "\n";
        return 1;
    }

    return 0;
}
