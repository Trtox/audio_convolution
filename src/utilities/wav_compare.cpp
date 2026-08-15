#include "wav.hpp"

#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <string>

// Usage: wav_compare <a.wav> <b.wav> [tolerance]
//
// tolerance is the largest per-sample absolute difference still considered a
// match (default 0, i.e. bit-identical). A tolerance of 1 is what the CPU and
// GPU paths need, since one accumulates in double and the other in float.
int main(int argc, char** argv) {
    if (argc < 3 || argc > 4) {
        std::cerr << "Usage: " << argv[0] << " <file1.wav> <file2.wav> [tolerance]\n";
        return 2;
    }

    long tolerance = 0;
    if (argc == 4) {
        try {
            tolerance = std::stol(argv[3]);
        } catch (const std::exception&) {
            std::cerr << "Invalid tolerance: " << argv[3] << "\n";
            return 2;
        }
        if (tolerance < 0) {
            std::cerr << "Tolerance must be non-negative\n";
            return 2;
        }
    }

    try {
        const WavFile wav1 = WavIO::read(argv[1]);
        const WavFile wav2 = WavIO::read(argv[2]);

        if (wav1.sampleRate != wav2.sampleRate ||
            wav1.numChannels != wav2.numChannels ||
            wav1.bitsPerSample != wav2.bitsPerSample) {
            std::cout << "DIFFER: Metadata mismatch\n";
            return 1;
        }

        if (wav1.samples.size() != wav2.samples.size()) {
            std::cout << "DIFFER: Sample count mismatch ("
                      << wav1.samples.size() << " vs " << wav2.samples.size() << ")\n";
            return 1;
        }

        std::size_t differing = 0;
        long worst = 0;
        std::size_t worst_at = 0;
        for (std::size_t i = 0; i < wav1.samples.size(); ++i) {
            const long delta = std::labs(static_cast<long>(wav1.samples[i]) -
                                         static_cast<long>(wav2.samples[i]));
            if (delta == 0) continue;
            ++differing;
            if (delta > worst) {
                worst = delta;
                worst_at = i;
            }
        }

        if (worst > tolerance) {
            std::cout << "DIFFER: " << differing << " sample(s) differ; worst is "
                      << worst << " LSB at sample " << worst_at << " ("
                      << wav1.samples[worst_at] << " vs " << wav2.samples[worst_at]
                      << "), tolerance " << tolerance << "\n";
            return 1;
        }

        if (worst == 0) {
            std::cout << "IDENTICAL\n";
        } else {
            // Still a pass, but say so rather than claiming bit-equality.
            std::cout << "WITHIN_TOLERANCE: " << differing << " sample(s) differ by at most "
                      << worst << " LSB (tolerance " << tolerance << ")\n";
        }
        return 0;

    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 2;
    }
}
