#include "wav.hpp"
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " <file1.wav> <file2.wav>\n";
        return 1;
    }

    try {
        WavFile wav1 = WavIO::read(argv[1]);
        WavFile wav2 = WavIO::read(argv[2]);

        if (wav1.sampleRate != wav2.sampleRate ||
            wav1.numChannels != wav2.numChannels ||
            wav1.bitsPerSample != wav2.bitsPerSample) {
            std::cout << "DIFFER: Metadata mismatch\n";
            return 1;
        }

        if (wav1.samples.size() != wav2.samples.size()) {
            std::cout << "Sample count mismatch (" 
                      << wav1.samples.size() << " vs " << wav2.samples.size() << ")\n";
            return 1;
        }

        for (size_t i = 0; i < wav1.samples.size(); ++i) {
            if (wav1.samples[i] != wav2.samples[i]) {
                std::cout << "Difference: Sample " << i << " differs ("
                          << wav1.samples[i] << " vs " << wav2.samples[i] << ")\n";
                return 1;
            }
        }

        std::cout << "IDENTICAL\n";
        return 0;

    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 2;
    }
}
