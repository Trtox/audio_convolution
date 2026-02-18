#include "wav.hpp"
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>
#include <random>

enum class SignalType {
    Sine,
    Noise,
    Silence,
    Impulse
};

WavFile generate_signal(std::size_t num_samples, SignalType type, uint32_t sample_rate = 44100) {
    WavFile wav;
    wav.audioFormat = 1;
    wav.numChannels = 1;
    wav.sampleRate = sample_rate;
    wav.bitsPerSample = 16;
    wav.samples.resize(num_samples);

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<int16_t> noise_dist(-32767, 32767);

    switch (type) {
        case SignalType::Sine: {
            // 440 Hz sine wave
            const double freq = 440.0;
            const double omega = 2.0 * M_PI * freq / sample_rate;
            for (std::size_t i = 0; i < num_samples; ++i) {
                wav.samples[i] = static_cast<int16_t>(20000.0 * std::sin(omega * i));
            }
            break;
        }
        case SignalType::Noise: {
            for (std::size_t i = 0; i < num_samples; ++i) {
                wav.samples[i] = noise_dist(gen);
            }
            break;
        }
        case SignalType::Silence: {
            for (std::size_t i = 0; i < num_samples; ++i) {
                wav.samples[i] = 0;
            }
            break;
        }
        case SignalType::Impulse: {
            for (std::size_t i = 0; i < num_samples; ++i) {
                wav.samples[i] = 0;
            }
            if (num_samples > 0) {
                wav.samples[0] = 32767;  // Single impulse at start
            }
            break;
        }
    }

    return wav;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <num_samples> <output.wav> [type]\n";
        std::cerr << "  type: sine (default), noise, silence, impulse\n";
        std::cerr << "Example: " << argv[0] << " 1000000 out.wav sine\n";
        return 1;
    }

    try {
        std::size_t num_samples = std::stoull(argv[1]);
        std::string output_path = argv[2];
        
        SignalType type = SignalType::Sine;
        if (argc >= 4) {
            std::string type_str = argv[3];
            if (type_str == "noise") type = SignalType::Noise;
            else if (type_str == "silence") type = SignalType::Silence;
            else if (type_str == "impulse") type = SignalType::Impulse;
        }

        std::cout << "Generating " << num_samples << " samples";
        double duration_s = static_cast<double>(num_samples) / 44100.0;
        std::cout << " (~" << duration_s << " seconds)...\n";

        WavFile wav = generate_signal(num_samples, type);
        WavIO::write(output_path, wav);

        std::cout << "Saved to: " << output_path << "\n";
        return 0;

    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
