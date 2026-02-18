#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct WavFile {
    std::uint16_t audioFormat{};   // PCM == 1
    std::uint16_t numChannels{};   // Must be 1 for mono
    std::uint32_t sampleRate{};
    std::uint16_t bitsPerSample{}; // Must be 16
    std::vector<std::int16_t> samples{};
};

class WavIO {
public:
    static WavFile read(const std::string &path);
    static void write(const std::string &path, const WavFile &file);

};
