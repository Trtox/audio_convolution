#include "wav.hpp"

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

void read_exact(std::ifstream &in, char *dst, std::streamsize n) {
    in.read(dst, n);
    if (in.gcount() != n) {
        throw std::runtime_error("Unexpected end of file while reading WAV");
    }
}

std::uint32_t read_u32_le(const char *bytes) {
    return static_cast<std::uint32_t>(
        (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[0]))) |
        (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[1])) << 8) |
        (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[2])) << 16) |
        (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[3])) << 24));
}

std::uint16_t read_u16_le(const char *bytes) {
    return static_cast<std::uint16_t>(
        (static_cast<std::uint16_t>(static_cast<unsigned char>(bytes[0]))) |
        (static_cast<std::uint16_t>(static_cast<unsigned char>(bytes[1])) << 8));
}

std::string read_fourcc(std::ifstream &in) {
    char buf[4];
    read_exact(in, buf, 4);
    return std::string(buf, 4);
}

void skip_bytes(std::ifstream &in, std::uint64_t n) {
    if (!in.seekg(static_cast<std::streamoff>(n), std::ios::cur)) {
        throw std::runtime_error("Failed to skip bytes in WAV file");
    }
}

// RIFF chunks are word-aligned: a chunk with an odd size is followed by a
// single pad byte that is not counted in the chunk size.
constexpr std::uint64_t padded(std::uint32_t chunk_size) {
    return static_cast<std::uint64_t>(chunk_size) + (chunk_size & 1u);
}

}

WavFile WavIO::read(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Cannot open WAV file: " + path);
    }

    char riff_header[12];
    read_exact(in, riff_header, 12);
    if (std::string_view(riff_header, 4) != "RIFF" || std::string_view(riff_header + 8, 4) != "WAVE") {
        throw std::runtime_error("Not a RIFF/WAVE file: " + path);
    }

    WavFile wav{};
    bool saw_fmt = false;
    bool saw_data = false;

    while (in && !saw_data) {
        const std::string chunk_id = read_fourcc(in);
        char chunk_size_bytes[4];
        read_exact(in, chunk_size_bytes, 4);
        const std::uint32_t chunk_size = read_u32_le(chunk_size_bytes);

        if (chunk_id == "fmt ") {
            if (chunk_size < 16) {
                throw std::runtime_error("Invalid fmt chunk size");
            }
            char fmt_buf[16];
            read_exact(in, fmt_buf, 16);
            wav.audioFormat = read_u16_le(fmt_buf + 0);
            wav.numChannels = read_u16_le(fmt_buf + 2);
            wav.sampleRate = read_u32_le(fmt_buf + 4);
            const std::uint16_t blockAlign = read_u16_le(fmt_buf + 12);
            wav.bitsPerSample = read_u16_le(fmt_buf + 14);

            if (chunk_size > 16) {
                skip_bytes(in, padded(chunk_size) - 16);
            } else if (chunk_size & 1u) {
                skip_bytes(in, 1);
            }

            if (wav.audioFormat != 1) {
                throw std::runtime_error("Only PCM (format 1) is supported");
            }
            if (wav.numChannels != 1) {
                throw std::runtime_error("Only mono files are supported");
            }
            if (wav.bitsPerSample != 16) {
                throw std::runtime_error("Only 16-bit samples are supported");
            }
            if (blockAlign != 2) {
                throw std::runtime_error("Unexpected blockAlign for mono 16-bit PCM");
            }
            saw_fmt = true;
        } else if (chunk_id == "data") {
            if (!saw_fmt) {
                throw std::runtime_error("Encountered data chunk before fmt chunk");
            }
            if (chunk_size % 2 != 0) {
                throw std::runtime_error("Data chunk size is not aligned to 16-bit samples");
            }
            const std::size_t sample_count = chunk_size / 2;
            wav.samples.resize(sample_count);

            std::vector<char> raw(chunk_size);
            read_exact(in, raw.data(), static_cast<std::streamsize>(chunk_size));
            for (std::size_t i = 0; i < sample_count; ++i) {
                const char *s = &raw[2 * i];
                wav.samples[i] = static_cast<std::int16_t>(
                    static_cast<std::uint16_t>(static_cast<unsigned char>(s[0])) |
                    (static_cast<std::uint16_t>(static_cast<unsigned char>(s[1])) << 8));
            }
            saw_data = true;
        } else {
            skip_bytes(in, padded(chunk_size));
        }
    }

    if (!saw_fmt) {
        throw std::runtime_error("Missing fmt chunk");
    }
    if (!saw_data) {
        throw std::runtime_error("Missing data chunk");
    }

    return wav;
}

void WavIO::write(const std::string &path, const WavFile &file) {
    if (file.audioFormat != 1 || file.numChannels != 1 || file.bitsPerSample != 16) {
        throw std::runtime_error("Writer only supports PCM mono 16-bit");
    }

    // RIFF sizes are 32-bit, so the payload plus the 36-byte header must fit.
    constexpr std::uint64_t max_data_bytes = 0xFFFFFFFFull - 36u;
    const std::uint64_t total_bytes = static_cast<std::uint64_t>(file.samples.size()) * sizeof(std::int16_t);
    if (total_bytes > max_data_bytes) {
        throw std::runtime_error("Sample data exceeds the 4 GB RIFF/WAV size limit");
    }

    const std::uint32_t data_bytes = static_cast<std::uint32_t>(total_bytes);
    const std::uint32_t riff_chunk_size = 36 + data_bytes;

    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Cannot open output WAV file: " + path);
    }

    auto write_u32 = [&out](std::uint32_t v) {
        char b[4] = {static_cast<char>(v & 0xFF), static_cast<char>((v >> 8) & 0xFF),
                     static_cast<char>((v >> 16) & 0xFF), static_cast<char>((v >> 24) & 0xFF)};
        out.write(b, 4);
    };
    auto write_u16 = [&out](std::uint16_t v) {
        char b[2] = {static_cast<char>(v & 0xFF), static_cast<char>((v >> 8) & 0xFF)};
        out.write(b, 2);
    };

    out.write("RIFF", 4);
    write_u32(riff_chunk_size);
    out.write("WAVE", 4);

    out.write("fmt ", 4);
    write_u32(16);                     // Subchunk1Size for PCM
    write_u16(file.audioFormat);       // AudioFormat = 1
    write_u16(file.numChannels);       // NumChannels = 1
    write_u32(file.sampleRate);        // SampleRate
    write_u32(file.sampleRate * 2);    // ByteRate = SampleRate * NumChannels * BitsPerSample/8
    write_u16(2);                      // BlockAlign = NumChannels * BitsPerSample/8
    write_u16(file.bitsPerSample);     // BitsPerSample = 16

    out.write("data", 4);
    write_u32(data_bytes);

    // Serialize in blocks rather than two bytes at a time; at 10^8 samples the
    // per-call overhead of the naive loop dominates the write.
    constexpr std::size_t block_samples = 1 << 16;
    std::vector<char> block(block_samples * 2);
    for (std::size_t base = 0; base < file.samples.size(); base += block_samples) {
        const std::size_t count = std::min(block_samples, file.samples.size() - base);
        for (std::size_t i = 0; i < count; ++i) {
            const std::uint16_t v = static_cast<std::uint16_t>(file.samples[base + i]);
            block[2 * i] = static_cast<char>(v & 0xFF);
            block[2 * i + 1] = static_cast<char>((v >> 8) & 0xFF);
        }
        out.write(block.data(), static_cast<std::streamsize>(count * 2));
    }

    if (!out) {
        throw std::runtime_error("Failed while writing WAV file: " + path);
    }
}
