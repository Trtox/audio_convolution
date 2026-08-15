#include "cli.hpp"

#include <cmath>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>

void CLIParser::printUsage(const char *program_name) {
    std::cerr << "Usage: " << program_name << " -i <input.wav> -o <output.wav> -k <coeffs>\n"
              << "       [--threads <N>] [--warmup <N>] [--runs <N>]\n"
              << "\n"
              << "  -i, --input <path>        Input WAV file (required)\n"
              << "  -o, --output <path>       Output WAV file (required)\n"
              << "  -k, --kernel <coeffs>     Kernel coefficients, comma-separated floats\n"
              << "                            Example: --kernel 0.2,0.6,0.2\n"
              << "                            (required)\n"
              << "  -t, --threads <N>         Number of OpenMP threads (default: 1)\n"
              << "  --warmup <N>              Unmeasured warmup iterations (default: 0)\n"
              << "  --runs <N>                Measured runs, one timing per line (default: 1)\n"
              << "  -h, --help                Show this message\n";
}

int CLIParser::parseCount(const std::string &value, const char *flag, int minimum) {
    int parsed = 0;
    std::size_t consumed = 0;
    try {
        parsed = std::stoi(value, &consumed);
    } catch (const std::exception &) {
        throw std::invalid_argument(std::string("Invalid ") + flag + " value: " + value);
    }
    if (consumed != value.size()) {
        throw std::invalid_argument(std::string("Invalid ") + flag + " value: " + value);
    }
    if (parsed < minimum) {
        throw std::invalid_argument(std::string(flag) + " must be at least " +
                                    std::to_string(minimum));
    }
    return parsed;
}

std::vector<float> CLIParser::parseKernel(const std::string &kernel_str) {
    std::vector<float> kernel;

    std::string processed = kernel_str;
    for (char &c : processed) {
        if (c == ',') c = ' ';
    }

    std::istringstream iss(processed);
    std::string token;

    while (iss >> token) {
        float value = 0.0f;
        std::size_t consumed = 0;
        try {
            value = std::stof(token, &consumed);
        } catch (const std::exception &) {
            throw std::invalid_argument("Invalid kernel coefficient: " + token);
        }
        if (consumed != token.size()) {
            throw std::invalid_argument("Invalid kernel coefficient: " + token);
        }
        if (!std::isfinite(value)) {
            throw std::invalid_argument("Kernel coefficient must be finite: " + token);
        }
        kernel.push_back(value);
    }

    if (kernel.empty()) {
        throw std::invalid_argument("Kernel is empty");
    }

    return kernel;
}

CLIArgs CLIParser::parse(int argc, char **argv) {
    CLIArgs args;
    bool hasInput = false;
    bool hasOutput = false;
    bool hasKernel = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];

        // Every flag below takes a value; reject a trailing flag with none.
        const bool needs_value = (arg != "-h" && arg != "--help");
        if (needs_value && i + 1 >= argc) {
            throw std::invalid_argument("Missing value for argument: " + arg);
        }

        if (arg == "-i" || arg == "--input") {
            args.input_path = argv[++i];
            hasInput = true;
        } else if (arg == "-o" || arg == "--output") {
            args.output_path = argv[++i];
            hasOutput = true;
        } else if (arg == "-k" || arg == "--kernel") {
            args.kernel = parseKernel(argv[++i]);
            hasKernel = true;
        } else if (arg == "-t" || arg == "--threads") {
            args.num_threads = parseCount(argv[++i], "--threads", 1);
        } else if (arg == "--warmup") {
            args.warmup = parseCount(argv[++i], "--warmup", 0);
        } else if (arg == "--runs") {
            args.runs = parseCount(argv[++i], "--runs", 1);
        } else if (arg == "-h" || arg == "--help") {
            args.help_requested = true;
            return args;
        } else {
            throw std::invalid_argument("Unknown argument: " + arg);
        }
    }

    if (!hasInput) {
        throw std::invalid_argument("Missing required argument: -i/--input");
    }
    if (!hasOutput) {
        throw std::invalid_argument("Missing required argument: -o/--output");
    }
    if (!hasKernel) {
        throw std::invalid_argument("Missing required argument: -k/--kernel");
    }

    return args;
}
