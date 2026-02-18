#include "cli.hpp"

#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>

void CLIParser::printUsage(const char *program_name) {
    std::cerr << "Usage: " << program_name << " -i <input.wav> -o <output.wav> -k <kernel>\n"
              << "       [--threads <N>] [--warmup <N>] [--runs <N>]\n"
              << "\n"
              << "  -i, --input <path>        Input WAV file (required)\n"
              << "  -o, --output <path>       Output WAV file (required)\n"
              << "  -k, --kernel <coeffs>     Kernel coefficients, comma-separated floats\n"
              << "                            Example: --kernel 0.2,0.6,0.2\n"
              << "                            (required)\n"
              << "  --threads <N>             Number of threads (default: 1)\n"
              << "  --warmup <N>              Warmup iterations (default: 1)\n"
              << "  --runs <N>                Measured runs (default: 5)\n";
}

std::vector<float> CLIParser::parseKernel(const std::string &kernel_str) {
    std::vector<float> kernel;
    std::istringstream iss(kernel_str);
    std::string token;

    std::string processed = kernel_str;
    for (char &c : processed) {
        if (c == ',') c = ' ';
    }

    iss.clear();
    iss.str(processed);

    while (iss >> token) {
        try {
            kernel.push_back(std::stof(token));
        } catch (const std::exception &ex) {
            throw std::invalid_argument("Invalid kernel coefficient: " + token);
        }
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

        if ((arg == "-i" || arg == "--input") && i + 1 < argc) {
            args.input_path = argv[++i];
            hasInput = true;
        } else if ((arg == "-o" || arg == "--output") && i + 1 < argc) {
            args.output_path = argv[++i];
            hasOutput = true;
        } else if ((arg == "-k" || arg == "--kernel") && i + 1 < argc) {
            args.kernel = parseKernel(argv[++i]);
            hasKernel = true;
        } else if (arg == "--threads" && i + 1 < argc) {
            try {
                args.num_threads = std::stoi(argv[++i]);
            } catch (const std::exception &ex) {
                throw std::invalid_argument("Invalid --threads value");
            }
        } else if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            throw std::runtime_error("Help requested");
        } else {
            throw std::invalid_argument("Unknown argument: " + arg);
        }
    }

    if (!hasInput)
        args.input_path = "input.wav";

    if (!hasOutput)
        args.output_path = "output.wav";

    if (!hasKernel)
        args.kernel = {1};
    return args;
}
