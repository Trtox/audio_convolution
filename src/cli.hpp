#pragma once

#include <string>
#include <vector>

struct CLIArgs {
    std::string input_path;
    std::string output_path;
    std::vector<float> kernel;
    int num_threads = 1;
    int warmup = 0;
    int runs = 1;
    bool help_requested = false;
};

class CLIParser {
public:
    static CLIArgs parse(int argc, char **argv);
    static void printUsage(const char *program_name);

private:
    static std::vector<float> parseKernel(const std::string &kernel_str);
    static int parseCount(const std::string &value, const char *flag, int minimum);
};
