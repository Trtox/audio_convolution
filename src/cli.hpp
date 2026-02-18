#pragma once

#include <string>
#include <vector>

struct CLIArgs {
    std::string input_path;
    std::string output_path;
    std::vector<float> kernel = {1};
    int num_threads = 1;
};

class CLIParser {
public:
    static CLIArgs parse(int argc, char **argv);

private:
    static void printUsage(const char *program_name);
    static std::vector<float> parseKernel(const std::string &kernel_str);
};
