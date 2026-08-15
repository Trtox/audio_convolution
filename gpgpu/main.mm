#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "../src/wav.hpp"
#include "../src/cli.hpp"

static const uint32_t THREADGROUP_SIZE = 256;
static const uint32_t KERNEL_MAX = 1024;  // must match convolve_gpu_heavy.metal

static id<MTLDevice> device = nil;
static id<MTLCommandQueue> commandQueue = nil;
static id<MTLComputePipelineState> pipelineState = nil;

// Device, queue and pipeline creation are one-time setup costs. They are
// deliberately kept out of the timed region: compiling the shader alone costs
// tens of milliseconds and would otherwise swamp the measurement entirely.
void init_metal() {
    if (pipelineState) return;

    device = MTLCreateSystemDefaultDevice();
    if (!device) {
        throw std::runtime_error("No Metal device available");
    }
    commandQueue = [device newCommandQueue];

    NSError *error = nil;
    id<MTLLibrary> library = nil;

    // Prefer the prebuilt metallib the build scripts produce; fall back to
    // compiling the .metal source only if it is not there.
    NSArray *libPaths = @[
        @"build/default.metallib",
        @"default.metallib",
        @"../build/default.metallib"
    ];
    for (NSString *path in libPaths) {
        if (![[NSFileManager defaultManager] fileExistsAtPath:path]) continue;
        library = [device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error];
        if (library) break;
    }

    if (!library) {
        NSArray *srcPaths = @[
            @"convolve_gpu_heavy.metal",
            @"gpgpu/convolve_gpu_heavy.metal",
            @"../gpgpu/convolve_gpu_heavy.metal"
        ];
        NSString *source = nil;
        for (NSString *path in srcPaths) {
            source = [NSString stringWithContentsOfFile:path
                                              encoding:NSUTF8StringEncoding
                                                 error:&error];
            if (source) break;
        }
        if (!source) {
            throw std::runtime_error("Failed to load default.metallib or convolve_gpu_heavy.metal");
        }
        library = [device newLibraryWithSource:source options:nil error:&error];
    }

    if (!library) {
        throw std::runtime_error(std::string("Metal compile error: ") +
                                 error.localizedDescription.UTF8String);
    }

    id<MTLFunction> fn = [library newFunctionWithName:@"convolve_1d_gpu_heavy"];
    if (!fn) {
        throw std::runtime_error("Kernel convolve_1d_gpu_heavy not found in Metal library");
    }

    pipelineState = [device newComputePipelineStateWithFunction:fn error:&error];
    if (!pipelineState) {
        throw std::runtime_error(std::string("Failed to create pipeline: ") +
                                 error.localizedDescription.UTF8String);
    }
}

// Buffers persist across runs so repeated timings measure the dispatch, not
// reallocation.
struct GpuBuffers {
    id<MTLBuffer> input = nil;
    id<MTLBuffer> kernel = nil;
    id<MTLBuffer> output = nil;
    uint32_t inputSize = 0;
    uint32_t kernelSize = 0;
};

GpuBuffers make_buffers(const std::vector<int16_t>& input, const std::vector<float>& kernel) {
    if (kernel.size() > KERNEL_MAX) {
        throw std::runtime_error("Kernel too large for the GPU kernel cache (max " +
                                 std::to_string(KERNEL_MAX) + " taps)");
    }
    if (input.empty()) {
        throw std::runtime_error("Input is empty");
    }

    GpuBuffers b;
    b.inputSize = (uint32_t)input.size();
    b.kernelSize = (uint32_t)kernel.size();

    b.input = [device newBufferWithBytes:input.data()
                                  length:input.size() * sizeof(int16_t)
                                 options:MTLResourceStorageModeShared];
    b.kernel = [device newBufferWithBytes:kernel.data()
                                   length:kernel.size() * sizeof(float)
                                  options:MTLResourceStorageModeShared];
    b.output = [device newBufferWithLength:input.size() * sizeof(int16_t)
                                   options:MTLResourceStorageModeShared];
    if (!b.input || !b.kernel || !b.output) {
        throw std::runtime_error("Failed to allocate Metal buffers");
    }
    return b;
}

void gpu_convolve(GpuBuffers& b) {
    id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];

    [encoder setComputePipelineState:pipelineState];
    [encoder setBuffer:b.input offset:0 atIndex:0];
    [encoder setBuffer:b.kernel offset:0 atIndex:1];
    [encoder setBuffer:b.output offset:0 atIndex:2];
    [encoder setBytes:&b.inputSize length:sizeof(uint32_t) atIndex:3];
    [encoder setBytes:&b.kernelSize length:sizeof(uint32_t) atIndex:4];

    uint32_t workItems = (b.inputSize + 3) / 4;

    MTLSize gridSize = MTLSizeMake(workItems, 1, 1);
    MTLSize tgSize   = MTLSizeMake(std::min<uint32_t>(THREADGROUP_SIZE, workItems), 1, 1);

    [encoder dispatchThreads:gridSize threadsPerThreadgroup:tgSize];
    [encoder endEncoding];
    [commandBuffer commit];
    [commandBuffer waitUntilCompleted];

    if (commandBuffer.error) {
        throw std::runtime_error(std::string("GPU execution failed: ") +
                                 commandBuffer.error.localizedDescription.UTF8String);
    }
}

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            CLIArgs args = CLIParser::parse(argc, argv);
            if (args.help_requested) {
                CLIParser::printUsage(argv[0]);
                return 0;
            }

            WavFile input_wav = WavIO::read(args.input_path);

            init_metal();
            GpuBuffers buffers = make_buffers(input_wav.samples, args.kernel);

            for (int i = 0; i < args.warmup; ++i) {
                gpu_convolve(buffers);
            }

            std::cout.precision(6);
            for (int i = 0; i < args.runs; ++i) {
                auto start = std::chrono::steady_clock::now();
                gpu_convolve(buffers);
                auto end = std::chrono::steady_clock::now();

                double ms = std::chrono::duration<double, std::milli>(end - start).count();
                std::cout << ms << "ms" << "\n";
            }

            std::vector<int16_t> output_samples(input_wav.samples.size());
            memcpy(output_samples.data(), buffers.output.contents,
                   output_samples.size() * sizeof(int16_t));

            WavFile output_wav = input_wav;
            output_wav.samples = output_samples;
            WavIO::write(args.output_path, output_wav);
        } catch (const std::exception& ex) {
            std::cerr << "\nError: " << ex.what() << "\n";
            return 1;
        }
    }
    return 0;
}
