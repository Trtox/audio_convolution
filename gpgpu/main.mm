#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include "../src/wav.hpp"
#include "../src/cli.hpp"

static const uint32_t THREADGROUP_SIZE = 256;

static id<MTLDevice> device = nil;
static id<MTLCommandQueue> commandQueue = nil;
static id<MTLComputePipelineState> pipelineState = nil;

void init_metal() {
    if (pipelineState) return;

    device = MTLCreateSystemDefaultDevice();
    commandQueue = [device newCommandQueue];

    NSError *error = nil;
    
    NSArray *possiblePaths = @[
        @"convolve_gpu_heavy.metal",
        @"gpgpu/convolve_gpu_heavy.metal",
        @"../gpgpu/convolve_gpu_heavy.metal"
    ];
    
    NSString *source = nil;
    for (NSString *path in possiblePaths) {
        source = [NSString stringWithContentsOfFile:path
                                          encoding:NSUTF8StringEncoding
                                             error:&error];
        if (source) {
            break;
        }
    }

    if (!source) {
        std::cerr << "Failed to load .metal file from any location\n";
        std::cerr << "Make sure convolve_gpu_heavy.metal exists\n";
        exit(1);
    }

    id<MTLLibrary> library =
        [device newLibraryWithSource:source options:nil error:&error];

    if (!library) {
        std::cerr << "Metal compile error: "
                  << error.localizedDescription.UTF8String << "\n";
        exit(1);
    }

    id<MTLFunction> fn =
        [library newFunctionWithName:@"convolve_1d_gpu_heavy"];

    pipelineState =
        [device newComputePipelineStateWithFunction:fn error:&error];

    if (!pipelineState) {
        std::cerr << "Failed to create pipeline\n";
        exit(1);
    }
}

std::vector<int16_t> gpu_convolve(
    const std::vector<int16_t>& input,
    const std::vector<float>& kernel
) {
    init_metal();

    uint32_t inputSize  = (uint32_t)input.size();
    uint32_t kernelSize = (uint32_t)kernel.size();

    std::vector<int16_t> output(inputSize);

    id<MTLBuffer> inputBuffer =
        [device newBufferWithBytes:input.data()
                            length:inputSize * sizeof(int16_t)
                           options:MTLResourceStorageModeShared];

    id<MTLBuffer> kernelBuffer =
        [device newBufferWithBytes:kernel.data()
                            length:kernelSize * sizeof(float)
                           options:MTLResourceStorageModeShared];

    id<MTLBuffer> outputBuffer =
        [device newBufferWithLength:inputSize * sizeof(int16_t)
                           options:MTLResourceStorageModeShared];

    id<MTLCommandBuffer> commandBuffer =
        [commandQueue commandBuffer];

    id<MTLComputeCommandEncoder> encoder =
        [commandBuffer computeCommandEncoder];

    [encoder setComputePipelineState:pipelineState];
    [encoder setBuffer:inputBuffer offset:0 atIndex:0];
    [encoder setBuffer:kernelBuffer offset:0 atIndex:1];
    [encoder setBuffer:outputBuffer offset:0 atIndex:2];
    [encoder setBytes:&inputSize length:sizeof(uint32_t) atIndex:3];
    [encoder setBytes:&kernelSize length:sizeof(uint32_t) atIndex:4];

    uint32_t workItems = (inputSize + 3) / 4;

    MTLSize gridSize = MTLSizeMake(workItems, 1, 1);
    MTLSize tgSize   = MTLSizeMake(THREADGROUP_SIZE, 1, 1);

    [encoder dispatchThreads:gridSize
      threadsPerThreadgroup:tgSize];

    [encoder endEncoding];
    [commandBuffer commit];
    [commandBuffer waitUntilCompleted];

    memcpy(output.data(),
           outputBuffer.contents,
           inputSize * sizeof(int16_t));

    return output;
}

int main(int argc, char** argv) {
    CLIArgs args = CLIParser::parse(argc, argv);
    
    WavFile input_wav = WavIO::read(args.input_path);
    
    auto start = std::chrono::high_resolution_clock::now();
    std::vector<int16_t> output_samples = gpu_convolve(input_wav.samples, args.kernel);
    auto end = std::chrono::high_resolution_clock::now();
    
    auto duration_us = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    double duration_ms = duration_us / 1000.0;
    
    WavFile output_wav = input_wav;
    output_wav.samples = output_samples;
    WavIO::write(args.output_path, output_wav);
    
    std::cout << duration_ms << "ms" << std::endl;
    
    return 0;
}