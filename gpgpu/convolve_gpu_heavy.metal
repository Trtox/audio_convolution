#include <metal_stdlib>
using namespace metal;

#define KERNEL_MAX 256
#define UNROLL 4

kernel void convolve_1d_gpu_heavy(
    device const int16_t* input [[buffer(0)]],
    device const float*  kern  [[buffer(1)]],
    device int16_t*       output [[buffer(2)]],
    constant uint& input_size [[buffer(3)]],
    constant uint& kernel_size [[buffer(4)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float tg_kernel[KERNEL_MAX];

    if (tid < kernel_size) {
        tg_kernel[tid] = kern[tid];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base = gid * UNROLL;
    if (base >= input_size) return;

    int kernel_half = int(kernel_size) / 2;

    #pragma unroll
    for (uint u = 0; u < UNROLL; ++u) {
        uint idx = base + u;
        if (idx >= input_size) break;

        float sum = 0.0f;

        for (uint k = 0; k < kernel_size; ++k) {
            int input_idx = int(idx) + int(k) - kernel_half;
            if (input_idx >= 0 && input_idx < int(input_size)) {
                sum += float(input[input_idx]) * tg_kernel[k];
            }
        }

        sum = clamp(sum, -32768.0f, 32767.0f);
        output[idx] = int16_t(round(sum));
    }
}