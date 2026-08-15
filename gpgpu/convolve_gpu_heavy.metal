#include <metal_stdlib>
using namespace metal;

#define KERNEL_MAX 1024
#define UNROLL 4

// Mirrors the CPU implementation: true convolution (kernel reversed relative to
// the input) with zero padding, y[i] = sum_j kern[j] * x[i + center - j].
kernel void convolve_1d_gpu_heavy(
    device const int16_t* input [[buffer(0)]],
    device const float*  kern  [[buffer(1)]],
    device int16_t*       output [[buffer(2)]],
    constant uint& input_size [[buffer(3)]],
    constant uint& kernel_size [[buffer(4)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads_per_tg [[threads_per_threadgroup]]
) {
    threadgroup float tg_kernel[KERNEL_MAX];

    // Strided load. The final threadgroup of a dispatchThreads: grid can be
    // smaller than the nominal size, so a plain `if (tid < kernel_size)` would
    // leave the upper taps unwritten there. Every thread walks the whole kernel
    // in steps of the *actual* threadgroup size instead.
    // Stored reversed so the inner loop walks input and coefficients forward.
    const uint taps = min(kernel_size, (uint)KERNEL_MAX);
    for (uint t = tid; t < taps; t += threads_per_tg) {
        tg_kernel[t] = kern[taps - 1 - t];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Oversized kernels would read past tg_kernel; refuse rather than corrupt.
    if (kernel_size > (uint)KERNEL_MAX) return;

    uint base = gid * UNROLL;
    if (base >= input_size) return;

    // Tap j reads input[i - offset + j] once the kernel is applied in reverse.
    int offset = int(kernel_size) - 1 - int(kernel_size / 2);

    #pragma unroll
    for (uint u = 0; u < UNROLL; ++u) {
        uint idx = base + u;
        if (idx >= input_size) break;

        float sum = 0.0f;

        for (uint k = 0; k < kernel_size; ++k) {
            int input_idx = int(idx) - offset + int(k);
            if (input_idx >= 0 && input_idx < int(input_size)) {
                sum += float(input[input_idx]) * tg_kernel[k];
            }
        }

        sum = clamp(sum, -32768.0f, 32767.0f);
        output[idx] = int16_t(round(sum));
    }
}
