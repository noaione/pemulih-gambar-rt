#include <cuda_fp16.h>
#include "../../common/conv48.cuh"

// mixed and fp16 sessions keep FP16 NHWC features and run every convolution on Tensor Cores, fused
// with the pointwise work that follows it. Bias, activation, and gate math is FP32.
// fp32 sessions use cuDNN convolutions and the `*_full` NCHW kernels at the end.

namespace {
// Planar RGB to 16 NHWC lanes, RGB first.
template<class T>
__device__ void pack_impl(half* output, const T* image, int area, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const T* source = image + size_t(i / area) * 3 * area + i % area;
    const float r = float(source[0]), g = float(source[area]), b = float(source[2 * size_t(area)]);
    for (int c = 0; c < 16; c += 2)
        store_pair(output + size_t(i) * 16 + c, make_float2(c == 0 ? r : c == 2 ? b : 0.f, c == 0 ? g : 0.f));
}

__device__ __forceinline__ float span_gate(float value, float shortcut) {
    // sigmoid(x) - 0.5 == 0.5 * tanh(x / 2), without the cancellation near zero.
    return (value + shortcut) * 0.5f * tanhf(0.5f * value);
}

// output = (value + shortcut) * (sigmoid(value) - 0.5). `output` may be `shortcut`.
template<bool HalfAcc>
__device__ __forceinline__ void conv_gate_impl(half* output, const half* input, const half* weight, const float* bias,
                                               const half* shortcut, int h, int w) {
    __shared__ Tile<features, features> smem;
    Accumulator<HalfAcc> acc[rows][features / 8];
    convolve(acc, smem, input, nullptr, weight, h, w);
    for_outputs(h, w, [&](int y, int x, int r, int half_row) {
        const size_t pixel = ((size_t(blockIdx.z) * h + y) * w + x) * features;
#pragma unroll
        for (int g = 0; g < features / 8; ++g) {
            const int c = g * 8 + (threadIdx.x & 3) * 2;
            const float2 v = add(acc[r][g].pair(half_row), *reinterpret_cast<const float2*>(bias + c));
            const float2 s = load_pair(shortcut + pixel + c);
            store_pair(output + pixel + c, make_float2(span_gate(v.x, s.x), span_gate(v.y, s.y)));
        }
    });
}

// Convolution and 2x pixel shuffle to planar [N, 3, 2h, 2w].
template<class T>
__device__ __forceinline__ void conv_tail_impl(T* output, const half* input, const half* weight, const float* bias,
                                               int h, int w) {
    __shared__ Tile<features, 16> smem;
    Accumulator<false> acc[rows][2];
    convolve(acc, smem, input, nullptr, weight, h, w);
    for_outputs(h, w, [&](int y, int x, int r, int half_row) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int lane = g * 8 + (threadIdx.x & 3) * 2; // channel * 4 + dy * 2
            if (lane >= 12) return;
            const float2 v = add(acc[r][g].pair(half_row), *reinterpret_cast<const float2*>(bias + lane));
            T* pair = output + ((size_t(blockIdx.z) * 3 + lane / 4) * 2 * h + 2 * y + (lane >> 1 & 1)) * 2 * w + 2 * x;
            pair[0] = T(v.x);
            pair[1] = T(v.y);
        }
    });
}
}

extern "C" __global__ void pack_f16(half* output, const half* image, int area, int count) {
    pack_impl(output, image, area, count);
}
extern "C" __global__ void pack_f32(half* output, const float* image, int area, int count) {
    pack_impl(output, image, area, count);
}

// conv_rgb, conv, mix and the tail accumulate in FP32 in every session. The suffix of the others is
// the accumulation type.
extern "C" __global__ void conv_rgb(half* output, const half* input, const half* weight, const float* bias,
                                    int h, int w) {
    conv_impl<16, false, false>(output, input, weight, bias, h, w);
}
extern "C" __global__ void conv(half* output, const half* input, const half* weight, const float* bias, int h, int w) {
    conv_impl<features, false, false>(output, input, weight, bias, h, w);
}
extern "C" __global__ void conv_silu_f16(half* output, const half* input, const half* weight, const float* bias,
                                         int h, int w) {
    conv_impl<features, true, true>(output, input, weight, bias, h, w);
}
extern "C" __global__ void conv_silu_f32(half* output, const half* input, const half* weight, const float* bias,
                                         int h, int w) {
    conv_impl<features, true, false>(output, input, weight, bias, h, w);
}
extern "C" __global__ void conv_gate_f16(half* output, const half* input, const half* weight, const float* bias,
                                         const half* shortcut, int h, int w) {
    conv_gate_impl<true>(output, input, weight, bias, shortcut, h, w);
}
extern "C" __global__ void conv_gate_f32(half* output, const half* input, const half* weight, const float* bias,
                                         const half* shortcut, int h, int w) {
    conv_gate_impl<false>(output, input, weight, bias, shortcut, h, w);
}
extern "C" __global__ void conv_tail_f16(half* output, const half* input, const half* weight, const float* bias,
                                         int h, int w) {
    conv_tail_impl(output, input, weight, bias, h, w);
}
extern "C" __global__ void conv_tail_f32(float* output, const half* input, const half* weight, const float* bias,
                                         int h, int w) {
    conv_tail_impl(output, input, weight, bias, h, w);
}

// 1x1 convolution of four concatenated 48-channel inputs, streamed one input at a time through two buffers.
extern "C" __global__ void mix(half* output, const half* first, const half* weight, const float* bias,
                               const half* second, const half* third, const half* fourth, int h, int w) {
    constexpr int pixels = tile_h * tile_w, chunks = features / 8;
    __shared__ half values[2][pixels * features];
    __shared__ half weights[2][features * features];
    Accumulator<false> acc[rows][features / 8];
    const half* inputs[4] = {first, second, third, fourth};
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    auto load = [&](int stage) {
        for (int i = tid; i < pixels * chunks; i += threads) {
            const int pixel = i / chunks, chunk = i % chunks;
            const int y = blockIdx.y * tile_h + pixel / tile_w, x = blockIdx.x * tile_w + pixel % tile_w;
            const bool valid = y < h && x < w;
            const half* source = inputs[stage] + ((size_t(blockIdx.z) * h + y) * w + x) * features + chunk * 8;
            copy_async(values[stage & 1] + (chunk >> 1) * pixels * 16 + swizzle16(pixel, chunk & 1),
                       valid ? source : inputs[stage], valid);
        }
        for (int i = tid; i < features * features / 8; i += threads)
            copy_async_always(weights[stage & 1] + i * 8, weight + (stage * features * features + i * 8));
        cp_async_commit();
    };
    load(0);
    cp_async_wait<0>();
    __syncthreads();
#pragma unroll
    for (int stage = 0; stage < 4; ++stage) {
        if (stage < 3) load(stage + 1);
#pragma unroll
        for (int plane = 0; plane < features / 16; ++plane) {
            unsigned a[rows][4];
#pragma unroll
            for (int r = 0; r < rows; ++r)
                load_matrix_x4(a[r], values[stage & 1] + plane * pixels * 16 +
                                         swizzle16((warp * rows + r) * tile_w + (lane & 15), lane >> 4));
            const half* filter = weights[stage & 1] + plane * features * 16;
#pragma unroll
            for (int g = 0; g < features / 16; ++g) {
                unsigned b[4];
                load_matrix_x4(b, filter + swizzle16(g * 16 + (lane >> 4) * 8 + (lane & 7), (lane >> 3) & 1));
#pragma unroll
                for (int r = 0; r < rows; ++r) {
                    acc[r][g * 2].mma(a[r], b[0], b[1]);
                    acc[r][g * 2 + 1].mma(a[r], b[2], b[3]);
                }
            }
        }
        if (stage < 3) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }
    for_outputs(h, w, [&](int y, int x, int r, int half_row) {
        half* pixel = output + ((size_t(blockIdx.z) * h + y) * w + x) * features;
#pragma unroll
        for (int g = 0; g < features / 8; ++g) {
            const int c = g * 8 + (tid & 3) * 2;
            store_pair(pixel + c, add(acc[r][g].pair(half_row), *reinterpret_cast<const float2*>(bias + c)));
        }
    });
}

extern "C" __global__ void bias_full(float* output, const float* bias, int silu, int area, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float value = output[i] + bias[i / area % features];
    output[i] = silu ? silu_value(value) : value;
}

extern "C" __global__ void gate_full(float* output, const float* projection, const float* shortcut, const float* bias,
                                     int area, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    output[i] = span_gate(projection[i] + bias[i / area % features], shortcut[i]);
}

// `count` is in pixels.
extern "C" __global__ void mix_full(float* output, const float* first, const float* weight, const float* bias,
                                    const float* second, const float* third, const float* fourth, int area,
                                    int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const size_t base = size_t(i / area) * features * area + i % area;
    const float* inputs[4] = {first, second, third, fourth};
    float values[4 * features];
    for (int c = 0; c < 4 * features; ++c) values[c] = inputs[c / features][base + size_t(c % features) * area];
    for (int out = 0; out < features; ++out) {
        float sum = bias[out];
        for (int c = 0; c < 4 * features; ++c) sum = fmaf(values[c], weight[out * 4 * features + c], sum);
        output[base + size_t(out) * area] = sum;
    }
}

extern "C" __global__ void shuffle_full(float* output, const float* input, const float* bias, int h, int w, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int x = i % (2 * w), row = i / (2 * w), y = row % (2 * h);
    const int n = row / (6 * h), c = row / (2 * h) % 3;
    const int lane = c * 4 + (y % 2) * 2 + x % 2;
    output[i] = input[((size_t(n) * 12 + lane) * h + y / 2) * w + x / 2] + bias[lane];
}
