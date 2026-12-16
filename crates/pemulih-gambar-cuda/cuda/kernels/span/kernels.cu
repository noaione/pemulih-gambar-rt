#include <cuda_fp16.h>
#define CONV48_TILE_H 16
#define CONV48_FAST_SILU true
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
    const half2 rgb[4] = {__floats2half2_rn(r, g), __floats2half2_rn(b, 0.f)};
    uint4* target = reinterpret_cast<uint4*>(output) + size_t(i) * 2;
    target[0] = *reinterpret_cast<const uint4*>(rgb);
    target[1] = make_uint4(0u, 0u, 0u, 0u);
}

template<bool Fast = false>
__device__ __forceinline__ float span_gate(float value, float shortcut) {
    // sigmoid(x) - 0.5 == 0.5 * tanh(x / 2), without the cancellation near zero.
    return (value + shortcut) * 0.5f * (Fast ? tanh_fast(0.5f * value) : tanhf(0.5f * value));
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
            store_pair(output + pixel + c, make_float2(span_gate<HalfAcc>(v.x, s.x), span_gate<HalfAcc>(v.y, s.y)));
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

// conv_rgb and the tail accumulate in FP32 in every session. The suffix of the others is
// the accumulation type.
extern "C" __global__ void conv_rgb(half* output, const half* input, const half* weight, const float* bias,
                                    int h, int w) {
    conv_impl<16, false, false>(output, input, weight, bias, h, w);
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

namespace {
// 3x3 convolution of `input` plus 1x1 convolutions of three more 48-channel inputs, whose weights
// follow the nine taps.
template<bool HalfAcc>
__device__ __forceinline__ void conv_mix_impl(half* output, const half* input, const half* weight, const float* bias,
                                              const half* second, const half* third, const half* fourth, int h, int w) {
    __shared__ Tile<features, features> smem;
    Accumulator<HalfAcc> acc[rows][features / 8];
    convolve(acc, smem, input, nullptr, weight, h, w);
    const half* inputs[3] = {second, third, fourth};
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        __syncthreads();
        load_pixels(smem, inputs[i], nullptr, h, w);
        load_weights(smem, weight, 9 + i);
        cp_async_commit();
        finish_loads();
        accumulate(acc, smem, 9 + i, 0, 4);
    }
    store_outputs<false>(acc, output, bias, h, w);
}
}
extern "C" __global__ void conv_mix_f16(half* output, const half* input, const half* weight, const float* bias,
                                        const half* second, const half* third, const half* fourth, int h, int w) {
    conv_mix_impl<true>(output, input, weight, bias, second, third, fourth, h, w);
}
extern "C" __global__ void conv_mix_f32(half* output, const half* input, const half* weight, const float* bias,
                                        const half* second, const half* third, const half* fourth, int h, int w) {
    conv_mix_impl<false>(output, input, weight, bias, second, third, fourth, h, w);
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
