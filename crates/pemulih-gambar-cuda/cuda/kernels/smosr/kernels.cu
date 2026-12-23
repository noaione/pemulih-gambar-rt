#include <cuda_fp16.h>
#define CONV48_FAST_SILU true
#include "../../common/conv48.cuh"

// mixed and fp16 sessions keep FP16 NHWC features and run every 3x3 convolution on Tensor Cores,
// fused with the pointwise work that follows it. Bias, activation, and residual math is FP32.
// fp32 sessions use cuDNN convolutions and the `*_full` NCHW kernels at the end.

namespace {
constexpr int context = 2;

__device__ int reflected(int coord, int extent) {
    if (coord < 0) return -coord;
    return coord < extent ? coord : 2 * extent - coord - 2;
}

// Reflection padding and the two 1x1 RGB projections. `input` gets 16 lanes, RGB first.
template<class T>
__device__ void stem_impl(half* input, half* rgb_skip, half* skip, const T* image, const half* rgb_weight,
                          const float* rgb_bias, const half* skip_weight, const float* skip_bias, int h, int w,
                          int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int padded_w = w + 2 * context, padded_h = h + 2 * context;
    const int x = reflected(i % padded_w - context, w), y = reflected(i / padded_w % padded_h - context, h);
    const size_t plane = size_t(h) * w;
    const T* source = image + (size_t(i / padded_w / padded_h) * 3 * h + y) * w + x;
    const float r = float(source[0]), g = float(source[plane]), b = float(source[2 * plane]);
    const half2 rgb[4] = {__floats2half2_rn(r, g), __floats2half2_rn(b, 0.f)};
    uint4* target = reinterpret_cast<uint4*>(input) + size_t(i) * 2;
    target[0] = *reinterpret_cast<const uint4*>(rgb);
    target[1] = make_uint4(0u, 0u, 0u, 0u);
    // Scalar reads and writes here made this kernel ten times slower.
    auto project = [&](half* output, const half* weight, const float* bias, int channels) {
#pragma unroll
        for (int c = 0; c < channels; c += 8) {
            uint4 packed;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint2 row = *reinterpret_cast<const uint2*>(weight + (c + j) * 8);
                const half* k = reinterpret_cast<const half*>(&row);
                reinterpret_cast<half*>(&packed)[j] =
                    __float2half_rn(r * float(k[0]) + g * float(k[1]) + b * float(k[2]) + bias[c + j]);
            }
            *reinterpret_cast<uint4*>(output + size_t(i) * channels + c) = packed;
        }
    };
    project(rgb_skip, rgb_weight, rgb_bias, 16);
    project(skip, skip_weight, skip_bias, features);
}

// output = (value + shortcut) * tanh(gate) + middle, where the convolution yields value and gate.
// `output` may be `shortcut`.
template<bool HalfAcc>
__device__ __forceinline__ void conv_gate_impl(half* output, const half* input, const half* weight, const float* bias,
                                               const half* shortcut, const half* middle, int h, int w) {
    __shared__ Tile<features, 2 * features> smem;
    Accumulator<HalfAcc> acc[rows][features / 4];
    convolve(acc, smem, input, nullptr, weight, h, w);
    for_parts(h, w, [&](bool inside, size_t offset, int r, int half_row, int q) {
        PixelPart value = gather_part(acc[r], half_row, q), gate = gather_part(acc[r] + features / 8, half_row, q);
        if (!inside) return;
        const PixelPart skip = load_part(shortcut + offset, q);
        PixelPart last = {};
        if (middle != nullptr) last = load_part(middle + offset, q);
        add_bias(value, bias, q);
        add_bias(gate, bias + features, q);
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const float2 v = add(value.v[i], skip.v[i]);
            float2 g = gate.v[i];
            if constexpr (HalfAcc)
                g = make_float2(tanh_fast(g.x), tanh_fast(g.y));
            else
                g = make_float2(tanhf(g.x), tanhf(g.y));
            value.v[i] = middle != nullptr ? make_float2(fmaf(v.x, g.x, last.v[i].x), fmaf(v.y, g.y, last.v[i].y))
                                           : make_float2(v.x * g.x, v.y * g.y);
        }
        store_part(output + offset, value, q);
    });
}

// Convolution of [body, RGB shortcut], 2x pixel shuffle, and crop to planar [N, 3, 2h, 2w].
// `h` and `w` are the unpadded input extents.
template<class T>
__device__ __forceinline__ void conv_tail_impl(T* output, const half* body, const half* rgb_skip, const half* weight,
                                               const float* bias, int h, int w) {
    __shared__ Tile<64, 16> smem;
    Accumulator<false> acc[rows][2];
    convolve(acc, smem, body, rgb_skip, weight, h + 2 * context, w + 2 * context, context);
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

#define STEM_KERNEL(SUFFIX, T)                                                                                   \
    extern "C" __global__ void stem_##SUFFIX(half* input, half* rgb_skip, half* skip, const T* image,            \
                                             const half* rgb_weight, const float* rgb_bias,                      \
                                             const half* skip_weight, const float* skip_bias, int h, int w,      \
                                             int count) {                                                        \
        stem_impl(input, rgb_skip, skip, image, rgb_weight, rgb_bias, skip_weight, skip_bias, h, w, count);      \
    }
STEM_KERNEL(f16, half)
STEM_KERNEL(f32, float)

// conv_rgb_silu, conv and the tail accumulate in FP32 in every session: rounding there dominates the
// FP16 result, and they are a small share of the time. The suffix of the others is the accumulation type.
extern "C" __global__ void conv_rgb_silu(half* output, const half* input, const half* weight, const float* bias,
                                         int h, int w) {
    conv_impl<16, true, false>(output, input, weight, bias, h, w);
}
extern "C" __global__ void conv(half* output, const half* input, const half* weight, const float* bias,
                                int h, int w) {
    conv_impl<features, false, false>(output, input, weight, bias, h, w);
}
extern "C" __global__ void conv_silu_f16(half* output, const half* input, const half* weight, const float* bias,
                                         int h, int w) {
    conv_impl<features, true, true>(output, input, weight, bias, h, w);
}
extern "C" __global__ void conv_gate_f16(half* output, const half* input, const half* weight, const float* bias,
                                         const half* shortcut, const half* middle, int h, int w) {
    conv_gate_impl<true>(output, input, weight, bias, shortcut, middle, h, w);
}
extern "C" __global__ void conv_silu_f32(half* output, const half* input, const half* weight, const float* bias,
                                         int h, int w) {
    conv_impl<features, true, false>(output, input, weight, bias, h, w);
}
extern "C" __global__ void conv_gate_f32(half* output, const half* input, const half* weight, const float* bias,
                                         const half* shortcut, const half* middle, int h, int w) {
    conv_gate_impl<false>(output, input, weight, bias, shortcut, middle, h, w);
}

// SUFFIX names the output type.
#define TAIL_KERNEL(SUFFIX, T)                                                                                   \
    extern "C" __global__ void conv_tail_##SUFFIX(T* output, const half* body, const half* rgb_skip,           \
                                    const half* weight, const float* bias, int h, int w) {                       \
        conv_tail_impl(output, body, rgb_skip, weight, bias, h, w);                                              \
    }
TAIL_KERNEL(f16, half)
TAIL_KERNEL(f32, float)

extern "C" __global__ void pack_full(float* output, const float* input, int h, int w, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int padded_w = w + 2 * context, padded_h = h + 2 * context;
    const int row = i / padded_w, plane = row / padded_h;
    const int c = plane % 8, n = plane / 8;
    const int x = reflected(i % padded_w - context, w), y = reflected(row % padded_h - context, h);
    output[i] = c < 3 ? input[((n * 3 + c) * h + y) * w + x] : 0.f;
}

extern "C" __global__ void silu_full(float* output, const float* bias, int area, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    output[i] = silu_value(output[i] + bias[i / area % features]);
}

extern "C" __global__ void gate_full(float* output, const float* projection, const float* shortcut,
                                     const float* bias, const float* shortcut_bias, const float* middle_skip,
                                     int area, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int plane = i / area, c = plane % features, span = features * area;
    const int src = i + plane / features * span;
    const float value = projection[src] + bias[c];
    const float gate = projection[src + span] + bias[c + features];
    float skip = shortcut[i];
    if (shortcut_bias) skip += shortcut_bias[c];
    const float result = __fmul_rn(value + skip, tanhf(gate));
    output[i] = middle_skip ? result + middle_skip[i] : result;
}

extern "C" __global__ void concat_full(float* output, const float* rgb, const float* rgb_bias, const float* body,
                                       const float* body_bias, int area, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int pixel = i % area, plane = i / area, c = plane % 64, n = plane / 64;
    if (c < 12) output[i] = rgb[(n * 16 + c) * area + pixel] + rgb_bias[c];
    else if (c < 60) output[i] = body[(n * features + c - 12) * area + pixel] + body_bias[c - 12];
    else output[i] = 0.f;
}

extern "C" __global__ void shuffle_full(float* output, const float* input, const float* bias, int h, int w, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int x = i % (2 * w), row = i / (2 * w), y = row % (2 * h);
    const int n = row / (6 * h), c = row / (2 * h) % 3;
    const int lane = c * 4 + (y % 2) * 2 + x % 2;
    const int src = ((n * 16 + lane) * (h + 2 * context) + y / 2 + context) * (w + 2 * context) + x / 2 + context;
    output[i] = input[src] + bias[lane];
}
