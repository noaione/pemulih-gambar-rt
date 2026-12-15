#include <cuda_fp16.h>
#include "../../common/tensor_core.cuh"

// mixed and fp16 sessions keep FP16 NHWC features and run every 3x3 convolution on Tensor Cores,
// fused with the pointwise work that follows it. Bias, activation, and residual math is FP32.
// fp32 sessions use cuDNN convolutions and the `*_full` NCHW kernels at the end.

namespace {
constexpr int context = 2;
constexpr int features = 48;
constexpr int tile_h = 8;
constexpr int tile_w = 16;
constexpr int rows = 2; // runs of 16 pixels per warp
constexpr int threads = tile_h / rows * 32;
constexpr int halo_w = tile_w + 2;
constexpr int halo_pixels = (tile_h + 2) * halo_w;

__device__ int reflected(int coord, int extent) {
    if (coord < 0) return -coord;
    return coord < extent ? coord : 2 * extent - coord - 2;
}

__device__ __forceinline__ float silu_value(float x) { return x / (1.f + expf(-x)); }

__device__ __forceinline__ float2 add(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }

__device__ __forceinline__ float2 load_pair(const half* p) {
    return __half22float2(*reinterpret_cast<const half2*>(p));
}

__device__ __forceinline__ void store_pair(half* p, float2 v) {
    *reinterpret_cast<half2*>(p) = __floats2half2_rn(v.x, v.y);
}

// Every input channel of the tile plus its weights. 48-channel inputs stream one filter tap at a
// time through two buffers; the others hold all nine taps.
template<int Cin, int Cout>
struct Tile {
    static constexpr int taps = Cin == features ? 1 : 9;
    static constexpr int stage = taps * Cin * Cout;
    half pixels[halo_pixels * Cin];
    half weights[(taps == 9 ? 1 : 2) * stage];
};

// 3x3 convolution of one 8x16-pixel tile. Inputs are staged as 16-channel planes; `extra` holds
// the last plane of the 64-channel tail input.
template<int Cin, int Cout, bool HalfAcc>
__device__ __forceinline__ void convolve(Accumulator<HalfAcc> (&acc)[rows][Cout / 8], Tile<Cin, Cout>& smem,
                                         const half* input, const half* extra, const half* weight, int h, int w) {
    using T = Tile<Cin, Cout>;
    constexpr int planes = Cin / 16;
    constexpr int stages = 9 / T::taps;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    for (int i = tid; i < halo_pixels * planes * 2; i += threads) {
        const int pixel = i / (planes * 2), chunk = i % (planes * 2), plane = chunk >> 1;
        const int y = blockIdx.y * tile_h + pixel / halo_w - 1, x = blockIdx.x * tile_w + pixel % halo_w - 1;
        const bool valid = y >= 0 && y < h && x >= 0 && x < w;
        const size_t p = (size_t(blockIdx.z) * h + y) * w + x;
        const half* source = Cin == 64 && plane == 3 ? extra + p * 16 + (chunk & 1) * 8
                                                     : input + p * (Cin == 64 ? features : Cin) + chunk * 8;
        copy_async(smem.pixels + plane * halo_pixels * 16 + swizzle16(pixel, chunk & 1), valid ? source : input, valid);
    }
    auto load_weights = [&](int stage) {
        for (int i = tid; i < T::stage / 8; i += threads)
            copy_async_always(smem.weights + (stage & 1) * T::stage + i * 8, weight + stage * T::stage + i * 8);
    };
    load_weights(0);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

#pragma unroll
    for (int stage = 0; stage < stages; ++stage) {
        if (stage + 1 < stages) {
            load_weights(stage + 1);
            cp_async_commit();
        }
#pragma unroll
        for (int t = 0; t < T::taps; ++t) {
            const int tap = stage * T::taps + t;
#pragma unroll
            for (int plane = 0; plane < planes; ++plane) {
                unsigned a[rows][4];
#pragma unroll
                for (int r = 0; r < rows; ++r) {
                    const int pixel = (warp * rows + r + tap / 3) * halo_w + (lane & 15) + tap % 3;
                    load_matrix_x4(a[r], smem.pixels + plane * halo_pixels * 16 + swizzle16(pixel, lane >> 4));
                }
                const half* filter = smem.weights + (stage & 1) * T::stage + (t * planes + plane) * Cout * 16;
#pragma unroll
                for (int g = 0; g < Cout / 16; ++g) {
                    unsigned b[4];
                    load_matrix_x4(b, filter + swizzle16(g * 16 + (lane >> 4) * 8 + (lane & 7), (lane >> 3) & 1));
#pragma unroll
                    for (int r = 0; r < rows; ++r) {
                        acc[r][g * 2].mma(a[r], b[0], b[1]);
                        acc[r][g * 2 + 1].mma(a[r], b[2], b[3]);
                    }
                }
            }
        }
        if (stage + 1 < stages) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }
}

// Calls emit(y, x, row, half_row) for each in-bounds pixel whose results this thread holds.
// Channels are 8 * accumulator + 2 * (lane & 3) and the next one.
template<typename Emit>
__device__ __forceinline__ void for_outputs(int h, int w, Emit emit) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int r = 0; r < rows; ++r) {
        const int y = blockIdx.y * tile_h + warp * rows + r;
#pragma unroll
        for (int half_row = 0; half_row < 2; ++half_row) {
            const int x = blockIdx.x * tile_w + half_row * 8 + (lane >> 2);
            if (y < h && x < w) emit(y, x, r, half_row);
        }
    }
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
    for (int c = 0; c < 16; c += 2)
        store_pair(input + size_t(i) * 16 + c, make_float2(c == 0 ? r : c == 2 ? b : 0.f, c == 0 ? g : 0.f));
    auto project = [&](half* output, const half* weight, const float* bias, int channels) {
        for (int c = 0; c < channels; ++c) {
            const half* k = weight + c * 8;
            output[size_t(i) * channels + c] =
                __float2half_rn(r * float(k[0]) + g * float(k[1]) + b * float(k[2]) + bias[c]);
        }
    };
    project(rgb_skip, rgb_weight, rgb_bias, 16);
    project(skip, skip_weight, skip_bias, features);
}

template<int Cin, bool Silu, bool HalfAcc>
__device__ __forceinline__ void conv_impl(half* output, const half* input, const half* weight, const float* bias,
                                          int h, int w) {
    __shared__ Tile<Cin, features> smem;
    Accumulator<HalfAcc> acc[rows][features / 8];
    convolve(acc, smem, input, nullptr, weight, h, w);
    for_outputs(h, w, [&](int y, int x, int r, int half_row) {
        half* pixel = output + ((size_t(blockIdx.z) * h + y) * w + x) * features;
#pragma unroll
        for (int g = 0; g < features / 8; ++g) {
            const int c = g * 8 + (threadIdx.x & 3) * 2;
            float2 v = add(acc[r][g].pair(half_row), *reinterpret_cast<const float2*>(bias + c));
            if (Silu) v = make_float2(silu_value(v.x), silu_value(v.y));
            store_pair(pixel + c, v);
        }
    });
}

// output = (value + shortcut) * tanh(gate) + middle, where the convolution yields value and gate.
// `output` may be `shortcut`.
template<bool HalfAcc>
__device__ __forceinline__ void conv_gate_impl(half* output, const half* input, const half* weight, const float* bias,
                                               const half* shortcut, const half* middle, int h, int w) {
    __shared__ Tile<features, 2 * features> smem;
    Accumulator<HalfAcc> acc[rows][features / 4];
    convolve(acc, smem, input, nullptr, weight, h, w);
    for_outputs(h, w, [&](int y, int x, int r, int half_row) {
        const size_t pixel = ((size_t(blockIdx.z) * h + y) * w + x) * features;
#pragma unroll
        for (int g = 0; g < features / 8; ++g) {
            const int c = g * 8 + (threadIdx.x & 3) * 2;
            const float2 b = *reinterpret_cast<const float2*>(bias + c);
            const float2 value = add(add(acc[r][g].pair(half_row), b), load_pair(shortcut + pixel + c));
            const float2 gate = add(acc[r][g + features / 8].pair(half_row),
                                    *reinterpret_cast<const float2*>(bias + features + c));
            float2 v = make_float2(value.x * tanhf(gate.x), value.y * tanhf(gate.y));
            if (middle != nullptr) v = add(v, load_pair(middle + pixel + c));
            store_pair(output + pixel + c, v);
        }
    });
}

// Convolution of [body, RGB shortcut], 2x pixel shuffle, and crop to planar [N, 3, 2h, 2w].
// `h` and `w` are the unpadded input extents.
template<class T>
__device__ __forceinline__ void conv_tail_impl(T* output, const half* body, const half* rgb_skip, const half* weight,
                                               const float* bias, int h, int w) {
    __shared__ Tile<64, 16> smem;
    Accumulator<false> acc[rows][2];
    convolve(acc, smem, body, rgb_skip, weight, h + 2 * context, w + 2 * context);
    for_outputs(h + 2 * context, w + 2 * context, [&](int y, int x, int r, int half_row) {
        y -= context;
        x -= context;
        if (y < 0 || y >= h || x < 0 || x >= w) return;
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
