// SMoSR HIP kernels (RDNA3/RDNA4 WMMA path). The scalar gfx10 variant lives in
// kernels_gfx10.hip.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "../../common/wmma.hpp"

namespace {

constexpr int wave = 32;
constexpr int tile_h = 16, tile_w = 16;
constexpr int context = 2;
constexpr int features = 48;

using pgrt_wmma::Float8;
using pgrt_wmma::Half8;
using pgrt_wmma::Operand;

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }

template <class T>
__device__ __forceinline__ T cast_out(float value);
template <>
__device__ __forceinline__ half cast_out<half>(float value) {
    return __float2half_rn(value);
}
template <>
__device__ __forceinline__ float cast_out<float>(float value) {
    return value;
}

__device__ __forceinline__ void store8(half *ptr, Float8 values) {
    *reinterpret_cast<uint4 *>(ptr) = __builtin_bit_cast(uint4, __builtin_convertvector(values, Half8));
}

enum class Epilogue { None, Silu };

template <Epilogue Post>
__device__ __forceinline__ void store_conv(half *output, const float *bias, int pixel, int cout, int oc,
                                           Float8 values) {
    if (bias) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            values[j] += bias[oc + j];
    }
    if constexpr (Post == Epilogue::Silu) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            values[j] = values[j] * sigmoid(values[j]);
    }
    store8(output + pixel * cout + oc, values);
}

// 3x3 WMMA convolution. Blocks cover a 16x16 pixel tile, staging haloed input
// and each tap's weight panel in LDS. One wave processes a 16-pixel row.
template <int OutTiles, int StaticCin, Epilogue Post>
__device__ void convolve_wmma(half *output, const half *input, const half *weight, const float *bias, int h, int w,
                              int stride, int cout, int batch) {
    (void)batch;
    constexpr int tap_count = 9;
    constexpr int in_stride = ((StaticCin / 8) | 1) * 8;
    constexpr int chunks = StaticCin / 8;
    constexpr int row_stride = (chunks | 1) * 8;
    __shared__ __align__(16) half in_shared[(tile_h + 2) * (tile_w + 2) * in_stride];
    __shared__ __align__(16) half w_shared[2][OutTiles * 16 * row_stride];
    const int lane = threadIdx.x % wave;
    const int wy = threadIdx.x / wave;
    const int p = lane % 16;
    const int k_start = pgrt_wmma::operand_start(lane);
    const int base_x = blockIdx.x * tile_w, base_y = blockIdx.y * tile_h, n = blockIdx.z;

    for (int i = threadIdx.x; i < (tile_h + 2) * (tile_w + 2) * chunks; i += blockDim.x) {
        const int chunk = i % chunks, pixel = i / chunks;
        const int hx = pixel % (tile_w + 2), hy = pixel / (tile_w + 2);
        const int gx = base_x + hx - 1, gy = base_y + hy - 1;
        uint4 value{};
        if (gx >= 0 && gx < w && gy >= 0 && gy < h) {
            const long long source = (static_cast<long long>(n) * h + gy) * w + gx;
            value = *reinterpret_cast<const uint4 *>(input + source * stride + chunk * 8);
        }
        *reinterpret_cast<uint4 *>(in_shared + pixel * in_stride + chunk * 8) = value;
    }

    auto load_weights = [&](int tap, int buf) {
        for (int i = threadIdx.x; i < cout * chunks; i += blockDim.x) {
            const int oc = i / chunks, chunk = i % chunks;
            *reinterpret_cast<uint4 *>(w_shared[buf] + oc * row_stride + chunk * 8) =
                *reinterpret_cast<const uint4 *>(weight + (oc * tap_count + tap) * StaticCin + chunk * 8);
        }
    };
    load_weights(0, 0);
    __syncthreads();
    Float8 accum[OutTiles]{};
#pragma unroll
    for (int tap = 0; tap < tap_count; ++tap) {
        const int dy = tap / 3 - 1;
        const int dx = tap % 3 - 1;
        const int buf = tap & 1;
        const half *src = in_shared + ((wy + 1 + dy) * (tile_w + 2) + (p + 1 + dx)) * in_stride;
#pragma unroll
        for (int k0 = 0; k0 < StaticCin; k0 += 16) {
            const int k = k0 + k_start;
            const int remaining = StaticCin - k;
            const Operand b = remaining > 0 ? pgrt_wmma::load(src + k, remaining) : Operand{};
#pragma unroll
            for (int oi = 0; oi < OutTiles; ++oi) {
                const int oc = oi * 16 + p;
                const Operand a = oc < cout && remaining > 0
                                      ? pgrt_wmma::load(w_shared[buf] + oc * row_stride + k, remaining)
                                      : Operand{};
                accum[oi] = pgrt_wmma::mma(a, b, accum[oi]);
            }
        }
        if (tap + 1 < tap_count) {
            load_weights(tap + 1, buf ^ 1);
            __syncthreads();
        }
    }
    const int x = base_x + p, y = base_y + wy;
    if (x >= w || y >= h)
        return;
    const int pixel = (n * h + y) * w + x;
#pragma unroll
    for (int oi = 0; oi < OutTiles; ++oi) {
        const int oc = oi * 16 + lane / 16 * 8;
        accum[oi] = pgrt_wmma::contiguous_rows(accum[oi], lane);
        if (oc >= cout)
            continue;
        store_conv<Post>(output, bias, pixel, cout, oc, accum[oi]);
    }
}

// 48 -> 96 projection fused with (value + shortcut) * tanh(gate) [+ middle].
__device__ void conv_gate_wmma(half *output, const half *input, const half *weight, const float *bias,
                               const half *shortcut, const half *middle, int h, int w, int batch) {
    (void)batch;
    constexpr int cin = features, cout = 2 * features;
    constexpr int tap_count = 9;
    constexpr int in_stride = ((cin / 8) | 1) * 8;
    constexpr int chunks = cin / 8;
    constexpr int row_stride = (chunks | 1) * 8;
    __shared__ __align__(16) half in_shared[(tile_h + 2) * (tile_w + 2) * in_stride];
    __shared__ __align__(16) half w_shared[2][96 * row_stride];
    const int lane = threadIdx.x % wave;
    const int wy = threadIdx.x / wave;
    const int p = lane % 16;
    const int k_start = pgrt_wmma::operand_start(lane);
    const int base_x = blockIdx.x * tile_w, base_y = blockIdx.y * tile_h, n = blockIdx.z;

    for (int i = threadIdx.x; i < (tile_h + 2) * (tile_w + 2) * chunks; i += blockDim.x) {
        const int chunk = i % chunks, pixel = i / chunks;
        const int hx = pixel % (tile_w + 2), hy = pixel / (tile_w + 2);
        const int gx = base_x + hx - 1, gy = base_y + hy - 1;
        uint4 value{};
        if (gx >= 0 && gx < w && gy >= 0 && gy < h) {
            const long long source = (static_cast<long long>(n) * h + gy) * w + gx;
            value = *reinterpret_cast<const uint4 *>(input + source * cin + chunk * 8);
        }
        *reinterpret_cast<uint4 *>(in_shared + pixel * in_stride + chunk * 8) = value;
    }

    auto load_weights = [&](int tap, int buf) {
        for (int i = threadIdx.x; i < cout * chunks; i += blockDim.x) {
            const int oc = i / chunks, chunk = i % chunks;
            *reinterpret_cast<uint4 *>(w_shared[buf] + oc * row_stride + chunk * 8) =
                *reinterpret_cast<const uint4 *>(weight + (oc * tap_count + tap) * cin + chunk * 8);
        }
    };
    load_weights(0, 0);
    __syncthreads();
    Float8 accum[6]{};
#pragma unroll
    for (int tap = 0; tap < tap_count; ++tap) {
        const int dy = tap / 3 - 1;
        const int dx = tap % 3 - 1;
        const int buf = tap & 1;
        const half *src = in_shared + ((wy + 1 + dy) * (tile_w + 2) + (p + 1 + dx)) * in_stride;
#pragma unroll
        for (int k0 = 0; k0 < cin; k0 += 16) {
            const int k = k0 + k_start;
            const int remaining = cin - k;
            const Operand b = remaining > 0 ? pgrt_wmma::load(src + k, remaining) : Operand{};
#pragma unroll
            for (int oi = 0; oi < 6; ++oi) {
                const int oc = oi * 16 + p;
                const Operand a = remaining > 0 ? pgrt_wmma::load(w_shared[buf] + oc * row_stride + k, remaining)
                                                : Operand{};
                accum[oi] = pgrt_wmma::mma(a, b, accum[oi]);
            }
        }
        if (tap + 1 < tap_count) {
            load_weights(tap + 1, buf ^ 1);
            __syncthreads();
        }
    }
    const int x = base_x + p, y = base_y + wy;
    if (x >= w || y >= h)
        return;
    const int pixel = (n * h + y) * w + x;
#pragma unroll
    for (int oi = 0; oi < 3; ++oi) {
        const int oc = oi * 16 + lane / 16 * 8;
        Float8 value = pgrt_wmma::contiguous_rows(accum[oi], lane);
        Float8 gate = pgrt_wmma::contiguous_rows(accum[oi + 3], lane);
        const Float8 skip = __builtin_convertvector(pgrt_wmma::load_vector(shortcut + pixel * features + oc), Float8);
        const Float8 extra =
            middle ? __builtin_convertvector(pgrt_wmma::load_vector(middle + pixel * features + oc), Float8)
                   : Float8{};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = value[j] + bias[oc + j] + skip[j];
            const float g = gate[j] + bias[features + oc + j];
            value[j] = v * tanhf(g) + extra[j];
        }
        store8(output + pixel * features + oc, value);
    }
}

// 64-channel (body + RGB shortcut) 3x3 convolution, 2x shuffle, and crop the
// two-pixel internal context. h and w are the unpadded input extents.
template <class T>
__device__ void conv_tail_wmma(T *output, const half *body, const half *rgb, const half *weight, const float *bias,
                               int h, int w, int batch) {
    (void)batch;
    constexpr int channels = 64, tap_count = 9;
    constexpr int in_stride = ((channels / 8) | 1) * 8; // 72 halves
    constexpr int chunks = channels / 8;
    constexpr int row_stride = (chunks | 1) * 8;
    __shared__ __align__(16) half in_shared[(tile_h + 2) * (tile_w + 2) * in_stride];
    __shared__ __align__(16) half w_shared[2][16 * row_stride];
    const int lane = threadIdx.x % wave;
    const int wy = threadIdx.x / wave;
    const int p = lane % 16;
    const int k_start = pgrt_wmma::operand_start(lane);
    const int pw = w + 2 * context, ph = h + 2 * context;
    const int base_x = blockIdx.x * tile_w, base_y = blockIdx.y * tile_h, n = blockIdx.z;

    for (int i = threadIdx.x; i < (tile_h + 2) * (tile_w + 2) * chunks; i += blockDim.x) {
        const int chunk = i % chunks, pixel = i / chunks;
        const int hx = pixel % (tile_w + 2), hy = pixel / (tile_w + 2);
        const int gx = base_x + hx - 1, gy = base_y + hy - 1;
        uint4 value{};
        if (gx >= 0 && gx < pw && gy >= 0 && gy < ph) {
            const long long source = (static_cast<long long>(n) * ph + gy) * pw + gx;
            if (chunk < 6)
                value = *reinterpret_cast<const uint4 *>(body + source * features + chunk * 8);
            else
                value = *reinterpret_cast<const uint4 *>(rgb + source * 16 + (chunk - 6) * 8);
        }
        *reinterpret_cast<uint4 *>(in_shared + pixel * in_stride + chunk * 8) = value;
    }

    auto load_weights = [&](int tap, int buf) {
        for (int i = threadIdx.x; i < 16 * chunks; i += blockDim.x) {
            const int oc = i / chunks, chunk = i % chunks;
            *reinterpret_cast<uint4 *>(w_shared[buf] + oc * row_stride + chunk * 8) =
                *reinterpret_cast<const uint4 *>(weight + (oc * tap_count + tap) * channels + chunk * 8);
        }
    };
    load_weights(0, 0);
    __syncthreads();
    Float8 accum{};
#pragma unroll
    for (int tap = 0; tap < tap_count; ++tap) {
        const int dy = tap / 3 - 1;
        const int dx = tap % 3 - 1;
        const int buf = tap & 1;
        const half *src = in_shared + ((wy + 1 + dy) * (tile_w + 2) + (p + 1 + dx)) * in_stride;
#pragma unroll
        for (int k0 = 0; k0 < channels; k0 += 16) {
            const int k = k0 + k_start;
            const int remaining = channels - k;
            const Operand b = remaining > 0 ? pgrt_wmma::load(src + k, remaining) : Operand{};
            const Operand a =
                remaining > 0 ? pgrt_wmma::load(w_shared[buf] + p * row_stride + k, remaining) : Operand{};
            accum = pgrt_wmma::mma(a, b, accum);
        }
        if (tap + 1 < tap_count) {
            load_weights(tap + 1, buf ^ 1);
            __syncthreads();
        }
    }
    const int x = base_x + p, y = base_y + wy;
    if (x < context || x >= w + context || y < context || y >= h + context)
        return;
    const int ox = 2 * (x - context), oy = 2 * (y - context);
    accum = pgrt_wmma::contiguous_rows(accum, lane);
    const int oc = lane / 16 * 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int c = oc + j;
        if (c >= 12)
            break;
        const float value = accum[j] + bias[c];
        const int channel = c / 4;
        const long long dst = ((static_cast<long long>(n) * 3 + channel) * (2 * h) + oy + ((c >> 1) & 1)) *
                                  (2 * w) +
                              ox + (c & 1);
        output[dst] = cast_out<T>(value);
    }
}

__device__ __forceinline__ int reflected(int coord, int extent) {
    if (coord < 0)
        return -coord;
    return coord < extent ? coord : 2 * extent - coord - 2;
}

template <class T>
__device__ void stem_impl(half *input, half *rgb_skip, half *skip, const T *image, const half *rgb_weight,
                          const float *rgb_bias, const half *skip_weight, const float *skip_bias, int h, int w,
                          int count) {
    __shared__ __align__(16) half we[16 * 8 + features * 8];
    __shared__ float be[16 + features];
    for (int i = threadIdx.x; i < 16 * 8; i += blockDim.x)
        we[i] = rgb_weight[i];
    for (int i = threadIdx.x; i < features * 8; i += blockDim.x)
        we[16 * 8 + i] = skip_weight[i];
    if (threadIdx.x < 16)
        be[threadIdx.x] = rgb_bias[threadIdx.x];
    if (threadIdx.x < features)
        be[16 + threadIdx.x] = skip_bias[threadIdx.x];
    __syncthreads();

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const int padded_w = w + 2 * context, padded_h = h + 2 * context;
    const int x = reflected(i % padded_w - context, w);
    const int y = reflected(i / padded_w % padded_h - context, h);
    const int n = i / padded_w / padded_h;
    const long long plane = static_cast<long long>(h) * w;
    const T *source = image + (static_cast<long long>(n) * 3 * h + y) * w + x;
    const float r = static_cast<float>(source[0]);
    const float g = static_cast<float>(source[plane]);
    const float b = static_cast<float>(source[2 * plane]);
    const half2 rgb[4] = {__floats2half2_rn(r, g), __floats2half2_rn(b, 0.0f)};
    uint4 *lanes = reinterpret_cast<uint4 *>(input + static_cast<long long>(i) * 16);
    lanes[0] = *reinterpret_cast<const uint4 *>(rgb);
    lanes[1] = make_uint4(0u, 0u, 0u, 0u);

    float values[8];
    for (int group = 0; group < 2; ++group) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = group * 8 + j;
            const half *k = we + c * 8;
            values[j] = r * __half2float(k[0]) + g * __half2float(k[1]) + b * __half2float(k[2]) + be[c];
        }
        uint4 out;
        half2 *pairs = reinterpret_cast<half2 *>(&out);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            pairs[j] = __floats2half2_rn(values[2 * j], values[2 * j + 1]);
        *reinterpret_cast<uint4 *>(rgb_skip + static_cast<long long>(i) * 16 + group * 8) = out;
    }
    for (int group = 0; group < features / 8; ++group) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = group * 8 + j;
            const half *k = we + 16 * 8 + c * 8;
            values[j] = r * __half2float(k[0]) + g * __half2float(k[1]) + b * __half2float(k[2]) + be[16 + c];
        }
        uint4 out;
        half2 *pairs = reinterpret_cast<half2 *>(&out);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            pairs[j] = __floats2half2_rn(values[2 * j], values[2 * j + 1]);
        *reinterpret_cast<uint4 *>(skip + static_cast<long long>(i) * features + group * 8) = out;
    }
}

} // namespace

extern "C" __global__ void __launch_bounds__(256) stem_f16(half *input, half *rgb_skip, half *skip, const half *image,
                                    const half *rgb_weight, const float *rgb_bias, const half *skip_weight,
                                    const float *skip_bias, int h, int w, int count) {
    stem_impl(input, rgb_skip, skip, image, rgb_weight, rgb_bias, skip_weight, skip_bias, h, w, count);
}

extern "C" __global__ void __launch_bounds__(256) stem_f32(half *input, half *rgb_skip, half *skip, const float *image,
                                    const half *rgb_weight, const float *rgb_bias, const half *skip_weight,
                                    const float *skip_bias, int h, int w, int count) {
    stem_impl(input, rgb_skip, skip, image, rgb_weight, rgb_bias, skip_weight, skip_bias, h, w, count);
}

extern "C" __global__ void __launch_bounds__(512) conv_rgb_silu(half *output, const half *input, const half *weight, const float *bias,
                                         int h, int w, int batch) {
    convolve_wmma<3, 16, Epilogue::Silu>(output, input, weight, bias, h, w, 16, features, batch);
}

extern "C" __global__ void __launch_bounds__(512) conv_silu(half *output, const half *input, const half *weight, const float *bias, int h,
                                     int w, int batch) {
    convolve_wmma<3, 48, Epilogue::Silu>(output, input, weight, bias, h, w, features, features, batch);
}

extern "C" __global__ void __launch_bounds__(512) conv(half *output, const half *input, const half *weight, const float *bias, int h,
                                int w, int batch) {
    convolve_wmma<3, 48, Epilogue::None>(output, input, weight, bias, h, w, features, features, batch);
}

extern "C" __global__ void __launch_bounds__(512) conv_gate(half *output, const half *input, const half *weight, const float *bias,
                                     const half *shortcut, const half *middle, int h, int w, int batch) {
    conv_gate_wmma(output, input, weight, bias, shortcut, middle, h, w, batch);
}

extern "C" __global__ void __launch_bounds__(512) conv_tail_f16(half *output, const half *body, const half *rgb, const half *weight,
                                         const float *bias, int h, int w, int batch) {
    conv_tail_wmma(output, body, rgb, weight, bias, h, w, batch);
}

extern "C" __global__ void __launch_bounds__(512) conv_tail_f32(float *output, const half *body, const half *rgb, const half *weight,
                                         const float *bias, int h, int w, int batch) {
    conv_tail_wmma(output, body, rgb, weight, bias, h, w, batch);
}

#include "../../tiling/kernels.hip"
#include "fp32.hip"
