// SPAN HIP kernels (RDNA3/RDNA4 WMMA path). The scalar gfx10 variant lives in
// kernels_gfx10.hip and uses the shared non_matmul helpers.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "../../common/wmma.hpp"

namespace {

constexpr int wave = 32;
constexpr int tile_h = 16, tile_w = 16;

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

enum class Epilogue { None, Silu, SpanGate };

template <Epilogue Post>
__device__ __forceinline__ void store_conv(half *output, const float *bias, const half *skip, int pixel, int cout,
                                           int oc, Float8 values) {
    if (bias) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            values[j] += bias[oc + j];
    }
    if constexpr (Post == Epilogue::Silu) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            values[j] = values[j] * sigmoid(values[j]);
    } else if constexpr (Post == Epilogue::SpanGate) {
        const Float8 residual =
            __builtin_convertvector(pgrt_wmma::load_vector(skip + pixel * cout + oc), Float8);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            values[j] = (values[j] + residual[j]) * 0.5f * tanhf(0.5f * values[j]);
    }
    store8(output + pixel * cout + oc, values);
}

template <class T>
__device__ __forceinline__ void store_tail(T *output, const float *bias, int pixel, int h, int w, int lane,
                                           Float8 values) {
    const int x = pixel % w;
    const int y = (pixel / w) % h;
    const int n = pixel / (h * w);
    const int oc = lane / 16 * 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int c = oc + j;
        if (c >= 12)
            break;
        const float value = values[j] + bias[c];
        const int channel = c / 4;
        const int oy = 2 * y + ((c >> 1) & 1);
        const int ox = 2 * x + (c & 1);
        const long long dst = ((static_cast<long long>(n) * 3 + channel) * (2 * h) + oy) * (2 * w) + ox;
        output[dst] = cast_out<T>(value);
    }
}

// WMMA convolution for 3x3 filters. A block covers an 8x16 pixel tile: the
// 8 waves each own one 16-pixel row, the block stages the haloed input tile
// and each tap's weight panel in LDS, and each wave computes all 48 outputs.
template <int OutTiles, int StaticCin, Epilogue Post>
__device__ void convolve_wmma(half *output, const half *input, const half *weight, const float *bias, int h, int w,
                              int stride, int cout, int batch, const half *skip) {
    (void)batch;
    constexpr int tap_count = 9;
    constexpr int in_stride = ((StaticCin / 8) | 1) * 8;
    constexpr int chunks = StaticCin / 8;
    constexpr int row_stride = (chunks | 1) * 8;
    __shared__ __align__(16) half in_shared[(tile_h + 2) * (tile_w + 2) * in_stride];
    __shared__ __align__(16) half w_shared[48 * row_stride];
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

    Float8 accum[OutTiles]{};
#pragma unroll
    for (int tap = 0; tap < tap_count; ++tap) {
        const int dy = tap / 3 - 1;
        const int dx = tap % 3 - 1;
        for (int i = threadIdx.x; i < cout * chunks; i += blockDim.x) {
            const int oc = i / chunks, chunk = i % chunks;
            *reinterpret_cast<uint4 *>(w_shared + oc * row_stride + chunk * 8) =
                *reinterpret_cast<const uint4 *>(weight + (oc * tap_count + tap) * StaticCin + chunk * 8);
        }
        __syncthreads();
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
                                      ? pgrt_wmma::load(w_shared + oc * row_stride + k, remaining)
                                      : Operand{};
                accum[oi] = pgrt_wmma::mma(a, b, accum[oi]);
            }
        }
        __syncthreads();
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
        store_conv<Post>(output, bias, skip, pixel, cout, oc, accum[oi]);
    }
}

template <int OutTiles>
__device__ void convolve_mix_wmma(half *output, const half *input, const half *weight, const float *bias,
                                  const half *second, const half *third, const half *fourth, int h, int w, int cout,
                                  int batch) {
    constexpr int channels = 48, tap_count = 12;
    constexpr int in_stride = ((channels / 8) | 1) * 8;
    constexpr int chunks = channels / 8, row_stride = (chunks | 1) * 8;
    __shared__ __align__(16) half in_shared[(tile_h + 2) * (tile_w + 2) * in_stride];
    __shared__ __align__(16) half w_shared[48 * row_stride];
    const int lane = threadIdx.x % wave;
    const int wy = threadIdx.x / wave;
    const int p = lane % 16;
    const int k_start = pgrt_wmma::operand_start(lane);
    const int base_x = blockIdx.x * tile_w, base_y = blockIdx.y * tile_h, n = blockIdx.z;
    const half *extras[3] = {second, third, fourth};

    for (int i = threadIdx.x; i < (tile_h + 2) * (tile_w + 2) * chunks; i += blockDim.x) {
        const int chunk = i % chunks, pixel = i / chunks;
        const int hx = pixel % (tile_w + 2), hy = pixel / (tile_w + 2);
        const int gx = base_x + hx - 1, gy = base_y + hy - 1;
        uint4 value{};
        if (gx >= 0 && gx < w && gy >= 0 && gy < h) {
            const long long source = (static_cast<long long>(n) * h + gy) * w + gx;
            value = *reinterpret_cast<const uint4 *>(input + source * channels + chunk * 8);
        }
        *reinterpret_cast<uint4 *>(in_shared + pixel * in_stride + chunk * 8) = value;
    }
    Float8 accum[OutTiles]{};
#pragma unroll
    for (int tap = 0; tap < tap_count; ++tap) {
        for (int i = threadIdx.x; i < cout * chunks; i += blockDim.x) {
            const int oc = i / chunks, chunk = i % chunks;
            *reinterpret_cast<uint4 *>(w_shared + oc * row_stride + chunk * 8) =
                *reinterpret_cast<const uint4 *>(weight + (oc * tap_count + tap) * channels + chunk * 8);
        }
        __syncthreads();
        const half *src = nullptr;
        if (tap < 9) {
            const int dy = tap / 3 - 1;
            const int dx = tap % 3 - 1;
            src = in_shared + ((wy + 1 + dy) * (tile_w + 2) + (p + 1 + dx)) * in_stride;
        } else {
            const int x = base_x + p, y = base_y + wy;
            if (x < w && y < h) {
                const long long pixel = (static_cast<long long>(n) * h + y) * w + x;
                src = extras[tap - 9] + pixel * channels;
            }
        }
#pragma unroll
        for (int k0 = 0; k0 < channels; k0 += 16) {
            const int k = k0 + k_start;
            const int remaining = channels - k;
            const Operand b = src && remaining > 0 ? pgrt_wmma::load(src + k, remaining) : Operand{};
#pragma unroll
            for (int oi = 0; oi < OutTiles; ++oi) {
                const int oc = oi * 16 + p;
                const Operand a = oc < cout && remaining > 0
                                      ? pgrt_wmma::load(w_shared + oc * row_stride + k, remaining)
                                      : Operand{};
                accum[oi] = pgrt_wmma::mma(a, b, accum[oi]);
            }
        }
        __syncthreads();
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
        store_conv<Epilogue::None>(output, bias, nullptr, pixel, cout, oc, accum[oi]);
    }
}

template <class T>
__device__ void convolve_tail_wmma(T *output, const half *input, const half *weight, const float *bias, int h, int w,
                                   int batch) {
    constexpr int channels = 48, taps = 9;
    const int lane = threadIdx.x % wave;
    const int tile = (blockIdx.x * blockDim.x + threadIdx.x) / wave;
    const int p = lane % 16;
    const int k_start = pgrt_wmma::operand_start(lane);
    const int sites = batch * h * w;
    const int pixel = tile * 16 + p;
    if (tile * 16 >= sites)
        return;
    const int ix = pixel % w;
    const int iy = (pixel / w) % h;
    Float8 accum{};
#pragma unroll
    for (int dy = 0; dy < 3; ++dy) {
#pragma unroll
        for (int dx = 0; dx < 3; ++dx) {
            const int tap = dy * 3 + dx;
            const int source = pixel + (dy - 1) * w + dx - 1;
            const int y = iy + dy - 1;
            const bool valid = pixel < sites && y >= 0 && y < h && ix + dx - 1 >= 0 && ix + dx - 1 < w;
#pragma unroll
            for (int k0 = 0; k0 < channels; k0 += 16) {
                const int k = k0 + k_start;
                const int remaining = channels - k;
                const Operand b = valid && remaining > 0
                                      ? pgrt_wmma::load(input + source * channels + k, remaining)
                                      : Operand{};
                const Operand a =
                    remaining > 0 ? pgrt_wmma::load(weight + (p * taps + tap) * channels + k, remaining)
                                  : Operand{};
                accum = pgrt_wmma::mma(a, b, accum);
            }
        }
    }
    if (pixel >= sites)
        return;
    accum = pgrt_wmma::contiguous_rows(accum, lane);
    store_tail<T>(output, bias, pixel, h, w, lane, accum);
}

template <class T>
__device__ void pack_impl(half *output, const T *image, int area, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const T *source = image + static_cast<long long>(i / area) * 3 * area + i % area;
    const float r = static_cast<float>(source[0]);
    const float g = static_cast<float>(source[area]);
    const float b = static_cast<float>(source[2 * static_cast<long long>(area)]);
    const half2 rgb[4] = {__floats2half2_rn(r, g), __floats2half2_rn(b, 0.0f)};
    uint4 *target = reinterpret_cast<uint4 *>(output) + static_cast<long long>(i) * 2;
    target[0] = *reinterpret_cast<const uint4 *>(rgb);
    target[1] = make_uint4(0u, 0u, 0u, 0u);
}

} // namespace

extern "C" __global__ void __launch_bounds__(256) pack_f16(half *output, const half *image, int area, int count) {
    pack_impl(output, image, area, count);
}

extern "C" __global__ void __launch_bounds__(256) pack_f32(half *output, const float *image, int area, int count) {
    pack_impl(output, image, area, count);
}

extern "C" __global__ void __launch_bounds__(512) conv_rgb(half *output, const half *input, const half *weight, const float *bias, int h,
                                    int w, int batch) {
    convolve_wmma<3, 16, Epilogue::None>(output, input, weight, bias, h, w, 16, 48, batch, nullptr);
}

extern "C" __global__ void __launch_bounds__(512) conv_silu(half *output, const half *input, const half *weight, const float *bias, int h,
                                     int w, int batch) {
    convolve_wmma<3, 48, Epilogue::Silu>(output, input, weight, bias, h, w, 48, 48, batch, nullptr);
}

extern "C" __global__ void __launch_bounds__(512) conv_gate(half *output, const half *input, const half *weight, const float *bias,
                                     const half *shortcut, int h, int w, int batch) {
    convolve_wmma<3, 48, Epilogue::SpanGate>(output, input, weight, bias, h, w, 48, 48, batch, shortcut);
}

extern "C" __global__ void __launch_bounds__(512) conv_mix(half *output, const half *input, const half *weight, const float *bias,
                                    const half *second, const half *third, const half *fourth, int h, int w,
                                    int batch) {
    convolve_mix_wmma<3>(output, input, weight, bias, second, third, fourth, h, w, 48, batch);
}

extern "C" __global__ void __launch_bounds__(256) conv_tail_f16(half *output, const half *input, const half *weight, const float *bias,
                                         int h, int w, int batch) {
    convolve_tail_wmma(output, input, weight, bias, h, w, batch);
}

extern "C" __global__ void __launch_bounds__(256) conv_tail_f32(float *output, const half *input, const half *weight, const float *bias,
                                         int h, int w, int batch) {
    convolve_tail_wmma(output, input, weight, bias, h, w, batch);
}

#include "../../tiling/kernels.hip"
#include "fp32.hip"
