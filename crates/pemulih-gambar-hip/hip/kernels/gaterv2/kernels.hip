// GateRV2 HIP kernels (RDNA3/RDNA4 WMMA projections/3x3 convolutions plus
// the shared pointwise/attention kernels).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "../../common/wmma.hpp"
#include "common.hpp"

namespace {

using pgrt_wmma::Float8;
using pgrt_wmma::Half8;
using pgrt_wmma::Operand;

template <int OutTiles, class OutT>
__device__ void project_rows_impl(OutT *output, const half *input, const half *weight, const float *bias, int rows,
                                  int stride, int cin, int cout) {
    const int lane = threadIdx.x % 32;
    const int p = lane % 16;
    const int k_start = pgrt_wmma::operand_start(lane);
    const int tile = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (tile * 16 >= rows)
        return;
    const int pixel = tile * 16 + p;
    const int base = blockIdx.y * (OutTiles * 16);
    Float8 accum[OutTiles]{};
    for (int k0 = 0; k0 < cin; k0 += 16) {
        const int k = k0 + k_start;
        const int remaining = cin - k;
        const Operand b = pixel < rows && remaining > 0
                              ? pgrt_wmma::load(input + size_t(pixel) * stride + k, remaining)
                              : Operand{};
#pragma unroll
        for (int oi = 0; oi < OutTiles; ++oi) {
            const int oc = base + oi * 16 + p;
            const Operand a = oc < cout && remaining > 0
                                  ? pgrt_wmma::load(weight + size_t(oc) * cin + k, remaining)
                                  : Operand{};
            accum[oi] = pgrt_wmma::mma(a, b, accum[oi]);
        }
    }
    if (pixel >= rows)
        return;
#pragma unroll
    for (int oi = 0; oi < OutTiles; ++oi) {
        const int oc = base + oi * 16 + lane / 16 * 8;
        accum[oi] = pgrt_wmma::contiguous_rows(accum[oi], lane);
        if (oc >= cout)
            continue;
        Float8 values = accum[oi];
        if (bias) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
                values[j] += bias[oc + j];
        }
        if constexpr (sizeof(OutT) == 2) {
            *reinterpret_cast<uint4 *>(output + size_t(pixel) * cout + oc) =
                __builtin_bit_cast(uint4, __builtin_convertvector(values, Half8));
        } else {
            float *dst = reinterpret_cast<float *>(output) + size_t(pixel) * cout + oc;
            *reinterpret_cast<float4 *>(dst) = make_float4(values[0], values[1], values[2], values[3]);
            *reinterpret_cast<float4 *>(dst + 4) = make_float4(values[4], values[5], values[6], values[7]);
        }
    }
}

template <int OutTiles>
__device__ void conv3_rows_impl(half *output, const half *input, const half *weight, int h, int w, int stride,
                                int cin, int cout, int batch) {
    const int lane = threadIdx.x % 32;
    const int p = lane % 16;
    const int k_start = pgrt_wmma::operand_start(lane);
    const int tile = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int sites = batch * h * w;
    if (tile * 16 >= sites)
        return;
    const int pixel = tile * 16 + p;
    const int ix = pixel % w, iy = (pixel / w) % h;
    const int base = blockIdx.y * (OutTiles * 16);
    Float8 accum[OutTiles]{};
#pragma unroll
    for (int dy = 0; dy < 3; ++dy) {
#pragma unroll
        for (int dx = 0; dx < 3; ++dx) {
            const int tap = dy * 3 + dx;
            const int source = pixel + (dy - 1) * w + dx - 1;
            const int y = iy + dy - 1;
            const bool valid = pixel < sites && y >= 0 && y < h && ix + dx - 1 >= 0 && ix + dx - 1 < w;
            for (int k0 = 0; k0 < cin; k0 += 16) {
                const int k = k0 + k_start;
                const int remaining = cin - k;
                const Operand b = valid && remaining > 0
                                      ? pgrt_wmma::load(input + size_t(source) * stride + k, remaining)
                                      : Operand{};
#pragma unroll
                for (int oi = 0; oi < OutTiles; ++oi) {
                    const int oc = base + oi * 16 + p;
                    const Operand a = oc < cout && remaining > 0
                                          ? pgrt_wmma::load(weight + (size_t(oc) * 9 + tap) * cin + k, remaining)
                                          : Operand{};
                    accum[oi] = pgrt_wmma::mma(a, b, accum[oi]);
                }
            }
        }
    }
    if (pixel >= sites)
        return;
#pragma unroll
    for (int oi = 0; oi < OutTiles; ++oi) {
        const int oc = base + oi * 16 + lane / 16 * 8;
        accum[oi] = pgrt_wmma::contiguous_rows(accum[oi], lane);
        if (oc >= cout)
            continue;
        *reinterpret_cast<uint4 *>(output + size_t(pixel) * cout + oc) =
            __builtin_bit_cast(uint4, __builtin_convertvector(accum[oi], Half8));
    }
}

template <int OutTiles, class OutT>
__device__ void project_lds_impl(OutT *output, const half *input, const half *weight, const float *bias, int rows,
                                 int stride, int cin, int cout) {
    constexpr int panel = 64, filters = OutTiles * 16, block_threads = 128, row_stride = 3;
    __shared__ uint4 stage[panel / 16][filters * row_stride];
    const int t = threadIdx.x, lane = t % 32, k_half = pgrt_wmma::operand_start(lane);
    const int p = lane % 16;
    const int tile = (blockIdx.x * blockDim.x + t) / 32;
    const int pixel = tile * 16 + p;
    const int base = blockIdx.y * filters;
    Float8 accum[OutTiles]{};
#pragma unroll 1
    for (int k = 0; k < cin; k += panel) {
        const int parts = min(panel, cin - k) / 16;
        for (int i = t; i < filters * parts; i += block_threads) {
            const int oc_local = i % filters, part = i / filters;
            const int oc = base + oc_local;
            const int global_k = k + part * 16;
            uint4 lo{}, hi{};
            if (oc < cout) {
                const auto *src =
                    reinterpret_cast<const uint4 *>(weight + size_t(oc) * cin + global_k);
                lo = src[0];
                hi = src[1];
            }
            stage[part][oc_local * row_stride] = lo;
            stage[part][oc_local * row_stride + 1] = hi;
        }
        __syncthreads();
        for (int part = 0; part < parts; ++part) {
            const int channel = k + part * 16 + k_half;
            const Operand b = pixel < rows
                                  ? pgrt_wmma::load(input + size_t(pixel) * stride + channel, 16 - k_half)
                                  : Operand{};
#pragma unroll
            for (int oi = 0; oi < OutTiles; ++oi) {
                const auto *src =
                    reinterpret_cast<const half *>(&stage[part][(oi * 16 + p) * row_stride]);
                accum[oi] = pgrt_wmma::mma(pgrt_wmma::load(src + k_half, 16 - k_half), b, accum[oi]);
            }
        }
        if (k + panel < cin)
            __syncthreads();
    }
    if (pixel >= rows)
        return;
#pragma unroll
    for (int oi = 0; oi < OutTiles; ++oi) {
        const int oc = base + oi * 16 + lane / 16 * 8;
        accum[oi] = pgrt_wmma::contiguous_rows(accum[oi], lane);
        if (oc >= cout)
            continue;
        Float8 values = accum[oi];
        if (bias) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
                values[j] += bias[oc + j];
        }
        if constexpr (sizeof(OutT) == 2) {
            *reinterpret_cast<uint4 *>(output + size_t(pixel) * cout + oc) =
                __builtin_bit_cast(uint4, __builtin_convertvector(values, Half8));
        } else {
            float *dst = reinterpret_cast<float *>(output) + size_t(pixel) * cout + oc;
            *reinterpret_cast<float4 *>(dst) = make_float4(values[0], values[1], values[2], values[3]);
            *reinterpret_cast<float4 *>(dst + 4) = make_float4(values[4], values[5], values[6], values[7]);
        }
    }
}

template <int OutTiles>
__device__ void conv3_lds_impl(half *output, const half *input, const half *weight, int h, int w, int stride,
                               int cin, int cout, int batch) {
    constexpr int panel = 64, filters = OutTiles * 16, block_threads = 128, row_stride = 3;
    __shared__ uint4 stage[panel / 16][filters * row_stride];
    const int t = threadIdx.x, lane = t % 32, k_half = pgrt_wmma::operand_start(lane);
    const int p = lane % 16;
    const int tile = (blockIdx.x * blockDim.x + t) / 32;
    const int sites = batch * h * w;
    const int pixel = tile * 16 + p;
    const int ix = pixel % w, iy = (pixel / w) % h;
    const int base = blockIdx.y * filters;
    Float8 accum[OutTiles]{};
#pragma unroll 1
    for (int dy = 0; dy < 3; ++dy) {
#pragma unroll 1
        for (int dx = 0; dx < 3; ++dx) {
            const int tap = dy * 3 + dx;
            const int source = pixel + (dy - 1) * w + dx - 1;
            const int y = iy + dy - 1;
            const bool valid = pixel < sites && y >= 0 && y < h && ix + dx - 1 >= 0 && ix + dx - 1 < w;
            for (int k = 0; k < cin; k += panel) {
                const int parts = min(panel, cin - k) / 16;
                for (int i = t; i < filters * parts; i += block_threads) {
                    const int oc_local = i % filters, part = i / filters;
                    const int oc = base + oc_local;
                    const int global_k = k + part * 16;
                    uint4 lo{}, hi{};
                    if (oc < cout) {
                        const auto *src = reinterpret_cast<const uint4 *>(
                            weight + (size_t(oc) * 9 + tap) * cin + global_k);
                        lo = src[0];
                        hi = src[1];
                    }
                    stage[part][oc_local * row_stride] = lo;
                    stage[part][oc_local * row_stride + 1] = hi;
                }
                __syncthreads();
                for (int part = 0; part < parts; ++part) {
                    const int channel = k + part * 16 + k_half;
                    const int remaining = 16 - k_half;
                    const Operand b =
                        valid ? pgrt_wmma::load(input + size_t(source) * stride + channel, remaining) : Operand{};
#pragma unroll
                    for (int oi = 0; oi < OutTiles; ++oi) {
                        const auto *src =
                            reinterpret_cast<const half *>(&stage[part][(oi * 16 + p) * row_stride]);
                        accum[oi] = pgrt_wmma::mma(pgrt_wmma::load(src + k_half, remaining), b, accum[oi]);
                    }
                }
                if (!(tap == 8 && k + panel >= cin))
                    __syncthreads();
            }
        }
    }
    if (pixel >= sites)
        return;
#pragma unroll
    for (int oi = 0; oi < OutTiles; ++oi) {
        const int oc = base + oi * 16 + lane / 16 * 8;
        accum[oi] = pgrt_wmma::contiguous_rows(accum[oi], lane);
        if (oc >= cout)
            continue;
        *reinterpret_cast<uint4 *>(output + size_t(pixel) * cout + oc) =
            __builtin_bit_cast(uint4, __builtin_convertvector(accum[oi], Half8));
    }
}

} // namespace

#define GV2_PROJ_H(N)                                                                                     \
    extern "C" __global__ void gaterv2_proj_h_##N(half *out, const half *input, const half *weight,       \
                                                  const float *bias, int rows, int stride, int cin,       \
                                                  int cout) {                                             \
        project_rows_impl<N, half>(out, input, weight, bias, rows, stride, cin, cout);                    \
    }
#define GV2_PROJ_F32(N)                                                                                   \
    extern "C" __global__ void gaterv2_proj_f32_##N(float *out, const half *input, const half *weight,    \
                                                    const float *bias, int rows, int stride, int cin,     \
                                                    int cout) {                                           \
        project_rows_impl<N, float>(out, input, weight, bias, rows, stride, cin, cout);                   \
    }
#define GV2_CONV3_H(N)                                                                                    \
    extern "C" __global__ void gaterv2_conv3_h_##N(half *out, const half *input, const half *weight,      \
                                                   int h, int w, int stride, int cin, int cout,           \
                                                   int batch) {                                           \
        conv3_rows_impl<N>(out, input, weight, h, w, stride, cin, cout, batch);                           \
    }
GV2_PROJ_H(1)
GV2_PROJ_H(2)
GV2_PROJ_H(3)
GV2_PROJ_H(4)
GV2_PROJ_H(5)
GV2_PROJ_H(6)
GV2_PROJ_H(7)
GV2_PROJ_H(8)
GV2_PROJ_F32(1)
GV2_PROJ_F32(2)
GV2_PROJ_F32(3)
GV2_PROJ_F32(4)
GV2_PROJ_F32(5)
GV2_PROJ_F32(6)
GV2_PROJ_F32(7)
GV2_PROJ_F32(8)
GV2_CONV3_H(1)
GV2_CONV3_H(2)
GV2_CONV3_H(3)
GV2_CONV3_H(4)
GV2_CONV3_H(5)
GV2_CONV3_H(6)
GV2_CONV3_H(7)
GV2_CONV3_H(8)
#define GV2_PROJLDS_H(N)                                                                                  \
    extern "C" __global__ void gaterv2_proj_lds_h_##N(                                                    \
        half *out, const half *input, const half *weight, const float *bias, int rows, int stride,        \
        int cin, int cout) {                                                                              \
        project_lds_impl<N, half>(out, input, weight, bias, rows, stride, cin, cout);                     \
    }
#define GV2_PROJLDS_F32(N)                                                                                \
    extern "C" __global__ void gaterv2_proj_lds_f32_##N(                                                  \
        float *out, const half *input, const half *weight, const float *bias, int rows, int stride,       \
        int cin, int cout) {                                                                              \
        project_lds_impl<N, float>(out, input, weight, bias, rows, stride, cin, cout);                    \
    }
GV2_PROJLDS_H(1)
GV2_PROJLDS_H(2)
GV2_PROJLDS_H(3)
GV2_PROJLDS_H(4)
GV2_PROJLDS_H(5)
GV2_PROJLDS_H(6)
GV2_PROJLDS_H(7)
GV2_PROJLDS_H(8)
GV2_PROJLDS_F32(1)
GV2_PROJLDS_F32(2)
GV2_PROJLDS_F32(3)
GV2_PROJLDS_F32(4)
GV2_PROJLDS_F32(5)
GV2_PROJLDS_F32(6)
GV2_PROJLDS_F32(7)
GV2_PROJLDS_F32(8)
#undef GV2_PROJLDS_H
#undef GV2_PROJLDS_F32
#define GV2_CONV3LDS_H(N)                                                                                 \
    extern "C" __global__ void gaterv2_conv3_lds_h_##N(half *out, const half *input, const half *weight,  \
                                                       int h, int w, int stride, int cin, int cout,       \
                                                       int batch) {                                       \
        conv3_lds_impl<N>(out, input, weight, h, w, stride, cin, cout, batch);                            \
    }
GV2_CONV3LDS_H(1)
GV2_CONV3LDS_H(2)
GV2_CONV3LDS_H(3)
GV2_CONV3LDS_H(4)
GV2_CONV3LDS_H(5)
GV2_CONV3LDS_H(6)
GV2_CONV3LDS_H(7)
GV2_CONV3LDS_H(8)
#undef GV2_CONV3LDS_H
#undef GV2_PROJ_H
#undef GV2_PROJ_F32
#undef GV2_CONV3_H

#include "../../tiling/kernels.hip"
#include "fp32.hip"
