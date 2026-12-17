// FDAT HIP matrix kernels (RDNA3/RDNA4 WMMA path) plus shared elementwise
// kernels from common.hpp.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "../../common/wmma.hpp"
#include "common.hpp"
#include "mega.hpp"

namespace {

using pgrt_wmma::Float8;
using pgrt_wmma::Half8;
using pgrt_wmma::Operand;

template <int OutTiles, class OutT, bool Gelu>
__device__ void gemm_wmma(OutT *out, const half *in, const half *weight, int rows, int in_stride, int cin,
                          int cout, int out_stride, int accumulate) {
    constexpr int panel = 64, filters = OutTiles * 16, block_threads = 128;
    __shared__ uint4 stage[panel / 16][filters * 2];
    const int t = threadIdx.x;
    const int lane = t % 32;
    const int p = lane % 16;
    const int k_half = pgrt_wmma::operand_start(lane);
    const int tile = blockIdx.x * (blockDim.x / 32) + t / 32;
    const int pixel = tile * 16 + p;
    const int base = blockIdx.y * filters;
    Float8 accum[OutTiles]{};
#pragma unroll 1
    for (int k = 0; k < cin; k += panel) {
        const int parts = (min(panel, cin - k) + 15) / 16;
        for (int i = t; i < filters * parts; i += blockDim.x) {
            const int oc_local = i % filters;
            const int part = i / filters;
            const int oc = base + oc_local;
            const int global_k = k + part * 16;
            uint4 lo{}, hi{};
            if (oc < cout && global_k < cin) {
                const half *row = weight + (long long)oc * cin + global_k;
                lo = *reinterpret_cast<const uint4 *>(row);
                if (global_k + 8 < cin)
                    hi = *reinterpret_cast<const uint4 *>(row + 8);
            }
            pgrt_wmma::panel_store(stage[part], oc_local, 0, lo);
            pgrt_wmma::panel_store(stage[part], oc_local, 1, hi);
        }
        __syncthreads();
        for (int part = 0; part < parts; ++part) {
            const int channel = k + part * 16 + k_half;
            const int remaining = cin - channel;
            const Operand b = pixel < rows && remaining > 0
                                  ? pgrt_wmma::load(in + (long long)pixel * in_stride + channel, min(16, remaining))
                                  : Operand{};
#pragma unroll
            for (int oi = 0; oi < OutTiles; ++oi) {
                accum[oi] = pgrt_wmma::mma(pgrt_wmma::panel_load(stage[part], oi * 16 + p, k_half / 8), b, accum[oi]);
            }
        }
        if (k + panel < cin)
            __syncthreads();
    }
#pragma unroll
    for (int oi = 0; oi < OutTiles; ++oi)
        accum[oi] = pgrt_wmma::contiguous_rows(accum[oi], lane);
    if (pixel >= rows)
        return;
#pragma unroll
    for (int oi = 0; oi < OutTiles; ++oi) {
        const int oc = base + oi * 16 + lane / 16 * 8;
        if (oc >= cout)
            continue;
        if constexpr (sizeof(OutT) == 2) {
            Float8 values = accum[oi];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if constexpr (Gelu)
                    values[j] = gelu_half(values[j]);
            const Half8 packed = __builtin_convertvector(values, Half8);
            *reinterpret_cast<uint4 *>(out + (long long)pixel * out_stride + oc) = __builtin_bit_cast(uint4, packed);
        } else {
            Float8 values = accum[oi];
            float *dst = reinterpret_cast<float *>(out) + (long long)pixel * out_stride + oc;
            if (accumulate) {
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    values[j] += dst[j];
            }
            *reinterpret_cast<float4 *>(dst) = make_float4(values[0], values[1], values[2], values[3]);
            *reinterpret_cast<float4 *>(dst + 4) = make_float4(values[4], values[5], values[6], values[7]);
        }
    }
}

template <int OutTiles>
__device__ void gemm_pair_wmma(float *out, const half *in, const half *w0, const half *w1, int rows, int in_stride,
                               int cin, int cout, int out_stride) {
    constexpr int panel = 64, filters = OutTiles * 16, block_threads = 128;
    __shared__ uint4 stage[panel / 16][filters * 2];
    const int t = threadIdx.x;
    const int lane = t % 32;
    const int p = lane % 16;
    const int k_half = pgrt_wmma::operand_start(lane);
    const int tile = blockIdx.x * (blockDim.x / 32) + t / 32;
    const int pixel = tile * 16 + p;
    const int base = blockIdx.y * filters;
    Float8 accum[OutTiles]{};
#pragma unroll 1
    for (int part = 0; part < 2; ++part) {
        const half *weight = part == 0 ? w0 : w1;
        const int in_off = part * cin;
#pragma unroll 1
        for (int k = 0; k < cin; k += panel) {
            const int parts = (min(panel, cin - k) + 15) / 16;
            for (int i = t; i < filters * parts; i += blockDim.x) {
                const int oc_local = i % filters;
                const int sub = i / filters;
                const int oc = base + oc_local;
                const int global_k = k + sub * 16;
                uint4 lo{}, hi{};
                if (oc < cout && global_k < cin) {
                    const half *row = weight + (long long)oc * cin + global_k;
                    lo = *reinterpret_cast<const uint4 *>(row);
                    if (global_k + 8 < cin)
                        hi = *reinterpret_cast<const uint4 *>(row + 8);
                }
                pgrt_wmma::panel_store(stage[sub], oc_local, 0, lo);
                pgrt_wmma::panel_store(stage[sub], oc_local, 1, hi);
            }
            __syncthreads();
            for (int sub = 0; sub < parts; ++sub) {
                const int channel = k + sub * 16 + k_half;
                const int remaining = cin - channel;
                const Operand b =
                    pixel < rows && remaining > 0
                        ? pgrt_wmma::load(in + (long long)pixel * in_stride + in_off + channel, min(16, remaining))
                        : Operand{};
#pragma unroll
                for (int oi = 0; oi < OutTiles; ++oi) {
                    accum[oi] = pgrt_wmma::mma(pgrt_wmma::panel_load(stage[sub], oi * 16 + p, k_half / 8), b, accum[oi]);
                }
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int oi = 0; oi < OutTiles; ++oi)
        accum[oi] = pgrt_wmma::contiguous_rows(accum[oi], lane);
    if (pixel >= rows)
        return;
#pragma unroll
    for (int oi = 0; oi < OutTiles; ++oi) {
        const int oc = base + oi * 16 + lane / 16 * 8;
        if (oc >= cout)
            continue;
        Float8 values = accum[oi];
        float *dst = out + (long long)pixel * out_stride + oc;
        *reinterpret_cast<float4 *>(dst) = make_float4(values[0], values[1], values[2], values[3]);
        *reinterpret_cast<float4 *>(dst + 4) = make_float4(values[4], values[5], values[6], values[7]);
    }
}

template <int OutTiles>
__device__ void fc2_wmma(void *x, half *out_half, half *norm, const half *in, const half *w0, const half *w1,
                         const float *gamma, const float *beta, int rows, int in_stride, int cin, int cout,
                         int out_stride, int x_half) {
    constexpr int panel = 64, filters = OutTiles * 16, block_threads = 128;
    __shared__ uint4 stage[panel / 16][filters * 2];
    const int t = threadIdx.x;
    const int lane = t % 32;
    const int p = lane % 16;
    const int hpart = lane / 16;
    const int k_half = pgrt_wmma::operand_start(lane);
    const int tile = blockIdx.x * (blockDim.x / 32) + t / 32;
    const int pixel = tile * 16 + p;
    Float8 accum[OutTiles]{};
#pragma unroll 1
    for (int part = 0; part < 2; ++part) {
        const half *weight = part == 0 ? w0 : w1;
        const int in_off = part * cin;
#pragma unroll 1
        for (int k = 0; k < cin; k += panel) {
            const int parts = (min(panel, cin - k) + 15) / 16;
            for (int i = t; i < filters * parts; i += block_threads) {
                const int oc_local = i % filters;
                const int sub = i / filters;
                const int global_k = k + sub * 16;
                uint4 lo{}, hi{};
                if (oc_local < cout && global_k < cin) {
                    const half *row = weight + (long long)oc_local * cin + global_k;
                    lo = *reinterpret_cast<const uint4 *>(row);
                    if (global_k + 8 < cin)
                        hi = *reinterpret_cast<const uint4 *>(row + 8);
                }
                pgrt_wmma::panel_store(stage[sub], oc_local, 0, lo);
                pgrt_wmma::panel_store(stage[sub], oc_local, 1, hi);
            }
            __syncthreads();
            for (int sub = 0; sub < parts; ++sub) {
                const int channel = k + sub * 16 + k_half;
                const int remaining = cin - channel;
                const Operand b = pixel < rows && remaining > 0
                                      ? pgrt_wmma::load(in + (long long)pixel * in_stride + in_off + channel,
                                                        min(16, remaining))
                                      : Operand{};
#pragma unroll
                for (int oi = 0; oi < OutTiles; ++oi) {
                    accum[oi] = pgrt_wmma::mma(
                        pgrt_wmma::panel_load(stage[sub], oi * 16 + p, k_half / 8), b, accum[oi]);
                }
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int oi = 0; oi < OutTiles; ++oi)
        accum[oi] = pgrt_wmma::contiguous_rows(accum[oi], lane);
    if (pixel >= rows)
        return;
    Float8 updated[OutTiles];
#pragma unroll
    for (int oi = 0; oi < OutTiles; ++oi) {
        const int oc = oi * 16 + hpart * 8;
        Float8 vals = accum[oi];
        if (oc < cout) {
            const long long at = (long long)pixel * out_stride + oc;
            if (x_half) {
                const half *src = static_cast<const half *>(x) + at;
                const Half8 raw = __builtin_bit_cast(Half8, *reinterpret_cast<const uint4 *>(src));
                const Float8 ex = __builtin_convertvector(raw, Float8);
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    vals[j] += ex[j];
                *reinterpret_cast<uint4 *>(static_cast<half *>(x) + at) =
                    __builtin_bit_cast(uint4, __builtin_convertvector(vals, Half8));
            } else {
                float *src = static_cast<float *>(x) + at;
                const float4 lo = *reinterpret_cast<const float4 *>(src);
                const float4 hi = *reinterpret_cast<const float4 *>(src + 4);
                vals[0] += lo.x;
                vals[1] += lo.y;
                vals[2] += lo.z;
                vals[3] += lo.w;
                vals[4] += hi.x;
                vals[5] += hi.y;
                vals[6] += hi.z;
                vals[7] += hi.w;
                *reinterpret_cast<float4 *>(src) = make_float4(vals[0], vals[1], vals[2], vals[3]);
                *reinterpret_cast<float4 *>(src + 4) = make_float4(vals[4], vals[5], vals[6], vals[7]);
            }
            if (out_half) {
                *reinterpret_cast<uint4 *>(out_half + at) =
                    __builtin_bit_cast(uint4, __builtin_convertvector(vals, Half8));
            }
        }
        updated[oi] = vals;
    }
    if (norm) {
        float sum = 0.0f;
#pragma unroll
        for (int oi = 0; oi < OutTiles; ++oi) {
            const int oc = oi * 16 + hpart * 8;
            if (oc >= cout)
                continue;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (((oc + j) & 31) < 30)
                    sum += updated[oi][j];
        }
        sum += __shfl_xor(sum, 16, 32);
        const int heads = cout / 32;
        const int valid = 30 * heads;
        const float mean = sum / float(valid);
        float sq = 0.0f;
#pragma unroll
        for (int oi = 0; oi < OutTiles; ++oi) {
            const int oc = oi * 16 + hpart * 8;
            if (oc >= cout)
                continue;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (((oc + j) & 31) < 30) {
                    const float d = updated[oi][j] - mean;
                    sq += d * d;
                }
        }
        sq += __shfl_xor(sq, 16, 32);
        const float inv = rsqrtf(sq / float(valid) + 1e-5f);
#pragma unroll
        for (int oi = 0; oi < OutTiles; ++oi) {
            const int oc = oi * 16 + hpart * 8;
            if (oc >= cout)
                continue;
            Float8 out{};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int slot = oc + j;
                out[j] = (slot & 31) < 30
                             ? (updated[oi][j] - mean) * inv * gamma[slot] + beta[slot]
                             : 0.0f;
            }
            pgrt_wmma::store8(norm + (long long)pixel * cout + oc, out);
        }
    }
}

} // namespace

extern "C" __global__ void __launch_bounds__(128) fdat_gemm_h_4(half *out, const half *in, const half *weight, int rows,
                                      int in_stride, int cin, int cout, int out_stride) {
    gemm_wmma<4, half, false>(out, in, weight, rows, in_stride, cin, cout, out_stride, 0);
}

extern "C" __global__ void __launch_bounds__(128) fdat_gemm_gelu_4(half *out, const half *in, const half *weight, int rows,
                                         int in_stride, int cin, int cout, int out_stride) {
    gemm_wmma<4, half, true>(out, in, weight, rows, in_stride, cin, cout, out_stride, 0);
}

extern "C" __global__ void __launch_bounds__(128) fdat_gemm_f32_4(float *out, const half *in, const half *weight, int rows,
                                        int in_stride, int cin, int cout, int out_stride, int accumulate) {
    gemm_wmma<4, float, false>(out, in, weight, rows, in_stride, cin, cout, out_stride, accumulate);
}

extern "C" __global__ void __launch_bounds__(128) fdat_gemm_f32_pair_4(float *out, const half *in, const half *w0,
                                             const half *w1, int rows, int in_stride, int cin, int cout,
                                             int out_stride) {
    gemm_pair_wmma<4>(out, in, w0, w1, rows, in_stride, cin, cout, out_stride);
}

extern "C" __global__ void __launch_bounds__(128) fdat_gemm_h_6(half *out, const half *in, const half *weight, int rows,
                                      int in_stride, int cin, int cout, int out_stride) {
    gemm_wmma<6, half, false>(out, in, weight, rows, in_stride, cin, cout, out_stride, 0);
}

extern "C" __global__ void __launch_bounds__(128) fdat_gemm_gelu_6(half *out, const half *in, const half *weight, int rows,
                                         int in_stride, int cin, int cout, int out_stride) {
    gemm_wmma<6, half, true>(out, in, weight, rows, in_stride, cin, cout, out_stride, 0);
}

extern "C" __global__ void __launch_bounds__(128) fdat_gemm_f32_6(float *out, const half *in, const half *weight, int rows,
                                        int in_stride, int cin, int cout, int out_stride, int accumulate) {
    gemm_wmma<6, float, false>(out, in, weight, rows, in_stride, cin, cout, out_stride, accumulate);
}

extern "C" __global__ void __launch_bounds__(128) fdat_gemm_f32_pair_6(float *out, const half *in, const half *w0,
                                             const half *w1, int rows, int in_stride, int cin, int cout,
                                             int out_stride) {
    gemm_pair_wmma<6>(out, in, w0, w1, rows, in_stride, cin, cout, out_stride);
}

extern "C" __global__ void __launch_bounds__(128) fdat_gemm_h_8(half *out, const half *in, const half *weight, int rows,
                                      int in_stride, int cin, int cout, int out_stride) {
    gemm_wmma<8, half, false>(out, in, weight, rows, in_stride, cin, cout, out_stride, 0);
}

extern "C" __global__ void __launch_bounds__(128) fdat_gemm_gelu_8(half *out, const half *in, const half *weight, int rows,
                                         int in_stride, int cin, int cout, int out_stride) {
    gemm_wmma<8, half, true>(out, in, weight, rows, in_stride, cin, cout, out_stride, 0);
}

extern "C" __global__ void __launch_bounds__(128) fdat_gemm_f32_8(float *out, const half *in, const half *weight, int rows,
                                        int in_stride, int cin, int cout, int out_stride, int accumulate) {
    gemm_wmma<8, float, false>(out, in, weight, rows, in_stride, cin, cout, out_stride, accumulate);
}

extern "C" __global__ void __launch_bounds__(128) fdat_gemm_f32_pair_8(float *out, const half *in, const half *w0,
                                             const half *w1, int rows, int in_stride, int cin, int cout,
                                             int out_stride) {
    gemm_pair_wmma<8>(out, in, w0, w1, rows, in_stride, cin, cout, out_stride);
}


#define FDAT_FC2(N)                                                                                        \
    extern "C" __global__ void __launch_bounds__(128) fdat_fc2_##N(                                       \
        void *x, half *out_half, half *norm, const half *in, const half *w0, const half *w1,              \
        const float *gamma, const float *beta, int rows, int in_stride, int cin, int cout,                \
        int out_stride, int x_half) {                                                                     \
        fc2_wmma<N>(x, out_half, norm, in, w0, w1, gamma, beta, rows, in_stride, cin, cout, out_stride,  \
                    x_half);                                                                              \
    }
FDAT_FC2(4)
FDAT_FC2(6)
FDAT_FC2(8)
#undef FDAT_FC2

template <int OutTiles>
__device__ void fdat_conv3_impl(half *out, const half *in, const half *weight, int h, int w, int batch,
                                      int in_stride, int cin, int cout, int out_stride) {
    constexpr int panel = 64, filters = OutTiles * 16, block_threads = 128;
    __shared__ uint4 stage[panel / 16][filters * 2];
    const int t = threadIdx.x;
    const int lane = t % 32;
    const int p = lane % 16;
    const int k_half = pgrt_wmma::operand_start(lane);
    const int tile = (blockIdx.x * blockDim.x + t) / 32;
    const int sites = batch * h * w;
    const int pixel = tile * 16 + p;
    const int ix = pixel % w;
    const int iy = (pixel / w) % h;
    const int base = blockIdx.y * filters;
    Float8 accum[OutTiles]{};
#pragma unroll 1
    for (int tap = 0; tap < 9; ++tap) {
        const int dy = tap / 3 - 1;
        const int dx = tap % 3 - 1;
        const int y = iy + dy;
        const int x = ix + dx;
        const bool valid = pixel < sites && y >= 0 && y < h && x >= 0 && x < w;
        const long long source = (long long)pixel + (long long)dy * w + dx;
        for (int k = 0; k < cin; k += panel) {
            const int parts = (min(panel, cin - k) + 15) / 16;
            for (int i = t; i < filters * parts; i += block_threads) {
                const int oc_local = i % filters;
                const int part = i / filters;
                const int oc = base + oc_local;
                const int global_k = k + part * 16;
                uint4 lo{}, hi{};
                if (oc < cout && global_k < cin) {
                    const half *row = weight + ((long long)oc * 9 + tap) * cin + global_k;
                    lo = *reinterpret_cast<const uint4 *>(row);
                    if (global_k + 8 < cin)
                        hi = *reinterpret_cast<const uint4 *>(row + 8);
                }
                pgrt_wmma::panel_store(stage[part], oc_local, 0, lo);
                pgrt_wmma::panel_store(stage[part], oc_local, 1, hi);
            }
            __syncthreads();
            for (int part = 0; part < parts; ++part) {
                const int channel = k + part * 16 + k_half;
                const int remaining = cin - channel;
                const Operand b = valid && remaining > 0
                                      ? pgrt_wmma::load(in + source * in_stride + channel, min(16, remaining))
                                      : Operand{};
#pragma unroll
                for (int oi = 0; oi < OutTiles; ++oi) {
                    accum[oi] = pgrt_wmma::mma(pgrt_wmma::panel_load(stage[part], oi * 16 + p, k_half / 8), b, accum[oi]);
                }
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int oi = 0; oi < OutTiles; ++oi)
        accum[oi] = pgrt_wmma::contiguous_rows(accum[oi], lane);
    if (pixel >= sites)
        return;
#pragma unroll
    for (int oi = 0; oi < OutTiles; ++oi) {
        const int oc = base + oi * 16 + lane / 16 * 8;
        if (oc >= cout)
            continue;
        const Half8 values = __builtin_convertvector(accum[oi], Half8);
        *reinterpret_cast<uint4 *>(out + (long long)pixel * out_stride + oc) = __builtin_bit_cast(uint4, values);
    }
}


#define FDAT_CONV3(NAME, N)                                                                                \
    extern "C" __global__ void __launch_bounds__(128) NAME(                                                \
        half *out, const half *in, const half *weight, int h, int w, int batch, int in_stride, int cin,     \
        int cout, int out_stride) {                                                                         \
        fdat_conv3_impl<N>(out, in, weight, h, w, batch, in_stride, cin, cout, out_stride);                 \
    }
FDAT_CONV3(fdat_conv3, 4)
FDAT_CONV3(fdat_conv3_1, 1)
FDAT_CONV3(fdat_conv3_6, 6)
FDAT_CONV3(fdat_conv3_8, 8)
#undef FDAT_CONV3

extern "C" __global__ void __launch_bounds__(128) fdat_gram(float *partial, const half *q, const half *k, int batch,
                                            int heads, int area) {
    constexpr int SPLITS = FDAT_CA_SPLITS, STEP = 128, STRIDE = 136;
    __shared__ __align__(16) half qt[32 * STRIDE];
    __shared__ __align__(16) half kt[32 * STRIDE];
    const int split = blockIdx.x;
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    if (b >= batch)
        return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int p = lane % 16;
    const int k_half = pgrt_wmma::operand_start(lane);
    const int qi = warp >> 1;
    const int kj = warp & 1;
    const int S = 32 * heads;
    const int start = int((long long)split * area / SPLITS);
    const int end = int((long long)(split + 1) * area / SPLITS);
    const int head_slot = head * 32;
    const half *qbase = q + (long long)b * area * S + head_slot;
    const half *kbase = k + (long long)b * area * S + head_slot;
    Float8 acc{};
    float qn = 0.0f, kn = 0.0f;
    for (int pos = start; pos < end; pos += STEP) {
        const int count = min(STEP, end - pos);
        for (int idx = tid; idx < STEP * 4; idx += 128) {
            const int tok = idx >> 2;
            const int c8 = idx & 3;
            uint4 qraw{}, kraw{};
            if (tok < count) {
                const long long at = (long long)(pos + tok) * S + c8 * 8;
                qraw = *reinterpret_cast<const uint4 *>(qbase + at);
                kraw = *reinterpret_cast<const uint4 *>(kbase + at);
                if (c8 == 3) {
                    qraw.w = 0u;
                    kraw.w = 0u;
                }
            }
            const half *qh = reinterpret_cast<const half *>(&qraw);
            const half *kh = reinterpret_cast<const half *>(&kraw);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                qt[(c8 * 8 + j) * STRIDE + tok] = qh[j];
                kt[(c8 * 8 + j) * STRIDE + tok] = kh[j];
            }
        }
        __syncthreads();
        if (tid < 30) {
            for (int t = 0; t < count; ++t) {
                const float qv = __half2float(qt[tid * STRIDE + t]);
                qn += qv * qv;
                const float kv = __half2float(kt[tid * STRIDE + t]);
                kn += kv * kv;
            }
        }
#pragma unroll
        for (int ktile = 0; ktile < STEP / 16; ++ktile) {
            const int offset = ktile * 16 + k_half;
            const Operand kfrag = pgrt_wmma::load(&kt[(kj * 16 + p) * STRIDE + offset], 16 - k_half);
            const Operand qfrag = pgrt_wmma::load(&qt[(qi * 16 + p) * STRIDE + offset], 16 - k_half);
            acc = pgrt_wmma::mma(kfrag, qfrag, acc);
        }
        __syncthreads();
    }
    float *dst = partial + (((long long)b * heads + head) * SPLITS + split) * 960;
    if (tid < 30) {
        dst[900 + tid] = qn;
        dst[930 + tid] = kn;
    }
    acc = pgrt_wmma::contiguous_rows(acc, lane);
    const int row = qi * 16 + p;
    if (row < 30) {
        const int col0 = kj * 16 + (lane / 16) * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = col0 + j;
            if (col < 30)
                dst[row * 30 + col] = acc[j];
        }
    }
}

extern "C" __global__ void __launch_bounds__(768) fdat_spatial_attn(half *q, const half *k, const half *v,
                                                             const float *table, int batch,
                                                             int h, int w, int S, int heads) {
    __shared__ __align__(16) half ksh_all[6 * 64 * 36];
    __shared__ __align__(16) half vt_all[6 * 32 * 68];
    const int slot_head = threadIdx.x >> 7;
    const int t = threadIdx.x & 127;
    half *ksh = ksh_all + slot_head * 64 * 36;
    half *vt = vt_all + slot_head * 32 * 68;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int p = lane & 15;
    const int hpart = lane >> 4;
    const int k_half = pgrt_wmma::operand_start(lane);
    const int win = blockIdx.x;
    const int head = slot_head;
    const int b = blockIdx.z;
    const int columns = (w + 7) / 8;
    const int y0 = (win / columns) * 8;
    const int x0 = (win % columns) * 8;
    const int base_head = head * 32;
    auto token_index = [&](int row) -> long long {
        const int y = y0 + (row >> 3);
        const int x = x0 + (row & 7);
        return ((long long)b * h + y) * w + x;
    };
    auto token_valid = [&](int row) -> bool {
        return y0 + (row >> 3) < h && x0 + (row & 7) < w;
    };
    for (int idx = t; idx < 64 * 4; idx += 128) {
        const int tok = idx >> 2;
        const int c8 = idx & 3;
        uint4 kraw{}, vraw{};
        if (token_valid(tok)) {
            const long long at = token_index(tok) * S + base_head + c8 * 8;
            kraw = *reinterpret_cast<const uint4 *>(k + at);
            vraw = *reinterpret_cast<const uint4 *>(v + at);
            if (c8 == 3) {
                kraw.w = 0u;
                vraw.w = 0u;
            }
        }
        const half *kh = reinterpret_cast<const half *>(&kraw);
        const half *vh = reinterpret_cast<const half *>(&vraw);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            ksh[tok * 36 + c8 * 8 + j] = kh[j];
            vt[(c8 * 8 + j) * 68 + tok] = vh[j];
        }
    }
    __syncthreads();
    Float8 score_acc[4]{};
#pragma unroll
    for (int kc = 0; kc < 2; ++kc) {
        const int channel = kc * 16 + k_half;
        const int row = warp * 16 + p;
        const Operand qb = token_valid(row)
                               ? pgrt_wmma::load(q + token_index(row) * S + base_head + channel, 16 - k_half)
                               : Operand{};
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int key_row = nt * 16 + p;
            const Operand ka = pgrt_wmma::load(ksh + key_row * 36 + channel, 16 - k_half);
            score_acc[nt] = pgrt_wmma::mma(ka, qb, score_acc[nt]);
        }
    }
    const int qrow = warp * 16 + p;
    const float *bias = table + ((long long)head * 64 + qrow) * 64;
    const float log2e = 1.4426950408889634f;
    Float8 prob[4];
    float local_max = -inf_f();
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        Float8 sc = pgrt_wmma::contiguous_rows(score_acc[nt], lane);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int key = nt * 16 + hpart * 8 + j;
            sc[j] = (sc[j] * FDAT_ATTN_SCALE + bias[key]) * log2e;
            local_max = fmaxf(local_max, sc[j]);
        }
        prob[nt] = sc;
    }
    const float top = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
    float local_sum = 0.0f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            prob[nt][j] = exp2f(prob[nt][j] - top);
            local_sum += prob[nt][j];
        }
    }
    const float inv = 1.0f / (local_sum + __shfl_xor(local_sum, 16, 32));
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            prob[nt][j] *= inv;
    }
    __syncthreads();
    Float8 out_acc[2]{};
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
        Operand prob_op{};
#if defined(__GFX11__)
        float other[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            other[j] = __shfl_xor(prob[kc][j], 16, 32);
        if (hpart == 0) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                prob_op[j] = static_cast<_Float16>(prob[kc][j]);
                prob_op[8 + j] = static_cast<_Float16>(other[j]);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                prob_op[j] = static_cast<_Float16>(other[j]);
                prob_op[8 + j] = static_cast<_Float16>(prob[kc][j]);
            }
        }
#else
#pragma unroll
        for (int j = 0; j < 8; ++j)
            prob_op[j] = static_cast<_Float16>(prob[kc][j]);
#endif
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int channel_row = nt * 16 + p;
            const Operand va = pgrt_wmma::load(&vt[channel_row * 68 + kc * 16 + k_half], 16 - k_half);
            out_acc[nt] = pgrt_wmma::mma(va, prob_op, out_acc[nt]);
        }
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const Float8 values = pgrt_wmma::contiguous_rows(out_acc[nt], lane);
        if (token_valid(qrow)) {
            const int col = nt * 16 + hpart * 8;
            pgrt_wmma::store8(q + token_index(qrow) * S + base_head + col, values);
        }
    }
}

extern "C" __global__ void __launch_bounds__(768) fdat_channel_apply(half *out, const half *v, const float *attn, int batch, int heads,
                                              int area) {
    __shared__ half am_all[6 * 32 * 32];
    const int slot_head = threadIdx.x >> 7;
    const int t = threadIdx.x & 127;
    half *am = am_all + slot_head * 32 * 32;
    const int lane = t % 32;
    const int warp = t / 32;
    const int p = lane % 16;
    const int k_half = pgrt_wmma::operand_start(lane);
    const int head = slot_head;
    const int b = blockIdx.z;
    const int S = 32 * heads;
    const float *am_src = attn + ((long long)b * heads + head) * 900;
    for (int idx = t; idx < 32 * 32; idx += 128) {
        const int i = idx >> 5, j = idx & 31;
        half val = __float2half_rn(0.0f);
        if (i < 30 && j < 30)
            val = __float2half_rn(am_src[i * 30 + j]);
        am[i * 32 + j] = val;
    }
    __syncthreads();
    const int row = blockIdx.x * 64 + warp * 16 + p;
    const bool valid = row < area;
    Float8 accum[2]{};
    for (int kc = 0; kc < 2; ++kc) {
        const int channel = kc * 16 + k_half;
        const Operand bop = valid ? pgrt_wmma::load(v + ((long long)b * area + row) * S + head * 32 + channel,
                                                    16 - k_half)
                                  : Operand{};
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int orow = nt * 16 + p;
            const Operand aop = pgrt_wmma::load(&am[orow * 32 + channel], 16 - k_half);
            accum[nt] = pgrt_wmma::mma(aop, bop, accum[nt]);
        }
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const Float8 values = pgrt_wmma::contiguous_rows(accum[nt], lane);
        if (!valid)
            continue;
        const int col = nt * 16 + (lane / 16) * 8;
        *reinterpret_cast<uint4 *>(out + ((long long)b * area + row) * S + head * 32 + col) =
            __builtin_bit_cast(uint4, __builtin_convertvector(values, Half8));
    }
}

template <int OutTiles>
__device__ void upsample_gelu_impl(half *out, const half *in, const half *weight, const float *bias,
                                   int n, int h, int w, int slots) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int p = lane % 16;
    const int k_start = pgrt_wmma::operand_start(lane);
    const int tile = blockIdx.x * 4 + warp;
    const int tokens = n * h * w;
    if (tile * 16 >= tokens)
        return;
    const int pixel = tile * 16 + p;
    const int phase = blockIdx.z;
    const int py = phase >> 1;
    const int px = phase & 1;
    const int base = blockIdx.y * (OutTiles * 16);
    const bool valid_pixel = pixel < tokens;
    int batch = 0, iy = 0, ix = 0;
    if (valid_pixel) {
        batch = pixel / (h * w);
        const int rem = pixel % (h * w);
        iy = rem / w;
        ix = rem % w;
    }
    Float8 accum[OutTiles]{};
#pragma unroll
    for (int ty = 0; ty < 2; ++ty) {
#pragma unroll
        for (int tx = 0; tx < 2; ++tx) {
            const int y = iy + py - 1 + ty;
            const int x = ix + px - 1 + tx;
            const bool valid = valid_pixel && y >= 0 && y < h && x >= 0 && x < w;
            const long long source = ((long long)batch * h + y) * w + x;
            const int matrix = phase * 4 + ty * 2 + tx;
            for (int k0 = 0; k0 < slots; k0 += 16) {
                const int k = k0 + k_start;
                const int remaining = slots - k;
                const Operand b =
                    valid && remaining > 0 ? pgrt_wmma::load(in + source * slots + k, remaining) : Operand{};
#pragma unroll
                for (int oi = 0; oi < OutTiles; ++oi) {
                    const int oc_row = base + oi * 16 + p;
                    const Operand a =
                        oc_row < slots && remaining > 0
                            ? pgrt_wmma::load(weight + ((long long)matrix * slots + oc_row) * slots + k,
                                              remaining)
                            : Operand{};
                    accum[oi] = pgrt_wmma::mma(a, b, accum[oi]);
                }
            }
        }
    }
#pragma unroll
    for (int oi = 0; oi < OutTiles; ++oi)
        accum[oi] = pgrt_wmma::contiguous_rows(accum[oi], lane);
    if (pixel >= tokens)
        return;
    const int out_h = 2 * h;
    const int out_w = 2 * w;
    const long long out_pixel = ((long long)batch * out_h + 2 * iy + py) * out_w + 2 * ix + px;
#pragma unroll
    for (int oi = 0; oi < OutTiles; ++oi) {
        const int oc = base + oi * 16 + lane / 16 * 8;
        if (oc >= slots)
            continue;
        Float8 values = accum[oi];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            values[j] = gelu_half(values[j] + bias[oc + j]);
        pgrt_wmma::store8(out + out_pixel * slots + oc, values);
    }
}

#define FDAT_UPSAMPLE_GELU(N)                                                                              \
    extern "C" __global__ void __launch_bounds__(128) fdat_upsample_gelu_##N(                              \
        half *out, const half *in, const half *weight, const float *bias, int n, int h, int w, int slots) {\
        upsample_gelu_impl<N>(out, in, weight, bias, n, h, w, slots);                                       \
    }
FDAT_UPSAMPLE_GELU(4)
FDAT_UPSAMPLE_GELU(6)
FDAT_UPSAMPLE_GELU(8)
#undef FDAT_UPSAMPLE_GELU

extern "C" __global__ void __launch_bounds__(128) fdat_upsample_rgb(half *out, const half *in, const half *weight, const float *bias,
                                             int n, int h, int w, int slots) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int p = lane % 16;
    const int k_start = pgrt_wmma::operand_start(lane);
    const int tile = blockIdx.x * 4 + warp;
    const int tokens = n * h * w;
    if (tile * 16 >= tokens)
        return;
    const int pixel = tile * 16 + p;
    const int phase = blockIdx.z;
    const int py = phase >> 1;
    const int px = phase & 1;
    const bool valid_pixel = pixel < tokens;
    int batch = 0, iy = 0, ix = 0;
    if (valid_pixel) {
        batch = pixel / (h * w);
        const int rem = pixel % (h * w);
        iy = rem / w;
        ix = rem % w;
    }
    Float8 accum{};
#pragma unroll
    for (int ty = 0; ty < 2; ++ty) {
#pragma unroll
        for (int tx = 0; tx < 2; ++tx) {
            const int y = iy + py - 1 + ty;
            const int x = ix + px - 1 + tx;
            const bool valid = valid_pixel && y >= 0 && y < h && x >= 0 && x < w;
            const long long source = ((long long)batch * h + y) * w + x;
            const int wrow = (((ty * 2 + py) * 3 + px + tx) * 2 + px) * 4;
            for (int k0 = 0; k0 < slots; k0 += 16) {
                const int k = k0 + k_start;
                const int remaining = slots - k;
                const Operand b =
                    valid && remaining > 0 ? pgrt_wmma::load(in + source * slots + k, remaining) : Operand{};
                Operand a{};
                if (p < 3 && remaining > 0)
                    a = pgrt_wmma::load(weight + (long long)(wrow + p) * slots + k, remaining);
                accum = pgrt_wmma::mma(a, b, accum);
            }
        }
    }
    accum = pgrt_wmma::contiguous_rows(accum, lane);
    if (pixel >= tokens || lane >= 16)
        return;
    Float8 values{};
#pragma unroll
    for (int c = 0; c < 3; ++c)
        values[c] = accum[c] + bias[c];
    const int out_h = 2 * h;
    const int out_w = 2 * w;
    const long long out_pixel = ((long long)batch * out_h + 2 * iy + py) * out_w + 2 * ix + px;
    Half8 packed = __builtin_convertvector(values, Half8);
    *reinterpret_cast<uint4 *>(out + out_pixel * 8) = __builtin_bit_cast(uint4, packed);
}

#include "fp32.hip"
