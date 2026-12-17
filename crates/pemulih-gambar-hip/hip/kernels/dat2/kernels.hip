// DAT2 HIP matrix kernels (RDNA3/RDNA4 WMMA path) plus shared elementwise
// kernels from common.hpp.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "../../common/wmma.hpp"
#include "common.hpp"

namespace {

using pgrt_wmma::Float8;
using pgrt_wmma::Half8;
using pgrt_wmma::Operand;

__device__ __forceinline__ void load_res8(const void *p, long long at, int res_half, float (&v)[8]) {
    if (res_half) {
        const uint4 bits = *reinterpret_cast<const uint4 *>(static_cast<const half *>(p) + at);
        const unsigned words[4] = {bits.x, bits.y, bits.z, bits.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(__builtin_bit_cast(half2, words[i]));
            v[2 * i] = 64.0f * f.x;
            v[2 * i + 1] = 64.0f * f.y;
        }
    } else {
        const float *src = static_cast<const float *>(p) + at;
        const float4 lo = *reinterpret_cast<const float4 *>(src);
        const float4 hi = *reinterpret_cast<const float4 *>(src + 4);
        v[0] = lo.x;
        v[1] = lo.y;
        v[2] = lo.z;
        v[3] = lo.w;
        v[4] = hi.x;
        v[5] = hi.y;
        v[6] = hi.z;
        v[7] = hi.w;
    }
}

__device__ __forceinline__ void store_res8(void *p, long long at, const float (&v)[8], int res_half) {
    if (res_half) {
        unsigned words[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const half2 h2 = __floats2half2_rn(v[2 * i] * (1.0f / 64.0f), v[2 * i + 1] * (1.0f / 64.0f));
            words[i] = __builtin_bit_cast(unsigned, h2);
        }
        const uint4 bits = make_uint4(words[0], words[1], words[2], words[3]);
        *reinterpret_cast<uint4 *>(static_cast<half *>(p) + at) = bits;
    } else {
        float *dst = static_cast<float *>(p) + at;
        *reinterpret_cast<float4 *>(dst) = make_float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<float4 *>(dst + 4) = make_float4(v[4], v[5], v[6], v[7]);
    }
}

template <int OutTiles, class OutT, bool Gelu, bool Planar>
__device__ void gemm_wmma(OutT *out, const half *in, const half *weight, const float *bias, int rows, int in_stride,
                          int cin, int cout, int out_stride, int accumulate, int plane_stride) {
    constexpr int panel = 64, filters = OutTiles * 16;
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
        Float8 values = accum[oi];
        if constexpr (sizeof(OutT) == 2) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float v = values[j] + bias[oc + j];
                if constexpr (Gelu)
                    v = gelu_half(v);
                values[j] = v;
            }
            const Half8 packed = __builtin_convertvector(values, Half8);
            if constexpr (Planar) {
                const int part = oc / 192;
                const int local_oc = oc - part * 192;
                *reinterpret_cast<uint4 *>(out + (long long)part * plane_stride +
                                           (long long)pixel * 192 + local_oc) = __builtin_bit_cast(uint4, packed);
            } else {
                *reinterpret_cast<uint4 *>(out + (long long)pixel * out_stride + oc) =
                    __builtin_bit_cast(uint4, packed);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j)
                values[j] += bias[oc + j];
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
__device__ void conv3_wmma(half *out, const half *in, const half *weight, int h, int w, int batch, int in_stride,
                           int cin, int cout, int out_stride) {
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

} // namespace

extern "C" __global__ void __launch_bounds__(128) dat2_gemm_gelu_h(half *out, const half *in, const half *weight, const float *bias,
                                            int rows, int in_stride, int cin, int cout, int out_stride) {
    gemm_wmma<6, half, true, false>(out, in, weight, bias, rows, in_stride, cin, cout, out_stride, 0, 0);
}

extern "C" __global__ void __launch_bounds__(128) dat2_gemm_f32(float *out, const half *in, const half *weight, const float *bias,
                                         int rows, int in_stride, int cin, int cout, int out_stride,
                                         int accumulate) {
    gemm_wmma<6, float, false, false>(out, in, weight, bias, rows, in_stride, cin, cout, out_stride, accumulate, 0);
}

// Fused FC1 (two 192-channel halves) with GELU and the SGFN LayerNorm folded
// into the x2 half, avoiding a second kernel launch and extra norm reads.
extern "C" __global__ void __launch_bounds__(128) dat2_fc1(half *hidden, const half *norm, const half *weight,
                                                            const float *bias, const float *gamma,
                                                            const float *beta, int rows) {
    constexpr int panel = 64, filters = 192, out_tiles = 12;
    __shared__ uint4 stage[panel / 16][filters * 2];
    const int t = threadIdx.x;
    const int lane = t % 32;
    const int p = lane % 16;
    const int hpart = lane / 16;
    const int k_half = pgrt_wmma::operand_start(lane);
    const int tile = blockIdx.x * (blockDim.x / 32) + t / 32;
    const int pixel = tile * 16 + p;
    Float8 accum[out_tiles]{};
    for (int part = 0; part < 2; ++part) {
        const half *part_weight = weight + (long long)part * filters * 192;
        const float *part_bias = bias + part * filters;
#pragma unroll
        for (int oi = 0; oi < out_tiles; ++oi)
            accum[oi] = Float8{};
#pragma unroll 1
        for (int k = 0; k < 192; k += panel) {
            const int parts = (min(panel, 192 - k) + 15) / 16;
            for (int i = t; i < filters * parts; i += blockDim.x) {
                const int oc_local = i % filters;
                const int sub = i / filters;
                const int global_k = k + sub * 16;
                uint4 lo{}, hi{};
                if (global_k < 192) {
                    const half *row = part_weight + (long long)oc_local * 192 + global_k;
                    lo = *reinterpret_cast<const uint4 *>(row);
                    if (global_k + 8 < 192)
                        hi = *reinterpret_cast<const uint4 *>(row + 8);
                }
                pgrt_wmma::panel_store(stage[sub], oc_local, 0, lo);
                pgrt_wmma::panel_store(stage[sub], oc_local, 1, hi);
            }
            __syncthreads();
            for (int sub = 0; sub < parts; ++sub) {
                const int channel = k + sub * 16 + k_half;
                const int remaining = 192 - channel;
                const Operand b = pixel < rows && remaining > 0
                                      ? pgrt_wmma::load(norm + (long long)pixel * 192 + channel,
                                                        min(16, remaining))
                                      : Operand{};
#pragma unroll
                for (int oi = 0; oi < out_tiles; ++oi) {
                    accum[oi] = pgrt_wmma::mma(
                        pgrt_wmma::panel_load(stage[sub], oi * 16 + p, k_half / 8), b, accum[oi]);
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int oi = 0; oi < out_tiles; ++oi)
            accum[oi] = pgrt_wmma::contiguous_rows(accum[oi], lane);
        if (part == 0) {
            if (pixel < rows) {
#pragma unroll
                for (int oi = 0; oi < out_tiles; ++oi) {
                    const int oc = oi * 16 + hpart * 8;
                    Float8 values = accum[oi];
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        values[j] = gelu_half(values[j] + part_bias[oc + j]);
                    pgrt_wmma::store8(hidden + (long long)pixel * 192 + oc, values);
                }
            }
        } else {
            Float8 values[out_tiles];
#pragma unroll
            for (int oi = 0; oi < out_tiles; ++oi) {
                const int oc = oi * 16 + hpart * 8;
                Float8 v = accum[oi];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int slot = oc + j;
                    const float e = gelu_half(v[j] + part_bias[slot]);
                    v[j] = __half2float(__float2half_rn(e));
                }
                values[oi] = v;
            }
            float sum = 0.0f;
#pragma unroll
            for (int oi = 0; oi < out_tiles; ++oi) {
                const int oc = oi * 16 + hpart * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (((oc + j) & 31) < 30)
                        sum += values[oi][j];
            }
            sum += __shfl_xor(sum, 16, 32);
            const float mean = sum / 180.0f;
            float sq = 0.0f;
#pragma unroll
            for (int oi = 0; oi < out_tiles; ++oi) {
                const int oc = oi * 16 + hpart * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (((oc + j) & 31) < 30) {
                        const float d = values[oi][j] - mean;
                        sq += d * d;
                    }
            }
            sq += __shfl_xor(sq, 16, 32);
            if (pixel < rows) {
                const float inv = rsqrtf(sq / 180.0f + 1e-5f);
                half *dst = hidden + (long long)(rows + pixel) * 192;
#pragma unroll
                for (int oi = 0; oi < out_tiles; ++oi) {
                    const int oc = oi * 16 + hpart * 8;
                    Float8 out = values[oi];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int slot = oc + j;
                        out[j] = (slot & 31) < 30
                                     ? (values[oi][j] - mean) * inv * gamma[slot] + beta[slot]
                                     : 0.0f;
                    }
                    pgrt_wmma::store8(dst + oc, out);
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) dat2_qkv(half *out, const half *in, const half *weight, const float *bias, int rows,
                                    int cin) {
    gemm_wmma<6, half, false, true>(out, in, weight, bias, rows, cin, cin, 576, 192, 0, rows * 192);
}

#define DAT2_CONV3(NAME, N)                                                                                \
    extern "C" __global__ void __launch_bounds__(128) NAME(half *out, const half *in, const half *weight,   \
                                                            int h, int w, int batch, int in_stride,       \
                                                            int cin, int cout, int out_stride) {          \
        conv3_wmma<N>(out, in, weight, h, w, batch, in_stride, cin, cout, out_stride);                    \
    }
DAT2_CONV3(dat2_conv3_1, 1)
DAT2_CONV3(dat2_conv3, 4)
DAT2_CONV3(dat2_conv3_6, 6)
DAT2_CONV3(dat2_conv3_8, 8)
#undef DAT2_CONV3

// Q^T K Gram partial sums for one head over one token split.
extern "C" __global__ void __launch_bounds__(128) dat2_channel_gram(float *partial, const half *qkv, int n, int area) {
    constexpr int SPLITS = 32, STEP = 128, STRIDE = 136;
    __shared__ __align__(16) half qt[32 * STRIDE];
    __shared__ __align__(16) half kt[32 * STRIDE];
    const int split = blockIdx.x;
    const int head = blockIdx.y;
    const int batch = blockIdx.z;
    if (batch >= n)
        return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int p = lane % 16;
    const int k_half = pgrt_wmma::operand_start(lane);
    const int qi = warp >> 1;
    const int kj = warp & 1;
    const int start = int((long long)split * area / SPLITS);
    const int end = int((long long)(split + 1) * area / SPLITS);
    const int head_slot = head * 32;
    const long long plane = (long long)n * area * 192;
    const half *qbase = qkv + (long long)batch * area * 192 + head_slot;
    const half *kbase = qbase + plane;
    Float8 acc{};
    float qn = 0.0f, kn = 0.0f;
    for (int pos = start; pos < end; pos += STEP) {
        const int count = min(STEP, end - pos);
        for (int idx = tid; idx < STEP * 4; idx += 128) {
            const int tok = idx >> 2;
            const int c8 = idx & 3;
            uint4 qraw{}, kraw{};
            if (tok < count) {
                const long long at = (long long)(pos + tok) * 192 + c8 * 8;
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
                const float v = __half2float(qt[tid * STRIDE + t]);
                qn += v * v;
            }
        } else if (tid >= 32 && tid < 62) {
            const int c = tid - 32;
            for (int t = 0; t < count; ++t) {
                const float v = __half2float(kt[c * STRIDE + t]);
                kn += v * v;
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
    float *dst = partial + (((long long)batch * 6 + head) * SPLITS + split) * 960;
    if (tid < 30)
        dst[900 + tid] = qn;
    if (tid >= 32 && tid < 62)
        dst[930 + (tid - 32)] = kn;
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

extern "C" __global__ void __launch_bounds__(128) dat2_channel_apply(half *out, const half *qkv, const float *attn, float *sums, int n,
                                              int area) {
    __shared__ __align__(16) half am[32 * 36];
    __shared__ float red[4 * 32];
    const int t = threadIdx.x;
    const int lane = t % 32;
    const int warp = t >> 5;
    const int p = lane % 16;
    const int k_half = pgrt_wmma::operand_start(lane);
    const int head = blockIdx.y;
    const int batch = blockIdx.z;
    const long long plane = (long long)n * area * 192;
    const half *vsrc = qkv + (long long)(2 * n + batch) * area * 192 + head * 32;
    half *dst = out + (long long)batch * area * 192 + head * 32;
    const float *am_src = attn + ((long long)batch * 6 + head) * 900;
    for (int idx = t; idx < 32 * 32; idx += 128) {
        const int i = idx >> 5;
        const int j = idx & 31;
        half val = __float2half_rn(0.0f);
        if (i < 30 && j < 30)
            val = __float2half_rn(am_src[i * 30 + j]);
        am[(idx >> 5) * 36 + (idx & 31)] = val;
    }
    red[t] = 0.0f;
    __syncthreads();
    float local[2][8] = {};
#pragma unroll 1
    for (int seg = 0; seg < 4; ++seg) {
        const int base = blockIdx.x * 256 + seg * 64;
        const int row = base + warp * 16 + p;
        const bool valid = row < area;
        Float8 accum[2]{};
#pragma unroll
        for (int kc = 0; kc < 2; ++kc) {
            const int channel = kc * 16 + k_half;
            const Operand bop =
                valid ? pgrt_wmma::load(vsrc + (long long)row * 192 + channel, 16 - k_half) : Operand{};
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int orow = nt * 16 + p;
                const Operand aop = pgrt_wmma::load(&am[orow * 36 + channel], 16 - k_half);
                accum[nt] = pgrt_wmma::mma(aop, bop, accum[nt]);
            }
        }
        Float8 values[2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            values[nt] = pgrt_wmma::contiguous_rows(accum[nt], lane);
            const int col = nt * 16 + (lane / 16) * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                values[nt][j] = col + j < 30 ? values[nt][j] : 0.0f;
            if (valid)
                pgrt_wmma::store8(dst + (long long)row * 192 + col, values[nt]);
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col = nt * 16 + (lane / 16) * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float s = valid && col + j < 30 ? values[nt][j] : 0.0f;
                s += __shfl_xor(s, 1, 32);
                s += __shfl_xor(s, 2, 32);
                s += __shfl_xor(s, 4, 32);
                s += __shfl_xor(s, 8, 32);
                if ((lane & 15) == 0 && col + j < 30)
                    local[nt][j] += s;
            }
        }
    }
    if ((lane & 15) == 0) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col = nt * 16 + (lane / 16) * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (col + j < 30)
                    red[warp * 32 + col + j] = local[nt][j];
        }
    }
    __syncthreads();
    if (t < 30) {
        const float total = red[t] + red[32 + t] + red[64 + t] + red[96 + t];
        atomicAdd(sums + (long long)batch * 192 + head * 32 + t, total);
    }
}

extern "C" __global__ void __launch_bounds__(128) dat2_gemm_res(half *out, void *x_out, const void *x_in, const half *in, const half *weight,
                                         const float *bias, int rows, int res_half, int mode) {
    constexpr int OutTiles = 6, panel = 64, filters = OutTiles * 16;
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
    for (int k = 0; k < 192; k += panel) {
        const int parts = (min(panel, 192 - k) + 15) / 16;
        for (int i = t; i < filters * parts; i += blockDim.x) {
            const int oc_local = i % filters;
            const int part = i / filters;
            const int oc = base + oc_local;
            const int global_k = k + part * 16;
            uint4 lo{}, hi{};
            if (oc < 192 && global_k < 192) {
                const half *row = weight + (long long)oc * 192 + global_k;
                lo = *reinterpret_cast<const uint4 *>(row);
                if (global_k + 8 < 192)
                    hi = *reinterpret_cast<const uint4 *>(row + 8);
            }
            pgrt_wmma::panel_store(stage[part], oc_local, 0, lo);
            pgrt_wmma::panel_store(stage[part], oc_local, 1, hi);
        }
        __syncthreads();
        for (int part = 0; part < parts; ++part) {
            const int channel = k + part * 16 + k_half;
            const int remaining = 192 - channel;
            const Operand b = pixel < rows && remaining > 0
                                  ? pgrt_wmma::load(in + (long long)pixel * 192 + channel, min(16, remaining))
                                  : Operand{};
#pragma unroll
            for (int oi = 0; oi < OutTiles; ++oi) {
                accum[oi] = pgrt_wmma::mma(pgrt_wmma::panel_load(stage[part], oi * 16 + p, k_half / 8), b, accum[oi]);
            }
        }
        if (k + panel < 192)
            __syncthreads();
    }
#pragma unroll
    for (int oi = 0; oi < OutTiles; ++oi)
        accum[oi] = pgrt_wmma::contiguous_rows(accum[oi], lane);
    if (pixel >= rows)
        return;
    const long long base_at = (long long)pixel * 192;
    const int hpart = lane >> 4;
#pragma unroll
    for (int oi = 0; oi < OutTiles; ++oi) {
        const int oc = base + oi * 16 + hpart * 8;
        if (oc >= 192)
            continue;
        const long long at = base_at + oc;
        float v[8];
        load_res8(x_in, at, res_half, v);
        const float4 blo = *reinterpret_cast<const float4 *>(bias + oc);
        const float4 bhi = *reinterpret_cast<const float4 *>(bias + oc + 4);
        v[0] += accum[oi][0] + blo.x;
        v[1] += accum[oi][1] + blo.y;
        v[2] += accum[oi][2] + blo.z;
        v[3] += accum[oi][3] + blo.w;
        v[4] += accum[oi][4] + bhi.x;
        v[5] += accum[oi][5] + bhi.y;
        v[6] += accum[oi][6] + bhi.z;
        v[7] += accum[oi][7] + bhi.w;
        if (mode == 0)
            store_res8(x_out, at, v, res_half);
        else
            store_res8(out, at, v, 1);
    }
}

namespace {

template <bool Shifted>
__device__ void spatial_attn_wmma(half *out, const half *qkv, const float *table, int n, int h, int w, int h_sp,
                                  int w_sp, int shift_y, int shift_x, int padded_h, int padded_w, int head_base) {
    __shared__ __align__(16) half ksh[256 * 36];
    __shared__ __align__(16) half vt[32 * 264];
    __shared__ float bsh[945];
    __shared__ unsigned char regs[256];

    const int win = blockIdx.x;
    const int windows_w = padded_w / w_sp;
    const int y0 = (win / windows_w) * h_sp;
    const int x0 = (win - (win / windows_w) * windows_w) * w_sp;
    const int head_local = blockIdx.y;
    const int head_slot = (head_base + head_local) * 32;
    const int batch = blockIdx.z;
    if (batch >= n)
        return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int p = lane & 15;
    const int hpart = lane >> 4;
    const int k_half = pgrt_wmma::operand_start(lane);
    const int log_wsp = w_sp == 8 ? 3 : 5;
    const long long plane = (long long)n * h * w * 192;
    const half *qbase = qkv + (long long)batch * h * w * 192;
    const half *kbase = qbase + plane;
    const half *vbase = qbase + 2 * plane;

    for (int idx = tid; idx < 945; idx += 512)
        bsh[idx] = table[idx * 3 + head_local];
    if constexpr (Shifted) {
        for (int t = tid; t < 256; t += 512) {
            const int y_roll = y0 + (t >> log_wsp);
            const int x_roll = x0 + (t & (w_sp - 1));
            regs[t] = static_cast<unsigned char>(
                attn_region(y_roll, padded_h, h_sp, shift_y) * 3 + attn_region(x_roll, padded_w, w_sp, shift_x));
        }
    }
    for (int idx = tid; idx < 256 * 4; idx += 512) {
        const int t = idx >> 2;
        const int c8 = idx & 3;
        const int ty = t >> log_wsp;
        const int tx = t & (w_sp - 1);
        int py = y0 + ty, px = x0 + tx;
        if constexpr (Shifted) {
            py += shift_y;
            px += shift_x;
            if (py >= padded_h)
                py -= padded_h;
            if (px >= padded_w)
                px -= padded_w;
        }
        const bool valid = py < h && px < w;
        const long long pix = (long long)py * w + px;
        uint4 kraw{}, vraw{};
        if (valid) {
            kraw = *reinterpret_cast<const uint4 *>(kbase + pix * 192 + head_slot + c8 * 8);
            vraw = *reinterpret_cast<const uint4 *>(vbase + pix * 192 + head_slot + c8 * 8);
            if (c8 == 3) {
                kraw.w = 0u;
                vraw.w = 0u;
            }
        }
        const half *kh = reinterpret_cast<const half *>(&kraw);
        const half *vh = reinterpret_cast<const half *>(&vraw);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            ksh[t * 36 + c8 * 8 + j] = kh[j];
            vt[(c8 * 8 + j) * 264 + t] = vh[j];
        }
    }
    __syncthreads();

    const int q_tok = warp * 16 + p;
    const int qy = q_tok >> log_wsp;
    const int qx = q_tok & (w_sp - 1);
    int qpy = y0 + qy, qpx = x0 + qx;
    if constexpr (Shifted) {
        qpy += shift_y;
        qpx += shift_x;
        if (qpy >= padded_h)
            qpy -= padded_h;
        if (qpx >= padded_w)
            qpx -= padded_w;
    }
    const bool qvalid = qpy < h && qpx < w;
    const long long qpix = (long long)qpy * w + qpx;
    Operand qfrag[2];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
        const int ch = kk * 16 + k_half;
        qfrag[kk] =
            qvalid ? pgrt_wmma::load(qbase + qpix * 192 + head_slot + ch, 16 - k_half) : Operand{};
    }
    const int tw = 2 * w_sp - 1;
    const int base_q = (qy + h_sp - 1) * tw + (qx + w_sp - 1);
    const unsigned char regq = Shifted ? regs[q_tok] : 0;
    float m = -inf_f();
    float l = 0.0f;
    const float log2e = 1.4426950408889634f;
    Float8 oacc[2]{};
#pragma unroll 1
    for (int kt = 0; kt < 16; ++kt) {
        const int key_row = kt * 16 + p;
        const Operand kfrag0 = pgrt_wmma::load(&ksh[key_row * 36 + k_half], 16 - k_half);
        const Operand kfrag1 = pgrt_wmma::load(&ksh[key_row * 36 + 16 + k_half], 16 - k_half);
        Float8 sacc{};
        sacc = pgrt_wmma::mma(kfrag0, qfrag[0], sacc);
        sacc = pgrt_wmma::mma(kfrag1, qfrag[1], sacc);
        const Float8 sc = pgrt_wmma::contiguous_rows(sacc, lane);
        const int key0 = kt * 16 + hpart * 8;
        float vals[8];
        float local_max = -inf_f();
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int key_tok = key0 + j;
            const int ky = key_tok >> log_wsp;
            const int kx = key_tok & (w_sp - 1);
            const int idx = base_q - (ky * tw + kx);
            float s = (sc[j] * DAT2_ATTN_SCALE + bsh[idx]) * log2e;
            if constexpr (Shifted) {
                if (regq != regs[key_tok])
                    s -= 100.0f * log2e;
            }
            vals[j] = s;
            local_max = fmaxf(local_max, s);
        }
        const float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
        const float m_new = fmaxf(m, tile_max);
        const float alpha = m == -inf_f() ? 0.0f : exp2f(m - m_new);
        l *= alpha;
        float local_sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            vals[j] = exp2f(vals[j] - m_new);
            local_sum += vals[j];
        }
        l += local_sum + __shfl_xor(local_sum, 16, 32);
        m = m_new;
        Operand prob_op{};
#if defined(__GFX11__)
        float other[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            other[j] = __shfl_xor(vals[j], 16, 32);
        if (hpart == 0) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                prob_op[j] = static_cast<_Float16>(vals[j]);
                prob_op[8 + j] = static_cast<_Float16>(other[j]);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                prob_op[j] = static_cast<_Float16>(other[j]);
                prob_op[8 + j] = static_cast<_Float16>(vals[j]);
            }
        }
#else
#pragma unroll
        for (int j = 0; j < 8; ++j)
            prob_op[j] = static_cast<_Float16>(vals[j]);
#endif
        const int key_base = kt * 16;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const Operand vfrag =
                pgrt_wmma::load(&vt[(nt * 16 + p) * 264 + key_base + k_half], 16 - k_half);
#pragma unroll
            for (int j = 0; j < 8; ++j)
                oacc[nt][j] *= alpha;
            oacc[nt] = pgrt_wmma::mma(vfrag, prob_op, oacc[nt]);
        }
    }
    if (!qvalid)
        return;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    const long long pix = (long long)batch * h * w + (long long)qpy * w + qpx;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col = nt * 16 + hpart * 8;
        Float8 values = pgrt_wmma::contiguous_rows(oacc[nt], lane);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = col + j;
            values[j] = c < 30 ? values[j] * inv : 0.0f;
        }
        pgrt_wmma::store8(out + pix * 192 + head_slot + col, values);
    }
}
} // namespace

extern "C" __global__ void __launch_bounds__(512) dat2_spatial_attn(half *out, const half *qkv, const float *table, int n, int h, int w,
                                             int h_sp, int w_sp, int shift_y, int shift_x, int padded_h,
                                             int padded_w, int head_base) {
    spatial_attn_wmma<false>(out, qkv, table, n, h, w, h_sp, w_sp, shift_y, shift_x, padded_h, padded_w,
                             head_base);
}

extern "C" __global__ void __launch_bounds__(512) dat2_spatial_attn_shifted(half *out, const half *qkv, const float *table, int n, int h,
                                                     int w, int h_sp, int w_sp, int shift_y, int shift_x,
                                                     int padded_h, int padded_w, int head_base) {
    spatial_attn_wmma<true>(out, qkv, table, n, h, w, h_sp, w_sp, shift_y, shift_x, padded_h, padded_w,
                            head_base);
}

#include "../../tiling/kernels.hip"
#include "fp32.hip"
