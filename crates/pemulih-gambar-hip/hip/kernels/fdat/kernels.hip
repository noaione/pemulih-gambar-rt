// FDAT HIP matrix kernels (RDNA3/RDNA4 WMMA path) plus shared elementwise
// kernels from common.hpp.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "../../common/wmma.hpp"
#include "common.hpp"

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


extern "C" __global__ void __launch_bounds__(128) fdat_conv3(half *out, const half *in, const half *weight, int h, int w, int batch,
                                      int in_stride, int cin, int cout, int out_stride) {
    constexpr int OutTiles = 4;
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


extern "C" __global__ void __launch_bounds__(128) fdat_spatial_attn(half *q, const half *k, const half *v, const float *table, int batch,
                                             int h, int w, int S, int heads) {
    __shared__ float scores[64][64];
    __shared__ half prob[64][64];
    __shared__ half vt[32][64];
    __shared__ half ksh[64][32];
    const int t = threadIdx.x;
    const int lane = t % 32;
    const int warp = t / 32;
    const int p = lane % 16;
    const int k_half = pgrt_wmma::operand_start(lane);
    const int win = blockIdx.x;
    const int head = blockIdx.y;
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
    // Stage K and V^T once per window (V transposed to [channel][token]).
    for (int idx = t; idx < 64 * 32; idx += 128) {
        const int tok = idx >> 5;
        const int c = idx & 31;
        half kval = __float2half_rn(0.0f), vval = __float2half_rn(0.0f);
        if (c < 30 && token_valid(tok)) {
            const long long at = token_index(tok) * S + base_head + c;
            kval = k[at];
            vval = v[at];
        }
        ksh[tok][c] = kval;
        vt[c][tok] = vval;
    }
    __syncthreads();
    // Phase 1: scores = Q K^T, one warp per 16-query tile, all 64 keys.
    Float8 score_acc[4]{};
    for (int kc = 0; kc < 2; ++kc) {
        const int channel = kc * 16 + k_half;
        const int row = warp * 16 + p;
        const Operand qb = token_valid(row)
                               ? pgrt_wmma::load(q + token_index(row) * S + base_head + channel, 16 - k_half)
                               : Operand{};
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int key_row = nt * 16 + p;
            const Operand ka = pgrt_wmma::load(ksh[key_row] + channel, 16 - k_half);
            score_acc[nt] = pgrt_wmma::mma(ka, qb, score_acc[nt]);
        }
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const Float8 values = pgrt_wmma::contiguous_rows(score_acc[nt], lane);
        const int row = warp * 16 + p;
        const int col = nt * 16 + (lane / 16) * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            scores[row][col + j] = values[j];
    }
    __syncthreads();
    // Softmax per query row: two adjacent threads split the 64 keys.
    const int row = t >> 1;
    const int half = t & 1;
    const int key0 = half * 32;
    const float *bias = table + ((long long)head * 64 + row) * 64 + key0;
    float top = -inf_f();
#pragma unroll
    for (int j = 0; j < 32; ++j)
        top = fmaxf(top, scores[row][key0 + j] * FDAT_ATTN_SCALE + bias[j]);
    top = fmaxf(top, __shfl_xor(top, 1, 32));
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float e = __expf(scores[row][key0 + j] * FDAT_ATTN_SCALE + bias[j] - top);
        scores[row][key0 + j] = e;
        sum += e;
    }
    sum += __shfl_xor(sum, 1, 32);
    const float inv = 1.0f / sum;
#pragma unroll
    for (int j = 0; j < 32; ++j)
        prob[row][key0 + j] = __float2half_rn(scores[row][key0 + j] * inv);
    __syncthreads();
    // Phase 2: output = P V, one warp per 16-query tile, 32 channels.
    Float8 out_acc[2]{};
    for (int kc = 0; kc < 4; ++kc) {
        const int key = kc * 16 + k_half;
        const int qrow = warp * 16 + p;
        const Operand pb =
            pgrt_wmma::load(prob[qrow] + key, 16 - k_half);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int channel_row = nt * 16 + p;
            const Operand va = pgrt_wmma::load(vt[channel_row] + key, 16 - k_half);
            out_acc[nt] = pgrt_wmma::mma(va, pb, out_acc[nt]);
        }
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const Float8 values = pgrt_wmma::contiguous_rows(out_acc[nt], lane);
        const int qrow = warp * 16 + p;
        if (token_valid(qrow)) {
            const int col = nt * 16 + (lane / 16) * 8;
            *reinterpret_cast<uint4 *>(q + token_index(qrow) * S + base_head + col) =
                __builtin_bit_cast(uint4, __builtin_convertvector(values, Half8));
        }
    }
}


extern "C" __global__ void __launch_bounds__(128) fdat_channel_apply(half *out, const half *v, const float *attn, int batch, int heads,
                                              int area) {
    __shared__ half am[32][32];
    const int t = threadIdx.x;
    const int lane = t % 32;
    const int warp = t / 32;
    const int p = lane % 16;
    const int k_half = pgrt_wmma::operand_start(lane);
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    const int S = 32 * heads;
    const float *am_src = attn + ((long long)b * heads + head) * 900;
    for (int idx = t; idx < 32 * 32; idx += 128) {
        const int i = idx >> 5, j = idx & 31;
        half val = __float2half_rn(0.0f);
        if (i < 30 && j < 30)
            val = __float2half_rn(am_src[i * 30 + j]);
        am[i][j] = val;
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
            const Operand aop = pgrt_wmma::load(&am[orow][channel], 16 - k_half);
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

extern "C" __global__ void __launch_bounds__(128) fdat_upsample_gelu(half *out, const half *in, const half *weight, const float *bias,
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
    const int base = blockIdx.y * 16;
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
            const int matrix = phase * 4 + ty * 2 + tx;
            for (int k0 = 0; k0 < slots; k0 += 16) {
                const int k = k0 + k_start;
                const int remaining = slots - k;
                const Operand b =
                    valid && remaining > 0 ? pgrt_wmma::load(in + source * slots + k, remaining) : Operand{};
                const int oc_row = base + p;
                const Operand a = remaining > 0
                                      ? pgrt_wmma::load(weight + ((long long)matrix * slots + oc_row) * slots + k,
                                                        remaining)
                                      : Operand{};
                accum = pgrt_wmma::mma(a, b, accum);
            }
        }
    }
    accum = pgrt_wmma::contiguous_rows(accum, lane);
    if (pixel >= tokens)
        return;
    const int oc = base + lane / 16 * 8;
    if (oc >= slots)
        return;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        accum[j] = gelu_half(accum[j] + bias[oc + j]);
    const int out_h = 2 * h;
    const int out_w = 2 * w;
    const long long out_pixel = ((long long)batch * out_h + 2 * iy + py) * out_w + 2 * ix + px;
    const Half8 values = __builtin_convertvector(accum, Half8);
    *reinterpret_cast<uint4 *>(out + out_pixel * slots + oc) = __builtin_bit_cast(uint4, values);
}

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

#include "../../tiling/kernels.hip"
#include "fp32.hip"
