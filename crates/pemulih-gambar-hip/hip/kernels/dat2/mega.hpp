// Fused 64x192 WMMA linears for the DAT2 half-precision path.
#pragma once
#include "../../common/wmma.hpp"

namespace dat2_mega {

using pgrt_wmma::Float8;
using pgrt_wmma::Half8;
using pgrt_wmma::Operand;

constexpr int M = 64;
constexpr int WARPS = 12;
constexpr int THREADS = WARPS * 32;
constexpr int S = 192;
constexpr int PANEL = 64;
constexpr int IN_HALFS = 6 * M * 32;
constexpr int W_HALFS = 4 * S * 16;
constexpr int TOTAL_HALFS = IN_HALFS + W_HALFS;
constexpr int PANEL_HALFS = S * 16;

__device__ __forceinline__ int panel_index(int row, int chunk) {
    return row * 2 + (chunk ^ ((row >> 2) & 1));
}

__device__ __forceinline__ half &input_half(uint4 *stage, int row, int channel) {
    const int block = channel >> 4;
    const int local = channel & 15;
    const int chunk = local >> 3;
    const int elem = local & 7;
    return reinterpret_cast<half *>(stage + block * M * 2 + panel_index(row, chunk))[elem];
}

__device__ __forceinline__ void input_panel_store(uint4 *stage, int row, int chunk8, uint4 value) {
    const int block = chunk8 >> 1;
    const int chunk = chunk8 & 1;
    stage[block * M * 2 + panel_index(row, chunk)] = value;
}

__device__ __forceinline__ Operand input_operand(const uint4 *stage, int chunk16, int row, int lane) {
    return pgrt_wmma::panel_load(stage + chunk16 * M * 2, row, lane >> 4);
}

__device__ __forceinline__ void load_weight_panel(uint4 *stage, const half *weight, int panel, int tid) {
    const int row = tid >> 1;
    const int chunk = tid & 1;
#pragma unroll
    for (int part = 0; part < 4; ++part) {
        const int col = panel * PANEL + part * 16 + chunk * 8;
        const uint4 value = *reinterpret_cast<const uint4 *>(weight + (long long)row * S + col);
        pgrt_wmma::panel_store(stage + part * S * 2, row, chunk, value);
    }
}

struct Acc4 {
    Float8 v0{}, v1{}, v2{}, v3{};
};

__device__ __forceinline__ void multiply_linear(Acc4 &acc, const uint4 *input, uint4 *weights,
                                                const half *weight, int warp, int lane, int tid) {
    const int warp_row = warp & 3;
    const int warp_col = warp >> 2;
    const int p = lane & 15;
    const int h = lane >> 4;
    const int in_row = warp_row * 16 + p;
#pragma unroll 1
    for (int panel = 0; panel < 3; ++panel) {
        load_weight_panel(weights, weight, panel, tid);
        __syncthreads();
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            const Operand b = input_operand(input, panel * 4 + part, in_row, lane);
            const uint4 *wpanel = weights + part * S * 2;
            const int base = warp_col * 64 + p;
            acc.v0 = pgrt_wmma::mma(pgrt_wmma::panel_load(wpanel, base, h), b, acc.v0);
            acc.v1 = pgrt_wmma::mma(pgrt_wmma::panel_load(wpanel, base + 16, h), b, acc.v1);
            acc.v2 = pgrt_wmma::mma(pgrt_wmma::panel_load(wpanel, base + 32, h), b, acc.v2);
            acc.v3 = pgrt_wmma::mma(pgrt_wmma::panel_load(wpanel, base + 48, h), b, acc.v3);
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void store_qkv_tile(half *dst, const Float8 &tile, const float *bias,
                                               int col, int lane) {
    Float8 values = pgrt_wmma::contiguous_rows(tile, lane);
#pragma unroll
    for (int j = 0; j < 8; ++j)
        values[j] += bias[col + j];
    const Half8 packed = __builtin_convertvector(values, Half8);
    *reinterpret_cast<uint4 *>(dst + col) = __builtin_bit_cast(uint4, packed);
}

__device__ __forceinline__ void store_qkv_part(half *qkv, const Acc4 &acc, const float *bias,
                                               int m0, int tokens, int part, int warp, int lane) {
    const int warp_row = warp & 3;
    const int warp_col = warp >> 2;
    const int p = lane & 15;
    const int h = lane >> 4;
    const int token = m0 + warp_row * 16 + p;
    if (token >= tokens)
        return;
    const long long base = (long long)part * tokens * S + (long long)token * S;
    const int c = warp_col * 64 + h * 8;
    store_qkv_tile(qkv + base, acc.v0, bias, c, lane);
    store_qkv_tile(qkv + base, acc.v1, bias, c + 16, lane);
    store_qkv_tile(qkv + base, acc.v2, bias, c + 32, lane);
    store_qkv_tile(qkv + base, acc.v3, bias, c + 48, lane);
}

__device__ __forceinline__ void store_hidden_tile(half *dst, const Float8 &tile, const float *bias,
                                                  int col, int lane) {
    Float8 values = pgrt_wmma::contiguous_rows(tile, lane);
#pragma unroll
    for (int j = 0; j < 8; ++j)
        values[j] = gelu_half(values[j] + bias[col + j]);
    const Half8 packed = __builtin_convertvector(values, Half8);
    *reinterpret_cast<uint4 *>(dst + col) = __builtin_bit_cast(uint4, packed);
}

__device__ __forceinline__ void store_hidden_gelu(half *hidden, const Acc4 &acc, const float *bias,
                                                  int m0, int tokens, int plane, int warp, int lane) {
    const int warp_row = warp & 3;
    const int warp_col = warp >> 2;
    const int p = lane & 15;
    const int h = lane >> 4;
    const int token = m0 + warp_row * 16 + p;
    if (token >= tokens)
        return;
    const long long base = (long long)(plane ? tokens : 0) * S + (long long)token * S;
    const int c = warp_col * 64 + h * 8;
    store_hidden_tile(hidden + base, acc.v0, bias, c, lane);
    store_hidden_tile(hidden + base, acc.v1, bias, c + 16, lane);
    store_hidden_tile(hidden + base, acc.v2, bias, c + 32, lane);
    store_hidden_tile(hidden + base, acc.v3, bias, c + 48, lane);
}

__device__ __forceinline__ int stage_offset(int row, int col) {
    return row * S + (col ^ ((row & 7) << 3));
}

__device__ __forceinline__ void stage_float_tile(float *stage, const Float8 &tile, const float *bias,
                                                 int row, int col, int lane) {
    const Float8 values = pgrt_wmma::contiguous_rows(tile, lane);
#pragma unroll
    for (int j = 0; j < 8; ++j)
        stage[stage_offset(row, col + j)] = values[j] + bias[col + j];
}

__device__ __forceinline__ void stage_float(float *stage, const Acc4 &acc, const float *bias,
                                            int warp, int lane) {
    const int row = (warp & 3) * 16 + (lane & 15);
    const int c = (warp >> 2) * 64 + (lane >> 4) * 8;
    stage_float_tile(stage, acc.v0, bias, row, c, lane);
    stage_float_tile(stage, acc.v1, bias, row, c + 16, lane);
    stage_float_tile(stage, acc.v2, bias, row, c + 32, lane);
    stage_float_tile(stage, acc.v3, bias, row, c + 48, lane);
}

__device__ __forceinline__ void stage_gelu_tile(half *stage, const Float8 &tile, const float *bias,
                                                int row, int col, int lane) {
    const Float8 values = pgrt_wmma::contiguous_rows(tile, lane);
#pragma unroll
    for (int j = 0; j < 8; ++j)
        stage[stage_offset(row, col + j)] = __float2half_rn(gelu_half(values[j] + bias[col + j]));
}

__device__ __forceinline__ void stage_gelu_half(half *stage, const Acc4 &acc, const float *bias,
                                                int warp, int lane) {
    const int row = (warp & 3) * 16 + (lane & 15);
    const int c = (warp >> 2) * 64 + (lane >> 4) * 8;
    stage_gelu_tile(stage, acc.v0, bias, row, c, lane);
    stage_gelu_tile(stage, acc.v1, bias, row, c + 16, lane);
    stage_gelu_tile(stage, acc.v2, bias, row, c + 32, lane);
    stage_gelu_tile(stage, acc.v3, bias, row, c + 48, lane);
}

__device__ __forceinline__ void stage_gated(uint4 *stage, const half *gated, int m0, int tokens, int tid) {
    for (int idx = tid; idx < M * 24; idx += THREADS) {
        const int row = idx / 24;
        const int chunk8 = idx - row * 24;
        const int token = m0 + row;
        uint4 value = make_uint4(0u, 0u, 0u, 0u);
        if (token < tokens)
            value = *reinterpret_cast<const uint4 *>(gated + (long long)token * S + chunk8 * 8);
        input_panel_store(stage, row, chunk8, value);
    }
}

template <typename R>
__device__ __forceinline__ void ln_qkv_impl(half *qkv, R *x, const half *w, const float *bias,
                                            const half *conv, const float *conv_b, int tokens) {
    constexpr int RES_HALF = sizeof(R) == 2;
    __shared__ __align__(16) half smem[TOTAL_HALFS];
    uint4 *input = reinterpret_cast<uint4 *>(smem);
    uint4 *weights = reinterpret_cast<uint4 *>(smem + IN_HALFS);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m0 = blockIdx.x * M;
    for (int row = warp; row < M; row += WARPS) {
        const int token = m0 + row;
        float v[6] = {};
        if (token < tokens) {
#pragma unroll
            for (int k = 0; k < 6; ++k) {
                const int slot = k * 32 + lane;
                const long long at = (long long)token * S + slot;
                float value = load_res(x, at, RES_HALF);
                if (conv)
                    value += 64.0f * __half2float(conv[at]) + conv_b[slot];
                if (conv)
                    store_res(x, at, value, RES_HALF);
                v[k] = lane < 30 ? value : 0.0f;
            }
        }
        normalize6(v, lane);
#pragma unroll
        for (int k = 0; k < 6; ++k)
            input_half(input, row, k * 32 + lane) = __float2half_rn(v[k]);
    }
    __syncthreads();
#pragma unroll
    for (int part = 0; part < 3; ++part) {
        Acc4 acc;
        multiply_linear(acc, input, weights, w + part * S * S, warp, lane, tid);
        store_qkv_part(qkv, acc, bias + part * S, m0, tokens, part, warp, lane);
    }
}

template <typename R>
__device__ __forceinline__ void fc2_ln_qkv_impl(R *x, const half *gated, const half *w, const float *bias,
                                                half *qkv, const half *qkv_w, const float *qkv_b, int tokens) {
    constexpr int RES_HALF = sizeof(R) == 2;
    constexpr int ROWS_PER_WARP = (M + WARPS - 1) / WARPS;
    __shared__ __align__(16) half smem[TOTAL_HALFS];
    uint4 *input = reinterpret_cast<uint4 *>(smem);
    uint4 *weights = reinterpret_cast<uint4 *>(smem + IN_HALFS);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m0 = blockIdx.x * M;
    stage_gated(input, gated, m0, tokens, tid);
    __syncthreads();

    Acc4 acc;
    multiply_linear(acc, input, weights, w, warp, lane, tid);
    float *stage = reinterpret_cast<float *>(smem);
    stage_float(stage, acc, bias, warp, lane);
    __syncthreads();

    half2 hold[ROWS_PER_WARP][3];
#pragma unroll
    for (int i = 0; i < ROWS_PER_WARP; ++i) {
        const int row = warp + i * WARPS;
        const int token = m0 + row;
        float v[6] = {};
        if (row < M && token < tokens) {
#pragma unroll
            for (int k = 0; k < 6; ++k) {
                const int slot = k * 32 + lane;
                const long long at = (long long)token * S + slot;
                const float value = load_res(x, at, RES_HALF) + stage[stage_offset(row, slot)];
                store_res(x, at, value, RES_HALF);
                v[k] = value;
            }
        }
        normalize6(v, lane);
#pragma unroll
        for (int k = 0; k < 3; ++k)
            hold[i][k] = __floats2half2_rn(v[2 * k], v[2 * k + 1]);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < ROWS_PER_WARP; ++i) {
        const int row = warp + i * WARPS;
        if (row >= M)
            continue;
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const half2 pair = hold[i][k >> 1];
            const half value = (k & 1) ? __high2half(pair) : __low2half(pair);
            input_half(input, row, k * 32 + lane) = value;
        }
    }
    __syncthreads();

#pragma unroll
    for (int part = 0; part < 3; ++part) {
        Acc4 qacc;
        multiply_linear(qacc, input, weights, qkv_w + part * S * S, warp, lane, tid);
        store_qkv_part(qkv, qacc, qkv_b + part * S, m0, tokens, part, warp, lane);
    }
}

template <typename R, bool Spatial>
__device__ __forceinline__ void proj_fc1_impl(R *x, const R *x_in, const half *att, const half *cv,
                                              const float *cmap, const float *si_w1, const float *si_b1,
                                              const float *si_w2, const float *si_b2, const half *proj_w,
                                              const float *proj_b, half *hidden, const half *fc1_w,
                                              const float *fc1_b, const float *gamma, const float *beta,
                                              int tokens, int area) {
    constexpr int RES_HALF = sizeof(R) == 2;
    constexpr int ROWS_PER_WARP = (M + WARPS - 1) / WARPS;
    __shared__ __align__(16) half smem[TOTAL_HALFS];
    uint4 *input = reinterpret_cast<uint4 *>(smem);
    uint4 *weights = reinterpret_cast<uint4 *>(smem + IN_HALFS);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m0 = blockIdx.x * M;

    for (int row = warp; row < M; row += WARPS) {
        const int token = m0 + row;
        const bool valid = token < tokens;
        const bool real = lane < 30;
        float a[6] = {}, c[6] = {}, hsum[11] = {};
        if (valid) {
#pragma unroll
            for (int k = 0; k < 6; ++k) {
                const int slot = k * 32 + lane;
                const long long at = (long long)token * S + slot;
                if (real) {
                    a[k] = __half2float(att[at]);
                    c[k] = __half2float(cv[at]);
                }
            }
            if (real) {
#pragma unroll
                for (int h = 0; h < 11; ++h) {
#pragma unroll
                    for (int k = 0; k < 6; ++k) {
                        const int slot = k * 32 + lane;
                        hsum[h] += (Spatial ? a[k] : c[k]) * si_w1[h * S + slot];
                    }
                }
            }
        }
        float gate = si_b2[0];
#pragma unroll
        for (int h = 0; h < 11; ++h)
            gate += gelu_half(warp_sum(hsum[h]) + si_b1[h]) * si_w2[h];
        const float sp = sigmoid(gate);
        const float *cm = cmap + (long long)(token / area) * S;
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int slot = k * 32 + lane;
            float result = 0.0f;
            if (valid && real) {
                const float ch = cm[slot];
                result = Spatial ? a[k] * ch + c[k] * sp : a[k] * sp + c[k] * ch;
            }
            input_half(input, row, slot) = __float2half_rn(result);
        }
    }
    __syncthreads();

    Acc4 acc;
    multiply_linear(acc, input, weights, proj_w, warp, lane, tid);
    float *stage = reinterpret_cast<float *>(smem);
    stage_float(stage, acc, proj_b, warp, lane);
    __syncthreads();

    half2 hold[ROWS_PER_WARP][3];
#pragma unroll
    for (int i = 0; i < ROWS_PER_WARP; ++i) {
        const int row = warp + i * WARPS;
        const int token = m0 + row;
        float v[6] = {};
        if (row < M && token < tokens) {
#pragma unroll
            for (int k = 0; k < 6; ++k) {
                const int slot = k * 32 + lane;
                const long long at = (long long)token * S + slot;
                const float value = load_res(x_in, at, RES_HALF) + stage[stage_offset(row, slot)];
                store_res(x, at, value, RES_HALF);
                v[k] = value;
            }
        }
        normalize6(v, lane);
#pragma unroll
        for (int k = 0; k < 3; ++k)
            hold[i][k] = __floats2half2_rn(v[2 * k], v[2 * k + 1]);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < ROWS_PER_WARP; ++i) {
        const int row = warp + i * WARPS;
        if (row >= M)
            continue;
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const half2 pair = hold[i][k >> 1];
            const half value = (k & 1) ? __high2half(pair) : __low2half(pair);
            input_half(input, row, k * 32 + lane) = value;
        }
    }
    __syncthreads();

    Acc4 fc1;
    multiply_linear(fc1, input, weights, fc1_w, warp, lane, tid);
    store_hidden_gelu(hidden, fc1, fc1_b, m0, tokens, 0, warp, lane);

    Acc4 x2;
    multiply_linear(x2, input, weights, fc1_w + S * S, warp, lane, tid);
    half *out_stage = reinterpret_cast<half *>(smem);
    stage_gelu_half(out_stage, x2, fc1_b + S, warp, lane);
    __syncthreads();
    for (int row = warp; row < M; row += WARPS) {
        const int token = m0 + row;
        float v[6] = {};
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int slot = k * 32 + lane;
            v[k] = lane < 30 ? __half2float(out_stage[stage_offset(row, slot)]) : 0.0f;
        }
        normalize6(v, lane);
        if (token < tokens) {
#pragma unroll
            for (int k = 0; k < 6; ++k) {
                const int slot = k * 32 + lane;
                const float value = lane < 30 ? v[k] * gamma[slot] + beta[slot] : 0.0f;
                hidden[(long long)(tokens + token) * S + slot] = __float2half_rn(value);
            }
        }
    }
}

} // namespace dat2_mega

extern "C" __global__ void __launch_bounds__(dat2_mega::THREADS) dat2_ln_qkv_mixed(
    half *qkv, float *x, const half *w, const float *bias, const half *conv, const float *conv_b, int tokens) {
    dat2_mega::ln_qkv_impl<float>(qkv, x, w, bias, conv, conv_b, tokens);
}

extern "C" __global__ void __launch_bounds__(dat2_mega::THREADS) dat2_ln_qkv_fp16(
    half *qkv, half *x, const half *w, const float *bias, const half *conv, const float *conv_b, int tokens) {
    dat2_mega::ln_qkv_impl<half>(qkv, x, w, bias, conv, conv_b, tokens);
}

extern "C" __global__ void __launch_bounds__(dat2_mega::THREADS) dat2_fc2_ln_qkv_mixed(
    float *x, const half *gated, const half *w, const float *bias, half *qkv, const half *qkv_w,
    const float *qkv_b, int tokens) {
    dat2_mega::fc2_ln_qkv_impl<float>(x, gated, w, bias, qkv, qkv_w, qkv_b, tokens);
}

extern "C" __global__ void __launch_bounds__(dat2_mega::THREADS) dat2_fc2_ln_qkv_fp16(
    half *x, const half *gated, const half *w, const float *bias, half *qkv, const half *qkv_w,
    const float *qkv_b, int tokens) {
    dat2_mega::fc2_ln_qkv_impl<half>(x, gated, w, bias, qkv, qkv_w, qkv_b, tokens);
}

extern "C" __global__ void __launch_bounds__(dat2_mega::THREADS) dat2_proj_fc1_mixed_spatial(
    float *x, const float *x_in, const half *att, const half *cv, const float *cmap, const float *si_w1,
    const float *si_b1, const float *si_w2, const float *si_b2, const half *proj_w, const float *proj_b,
    half *hidden, const half *fc1_w, const float *fc1_b, const float *gamma, const float *beta,
    int tokens, int area) {
    dat2_mega::proj_fc1_impl<float, true>(x, x_in, att, cv, cmap, si_w1, si_b1, si_w2, si_b2, proj_w,
                                          proj_b, hidden, fc1_w, fc1_b, gamma, beta, tokens, area);
}

extern "C" __global__ void __launch_bounds__(dat2_mega::THREADS) dat2_proj_fc1_mixed_channel(
    float *x, const float *x_in, const half *att, const half *cv, const float *cmap, const float *si_w1,
    const float *si_b1, const float *si_w2, const float *si_b2, const half *proj_w, const float *proj_b,
    half *hidden, const half *fc1_w, const float *fc1_b, const float *gamma, const float *beta,
    int tokens, int area) {
    dat2_mega::proj_fc1_impl<float, false>(x, x_in, att, cv, cmap, si_w1, si_b1, si_w2, si_b2, proj_w,
                                           proj_b, hidden, fc1_w, fc1_b, gamma, beta, tokens, area);
}

extern "C" __global__ void __launch_bounds__(dat2_mega::THREADS) dat2_proj_fc1_fp16_spatial(
    half *x, const half *x_in, const half *att, const half *cv, const float *cmap, const float *si_w1,
    const float *si_b1, const float *si_w2, const float *si_b2, const half *proj_w, const float *proj_b,
    half *hidden, const half *fc1_w, const float *fc1_b, const float *gamma, const float *beta,
    int tokens, int area) {
    dat2_mega::proj_fc1_impl<half, true>(x, x_in, att, cv, cmap, si_w1, si_b1, si_w2, si_b2, proj_w,
                                         proj_b, hidden, fc1_w, fc1_b, gamma, beta, tokens, area);
}

extern "C" __global__ void __launch_bounds__(dat2_mega::THREADS) dat2_proj_fc1_fp16_channel(
    half *x, const half *x_in, const half *att, const half *cv, const float *cmap, const float *si_w1,
    const float *si_b1, const float *si_w2, const float *si_b2, const half *proj_w, const float *proj_b,
    half *hidden, const half *fc1_w, const float *fc1_b, const float *gamma, const float *beta,
    int tokens, int area) {
    dat2_mega::proj_fc1_impl<half, false>(x, x_in, att, cv, cmap, si_w1, si_b1, si_w2, si_b2, proj_w,
                                          proj_b, hidden, fc1_w, fc1_b, gamma, beta, tokens, area);
}
