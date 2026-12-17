// Fused WMMA linears for the FDAT half-precision path.
#pragma once
#include "../../common/wmma.hpp"

namespace fdat_mega {

using pgrt_wmma::Float8;
using pgrt_wmma::Half8;
using pgrt_wmma::Operand;

constexpr int M = 64;

template <int H>
struct Shape {
    static constexpr int S = 32 * H;
    static constexpr int COL_GROUPS = S / 64;
    static constexpr int WARPS = 4 * COL_GROUPS;
    static constexpr int THREADS = WARPS * 32;
    static constexpr int IN_HALFS = M * S;
    static constexpr int W_HALFS = 4 * S * 16;
    static constexpr int TOTAL_HALFS = IN_HALFS + W_HALFS;
    static constexpr int ROWS_PER_WARP = (M + WARPS - 1) / WARPS;
    static constexpr int CHUNKS8 = S / 8;
};

struct Acc4 {
    Float8 v0{}, v1{}, v2{}, v3{};
};

__device__ __forceinline__ Float8 load_float8(const float *p) {
    const float4 lo = *reinterpret_cast<const float4 *>(p);
    const float4 hi = *reinterpret_cast<const float4 *>(p + 4);
    Float8 v;
    v[0] = lo.x;
    v[1] = lo.y;
    v[2] = lo.z;
    v[3] = lo.w;
    v[4] = hi.x;
    v[5] = hi.y;
    v[6] = hi.z;
    v[7] = hi.w;
    return v;
}

__device__ __forceinline__ Float8 load_r_tile(const void *p, long long at, int fp16) {
    Float8 v;
    if (fp16) {
        const Half8 raw = __builtin_bit_cast(Half8, *reinterpret_cast<const uint4 *>(
                                                        static_cast<const half *>(p) + at));
        v = __builtin_convertvector(raw, Float8);
    } else {
        const float4 lo = *reinterpret_cast<const float4 *>(static_cast<const float *>(p) + at);
        const float4 hi = *reinterpret_cast<const float4 *>(static_cast<const float *>(p) + at + 4);
        v[0] = lo.x;
        v[1] = lo.y;
        v[2] = lo.z;
        v[3] = lo.w;
        v[4] = hi.x;
        v[5] = hi.y;
        v[6] = hi.z;
        v[7] = hi.w;
    }
    return v;
}

__device__ __forceinline__ void store_r_tile(void *p, long long at, const Float8 &v, int fp16) {
    if (fp16) {
        const Half8 packed = __builtin_convertvector(v, Half8);
        *reinterpret_cast<uint4 *>(static_cast<half *>(p) + at) = __builtin_bit_cast(uint4, packed);
    } else {
        *reinterpret_cast<float4 *>(static_cast<float *>(p) + at) = make_float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<float4 *>(static_cast<float *>(p) + at + 4) =
            make_float4(v[4], v[5], v[6], v[7]);
    }
}

__device__ __forceinline__ Float8 load_half8(const half *p, long long at) {
    return __builtin_convertvector(
        __builtin_bit_cast(Half8, *reinterpret_cast<const uint4 *>(p + at)), Float8);
}

__device__ __forceinline__ int panel_index(int row, int chunk) {
    return row * 2 + (chunk ^ ((row >> 2) & 1));
}

template <int H>
__device__ __forceinline__ half &input_half(uint4 *stage, int row, int channel) {
    constexpr int S = Shape<H>::S;
    (void)S;
    const int block = channel >> 4;
    const int local = channel & 15;
    const int chunk = local >> 3;
    const int elem = local & 7;
    return reinterpret_cast<half *>(stage + block * M * 2 + panel_index(row, chunk))[elem];
}

template <int H>
__device__ __forceinline__ void input_panel_store(uint4 *stage, int row, int chunk8, uint4 value) {
    const int block = chunk8 >> 1;
    const int chunk = chunk8 & 1;
    stage[block * M * 2 + panel_index(row, chunk)] = value;
}

template <int H>
__device__ __forceinline__ Operand input_operand(const uint4 *stage, int chunk16, int row, int lane) {
    (void)H;
    return pgrt_wmma::panel_load(stage + chunk16 * M * 2, row, lane >> 4);
}

// One 8x8 window of tokens (rows 0..63) for the fused window kernels.
struct Window {
    int h, w, batch, y0, x0;

    __device__ __forceinline__ bool valid(int row) const {
        return y0 + (row >> 3) < h && x0 + (row & 7) < w;
    }
    __device__ __forceinline__ long long token(int row) const {
        return ((long long)batch * h + y0 + (row >> 3)) * w + x0 + (row & 7);
    }
};

__device__ __forceinline__ Window window_at(int h, int w) {
    const int columns = (w + 7) / 8;
    return Window{h, w, int(blockIdx.y), int(blockIdx.x / columns) * 8, int(blockIdx.x % columns) * 8};
}

// Operand of a [64][64] row-major K tile. Unlike the panel layout, rows are contiguous.
template <int H>
__device__ __forceinline__ Operand input_operand_window(const half *stage, int chunk16, int row, int lane) {
    const half *at = stage + row * 64 + chunk16 * 16;
#if defined(__GFX11__)
    const Half8 lo = pgrt_wmma::load_vector(at);
    const Half8 hi = pgrt_wmma::load_vector(at + 8);
    Operand values;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        values[i] = lo[i];
        values[8 + i] = hi[i];
    }
    return values;
#else
    (void)lane;
    return pgrt_wmma::load_vector(at + (lane >> 4) * 8);
#endif
}

template <int H>
__device__ __forceinline__ void load_weight_panel(uint4 *stage, const half *weight, int panel, int tid) {
    constexpr int S = Shape<H>::S;
    const int row = tid >> 1;
    const int chunk = tid & 1;
#pragma unroll
    for (int part = 0; part < 4; ++part) {
        const int col = panel * 64 + part * 16 + chunk * 8;
        const uint4 value = *reinterpret_cast<const uint4 *>(weight + (long long)row * S + col);
        pgrt_wmma::panel_store(stage + part * S * 2, row, chunk, value);
    }
}

template <int H>
__device__ __forceinline__ void multiply_s(Acc4 &acc, const uint4 *input, uint4 *weights,
                                           const half *weight, int warp, int lane, int tid) {
    constexpr int S = Shape<H>::S;
    constexpr int PANELS = S / 64;
    const int warp_row = warp & 3;
    const int warp_col = warp >> 2;
    const int p = lane & 15;
    const int h = lane >> 4;
    const int in_row = warp_row * 16 + p;
#pragma unroll 1
    for (int panel = 0; panel < PANELS; ++panel) {
        load_weight_panel<H>(weights, weight, panel, tid);
        __syncthreads();
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            const Operand b = input_operand<H>(input, panel * 4 + part, in_row, lane);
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

template <int H>
__device__ __forceinline__ void store_plain_tile(half *dst, const Float8 &tile, int col, int lane) {
    const Float8 values = pgrt_wmma::contiguous_rows(tile, lane);
    const Half8 packed = __builtin_convertvector(values, Half8);
    *reinterpret_cast<uint4 *>(dst + col) = __builtin_bit_cast(uint4, packed);
}

template <int H>
__device__ __forceinline__ void store_plain(half *out, const Acc4 &acc, int m0, int tokens,
                                            int warp, int lane) {
    constexpr int S = Shape<H>::S;
    const int token = m0 + (warp & 3) * 16 + (lane & 15);
    if (token >= tokens)
        return;
    const int c = (warp >> 2) * 64 + (lane >> 4) * 8;
    half *dst = out + (long long)token * S;
    store_plain_tile<H>(dst, acc.v0, c, lane);
    store_plain_tile<H>(dst, acc.v1, c + 16, lane);
    store_plain_tile<H>(dst, acc.v2, c + 32, lane);
    store_plain_tile<H>(dst, acc.v3, c + 48, lane);
}

template <int H>
__device__ __forceinline__ void store_plain_window(half *out, const Acc4 &acc, const Window &win,
                                                   int warp, int lane) {
    constexpr int S = Shape<H>::S;
    const int row = (warp & 3) * 16 + (lane & 15);
    if (!win.valid(row))
        return;
    const long long token = win.token(row);
    const int c = (warp >> 2) * 64 + (lane >> 4) * 8;
    half *dst = out + token * S;
    store_plain_tile<H>(dst, acc.v0, c, lane);
    store_plain_tile<H>(dst, acc.v1, c + 16, lane);
    store_plain_tile<H>(dst, acc.v2, c + 32, lane);
    store_plain_tile<H>(dst, acc.v3, c + 48, lane);
}

template <int H>
__device__ __forceinline__ void store_gelu_tile(half *dst, const Float8 &tile, int col, int lane) {
    Float8 values = pgrt_wmma::contiguous_rows(tile, lane);
#pragma unroll
    for (int j = 0; j < 8; ++j)
        values[j] = gelu_half(values[j]);
    const Half8 packed = __builtin_convertvector(values, Half8);
    *reinterpret_cast<uint4 *>(dst + col) = __builtin_bit_cast(uint4, packed);
}

template <int H>
__device__ __forceinline__ void store_gelu(half *out, const Acc4 &acc, int m0, int tokens,
                                           int col_base, int warp, int lane) {
    constexpr int S = Shape<H>::S;
    const int token = m0 + (warp & 3) * 16 + (lane & 15);
    if (token >= tokens)
        return;
    const int c = col_base + (warp >> 2) * 64 + (lane >> 4) * 8;
    half *dst = out + (long long)token * (2 * S);
    store_gelu_tile<H>(dst, acc.v0, c, lane);
    store_gelu_tile<H>(dst, acc.v1, c + 16, lane);
    store_gelu_tile<H>(dst, acc.v2, c + 32, lane);
    store_gelu_tile<H>(dst, acc.v3, c + 48, lane);
}

template <int H>
__device__ __forceinline__ int stage_offset(int row, int col) {
    constexpr int S = Shape<H>::S;
    return row * S + (col ^ ((row & 7) << 3));
}

template <int H>
__device__ __forceinline__ void stage_float_tile(float *stage, const Float8 &tile, const float *bias,
                                                 int row, int col, int lane) {
    const Float8 values = pgrt_wmma::contiguous_rows(tile, lane);
#pragma unroll
    for (int j = 0; j < 8; ++j)
        stage[stage_offset<H>(row, col + j)] = values[j] + (bias ? bias[col + j] : 0.0f);
}

template <int H>
__device__ __forceinline__ void stage_float(float *stage, const Acc4 &acc, const float *bias,
                                            int warp, int lane) {
    const int row = (warp & 3) * 16 + (lane & 15);
    const int c = (warp >> 2) * 64 + (lane >> 4) * 8;
    stage_float_tile<H>(stage, acc.v0, bias, row, c, lane);
    stage_float_tile<H>(stage, acc.v1, bias, row, c + 16, lane);
    stage_float_tile<H>(stage, acc.v2, bias, row, c + 32, lane);
    stage_float_tile<H>(stage, acc.v3, bias, row, c + 48, lane);
}

template <int H>
__device__ __forceinline__ void stage_global_input(uint4 *input, const half *src, int m0,
                                                   int tokens, int channels, int tid) {
    constexpr int THREADS = Shape<H>::THREADS;
    const int chunks8 = channels / 8;
    for (int idx = tid; idx < M * chunks8; idx += THREADS) {
        const int row = idx / chunks8;
        const int chunk8 = idx - row * chunks8;
        const int token = m0 + row;
        uint4 value = make_uint4(0u, 0u, 0u, 0u);
        if (token < tokens)
            value = *reinterpret_cast<const uint4 *>(src + (long long)token * channels + chunk8 * 8);
        input_panel_store<H>(input, row, chunk8, value);
    }
}

template <int H>
__device__ __forceinline__ void layernorm_values(float (&v)[H], int lane, const float *gamma,
                                                 const float *beta, half2 (&hold)[H / 2]) {
    constexpr float scale = 1.0f / (30.0f * H);
    const bool real = lane < 30;
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < H; ++k)
        sum += real ? v[k] : 0.0f;
    const float mean = warp_sum(sum) * scale;
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < H; ++k) {
        v[k] = real ? v[k] - mean : 0.0f;
        sq += v[k] * v[k];
    }
    const float inv = rsqrtf(warp_sum(sq) * scale + 1e-5f);
#pragma unroll
    for (int c = 0; c < H / 2; ++c) {
        const int k0 = 2 * c;
        const int k1 = k0 + 1;
        const int s0 = k0 * 32 + lane;
        const int s1 = k1 * 32 + lane;
        const float n0 = real ? v[k0] * inv * gamma[s0] + beta[s0] : 0.0f;
        const float n1 = real ? v[k1] * inv * gamma[s1] + beta[s1] : 0.0f;
        hold[c] = __floats2half2_rn(n0, n1);
    }
}

template <int H>
__device__ __forceinline__ void write_hold(uint4 *input, int row, int lane,
                                           const half2 (&hold)[H / 2]) {
#pragma unroll
    for (int k = 0; k < H; ++k) {
        const half value = (k & 1) ? __high2half(hold[k >> 1]) : __low2half(hold[k >> 1]);
        input_half<H>(input, row, k * 32 + lane) = value;
    }
}

template <int H>
__device__ __forceinline__ void write_norm_hold(half *norm, int token, int lane,
                                                const half2 (&hold)[H / 2]) {
    constexpr int S = Shape<H>::S;
    half *dst = norm + (long long)token * S;
#pragma unroll
    for (int k = 0; k < H; ++k) {
        const half value = (k & 1) ? __high2half(hold[k >> 1]) : __low2half(hold[k >> 1]);
        dst[k * 32 + lane] = value;
    }
}

template <int H>
__device__ __forceinline__ void ln_qkv_impl(void *x, const half *conv, half *norm, half *q,
                                            half *k, half *v, const half *weight, const float *gamma,
                                            const float *beta, int tokens, int fp16) {
    constexpr int S = Shape<H>::S;
    constexpr int WARPS = Shape<H>::WARPS;
    constexpr int ROWS = Shape<H>::ROWS_PER_WARP;
    __shared__ __align__(16) half smem[Shape<H>::TOTAL_HALFS];
    uint4 *input = reinterpret_cast<uint4 *>(smem);
    uint4 *weights = reinterpret_cast<uint4 *>(smem + Shape<H>::IN_HALFS);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m0 = blockIdx.x * M;
    half2 hold[ROWS][H / 2];
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
        const int row = warp + i * WARPS;
        const int token = m0 + row;
        float vals[H] = {};
        if (row < M && token < tokens) {
#pragma unroll
            for (int c = 0; c < H; ++c) {
                const int slot = c * 32 + lane;
                const long long at = (long long)token * S + slot;
                float value = load_r(x, at, fp16);
                if (conv) {
                    value += __half2float(conv[at]);
                    store_r(x, at, value, fp16);
                }
                vals[c] = lane < 30 ? value : 0.0f;
            }
            layernorm_values<H>(vals, lane, gamma, beta, hold[i]);
        } else {
#pragma unroll
            for (int c = 0; c < H / 2; ++c)
                hold[i][c] = __halves2half2(__float2half_rn(0.0f), __float2half_rn(0.0f));
        }
    }
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
        const int row = warp + i * WARPS;
        const int token = m0 + row;
        if (row < M && token < tokens)
            write_norm_hold<H>(norm, token, lane, hold[i]);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
        const int row = warp + i * WARPS;
        if (row < M)
            write_hold<H>(input, row, lane, hold[i]);
    }
    __syncthreads();
    half *outputs[3] = {q, k, v};
#pragma unroll
    for (int part = 0; part < 3; ++part) {
        Acc4 acc;
        multiply_s<H>(acc, input, weights, weight + part * S * S, warp, lane, tid);
        store_plain<H>(outputs[part], acc, m0, tokens, warp, lane);
    }
}

template <int H, bool Spatial>
__device__ __forceinline__ void proj_fc1_impl(void *x, const void *x_in, const half *values,
                                              const half *side, const float *cmap, const float *gate,
                                              const half *proj_w, const float *proj_b, const float *gamma,
                                              const float *beta, half *hidden, const half *fc1_w,
                                              int tokens, int area, int fp16) {
    constexpr int S = Shape<H>::S;
    constexpr int COLS = Shape<H>::COL_GROUPS;
    __shared__ __align__(16) half smem[Shape<H>::TOTAL_HALFS];
    uint4 *input = reinterpret_cast<uint4 *>(smem);
    uint4 *weights = reinterpret_cast<uint4 *>(smem + Shape<H>::IN_HALFS);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m0 = blockIdx.x * M;
    stage_global_input<H>(input, values, m0, tokens, S, tid);
    __syncthreads();

    Acc4 acc;
    multiply_s<H>(acc, input, weights, proj_w, warp, lane, tid);
    float *stats = reinterpret_cast<float *>(weights);
    const int warp_row = warp & 3;
    const int warp_col = warp >> 2;
    const int p = lane & 15;
    const int h = lane >> 4;
    const int lane_row = warp_row * 16 + p;
    const int token = m0 + lane_row;
    const bool token_valid = token < tokens;
    Float8 vals[4] = {acc.v0, acc.v1, acc.v2, acc.v3};
    float gate_map = 0.0f;
    if constexpr (!Spatial) {
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int base_slot = warp_col * 64 + i * 16 + h * 8;
            const Float8 bias = load_float8(proj_b + base_slot);
            const Float8 gatev = load_float8(gate + base_slot);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float pv = vals[i][j] + bias[j];
                vals[i][j] = pv;
                dot += pv * gatev[j];
            }
        }
        dot += __shfl_xor(dot, 16, 32);
        if (h == 0)
            stats[lane_row * COLS + warp_col] = dot;
        __syncthreads();
        float total = 0.0f;
#pragma unroll
        for (int c = 0; c < COLS; ++c)
            total += stats[lane_row * COLS + c];
        gate_map = sigmoid(total);
    }

    const int batch = token / area;
    const float *cm = cmap + (long long)batch * S;
    float partial_sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int base_slot = warp_col * 64 + i * 16 + h * 8;
        const long long at = (long long)token * S + base_slot;
        Float8 outv{};
        if (token_valid) {
            const Float8 residual = load_r_tile(x_in, at, fp16);
            const Float8 cv = load_half8(side, at);
            if constexpr (Spatial) {
                const Float8 bias = load_float8(proj_b + base_slot);
                const Float8 cmv = load_float8(cm + base_slot);
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    outv[j] = residual[j] + (vals[i][j] + bias[j]) * cmv[j] + cv[j];
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    outv[j] = residual[j] + vals[i][j] + cv[j] * gate_map;
            }
            store_r_tile(x, at, outv, fp16);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int slot = base_slot + j;
            const bool valid = (slot & 31) < 30;
            vals[i][j] = valid ? outv[j] : 0.0f;
            partial_sum += vals[i][j];
        }
    }
    partial_sum += __shfl_xor(partial_sum, 16, 32);
    const int sum_base = M * COLS;
    if (h == 0)
        stats[sum_base + lane_row * COLS + warp_col] = partial_sum;
    __syncthreads();
    const float scale = 1.0f / (30.0f * float(H));
    float mean = 0.0f;
#pragma unroll
    for (int c = 0; c < COLS; ++c)
        mean += stats[sum_base + lane_row * COLS + c];
    mean *= scale;
    float partial_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int base_slot = warp_col * 64 + i * 16 + h * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int slot = base_slot + j;
            if ((slot & 31) < 30) {
                vals[i][j] -= mean;
                partial_sq += vals[i][j] * vals[i][j];
            }
        }
    }
    partial_sq += __shfl_xor(partial_sq, 16, 32);
    const int sq_base = 2 * M * COLS;
    if (h == 0)
        stats[sq_base + lane_row * COLS + warp_col] = partial_sq;
    __syncthreads();
    float sq = 0.0f;
#pragma unroll
    for (int c = 0; c < COLS; ++c)
        sq += stats[sq_base + lane_row * COLS + c];
    const float inv = token_valid ? rsqrtf(sq * scale + 1e-5f) : 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int base_slot = warp_col * 64 + i * 16 + h * 8;
        const Float8 gv = load_float8(gamma + base_slot);
        const Float8 bv = load_float8(beta + base_slot);
        Float8 outv{};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int slot = base_slot + j;
            outv[j] = token_valid && (slot & 31) < 30 ? vals[i][j] * inv * gv[j] + bv[j] : 0.0f;
        }
        const Half8 packed = __builtin_convertvector(outv, Half8);
        input_panel_store<H>(input, lane_row, warp_col * 8 + i * 2 + h,
                             __builtin_bit_cast(uint4, packed));
    }
    __syncthreads();

#pragma unroll
    for (int part = 0; part < 2; ++part) {
        Acc4 fc1;
        multiply_s<H>(fc1, input, weights, fc1_w + part * S * S, warp, lane, tid);
        store_gelu<H>(hidden, fc1, m0, tokens, part * S, warp, lane);
    }
}

template <int H>
__device__ __forceinline__ void depthwise_group_window(half *dw, uint4 *halo, const half *hidden,
                                                       const float *smix, const Window &win, int group, int tid,
                                                       int warp, int lane) {
    constexpr int S = Shape<H>::S;
    constexpr int WARPS = Shape<H>::WARPS;
    constexpr int THREADS = Shape<H>::THREADS;
    constexpr int GROUPS_PER_HALF = H / 2;
    const int hidden_part = group / GROUPS_PER_HALF;
    const int local_base = group % GROUPS_PER_HALF * 64;
    const int channel_base = group * 64;
    for (int idx = tid; idx < 800; idx += THREADS) {
        const int pixel = idx >> 3;
        const int chunk = idx & 7;
        const int y = win.y0 + pixel / 10 - 1;
        const int x = win.x0 + pixel % 10 - 1;
        uint4 value{};
        if (y >= 0 && y < win.h && x >= 0 && x < win.w) {
            const long long token = ((long long)win.batch * win.h + y) * win.w + x;
            value = *reinterpret_cast<const uint4 *>(hidden + token * (2 * S) + channel_base + chunk * 8);
        }
        halo[idx] = value;
    }
    __syncthreads();
    float2 taps[9];
#pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
        const float *at = smix + (long long)(hidden_part * 9 + tap) * S + local_base + lane * 2;
        taps[tap] = make_float2(at[0], at[1]);
    }
    const half *scratch = reinterpret_cast<const half *>(halo) + lane * 2;
#pragma unroll 1
    for (int row = warp; row < M; row += WARPS) {
        const half *corner = scratch + ((row >> 3) * 10 + (row & 7)) * 64;
        float2 sum = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int tap = 0; tap < 9; ++tap) {
            const half2 raw = *reinterpret_cast<const half2 *>(corner + (tap / 3 * 10 + tap % 3) * 64);
            const float2 value = __half22float2(raw);
            sum.x += value.x * taps[tap].x;
            sum.y += value.y * taps[tap].y;
        }
        *reinterpret_cast<half2 *>(dw + row * 64 + lane * 2) = __floats2half2_rn(sum.x, sum.y);
    }
    __syncthreads();
}

// Depthwise of the two hidden planes followed by fc2, all from a window's hidden pixels.
template <int H>
__device__ __forceinline__ void fc2_depthwise_multiply(half *smem, Acc4 &acc, const half *hidden,
                                                      const float *smix, const half *w0, const half *w1,
                                                      const Window &win) {
    constexpr int S = Shape<H>::S;
    constexpr int GROUPS = 2 * S / 64;
    half *dw = smem;
    uint4 *halo = reinterpret_cast<uint4 *>(smem + M * 64);
    uint4 *weights = reinterpret_cast<uint4 *>(smem + M * 64 + 100 * 64);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = lane >> 4;
    const int row = tid >> 1;
    const int chunk = tid & 1;
    const int in_row = (warp & 3) * 16 + (lane & 15);
#pragma unroll 1
    for (int group = 0; group < GROUPS; ++group) {
        depthwise_group_window<H>(dw, halo, hidden, smix, win, group, tid, warp, lane);
        const int hidden_part = group / (H / 2);
        const int local_base = group % (H / 2) * 64;
        const half *weight = hidden_part == 0 ? w0 : w1;
#pragma unroll 1
        for (int panel = 0; panel < 2; ++panel) {
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                const int col = local_base + panel * 32 + part * 16 + chunk * 8;
                const uint4 value = *reinterpret_cast<const uint4 *>(weight + (long long)row * S + col);
                pgrt_wmma::panel_store(weights + part * S * 2, row, chunk, value);
            }
            __syncthreads();
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                const Operand b = input_operand_window<H>(dw, panel * 2 + part, in_row, lane);
                const uint4 *wpanel = weights + part * S * 2;
                const int base = (warp >> 2) * 64 + (lane & 15);
                acc.v0 = pgrt_wmma::mma(pgrt_wmma::panel_load(wpanel, base, h), b, acc.v0);
                acc.v1 = pgrt_wmma::mma(pgrt_wmma::panel_load(wpanel, base + 16, h), b, acc.v1);
                acc.v2 = pgrt_wmma::mma(pgrt_wmma::panel_load(wpanel, base + 32, h), b, acc.v2);
                acc.v3 = pgrt_wmma::mma(pgrt_wmma::panel_load(wpanel, base + 48, h), b, acc.v3);
            }
            __syncthreads();
        }
    }
}

template <int H>
__device__ __forceinline__ void fc2_qkv_impl(void *x, const half *hidden, const float *smix,
                                             const half *w0, const half *w1, const float *gamma,
                                             const float *beta, half *norm, const half *qkv_w, half *q,
                                             half *k, half *v, int h, int w, int fp16) {
    constexpr int S = Shape<H>::S;
    constexpr int THREADS = Shape<H>::THREADS;
    __shared__ __align__(16) half smem[Shape<H>::TOTAL_HALFS];
    uint4 *input = reinterpret_cast<uint4 *>(smem);
    uint4 *weights = reinterpret_cast<uint4 *>(smem + Shape<H>::IN_HALFS);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const Window win = window_at(h, w);
    Acc4 acc{};
    fc2_depthwise_multiply<H>(smem, acc, hidden, smix, w0, w1, win);
    constexpr int COLS = Shape<H>::COL_GROUPS;
    float *stats = reinterpret_cast<float *>(smem + Shape<H>::IN_HALFS);
    const int warp_row = warp & 3;
    const int warp_col = warp >> 2;
    const int p = lane & 15;
    const int hpart = lane >> 4;
    const int lane_row = warp_row * 16 + p;
    const bool token_valid = win.valid(lane_row);
    const long long token = token_valid ? win.token(lane_row) : 0;
    Float8 vals[4] = {acc.v0, acc.v1, acc.v2, acc.v3};
    float partial_sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int base_slot = warp_col * 64 + i * 16 + hpart * 8;
        const long long at = token * S + base_slot;
        Float8 outv{};
        if (token_valid) {
            const Float8 residual = load_r_tile(x, at, fp16);
#pragma unroll
            for (int j = 0; j < 8; ++j)
                outv[j] = residual[j] + vals[i][j];
            store_r_tile(x, at, outv, fp16);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int slot = base_slot + j;
            const bool valid = (slot & 31) < 30;
            vals[i][j] = valid ? outv[j] : 0.0f;
            partial_sum += vals[i][j];
        }
    }
    partial_sum += __shfl_xor(partial_sum, 16, 32);
    if (hpart == 0)
        stats[lane_row * COLS + warp_col] = partial_sum;
    __syncthreads();
    const float scale = 1.0f / (30.0f * float(H));
    float mean = 0.0f;
#pragma unroll
    for (int c = 0; c < COLS; ++c)
        mean += stats[lane_row * COLS + c];
    mean *= scale;
    float partial_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int base_slot = warp_col * 64 + i * 16 + hpart * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int slot = base_slot + j;
            if ((slot & 31) < 30) {
                vals[i][j] -= mean;
                partial_sq += vals[i][j] * vals[i][j];
            }
        }
    }
    partial_sq += __shfl_xor(partial_sq, 16, 32);
    const int sq_base = M * COLS;
    if (hpart == 0)
        stats[sq_base + lane_row * COLS + warp_col] = partial_sq;
    __syncthreads();
    float sq = 0.0f;
#pragma unroll
    for (int c = 0; c < COLS; ++c)
        sq += stats[sq_base + lane_row * COLS + c];
    const float inv = token_valid ? rsqrtf(sq * scale + 1e-5f) : 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int base_slot = warp_col * 64 + i * 16 + hpart * 8;
        const Float8 gv = load_float8(gamma + base_slot);
        const Float8 bv = load_float8(beta + base_slot);
        Float8 outv{};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int slot = base_slot + j;
            outv[j] = token_valid && (slot & 31) < 30 ? vals[i][j] * inv * gv[j] + bv[j] : 0.0f;
        }
        const Half8 packed = __builtin_convertvector(outv, Half8);
        const uint4 raw = __builtin_bit_cast(uint4, packed);
        input_panel_store<H>(input, lane_row, warp_col * 8 + i * 2 + hpart, raw);
        if (token_valid)
            *reinterpret_cast<uint4 *>(norm + token * S + base_slot) = raw;
    }
    __syncthreads();
    half *outputs[3] = {q, k, v};
#pragma unroll
    for (int part = 0; part < 3; ++part) {
        Acc4 qacc{};
        multiply_s<H>(qacc, input, weights, qkv_w + part * S * S, warp, lane, tid);
        store_plain_window<H>(outputs[part], qacc, win, warp, lane);
    }
}

template <int H>
__device__ __forceinline__ void fc2_last_impl(void *x, half *out_half, const half *hidden,
                                              const float *smix, const half *w0, const half *w1, int h,
                                              int w, int fp16) {
    constexpr int S = Shape<H>::S;
    constexpr int WARPS = Shape<H>::WARPS;
    constexpr int ROWS = Shape<H>::ROWS_PER_WARP;
    __shared__ __align__(16) half smem[Shape<H>::TOTAL_HALFS];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const Window win = window_at(h, w);
    Acc4 acc{};
    fc2_depthwise_multiply<H>(smem, acc, hidden, smix, w0, w1, win);
    float *stage = reinterpret_cast<float *>(smem);
    stage_float<H>(stage, acc, nullptr, warp, lane);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
        const int row = warp + i * WARPS;
        if (row >= M || !win.valid(row))
            continue;
        const long long token = win.token(row);
        half *dst = out_half + token * S;
#pragma unroll
        for (int c = 0; c < H; ++c) {
            const int slot = c * 32 + lane;
            const long long at = token * S + slot;
            const float value = load_r(x, at, fp16) + stage[stage_offset<H>(row, slot)];
            store_r(x, at, value, fp16);
            dst[slot] = __float2half_rn(value);
        }
    }
}

} // namespace fdat_mega

template <int H>
__device__ __forceinline__ void fdat_ln_qkv_launch(void *x, const half *conv, half *norm, half *q,
                                                   half *k, half *v, const half *weight,
                                                   const float *gamma, const float *beta, int tokens,
                                                   int fp16) {
    fdat_mega::ln_qkv_impl<H>(x, conv, norm, q, k, v, weight, gamma, beta, tokens, fp16);
}

#define FDAT_MEGA_LN(H)                                                                                 \
    extern "C" __global__ void __launch_bounds__(64 * H) fdat_ln_qkv_h##H(                              \
        void *x, const half *conv, half *norm, half *q, half *k, half *v, const half *weight,           \
        const float *gamma, const float *beta, int tokens, int fp16) {                                  \
        fdat_mega::ln_qkv_impl<H>(x, conv, norm, q, k, v, weight, gamma, beta, tokens, fp16);           \
    }
FDAT_MEGA_LN(4)
FDAT_MEGA_LN(6)
#undef FDAT_MEGA_LN

#define FDAT_MEGA_PROJ(H)                                                                               \
    extern "C" __global__ void __launch_bounds__(64 * H) fdat_proj_fc1_h##H##_spatial(                 \
        void *x, const void *x_in, const half *values, const half *side, const float *cmap,             \
        const float *gate, const half *proj_w, const float *proj_b, const float *gamma,                 \
        const float *beta, half *hidden, const half *fc1_w, int tokens, int area, int fp16) {           \
        fdat_mega::proj_fc1_impl<H, true>(x, x_in, values, side, cmap, gate, proj_w, proj_b, gamma,      \
                                          beta, hidden, fc1_w, tokens, area, fp16);                     \
    }                                                                                                   \
    extern "C" __global__ void __launch_bounds__(64 * H) fdat_proj_fc1_h##H##_channel(                 \
        void *x, const void *x_in, const half *values, const half *side, const float *cmap,             \
        const float *gate, const half *proj_w, const float *proj_b, const float *gamma,                 \
        const float *beta, half *hidden, const half *fc1_w, int tokens, int area, int fp16) {           \
        fdat_mega::proj_fc1_impl<H, false>(x, x_in, values, side, cmap, gate, proj_w, proj_b, gamma,     \
                                           beta, hidden, fc1_w, tokens, area, fp16);                    \
    }                                                                                                   \
    extern "C" __global__ void __launch_bounds__(64 * H) fdat_fc2_qkv_h##H(                            \
        void *x, const half *hidden, const float *smix, const half *w0, const half *w1,                \
        const float *gamma, const float *beta, half *norm, const half *qkv_w, half *q, half *k,         \
        half *v, int h, int w, int fp16) {                                                              \
        fdat_mega::fc2_qkv_impl<H>(x, hidden, smix, w0, w1, gamma, beta, norm, qkv_w, q, k, v, h, w,    \
                                   fp16);                                                               \
    }                                                                                                   \
    extern "C" __global__ void __launch_bounds__(64 * H) fdat_fc2_h##H(                                \
        void *x, half *out_half, const half *hidden, const float *smix, const half *w0,                 \
        const half *w1, int h, int w, int fp16) {                                                        \
        fdat_mega::fc2_last_impl<H>(x, out_half, hidden, smix, w0, w1, h, w, fp16);                     \
    }
FDAT_MEGA_PROJ(4)
FDAT_MEGA_PROJ(6)
#undef FDAT_MEGA_PROJ
