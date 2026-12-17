// DAT2 HIP pointwise, normalization, depthwise, and attention helper kernels
// for the half-storage modes (mixed and fp16). Matrix kernels live in
// kernels.hip (WMMA) and kernels_gfx10.hip (scalar fallback).
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

namespace {

constexpr int DAT2_PAD = 192;
constexpr int DAT2_GRAM_SPLITS = 32;
constexpr float DAT2_ATTN_SCALE = 0.18257418583505536f;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ float inf_f() { return __int_as_float(0x7f800000); }

__device__ __forceinline__ float gelu_half(float x) {
    const float x2 = fminf(x * x, 100.0f);
    const float arg = x * (0.797704294f + x2 * (0.0368194288f - 0.000320606758f * x2));
    const float e = __expf(-2.0f * fabsf(arg));
    const float t = copysignf((1.0f - e) * __frcp_rn(1.0f + e), arg);
    return 0.5f * x * (1.0f + t);
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ float load_res(const void *p, long long i, int res_half) {
    return res_half ? 64.0f * __half2float(static_cast<const half *>(p)[i])
                    : static_cast<const float *>(p)[i];
}

__device__ __forceinline__ void store_res(void *p, long long i, float v, int res_half) {
    if (res_half)
        static_cast<half *>(p)[i] = __float2half_rn(v * (1.0f / 64.0f));
    else
        static_cast<float *>(p)[i] = v;
}

// Normalizes one 180-channel row (six 30-lane head slots in 192 slots) and
// zeroes the two padding lanes of each head.
__device__ __forceinline__ void normalize6(float (&v)[6], int lane) {
    const bool real = lane < 30;
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k)
        sum += real ? v[k] : 0.0f;
    const float mean = warp_sum(sum) / 180.0f;
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        v[k] = real ? v[k] - mean : 0.0f;
        sq += v[k] * v[k];
    }
    const float inv = rsqrtf(warp_sum(sq) / 180.0f + 1e-5f);
#pragma unroll
    for (int k = 0; k < 6; ++k)
        v[k] *= inv;
}

__device__ __forceinline__ int attn_region(int coord, int extent, int window, int shift) {
    if (coord < extent - window)
        return 0;
    return coord < extent - shift ? 1 : 2;
}

} // namespace

// -----------------------------------------------------------------------------
// Input / output staging
// -----------------------------------------------------------------------------

extern "C" __global__ void dat2_pack(half *out, const void *in, int n, int h, int w, int input_half) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long count = (long long)h * w;
    const long long total = (long long)n * count;
    if (idx >= total * 8)
        return;
    const int pixel = int(idx >> 3);
    const int c = int(idx & 7);
    const int batch = int(pixel / count);
    const int local = int(pixel - (long long)batch * count);
    float value = 0.0f;
    if (c < 3) {
        const long long src = ((long long)batch * 3 + c) * count + local;
        const float raw = input_half ? __half2float(static_cast<const half *>(in)[src])
                                     : static_cast<const float *>(in)[src];
        constexpr float mean[3] = {0.4488f, 0.4371f, 0.4040f};
        value = raw - mean[c];
    }
    out[idx] = __float2half_rn(value);
}

extern "C" __global__ void dat2_unpack(void *out, const half *raw, const float *bias, int plane, int count,
                                       int out_half) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count)
        return;
    constexpr float mean[3] = {0.4488f, 0.4371f, 0.4040f};
    const half *px = raw + (long long)idx * 8;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float v = __half2float(px[c]) + bias[c] + mean[c];
        const long long dst = (long long)c * plane + idx;
        if (out_half)
            static_cast<half *>(out)[dst] = __float2half_rn(v);
        else
            static_cast<float *>(out)[dst] = v;
    }
}

// -----------------------------------------------------------------------------
// LayerNorm and residual helpers (head-slot layout, 180 valid of 192 slots)
// -----------------------------------------------------------------------------

extern "C" __global__ void dat2_ln_init(void *res, const half *fea, const float *bias, const float *gamma,
                                        const float *beta, int tokens, int res_half) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int token = blockIdx.x * 8 + warp;
    if (token >= tokens)
        return;
    float v[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int slot = k * 32 + lane;
        const float f = __half2float(fea[(long long)token * 192 + slot]);
        v[k] = lane < 30 ? f + bias[slot] : 0.0f;
    }
    normalize6(v, lane);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int slot = k * 32 + lane;
        const float out = lane < 30 ? v[k] * gamma[slot] + beta[slot] : 0.0f;
        store_res(res, (long long)token * 192 + slot, out, res_half);
    }
}

extern "C" __global__ void dat2_group_start(void *res, const half *conv, const float *conv_bias, half *norm,
                                            int tokens, int res_half, int has_conv) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int token = blockIdx.x * 8 + warp;
    if (token >= tokens)
        return;
    float v[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const long long at = (long long)token * 192 + k * 32 + lane;
        float val = load_res(res, at, res_half);
        if (has_conv) {
            val += 64.0f * __half2float(conv[at]) + conv_bias[k * 32 + lane];
            store_res(res, at, val, res_half);
        }
        v[k] = lane < 30 ? val : 0.0f;
    }
    normalize6(v, lane);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const long long at = (long long)token * 192 + k * 32 + lane;
        norm[at] = __float2half_rn(v[k]);
    }
}

extern "C" __global__ void dat2_norm_bare(half *out, const void *x, int tokens, int res_half) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int token = blockIdx.x * 8 + warp;
    if (token >= tokens)
        return;
    float v[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const long long at = (long long)token * 192 + k * 32 + lane;
        v[k] = lane < 30 ? load_res(x, at, res_half) : 0.0f;
    }
    normalize6(v, lane);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const long long at = (long long)token * 192 + k * 32 + lane;
        out[at] = __float2half_rn(v[k]);
    }
}

extern "C" __global__ void dat2_sg_norm(half *x2, const float *gamma, const float *beta, int tokens) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int token = blockIdx.x * 8 + warp;
    if (token >= tokens)
        return;
    float v[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const long long at = (long long)token * 192 + k * 32 + lane;
        v[k] = lane < 30 ? __half2float(x2[at]) : 0.0f;
    }
    normalize6(v, lane);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int slot = k * 32 + lane;
        const long long at = (long long)token * 192 + slot;
        x2[at] = __float2half_rn(lane < 30 ? v[k] * gamma[slot] + beta[slot] : 0.0f);
    }
}

extern "C" __global__ void dat2_ln_final(half *out, const void *x, const float *gamma, const float *beta,
                                         int tokens, int res_half) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int token = blockIdx.x * 8 + warp;
    if (token >= tokens)
        return;
    float v[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const long long at = (long long)token * 192 + k * 32 + lane;
        v[k] = lane < 30 ? load_res(x, at, res_half) : 0.0f;
    }
    normalize6(v, lane);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int slot = k * 32 + lane;
        const long long at = (long long)token * 192 + slot;
        out[at] = __float2half_rn(lane < 30 ? v[k] * gamma[slot] + beta[slot] : 0.0f);
    }
}

extern "C" __global__ void dat2_group_residual(void *x, const void *res, const half *conv, const float *bias,
                                               int count, int res_half) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count)
        return;
    const float v = load_res(res, idx, res_half) + 64.0f * __half2float(conv[idx]) + bias[idx % 192];
    store_res(x, idx, v, res_half);
}

extern "C" __global__ void dat2_body_output(half *out, const half *conv_after, const float *bias_after,
                                            const half *fea, const float *bias_first, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count)
        return;
    const int slot = idx % 192;
    const float v = __half2float(conv_after[idx]) + __half2float(fea[idx]) + bias_after[slot] + bias_first[slot];
    out[idx] = __float2half_rn(v);
}

extern "C" __global__ void dat2_bias_leaky(half *x, const float *bias, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count)
        return;
    const int c = idx % 64;
    float v = __half2float(x[idx]) + bias[c];
    v = v >= 0.0f ? v : v * 0.01f;
    x[idx] = __float2half_rn(v);
}

extern "C" __global__ void dat2_shuffle(half *out, const half *raw, const float *bias, int n, int h, int w) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int per_batch = h * w;
    const long long total = (long long)n * per_batch * 64;
    if (idx >= total)
        return;
    const int c = int(idx & 63);
    const long long pix = idx >> 6;
    const int batch = int(pix / per_batch);
    const int local = int(pix - (long long)batch * per_batch);
    const int y = local / w;
    const int x = local - y * w;
    const int ow = w * 2;
    const int oh = h * 2;
#pragma unroll
    for (int dy = 0; dy < 2; ++dy) {
#pragma unroll
        for (int dx = 0; dx < 2; ++dx) {
            const int s = c * 4 + dy * 2 + dx;
            const float v = __half2float(raw[pix * 256 + s]) + bias[s];
            const long long out_pix = (long long)batch * oh * ow + (long long)(2 * y + dy) * ow + (2 * x + dx);
            out[out_pix * 64 + c] = __float2half_rn(v);
        }
    }
}

// -----------------------------------------------------------------------------
// Depthwise 3x3 for the attention branch and the SGFN gate
// -----------------------------------------------------------------------------

extern "C" __global__ void dat2_depthwise(half *out, const half *in, const float *weight, const float *bias,
                                          float *sums, int batch, int h, int w, int do_sums, int gate,
                                          const half *gate_in) {
    constexpr int TH = 16, TW = 16;
    constexpr int SH_H = TH + 2, SH_W = TW + 2;
    constexpr int HALO = SH_H * SH_W;
    __shared__ __align__(16) half sh[HALO * 64];
    __shared__ float red[8][64];

    const int tid = threadIdx.x;
    const int group_ch = blockIdx.x * 64;
    const int bx = blockIdx.y * TW;
    const int tiles_h = (h + TH - 1) / TH;
    const int b = blockIdx.z / tiles_h;
    const int by = (blockIdx.z - b * tiles_h) * TH;
    const int row_valid = min(TH, h - by);
    const int col_valid = min(TW, w - bx);
    for (int idx = tid; idx < HALO * 8; idx += 256) {
        const int chunk = idx & 7;
        const int pix = idx >> 3;
        const int hx = pix % SH_W;
        const int hy = pix / SH_W;
        const int gx = bx + hx - 1;
        const int gy = by + hy - 1;
        uint4 value{};
        if (gx >= 0 && gx < w && gy >= 0 && gy < h) {
            const long long source = ((long long)b * h + gy) * w + gx;
            value = *reinterpret_cast<const uint4 *>(in + source * 192 + group_ch + chunk * 8);
        }
        *reinterpret_cast<uint4 *>(sh + pix * 64 + chunk * 8) = value;
    }
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int slot0 = group_ch + lane * 2;
    float w0[9], w1[9];
#pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
        w0[tap] = weight[tap * 192 + slot0];
        w1[tap] = weight[tap * 192 + slot0 + 1];
    }
    const float b0 = bias[slot0];
    const float b1 = bias[slot0 + 1];
    float total0 = 0.0f, total1 = 0.0f;
    const half2 *sh2 = reinterpret_cast<const half2 *>(sh) + lane;
    const int first_row = warp * 2;
    const bool valid0 = first_row < row_valid;
    const bool valid1 = first_row + 1 < row_valid;
    if (valid0 || valid1) {
        const half2 *rows[4];
#pragma unroll
        for (int rr = 0; rr < 4; ++rr)
            rows[rr] = sh2 + (first_row + rr) * SH_W * 32;
        float2 win[4][3];
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
#pragma unroll
            for (int c = 0; c < 3; ++c)
                win[rr][c] = __half22float2(rows[rr][c * 32]);
        }
        const long long token_row = ((long long)b * h + by + first_row) * w + bx;
        half2 *dst_row0 = reinterpret_cast<half2 *>(out + token_row * 192 + slot0);
        half2 *dst_row1 = dst_row0 + (long long)w * 96;
        const half2 *gate_row0 =
            gate ? reinterpret_cast<const half2 *>(gate_in + token_row * 192 + slot0) : nullptr;
        const half2 *gate_row1 = gate ? gate_row0 + (long long)w * 96 : nullptr;
        for (int px = 0; px < col_valid; ++px) {
            float2 a0 = make_float2(b0, b1);
            float2 a1 = make_float2(b0, b1);
#pragma unroll
            for (int tap = 0; tap < 9; ++tap) {
                const int rr = tap / 3, cc = tap % 3;
                const float2 r0 = win[rr][cc];
                const float2 r1 = win[rr + 1][cc];
                a0.x += r0.x * w0[tap];
                a0.y += r0.y * w1[tap];
                a1.x += r1.x * w0[tap];
                a1.y += r1.y * w1[tap];
            }
            if (gate) {
                if (valid0) {
                    const float2 gf = __half22float2(gate_row0[px * 96]);
                    a0.x *= gf.x;
                    a0.y *= gf.y;
                    dst_row0[px * 96] = __floats2half2_rn(a0.x, a0.y);
                }
                if (valid1) {
                    const float2 gf = __half22float2(gate_row1[px * 96]);
                    a1.x *= gf.x;
                    a1.y *= gf.y;
                    dst_row1[px * 96] = __floats2half2_rn(a1.x, a1.y);
                }
            } else {
                if (valid0) {
                    a0.x = gelu_half(a0.x);
                    a0.y = gelu_half(a0.y);
                    dst_row0[px * 96] = __floats2half2_rn(a0.x, a0.y);
                    if (do_sums) {
                        total0 += a0.x;
                        total1 += a0.y;
                    }
                }
                if (valid1) {
                    a1.x = gelu_half(a1.x);
                    a1.y = gelu_half(a1.y);
                    dst_row1[px * 96] = __floats2half2_rn(a1.x, a1.y);
                    if (do_sums) {
                        total0 += a1.x;
                        total1 += a1.y;
                    }
                }
            }
            if (px + 1 < col_valid) {
#pragma unroll
                for (int rr = 0; rr < 4; ++rr) {
                    win[rr][0] = win[rr][1];
                    win[rr][1] = win[rr][2];
                    win[rr][2] = __half22float2(rows[rr][(px + 3) * 32]);
                }
            }
        }
    }
    if (do_sums && !gate) {
        red[warp][lane * 2] = total0;
        red[warp][lane * 2 + 1] = total1;
        __syncthreads();
        if (tid < 64) {
            const int c = group_ch + tid;
            float value = 0.0f;
#pragma unroll
            for (int wi = 0; wi < 8; ++wi)
                value += red[wi][tid];
            atomicAdd(sums + (long long)b * 192 + c, value);
        }
    }
}

extern "C" __global__ void dat2_zero(float *dst, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        dst[i] = 0.0f;
}

// -----------------------------------------------------------------------------
// Channel map and spatial/channel interaction
// -----------------------------------------------------------------------------

extern "C" __global__ void dat2_channel_map(float *cmap, const float *sums, const float *w1, const float *b1,
                                            const float *w2, const float *b2, int n, int area) {
    __shared__ float mean[192];
    __shared__ float hidden[22];
    const int batch = blockIdx.x;
    if (batch >= n)
        return;
    const int tid = threadIdx.x;
    if (tid < 192) {
        const bool valid = (tid & 31) < 30;
        mean[tid] = valid ? sums[(long long)batch * 192 + tid] / static_cast<float>(area) : 0.0f;
    }
    __syncthreads();
    if (tid < 22) {
        float s = b1[tid];
        for (int i = 0; i < 192; ++i)
            s += w1[tid * 192 + i] * mean[i];
        hidden[tid] = gelu_half(s);
    }
    __syncthreads();
    if (tid < 192) {
        const bool valid = (tid & 31) < 30;
        float v = 0.0f;
        if (valid) {
            v = b2[tid];
            for (int o = 0; o < 22; ++o)
                v += w2[tid * 22 + o] * hidden[o];
            v = sigmoid(v);
        }
        cmap[(long long)batch * 192 + tid] = v;
    }
}

extern "C" __global__ void dat2_interaction(half *out, const half *att, const half *cv, const float *cmap,
                                            const float *si_w1, const float *si_b1, const float *si_w2,
                                            const float *si_b2, int tokens, int area, int spatial) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int token = blockIdx.x * 8 + warp;
    if (token >= tokens)
        return;
    const bool real = lane < 30;
    float a[6], c[6], hsum[11];
#pragma unroll
    for (int h = 0; h < 11; ++h)
        hsum[h] = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const long long at = (long long)token * 192 + k * 32 + lane;
        a[k] = real ? __half2float(att[at]) : 0.0f;
        c[k] = real ? __half2float(cv[at]) : 0.0f;
    }
    if (real) {
#pragma unroll
        for (int h = 0; h < 11; ++h) {
#pragma unroll
            for (int k = 0; k < 6; ++k) {
                const float src = spatial ? a[k] : c[k];
                hsum[h] += src * si_w1[h * 192 + k * 32 + lane];
            }
        }
    }
    float gate = si_b2[0];
#pragma unroll
    for (int h = 0; h < 11; ++h) {
        const float v = gelu_half(warp_sum(hsum[h]) + si_b1[h]);
        gate += v * si_w2[h];
    }
    const float sp = sigmoid(gate);
    const int batch = token / area;
    const float *cm = cmap + (long long)batch * 192;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const long long at = (long long)token * 192 + k * 32 + lane;
        const int slot = k * 32 + lane;
        float result = 0.0f;
        if (real) {
            const float ch = cm[slot];
            result = spatial ? a[k] * ch + c[k] * sp : a[k] * sp + c[k] * ch;
        }
        out[at] = __float2half_rn(result);
    }
}

extern "C" __global__ void dat2_channel_softmax(float *attn, const float *partial, const float *temperature,
                                                int n) {
    const int row_id = blockIdx.x;
    const int head = row_id / 30;
    const int i = row_id - head * 30;
    const int batch = blockIdx.y;
    const int lane = threadIdx.x;
    if (batch >= n)
        return;
    float g = 0.0f, qn = 0.0f, kn = 0.0f;
    const float *base = partial + ((long long)batch * 6 + head) * DAT2_GRAM_SPLITS * 960;
    for (int s = 0; s < DAT2_GRAM_SPLITS; ++s) {
        const float *p = base + s * 960;
        qn += p[900 + i];
        if (lane < 30) {
            kn += p[930 + lane];
            g += p[i * 30 + lane];
        }
    }
    qn = fmaxf(sqrtf(fmaxf(qn, 0.0f)), 1e-12f);
    kn = fmaxf(sqrtf(fmaxf(kn, 0.0f)), 1e-12f);
    const float score = lane < 30 ? g / (qn * kn) * temperature[head] : -inf_f();
    const float top = warp_max(score);
    const float e = lane < 30 ? expf(score - top) : 0.0f;
    const float sum = warp_sum(e);
    if (lane < 30)
        attn[((long long)batch * 6 + head) * 900 + i * 30 + lane] = e / sum;
}
