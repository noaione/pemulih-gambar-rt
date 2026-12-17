// DAT2 FP32 reference path kernels (NHWC/head-slot FP32 features, NCHW FP32 I/O).
#include <hip/hip_runtime.h>
#include "../../common/fp32.hpp"

namespace {

constexpr int df32_pad = 192;
constexpr int df32_splits = 32;
constexpr float df32_attn_scale = 0.18257418583505536f;
constexpr float df32_log2e = 1.4426950408889634f;

__device__ __forceinline__ float df32_gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
}

__device__ __forceinline__ float df32_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float df32_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float df32_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ float df32_inf() { return __int_as_float(0x7f800000); }

__device__ __forceinline__ int df32_attn_region(int coord, int extent, int window, int shift) {
    if (coord < extent - window)
        return 0;
    return coord < extent - shift ? 1 : 2;
}

} // namespace

extern "C" __global__ void dat2_f32_pack(float *out, const float *in, int n, int h, int w) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long count = static_cast<long long>(h) * w;
    const long long total = static_cast<long long>(n) * count;
    if (idx >= total * 8)
        return;
    const int pixel = static_cast<int>(idx >> 3);
    const int c = static_cast<int>(idx & 7);
    const int batch = static_cast<int>(pixel / count);
    const int local = static_cast<int>(pixel - static_cast<long long>(batch) * count);
    float value = 0.0f;
    if (c < 3) {
        constexpr float mean[3] = {0.4488f, 0.4371f, 0.4040f};
        value = in[(static_cast<long long>(batch) * 3 + c) * count + local] - mean[c];
    }
    out[idx] = value;
}

extern "C" __global__ void dat2_f32_copy(float *dst, const float *src, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count)
        dst[idx] = src[idx];
}

extern "C" __global__ void dat2_f32_unpack(float *out, const float *raw, const float *bias, int plane, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count)
        return;
    constexpr float mean[3] = {0.4488f, 0.4371f, 0.4040f};
    const float *px = raw + static_cast<long long>(idx) * 8;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const long long dst = static_cast<long long>(c) * plane + idx;
        out[dst] = px[c] + bias[c] + mean[c];
    }
}

template <typename S>
__device__ __forceinline__ void df32_ln_init_impl(float *x, const S *fea, const float *bias, const float *gamma,
                                                  const float *beta, int tokens) {
    const int lane = threadIdx.x & 31;
    const int token = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (token >= tokens)
        return;
    float v[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int slot = k * 32 + lane;
        v[k] = lane < 30 ? fea[static_cast<long long>(token) * 192 + slot] + bias[slot] : 0.0f;
    }
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k)
        sum += v[k];
    const float mean = df32_warp_sum(sum) / 180.0f;
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        if (lane < 30) {
            const float d = v[k] - mean;
            sq += d * d;
        }
    }
    const float inv = rsqrtf(df32_warp_sum(sq) / 180.0f + 1e-5f);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int slot = k * 32 + lane;
        x[static_cast<long long>(token) * 192 + slot] =
            lane < 30 ? (v[k] - mean) * inv * gamma[slot] + beta[slot] : 0.0f;
    }
}

extern "C" __global__ void dat2_f32_ln_init(float *x, const float *fea, const float *bias, const float *gamma,
                                            const float *beta, int tokens) {
    df32_ln_init_impl<float>(x, fea, bias, gamma, beta, tokens);
}

extern "C" __global__ void dat2_f32_ln_bare(float *out, const float *x, int tokens) {
    const int lane = threadIdx.x & 31;
    const int token = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (token >= tokens)
        return;
    float v[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int slot = k * 32 + lane;
        v[k] = lane < 30 ? x[static_cast<long long>(token) * 192 + slot] : 0.0f;
    }
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k)
        sum += v[k];
    const float mean = df32_warp_sum(sum) / 180.0f;
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        if (lane < 30) {
            const float d = v[k] - mean;
            sq += d * d;
        }
    }
    const float inv = rsqrtf(df32_warp_sum(sq) / 180.0f + 1e-5f);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int slot = k * 32 + lane;
        out[static_cast<long long>(token) * 192 + slot] = lane < 30 ? (v[k] - mean) * inv : 0.0f;
    }
}

extern "C" __global__ void dat2_f32_ln_affine(float *out, const float *x, const float *gamma, const float *beta,
                                              int tokens) {
    const int lane = threadIdx.x & 31;
    const int token = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (token >= tokens)
        return;
    float v[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int slot = k * 32 + lane;
        v[k] = lane < 30 ? x[static_cast<long long>(token) * 192 + slot] : 0.0f;
    }
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k)
        sum += v[k];
    const float mean = df32_warp_sum(sum) / 180.0f;
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        if (lane < 30) {
            const float d = v[k] - mean;
            sq += d * d;
        }
    }
    const float inv = rsqrtf(df32_warp_sum(sq) / 180.0f + 1e-5f);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int slot = k * 32 + lane;
        out[static_cast<long long>(token) * 192 + slot] =
            lane < 30 ? (v[k] - mean) * inv * gamma[slot] + beta[slot] : 0.0f;
    }
}

extern "C" __global__ void dat2_f32_convert_x(float *out, const float *x, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count)
        out[idx] = x[idx] * (1.0f / 64.0f);
}

extern "C" __global__ void dat2_f32_group_residual(float *x, const float *res, const float *conv, const float *bias,
                                                   int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count)
        return;
    x[idx] = res[idx] + 64.0f * conv[idx] + bias[idx % 192];
}

extern "C" __global__ void dat2_f32_body_output(float *out, const float *conv_after, const float *bias_after,
                                                const float *fea, const float *bias_first, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count)
        return;
    const int slot = idx % 192;
    out[idx] = conv_after[idx] + bias_after[slot] + fea[idx] + bias_first[slot];
}

extern "C" __global__ void dat2_f32_bias_leaky(float *x, const float *bias, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count)
        return;
    const int c = idx % 64;
    float v = x[idx] + bias[c];
    x[idx] = v >= 0.0f ? v : 0.01f * v;
}

extern "C" __global__ void dat2_f32_shuffle(float *out, const float *raw, const float *bias, int n, int h, int w) {
    const long long total = static_cast<long long>(n) * h * w * 64;
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;
    const int c = static_cast<int>(idx & 63);
    const long long pix = idx >> 6;
    const long long per_batch = static_cast<long long>(h) * w;
    const int batch = static_cast<int>(pix / per_batch);
    const int local = static_cast<int>(pix - static_cast<long long>(batch) * per_batch);
    const int y = local / w;
    const int x = local - y * w;
    const int ow = 2 * w;
    const int oh = 2 * h;
#pragma unroll
    for (int dy = 0; dy < 2; ++dy) {
#pragma unroll
        for (int dx = 0; dx < 2; ++dx) {
            const int s = c * 4 + dy * 2 + dx;
            const float v = raw[static_cast<long long>(pix) * 256 + s] + bias[s];
            const long long out_pix =
                static_cast<long long>(batch) * oh * ow + static_cast<long long>(2 * y + dy) * ow + (2 * x + dx);
            out[out_pix * 64 + c] = v;
        }
    }
}

// Depthwise 3x3 on the V plane of the interleaved FP32 QKV buffer.
extern "C" __global__ void dat2_f32_depthwise(float *out, const float *qkv, const float *weight,
                                              const float *bias, float *sums, int n, int h, int w, int do_sums) {
    constexpr int TH = 8, TW = 8;
    constexpr int SH_H = TH + 2, SH_W = TW + 2;
    constexpr int HALO = SH_H * SH_W;
    __shared__ __align__(16) float sh[HALO * 64];
    __shared__ float red[8][64];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = blockIdx.x;
    const int bx = blockIdx.y * TW;
    const int tiles_h = (h + TH - 1) / TH;
    const int b = blockIdx.z / tiles_h;
    const int by = (blockIdx.z - b * tiles_h) * TH;
    const long long area = static_cast<long long>(h) * w;
    for (int idx = tid; idx < HALO * 16; idx += 256) {
        const int chunk = idx & 15;
        const int pix = idx >> 4;
        const int hx = pix % SH_W;
        const int hy = pix / SH_W;
        const int gx = bx + hx - 1;
        const int gy = by + hy - 1;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (gx >= 0 && gx < w && gy >= 0 && gy < h) {
            const long long token = static_cast<long long>(b) * area + gy * w + gx;
            v = *reinterpret_cast<const float4 *>(qkv + token * 576 + 384 + group * 64 + chunk * 4);
        }
        *reinterpret_cast<float4 *>(sh + pix * 64 + chunk * 4) = v;
    }
    __syncthreads();
    const int slot0 = group * 64 + lane * 2;
    float w0[9], w1[9];
#pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
        w0[tap] = weight[tap * 192 + slot0];
        w1[tap] = weight[tap * 192 + slot0 + 1];
    }
    const float b0 = bias[slot0];
    const float b1 = bias[slot0 + 1];
    float total0 = 0.0f, total1 = 0.0f;
    for (int p = warp; p < TH * TW; p += 8) {
        const int py = p / TW;
        const int px = p % TW;
        const int y = by + py;
        const int x = bx + px;
        if (y >= h || x >= w)
            continue;
        float a0 = b0, a1 = b1;
#pragma unroll
        for (int tap = 0; tap < 9; ++tap) {
            const int ky = tap / 3;
            const int kx = tap % 3;
            const float2 v = *reinterpret_cast<const float2 *>(sh + ((py + ky) * SH_W + (px + kx)) * 64 + lane * 2);
            a0 += v.x * w0[tap];
            a1 += v.y * w1[tap];
        }
        a0 = df32_gelu(a0);
        a1 = df32_gelu(a1);
        if (do_sums) {
            total0 += a0;
            total1 += a1;
        }
        const long long token = static_cast<long long>(b) * area + static_cast<long long>(y) * w + x;
        *reinterpret_cast<float2 *>(out + token * 192 + slot0) = make_float2(a0, a1);
    }
    if (do_sums) {
        red[warp][lane * 2] = total0;
        red[warp][lane * 2 + 1] = total1;
        __syncthreads();
        if (tid < 64) {
            float value = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                value += red[i][tid];
            atomicAdd(sums + static_cast<long long>(b) * 192 + group * 64 + tid, value);
        }
    }
}

// SpatialGate (SGFN gate): GELU, LayerNorm on the second half, depthwise 3x3, multiply by GELU(first half).
extern "C" __global__ void dat2_f32_gate(float *gated, const float *hidden, const float *gamma, const float *beta,
                                         const float *weight, const float *bias, int n, int h, int w) {
    constexpr int TH = 4, TW = 8;
    constexpr int SH_W = TW + 2, SH_H = TH + 2;
    constexpr int HALO = SH_H * SH_W;
    __shared__ float norm[HALO * 192];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tiles_h = (h + TH - 1) / TH;
    const int b = blockIdx.z / tiles_h;
    const int by = (blockIdx.z - b * tiles_h) * TH;
    const int bx = blockIdx.y * TW;
    const long long area = static_cast<long long>(h) * w;
    for (int hp = warp; hp < HALO; hp += 8) {
        const int hy = hp / SH_W;
        const int hx = hp - hy * SH_W;
        const int gy = by + hy - 1;
        const int gx = bx + hx - 1;
        const bool valid = gy >= 0 && gy < h && gx >= 0 && gx < w;
        float v[6];
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int slot = k * 32 + lane;
            float f = 0.0f;
            if (valid && lane < 30) {
                const long long token = static_cast<long long>(b) * area + gy * w + gx;
                f = df32_gelu(hidden[token * 384 + 192 + slot]);
            }
            v[k] = f;
        }
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 6; ++k)
            sum += v[k];
        const float mean = df32_warp_sum(sum) / 180.0f;
        float sq = 0.0f;
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            if (lane < 30) {
                const float d = v[k] - mean;
                sq += d * d;
            }
        }
        const float inv = rsqrtf(df32_warp_sum(sq) / 180.0f + 1e-5f);
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int slot = k * 32 + lane;
            const float out_val = valid && lane < 30 ? (v[k] - mean) * inv * gamma[slot] + beta[slot] : 0.0f;
            norm[hp * 192 + slot] = out_val;
        }
    }
    __syncthreads();
#pragma unroll 1
    for (int g = 0; g < 3; ++g) {
        const int slot0 = g * 64 + lane * 2;
        float w0[9], w1[9];
#pragma unroll
        for (int tap = 0; tap < 9; ++tap) {
            w0[tap] = weight[tap * 192 + slot0];
            w1[tap] = weight[tap * 192 + slot0 + 1];
        }
        const float b0 = bias[slot0];
        const float b1 = bias[slot0 + 1];
        for (int p = warp; p < TH * TW; p += 8) {
            const int py = p / TW;
            const int px = p - py * TW;
            const int gy = by + py;
            const int gx = bx + px;
            if (gy >= h || gx >= w)
                continue;
            float a0 = b0, a1 = b1;
#pragma unroll
            for (int tap = 0; tap < 9; ++tap) {
                const int ky = tap / 3;
                const int kx = tap - ky * 3;
                const int hpix = (py + ky) * SH_W + (px + kx);
                const float2 v = *reinterpret_cast<const float2 *>(norm + hpix * 192 + slot0);
                a0 += v.x * w0[tap];
                a1 += v.y * w1[tap];
            }
            const long long token = static_cast<long long>(b) * area + gy * w + gx;
            const float2 x1 = *reinterpret_cast<const float2 *>(hidden + token * 384 + slot0);
            *reinterpret_cast<float2 *>(gated + token * 192 + slot0) =
                make_float2(a0 * df32_gelu(x1.x), a1 * df32_gelu(x1.y));
        }
    }
}

extern "C" __global__ void dat2_f32_channel_map(float *cmap, const float *sums, const float *w1, const float *b1,
                                                const float *w2, const float *b2, int n, int area) {
    __shared__ float mean[192];
    __shared__ float hidden[22];
    const int batch = blockIdx.x;
    if (batch >= n)
        return;
    const int tid = threadIdx.x;
    if (tid < 192) {
        const bool valid = (tid & 31) < 30;
        mean[tid] = valid ? sums[static_cast<long long>(batch) * 192 + tid] / static_cast<float>(area) : 0.0f;
    }
    __syncthreads();
    if (tid < 22) {
        float s = b1[tid];
        for (int i = 0; i < 192; ++i)
            s += w1[tid * 192 + i] * mean[i];
        hidden[tid] = df32_gelu(s);
    }
    __syncthreads();
    if (tid < 192) {
        const bool valid = (tid & 31) < 30;
        float v = 0.0f;
        if (valid) {
            v = b2[tid];
            for (int o = 0; o < 22; ++o)
                v += w2[tid * 22 + o] * hidden[o];
        }
        cmap[static_cast<long long>(batch) * 192 + tid] = v;
    }
}

extern "C" __global__ void dat2_f32_interaction(float *out, const float *att, const float *cv, const float *cmap,
                                                const float *si_w1, const float *si_b1, const float *si_w2,
                                                const float *si_b2, int tokens, int area, int spatial) {
    __shared__ float sw[11 * 192];
    __shared__ float sb[11];
    __shared__ float sw2[11];
    __shared__ float sb2;
    const int tid = threadIdx.x;
    for (int idx = tid; idx < 11 * 192; idx += 256)
        sw[idx] = si_w1[idx];
    if (tid < 11) {
        sb[tid] = si_b1[tid];
        sw2[tid] = si_w2[tid];
    }
    if (tid == 0)
        sb2 = si_b2[0];
    __syncthreads();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int token = blockIdx.x * 8 + warp;
    if (token >= tokens)
        return;
    const float *s_input = spatial ? att : cv;
    float hsum[11];
#pragma unroll
    for (int h = 0; h < 11; ++h)
        hsum[h] = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int slot = k * 32 + lane;
        const float v = s_input[static_cast<long long>(token) * 192 + slot];
#pragma unroll
        for (int h = 0; h < 11; ++h)
            hsum[h] += v * sw[h * 192 + slot];
    }
    float gate = sb2;
#pragma unroll
    for (int h = 0; h < 11; ++h) {
        const float v = df32_gelu(df32_warp_sum(hsum[h]) + sb[h]);
        gate += v * sw2[h];
    }
    const float sp = df32_sigmoid(gate);
    const int batch = token / area;
    const float *cm = cmap + static_cast<long long>(batch) * 192;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int slot = k * 32 + lane;
        const float a = att[static_cast<long long>(token) * 192 + slot];
        const float c = cv[static_cast<long long>(token) * 192 + slot];
        const float cmv = df32_sigmoid(cm[slot]);
        out[static_cast<long long>(token) * 192 + slot] = spatial ? a * cmv + c * sp : a * sp + c * cmv;
    }
}

extern "C" __global__ void dat2_f32_channel_gram(float *partial, const float *qkv, int n, int area) {
    __shared__ float sq[64 * 32];
    __shared__ float sk[64 * 32];
    const int split = blockIdx.x;
    const int head = blockIdx.y;
    const int batch = blockIdx.z;
    if (batch >= n)
        return;
    const int tid = threadIdx.x;
    const int start = (split * area) / df32_splits;
    const int end = ((split + 1) * area) / df32_splits;
    if (start >= end)
        return;
    int pi[4], pj[4], pc = 0;
    for (int p = tid; p < 900; p += 256) {
        const int i = p / 30;
        pi[pc] = i;
        pj[pc] = p - i * 30;
        ++pc;
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float qn = 0.0f, kn = 0.0f;
    for (int pos = start; pos < end; pos += 64) {
        const int count = min(64, end - pos);
        for (int idx = tid; idx < count * 32; idx += 256) {
            const int t = idx >> 5;
            const int slot = idx & 31;
            const long long base = (static_cast<long long>(batch) * area + pos + t) * 576 + head * 32 + slot;
            sq[idx] = qkv[base];
            sk[idx] = qkv[base + 192];
        }
        __syncthreads();
        for (int m = 0; m < pc; ++m) {
            float a = 0.0f;
            const float *qp = sq + pi[m];
            const float *kp = sk + pj[m];
            for (int t = 0; t < count; ++t)
                a += qp[t * 32] * kp[t * 32];
            acc[m] += a;
        }
        if (tid < 30) {
            for (int t = 0; t < count; ++t) {
                const float q = sq[t * 32 + tid];
                const float k = sk[t * 32 + tid];
                qn += q * q;
                kn += k * k;
            }
        }
        __syncthreads();
    }
    float *dst = partial + ((static_cast<long long>(batch) * 6 + head) * df32_splits + split) * 960;
    if (tid < 30) {
        dst[900 + tid] = qn;
        dst[930 + tid] = kn;
    }
    for (int m = 0; m < pc; ++m) {
        const int p = tid + m * 256;
        if (p < 900)
            dst[p] = acc[m];
    }
}

extern "C" __global__ void dat2_f32_channel_apply(float *out, const float *qkv, const float *attn, float *sums, int n,
                                                  int area) {
    __shared__ float vsm[128 * 32];
    __shared__ float ash[900];
    __shared__ float red[8][32];
    const int batch = blockIdx.z;
    const int head = blockIdx.y;
    if (batch >= n)
        return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int base = blockIdx.x * 128;
    const int count = min(128, area - base);
    if (count <= 0)
        return;
    const float *am = attn + (static_cast<long long>(batch) * 6 + head) * 900;
    for (int idx = tid; idx < 900; idx += 256)
        ash[idx] = am[idx];
    for (int idx = tid; idx < count * 32; idx += 256) {
        const int t = idx >> 5;
        const int slot = idx & 31;
        const long long src =
            (static_cast<long long>(batch) * area + base + t) * 576 + 384 + head * 32 + slot;
        vsm[t * 32 + slot] = qkv[src];
    }
    __syncthreads();
    float csum = 0.0f;
    for (int t = warp; t < count; t += 8) {
        float acc = 0.0f;
        const long long dst = (static_cast<long long>(batch) * area + base + t) * 192 + head * 32 + lane;
        if (lane < 30) {
            for (int j = 0; j < 30; ++j)
                acc += ash[lane * 30 + j] * vsm[t * 32 + j];
            csum += acc;
            out[dst] = acc;
        } else {
            out[dst] = 0.0f;
        }
    }
    red[warp][lane] = csum;
    __syncthreads();
    if (warp == 0 && lane < 30) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w)
            total += red[w][lane];
        atomicAdd(sums + static_cast<long long>(batch) * 192 + head * 32 + lane, total);
    }
}

extern "C" __global__ void dat2_f32_spatial(float *out, const float *qkv, const float *table, int n, int h, int w,
                                            int h_sp, int w_sp, int shift_y, int shift_x, int padded_h, int padded_w,
                                            int head_base, int shifted) {
    __shared__ float ksh[64 * 32];
    __shared__ float vsh[64 * 32];
    __shared__ float bsh[945];
    __shared__ unsigned char regs[256];
    const int windows_w = padded_w / w_sp;
    const int win = blockIdx.x;
    const int y0 = (win / windows_w) * h_sp;
    const int x0 = (win - (win / windows_w) * windows_w) * w_sp;
    const int head_local = blockIdx.y;
    const int head_index = head_base + head_local;
    const int head_slot = head_index * 32;
    const int batch = blockIdx.z;
    if (batch >= n)
        return;
    const int tid = threadIdx.x;
    for (int idx = tid; idx < 945; idx += 256)
        bsh[idx] = table[idx * 3 + head_local];
    if (shifted && tid < 256) {
        const int y_roll = y0 + tid / w_sp;
        const int x_roll = x0 + tid % w_sp;
        regs[tid] = static_cast<unsigned char>(
            df32_attn_region(y_roll, padded_h, h_sp, shift_y) * 3 +
            df32_attn_region(x_roll, padded_w, w_sp, shift_x));
    }
    const int q_tok = tid;
    const int qy = q_tok / w_sp;
    const int qx = q_tok - qy * w_sp;
    int qpy = y0 + qy;
    int qpx = x0 + qx;
    if (shifted) {
        qpy += shift_y;
        qpx += shift_x;
        if (qpy >= padded_h)
            qpy -= padded_h;
        if (qpx >= padded_w)
            qpx -= padded_w;
    }
    const bool valid_q = qpy < h && qpx < w;
    float q[30];
    if (valid_q) {
        const long long pixel = static_cast<long long>(batch) * h * w + static_cast<long long>(qpy) * w + qpx;
        const float *qp = qkv + pixel * 576 + head_slot;
#pragma unroll
        for (int d = 0; d < 30; ++d)
            q[d] = qp[d];
    } else {
#pragma unroll
        for (int d = 0; d < 30; ++d)
            q[d] = 0.0f;
    }
    float o[30];
#pragma unroll
    for (int d = 0; d < 30; ++d)
        o[d] = 0.0f;
    float m = -df32_inf();
    float l = 0.0f;
    const int tw = 2 * w_sp - 1;
    const int base_q = (qy + h_sp - 1) * tw + (qx + w_sp - 1);
    const unsigned char regq = shifted ? regs[q_tok] : 0;
    constexpr float LOG2E = 1.4426950408889634f;
    const float score_scale = df32_attn_scale * LOG2E;
    const float mask_penalty = -100.0f * LOG2E;
    const long long area = static_cast<long long>(h) * w;

    for (int first = 0; first < 256; first += 64) {
        for (int idx = tid; idx < 64 * 8; idx += 256) {
            const int j = idx >> 3;
            const int chunk = idx & 7;
            const int t = first + j;
            const int ky = t / w_sp;
            const int kx = t - ky * w_sp;
            int py = y0 + ky;
            int px = x0 + kx;
            if (shifted) {
                py += shift_y;
                px += shift_x;
                if (py >= padded_h)
                    py -= padded_h;
                if (px >= padded_w)
                    px -= padded_w;
            }
            const bool valid = py < h && px < w;
            float4 k4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 v4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (valid) {
                const long long pixel = static_cast<long long>(batch) * area + static_cast<long long>(py) * w + px;
                k4 = *reinterpret_cast<const float4 *>(qkv + pixel * 576 + 192 + head_slot + chunk * 4);
                v4 = *reinterpret_cast<const float4 *>(qkv + pixel * 576 + 384 + head_slot + chunk * 4);
            }
            *reinterpret_cast<float4 *>(ksh + j * 32 + chunk * 4) = k4;
            *reinterpret_cast<float4 *>(vsh + j * 32 + chunk * 4) = v4;
        }
        __syncthreads();
        if (valid_q) {
            for (int j = 0; j < 64; ++j) {
                const int t = first + j;
                const int ky = t / w_sp;
                const int kx = t - ky * w_sp;
                float dot = 0.0f;
#pragma unroll
                for (int d = 0; d < 30; ++d)
                    dot += q[d] * ksh[j * 32 + d];
                float score = dot * score_scale + bsh[base_q - (ky * tw + kx)] * LOG2E;
                if (shifted && regq != regs[t])
                    score += mask_penalty;
                if (score > m) {
                    const float alpha = exp2f(m - score);
                    l *= alpha;
#pragma unroll
                    for (int d = 0; d < 30; ++d)
                        o[d] *= alpha;
                    m = score;
                }
                const float p = exp2f(score - m);
                l += p;
#pragma unroll
                for (int d = 0; d < 30; ++d)
                    o[d] += p * vsh[j * 32 + d];
            }
        }
        __syncthreads();
    }
    if (!valid_q)
        return;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    const long long pixel = static_cast<long long>(batch) * area + static_cast<long long>(qpy) * w + qpx;
    float *dst = out + pixel * 192 + head_slot;
#pragma unroll
    for (int d = 0; d < 30; ++d)
        dst[d] = o[d] * inv;
    dst[30] = 0.0f;
    dst[31] = 0.0f;
}
