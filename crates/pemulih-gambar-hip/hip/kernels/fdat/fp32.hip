// FDAT FP32 reference path kernels (NHWC FP32 features, NCHW FP32 RGB I/O).
#include <hip/hip_runtime.h>
#include "../../common/fp32.hpp"

namespace {

constexpr float fdat_f32_attn_scale = 0.18257418583505536f;
constexpr int fdat_f32_splits = 128;

__device__ __forceinline__ float fdat_f32_gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
}

__device__ __forceinline__ float fdat_f32_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float fdat_f32_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float fdat_f32_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ float fdat_f32_inf() { return __int_as_float(0x7f800000); }

} // namespace

extern "C" __global__ void fdat_f32_pack(float *out, const float *in, int n, int h, int w, int fh, int fw, int u,
                                         int lanes) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(n) * fh * fw * lanes;
    if (idx >= total)
        return;
    const int pixel = static_cast<int>(idx / lanes);
    const int channel = static_cast<int>(idx - static_cast<long long>(pixel) * lanes);
    float v = 0.0f;
    if (channel < 3 * u * u) {
        const int batch = pixel / (fh * fw);
        const int local = pixel - batch * fh * fw;
        int y = (local / fw) * u + (channel / u) % u;
        int x = (local % fw) * u + channel % u;
        if (y >= h)
            y = 2 * (h - 1) - y;
        if (x >= w)
            x = 2 * (w - 1) - x;
        const int c = channel / (u * u);
        const long long at = (static_cast<long long>(batch) * 3 + c) * h * w + static_cast<long long>(y) * w + x;
        v = in[at];
    }
    out[idx] = v;
}

extern "C" __global__ void fdat_f32_unpack(float *out, const float *raw, const float *bias, int n, int height,
                                           int width, int oh, int ow) {
    const long long total = static_cast<long long>(n) * oh * ow;
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;
    const int local = static_cast<int>(idx % (static_cast<long long>(oh) * ow));
    const int batch = static_cast<int>(idx / (static_cast<long long>(oh) * ow));
    const long long pixel = static_cast<long long>(batch) * height * width +
                            static_cast<long long>(local / ow) * width + local % ow;
    const float *px = raw + pixel * 8;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const long long at = (static_cast<long long>(batch) * 3 + c) * oh * ow + local;
        out[at] = px[c] + bias[c];
    }
}

extern "C" __global__ void fdat_f32_sum(float *out, const float *a, const float *b, const float *bias, int count,
                                        int S) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    float v = a[i];
    if (b)
        v += b[i];
    if (bias)
        v += bias[i % S];
    out[i] = v;
}

template <int H> __device__ __forceinline__ void fdat_f32_norm_impl(float *out, float *x, const float *conv,
                                                                   const float *gamma, const float *beta,
                                                                   int tokens) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int token = blockIdx.x * 8 + warp;
    if (token >= tokens)
        return;
    constexpr int S = 32 * H;
    const bool real = lane < 30;
    const long long at = static_cast<long long>(token) * S + lane;
    float v[H];
#pragma unroll
    for (int k = 0; k < H; ++k) {
        float value = x[at + k * 32];
        if (conv) {
            value += conv[at + k * 32];
            x[at + k * 32] = value;
        }
        v[k] = value;
    }
    float sum = 0.0f, sq = 0.0f;
#pragma unroll
    for (int k = 0; k < H; ++k)
        sum += real ? v[k] : 0.0f;
    const float mean = fdat_f32_warp_sum(sum) * (1.0f / (30.0f * H));
#pragma unroll
    for (int k = 0; k < H; ++k) {
        v[k] = real ? v[k] - mean : 0.0f;
        sq += v[k] * v[k];
    }
    const float inv = rsqrtf(fdat_f32_warp_sum(sq) * (1.0f / (30.0f * H)) + 1e-5f);
#pragma unroll
    for (int k = 0; k < H; ++k) {
        const int slot = k * 32 + lane;
        out[at + k * 32] = real ? v[k] * inv * gamma[slot] + beta[slot] : 0.0f;
    }
}

extern "C" __global__ void fdat_f32_norm(float *out, float *x, const float *conv, const float *gamma,
                                         const float *beta, int tokens, int heads) {
    if (heads == 4)
        fdat_f32_norm_impl<4>(out, x, conv, gamma, beta, tokens);
    else if (heads == 6)
        fdat_f32_norm_impl<6>(out, x, conv, gamma, beta, tokens);
}

template <int H, bool Spatial>
__device__ __forceinline__ void fdat_f32_residual_impl(float *x, const float *x_in, const float *proj,
                                                       const float *proj_b, const float *cv, const float *gate,
                                                       float *out, const float *gamma, const float *beta,
                                                       int tokens, int area) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int token = blockIdx.x * 8 + warp;
    if (token >= tokens)
        return;
    constexpr int S = 32 * H;
    const bool real = lane < 30;
    const long long at = static_cast<long long>(token) * S + lane;
    float v[H], p[H], c[H];
#pragma unroll
    for (int k = 0; k < H; ++k) {
        v[k] = x_in[at + k * 32];
        p[k] = proj[at + k * 32] + proj_b[k * 32 + lane];
        c[k] = cv[at + k * 32];
    }
    if constexpr (Spatial) {
        const float *map = gate + static_cast<long long>(token / area) * S;
#pragma unroll
        for (int k = 0; k < H; ++k)
            v[k] += p[k] * map[k * 32 + lane] + c[k];
    } else {
        float dot = 0.0f;
#pragma unroll
        for (int k = 0; k < H; ++k)
            dot += p[k] * gate[k * 32 + lane];
        const float map = fdat_f32_sigmoid(fdat_f32_warp_sum(dot));
#pragma unroll
        for (int k = 0; k < H; ++k)
            v[k] += p[k] + c[k] * map;
    }
#pragma unroll
    for (int k = 0; k < H; ++k)
        x[at + k * 32] = v[k];
    float sum = 0.0f, sq = 0.0f;
#pragma unroll
    for (int k = 0; k < H; ++k)
        sum += real ? v[k] : 0.0f;
    const float mean = fdat_f32_warp_sum(sum) * (1.0f / (30.0f * H));
#pragma unroll
    for (int k = 0; k < H; ++k) {
        v[k] = real ? v[k] - mean : 0.0f;
        sq += v[k] * v[k];
    }
    const float inv = rsqrtf(fdat_f32_warp_sum(sq) * (1.0f / (30.0f * H)) + 1e-5f);
#pragma unroll
    for (int k = 0; k < H; ++k) {
        const int slot = k * 32 + lane;
        out[at + k * 32] = real ? v[k] * inv * gamma[slot] + beta[slot] : 0.0f;
    }
}

extern "C" __global__ void fdat_f32_residual(float *x, const float *x_in, const float *proj, const float *proj_b,
                                             const float *cv, const float *gate, float *out, const float *gamma,
                                             const float *beta, int tokens, int area, int heads, int spatial) {
    if (spatial) {
        if (heads == 4)
            fdat_f32_residual_impl<4, true>(x, x_in, proj, proj_b, cv, gate, out, gamma, beta, tokens, area);
        else if (heads == 6)
            fdat_f32_residual_impl<6, true>(x, x_in, proj, proj_b, cv, gate, out, gamma, beta, tokens, area);
    } else {
        if (heads == 4)
            fdat_f32_residual_impl<4, false>(x, x_in, proj, proj_b, cv, gate, out, gamma, beta, tokens, area);
        else if (heads == 6)
            fdat_f32_residual_impl<6, false>(x, x_in, proj, proj_b, cv, gate, out, gamma, beta, tokens, area);
    }
}

// Depthwise 3x3 over `planes` planar [batch][h][w][S] tensors. `branch`
// applies the exact GELU after the convolution and optionally pools the output
// into `sums`; otherwise the exact GELU is applied to the input before the
// convolution (the FFN mixer).
extern "C" __global__ void fdat_f32_depthwise(float *out, const float *in, const float *weight, float *sums,
                                              int batch_total, int h, int w, int S, int planes, int branch) {
    constexpr int TH = 8, TW = 8;
    constexpr int SH_H = TH + 2, SH_W = TW + 2;
    constexpr int HALO = SH_H * SH_W;
    __shared__ __align__(16) float sh[HALO * 64];
    __shared__ float red[8][64];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tiles_h = (h + TH - 1) / TH;
    const int b = blockIdx.z / tiles_h;
    const int by = (blockIdx.z - b * tiles_h) * TH;
    const int bx = blockIdx.y * TW;
    const int groups_per_plane = S / 64;
    const int plane = blockIdx.x / groups_per_plane;
    const int group = blockIdx.x - plane * groups_per_plane;
    const int group_ch = group * 64;
    const long long base = (static_cast<long long>(plane) * batch_total + b) * h * w * S + group_ch;
    const float *src = in + base;
    float *dst = out + base;
    for (int idx = tid; idx < HALO * 16; idx += 256) {
        const int chunk = idx & 15;
        const int pix = idx >> 4;
        const int hx = pix % SH_W;
        const int hy = pix / SH_W;
        const int gx = bx + hx - 1;
        const int gy = by + hy - 1;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (gx >= 0 && gx < w && gy >= 0 && gy < h) {
            v = *reinterpret_cast<const float4 *>(src + (static_cast<long long>(gy) * w + gx) * S + chunk * 4);
            if (!branch) {
                v.x = fdat_f32_gelu(v.x);
                v.y = fdat_f32_gelu(v.y);
                v.z = fdat_f32_gelu(v.z);
                v.w = fdat_f32_gelu(v.w);
            }
        }
        *reinterpret_cast<float4 *>(sh + pix * 64 + chunk * 4) = v;
    }
    __syncthreads();
    const int local = group_ch + lane * 2;
    const float *taps = weight + (static_cast<long long>(plane) * 9) * S + local;
    float w0[9], w1[9];
#pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
        w0[tap] = taps[tap * S];
        w1[tap] = taps[tap * S + 1];
    }
    float total0 = 0.0f, total1 = 0.0f;
    for (int p = warp; p < TH * TW; p += 8) {
        const int py = p / TW;
        const int px = p % TW;
        const int y = by + py;
        const int x = bx + px;
        if (y >= h || x >= w)
            continue;
        float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
        for (int tap = 0; tap < 9; ++tap) {
            const int ky = tap / 3;
            const int kx = tap % 3;
            const float2 v = *reinterpret_cast<const float2 *>(sh + ((py + ky) * SH_W + (px + kx)) * 64 + lane * 2);
            a0 += v.x * w0[tap];
            a1 += v.y * w1[tap];
        }
        if (branch) {
            a0 = fdat_f32_gelu(a0);
            a1 = fdat_f32_gelu(a1);
            total0 += a0;
            total1 += a1;
        }
        const long long at = (static_cast<long long>(y) * w + x) * S + lane * 2;
        *reinterpret_cast<float2 *>(dst + at) = make_float2(a0, a1);
    }
    if (branch && sums) {
        red[warp][lane * 2] = total0;
        red[warp][lane * 2 + 1] = total1;
        __syncthreads();
        if (tid < 64) {
            float value = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                value += red[i][tid];
            atomicAdd(sums + static_cast<long long>(b) * S + group_ch + tid, value);
        }
    }
}

extern "C" __global__ void fdat_f32_channel_map(float *cmap, const float *sums, const float *w1, const float *w2,
                                                int batch, int S, int aim, int area) {
    __shared__ float mean[256];
    __shared__ float hidden[256];
    const int tid = threadIdx.x;
    const int b = blockIdx.x;
    if (tid < S)
        mean[tid] = sums[static_cast<long long>(b) * S + tid] / static_cast<float>(area);
    __syncthreads();
    if (tid < aim) {
        float v = 0.0f;
        for (int i = 0; i < S; ++i)
            v += w1[tid * S + i] * mean[i];
        hidden[tid] = fdat_f32_gelu(v);
    }
    __syncthreads();
    if (tid < S) {
        float v = 0.0f;
        for (int i = 0; i < aim; ++i)
            v += w2[tid * aim + i] * hidden[i];
        cmap[static_cast<long long>(b) * S + tid] = fdat_f32_sigmoid(v);
    }
}

extern "C" __global__ void fdat_f32_gram(float *partial, const float *qkv, int n, int heads, int area) {
    __shared__ float sq[64 * 32];
    __shared__ float sk[64 * 32];
    const int split = blockIdx.x;
    const int head = blockIdx.y;
    const int batch = blockIdx.z;
    const int tid = threadIdx.x;
    const int S = 32 * heads;
    const int start = static_cast<int>(static_cast<long long>(split) * area / fdat_f32_splits);
    const int end = static_cast<int>(static_cast<long long>(split + 1) * area / fdat_f32_splits);
    const float *q_src = qkv + static_cast<long long>(batch) * area * S + head * 32;
    const float *k_src = q_src + static_cast<long long>(n) * area * S;
    float acc[4] = {};
    float qn = 0.0f, kn = 0.0f;
    for (int pos = start; pos < end; pos += 64) {
        const int count = min(64, end - pos);
        for (int idx = tid; idx < count * 32; idx += 256) {
            const long long at = static_cast<long long>(pos + (idx >> 5)) * S + (idx & 31);
            sq[idx] = q_src[at];
            sk[idx] = k_src[at];
        }
        __syncthreads();
        for (int m = 0; m < 4; ++m) {
            const int p = tid + m * 256;
            if (p >= 900)
                break;
            for (int t = 0; t < count; ++t)
                acc[m] += sq[t * 32 + p / 30] * sk[t * 32 + p % 30];
        }
        if (tid < 30) {
            for (int t = 0; t < count; ++t) {
                qn += sq[t * 32 + tid] * sq[t * 32 + tid];
                kn += sk[t * 32 + tid] * sk[t * 32 + tid];
            }
        }
        __syncthreads();
    }
    float *dst = partial + ((static_cast<long long>(batch) * heads + head) * fdat_f32_splits + split) * 960;
    if (tid < 30) {
        dst[900 + tid] = qn;
        dst[930 + tid] = kn;
    }
    for (int m = 0; m < 4; ++m) {
        const int p = tid + m * 256;
        if (p < 900)
            dst[p] = acc[m];
    }
}

extern "C" __global__ void fdat_f32_channel_softmax(float *attn, const float *partial, const float *temperature,
                                                    int heads) {
    const int head = blockIdx.x / 30;
    const int i = blockIdx.x % 30;
    const int batch = blockIdx.y;
    const int lane = threadIdx.x;
    float g = 0.0f, qn = 0.0f, kn = 0.0f;
    const float *p = partial + (static_cast<long long>(batch) * heads + head) * fdat_f32_splits * 960;
    for (int s = 0; s < fdat_f32_splits; ++s, p += 960) {
        qn += p[900 + i];
        if (lane < 30) {
            kn += p[930 + lane];
            g += p[i * 30 + lane];
        }
    }
    qn = fmaxf(sqrtf(qn), 1e-12f);
    kn = fmaxf(sqrtf(kn), 1e-12f);
    const float score = lane < 30 ? g / (qn * kn) * temperature[head] : -fdat_f32_inf();
    const float top = fdat_f32_warp_max(score);
    const float e = lane < 30 ? expf(score - top) : 0.0f;
    const float sum = fdat_f32_warp_sum(e);
    if (lane < 30)
        attn[(static_cast<long long>(batch) * heads + head) * 900 + i * 30 + lane] = e / sum;
}

extern "C" __global__ void fdat_f32_channel_apply(float *qkv, const float *attn, int n, int heads, int area) {
    __shared__ float vs[128 * 32];
    __shared__ float as[900];
    const int head = blockIdx.y;
    const int batch = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int S = 32 * heads;
    const int base = blockIdx.x * 128;
    const int count = min(128, area - base);
    if (count <= 0)
        return;
    float *dst = qkv + (static_cast<long long>(batch) * area + base) * S + head * 32;
    const float *src = dst + 2 * static_cast<long long>(n) * area * S;
    const float *am = attn + (static_cast<long long>(batch) * heads + head) * 900;
    for (int idx = tid; idx < 900; idx += 256)
        as[idx] = am[idx];
    for (int idx = tid; idx < count * 32; idx += 256)
        vs[idx] = src[static_cast<long long>(idx >> 5) * S + (idx & 31)];
    __syncthreads();
    for (int t = tid >> 5; t < count; t += 8) {
        float v = 0.0f;
        if (lane < 30) {
            for (int j = 0; j < 30; ++j)
                v += as[lane * 30 + j] * vs[t * 32 + j];
        }
        dst[static_cast<long long>(t) * S + lane] = v;
    }
}

extern "C" __global__ void fdat_f32_spatial(float *qkv, const float *table, int n, int h, int w, int heads) {
    __shared__ float ks[64 * 32];
    __shared__ float vs[64 * 32];
    const int windows_w = (w + 7) / 8;
    const int y0 = (blockIdx.x / windows_w) * 8;
    const int x0 = (blockIdx.x % windows_w) * 8;
    const int head = blockIdx.y;
    const int S = 32 * heads;
    const long long plane = static_cast<long long>(n) * h * w * S;
    float *base = qkv + static_cast<long long>(blockIdx.z) * h * w * S + head * 32;
    const int tid = threadIdx.x;
    for (int idx = tid; idx < 64 * 32; idx += 64) {
        const int y = y0 + (idx >> 8);
        const int x = x0 + ((idx >> 5) & 7);
        const bool valid = y < h && x < w;
        const float *src = valid ? base + (static_cast<long long>(y) * w + x) * S + (idx & 31) : base;
        ks[idx] = valid ? src[plane] : 0.0f;
        vs[idx] = valid ? src[2 * plane] : 0.0f;
    }
    __syncthreads();
    const int y = y0 + (tid >> 3);
    const int x = x0 + (tid & 7);
    if (y >= h || x >= w)
        return;
    float *dst = base + (static_cast<long long>(y) * w + x) * S;
    const float *bias = table + (head * 64 + tid) * 64;
    float q[30], score[64], top = -fdat_f32_inf(), sum = 0.0f;
#pragma unroll
    for (int d = 0; d < 30; ++d)
        q[d] = dst[d];
    for (int j = 0; j < 64; ++j) {
        float dot = 0.0f;
#pragma unroll
        for (int d = 0; d < 30; ++d)
            dot += q[d] * ks[j * 32 + d];
        score[j] = dot * fdat_f32_attn_scale + bias[j];
        top = fmaxf(top, score[j]);
    }
    for (int j = 0; j < 64; ++j) {
        score[j] = expf(score[j] - top);
        sum += score[j];
    }
#pragma unroll
    for (int d = 0; d < 30; ++d)
        q[d] = 0.0f;
    for (int j = 0; j < 64; ++j) {
#pragma unroll
        for (int d = 0; d < 30; ++d)
            q[d] += score[j] * vs[j * 32 + d];
    }
#pragma unroll
    for (int d = 0; d < 30; ++d)
        dst[d] = q[d] / sum;
}

extern "C" __global__ void fdat_f32_shuffle(float *out, const float *raw, const float *bias, int n, int h, int w,
                                            int raw_lanes, int lanes, int gelu) {
    const long long total = static_cast<long long>(n) * h * w * 4 * lanes;
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;
    const int at = static_cast<int>(idx / lanes);
    const int c = static_cast<int>(idx - static_cast<long long>(at) * lanes);
    const int pixel = at >> 2;
    const int row = pixel / w;
    float v = 0.0f;
    if (c < raw_lanes)
        v = raw[static_cast<long long>(at) * raw_lanes + c] + bias[c];
    if (gelu)
        v = fdat_f32_gelu(v);
    const long long dst = (static_cast<long long>(2 * row + ((at >> 1) & 1)) * 2 * w +
                           2 * (pixel - row * w) + (at & 1)) *
                              lanes +
                          c;
    out[dst] = v;
}
