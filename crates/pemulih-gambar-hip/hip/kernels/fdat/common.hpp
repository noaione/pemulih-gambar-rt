// FDAT HIP pointwise, attention, depthwise, and normalization kernels for the
// half-storage modes (mixed and fp16). Matrix kernels live in kernels.hip
// (WMMA) and kernels_gfx10.hip (scalar fallback).
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

namespace {

constexpr int FDAT_CA_SPLITS = 128;
constexpr float FDAT_ATTN_SCALE = 0.18257418583505536f;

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

__device__ __forceinline__ float load_r(const void *p, long long i, int fp16) {
    return fp16 ? __half2float(static_cast<const half *>(p)[i]) : static_cast<const float *>(p)[i];
}

__device__ __forceinline__ void store_r(void *p, long long i, float v, int fp16) {
    if (fp16)
        static_cast<half *>(p)[i] = __float2half_rn(v);
    else
        static_cast<float *>(p)[i] = v;
}

__device__ __forceinline__ void layernorm_write(float (&v)[8], int heads, int lane, const float *gamma,
                                                const float *beta, half *norm, long long base) {
    const bool real = lane < 30;
    const float scale = 1.0f / (30.0f * float(heads));
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k)
        if (k < heads)
            sum += real ? v[k] : 0.0f;
    const float mean = warp_sum(sum) * scale;
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < heads) {
            v[k] = real ? v[k] - mean : 0.0f;
            sq += v[k] * v[k];
        }
    }
    const float inv = rsqrtf(warp_sum(sq) * scale + 1e-5f);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < heads) {
            const int slot = k * 32 + lane;
            const float nv = real ? v[k] * inv * gamma[slot] + beta[slot] : 0.0f;
            norm[base + k * 32] = __float2half_rn(nv);
        }
    }
}

} // namespace

// NCHW RGB -> NHWC with u x u pixel unshuffle and reflection pad up to a
// multiple of u. `lanes` pads the 3 * u * u channels.
extern "C" __global__ void fdat_pack(half *out, const void *in, int n, int h, int w, int fh, int fw, int u, int lanes,
                                     int fp16) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)n * fh * fw * lanes;
    if (idx >= total)
        return;
    const int pixel = int(idx / lanes);
    const int channel = int(idx - (long long)pixel * lanes);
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
        const long long at = ((long long)batch * 3 + c) * h * w + (long long)y * w + x;
        v = fp16 ? __half2float(static_cast<const half *>(in)[at]) : static_cast<const float *>(in)[at];
    }
    out[idx] = __float2half_rn(v);
}

// [height][width][8] pixels -> NCHW, dropping reflected padding.
extern "C" __global__ void fdat_unpack(void *out, const half *raw, const float *bias, int n, int height, int width,
                                       int oh, int ow, int fp16) {
    const long long total = (long long)n * oh * ow;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;
    const int local = int(idx % ((long long)oh * ow));
    const int batch = int(idx / ((long long)oh * ow));
    const long long pixel = (long long)batch * height * width + (long long)(local / ow) * width + local % ow;
    const half *px = raw + pixel * 8;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float v = __half2float(px[c]) + bias[c];
        const long long at = ((long long)batch * 3 + c) * oh * ow + local;
        if (fp16)
            static_cast<half *>(out)[at] = __float2half_rn(v);
        else
            static_cast<float *>(out)[at] = v;
    }
}

extern "C" __global__ void fdat_init_res(void *res, const half *first, const float *bias, int count, int S, int fp16) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const float v = __half2float(first[i]) + bias[i % S];
    store_r(res, i, v, fp16);
}

extern "C" __global__ void fdat_trunk_sum(half *out, const half *a, const void *res, int count, int fp16) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    out[i] = __float2half_rn(__half2float(a[i]) + load_r(res, i, fp16));
}

extern "C" __global__ void fdat_body_sum(half *out, const half *a, const half *b, const float *bias, int count,
                                         int S) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    out[i] = __float2half_rn(__half2float(a[i]) + __half2float(b[i]) + bias[i % S]);
}

// x += conv (when given), then norm = LN(x). One warp per token.
extern "C" __global__ void fdat_add_conv_norm(void *x, const half *conv, half *norm, const float *gamma,
                                              const float *beta, int tokens, int heads, int fp16) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int token = blockIdx.x * 8 + warp;
    if (token >= tokens)
        return;
    const int S = 32 * heads;
    const long long base = (long long)token * S + lane;
    float v[8] = {};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < heads) {
            const long long at = base + k * 32;
            float val = load_r(x, at, fp16);
            if (conv) {
                val += __half2float(conv[at]);
                store_r(x, at, val, fp16);
            }
            v[k] = lane < 30 ? val : 0.0f;
        }
    }
    layernorm_write(v, heads, lane, gamma, beta, norm, base);
}

// FC2 residual add: x (R) += add, out (half) = x, and optionally norm =
// LN(residual) from the unrounded FP32 value (matching the fused CUDA kernel).
extern "C" __global__ void fdat_fc2_add_norm(void *x, half *out, const float *add, half *norm, const float *gamma,
                                             const float *beta, int tokens, int heads, int fp16) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int token = blockIdx.x * 8 + warp;
    if (token >= tokens)
        return;
    const int S = 32 * heads;
    const long long base = (long long)token * S + lane;
    float v[8] = {};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < heads) {
            const long long at = base + k * 32;
            const float val = add ? load_r(x, at, fp16) + add[at] : load_r(x, at, fp16);
            if (add)
                store_r(x, at, val, fp16);
            if (out)
                out[at] = __float2half_rn(val);
            v[k] = lane < 30 ? val : 0.0f;
        }
    }
    if (norm)
        layernorm_write(v, heads, lane, gamma, beta, norm, base);
}

// GELU(depthwise 3x3) for `channels` channels. The weight layout is
// [part][tap][S], where part = channel / S and S is the head-padded width.
// `gelu` applies the half-mode GELU after the convolution (branch); smix uses 0.
// One block handles an 8x16 spatial tile and 64 channels per batch item with
// a shared halo, so each input pixel is fetched once for all 9 taps.
extern "C" __global__ void fdat_depthwise(half *out, const half *in, const float *weight, float *sums, int batch,
                                          int h, int w, int S, int channels, int gelu, int do_sums) {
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
            value = *reinterpret_cast<const uint4 *>(in + source * channels + group_ch + chunk * 8);
        }
        *reinterpret_cast<uint4 *>(sh + pix * 64 + chunk * 8) = value;
    }
    __syncthreads();
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int part = group_ch / S;
    const int local = group_ch - part * S + lane * 2;
    float2 wt[9];
#pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
        const float *at = weight + (part * 9 + tap) * S + local;
        wt[tap] = make_float2(at[0], at[1]);
    }
    float2 total = make_float2(0.0f, 0.0f);
    const half2 *sh2 = reinterpret_cast<const half2 *>(sh) + lane;
    const int stride2 = channels >> 1;
    for (int r = 0; r < 2; ++r) {
        const int py = warp * 2 + r;
        if (py >= row_valid)
            continue;
        const half2 *row_sh = sh2 + py * SH_W * 32;
        half2 *dst_row = reinterpret_cast<half2 *>(
                             out + (((long long)b * h + by + py) * w + bx) * channels + group_ch) +
                         lane;
#pragma unroll 2
        for (int px = 0; px < col_valid; ++px) {
            const half2 *p0 = row_sh + px * 32;
            float2 sum = make_float2(0.0f, 0.0f);
#pragma unroll
            for (int tap = 0; tap < 9; ++tap) {
                const int off = ((tap / 3) * SH_W + (tap % 3)) * 32;
                const float2 fv = __half22float2(p0[off]);
                sum.x += fv.x * wt[tap].x;
                sum.y += fv.y * wt[tap].y;
            }
            if (gelu) {
                sum.x = gelu_half(sum.x);
                sum.y = gelu_half(sum.y);
            }
            if (do_sums) {
                total.x += sum.x;
                total.y += sum.y;
            }
            dst_row[px * stride2] = __floats2half2_rn(sum.x, sum.y);
        }
    }
    if (do_sums) {
        red[warp][lane * 2] = total.x;
        red[warp][lane * 2 + 1] = total.y;
        __syncthreads();
        if (tid < 64) {
            const int c = group_ch + tid;
            if (c < channels) {
                float value = 0.0f;
#pragma unroll
                for (int w0 = 0; w0 < 8; ++w0)
                    value += red[w0][tid];
                atomicAdd(sums + (long long)b * S + c, value);
            }
        }
    }
}

extern "C" __global__ void fdat_zero(float *dst, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        dst[i] = 0.0f;
}


extern "C" __global__ void fdat_channel_map(float *cmap, const float *sums, const float *w1, const float *w2,
                                            int batch, int S, int aim, int area) {
    __shared__ float mean[256];
    __shared__ float hidden[256];
    const int tid = threadIdx.x;
    const int b = blockIdx.x;
    if (tid < S)
        mean[tid] = sums[(long long)b * S + tid] / float(area);
    __syncthreads();
    if (tid < aim) {
        float v = 0.0f;
        for (int i = 0; i < S; ++i)
            v += w1[tid * S + i] * mean[i];
        hidden[tid] = gelu_half(v);
    }
    __syncthreads();
    if (tid < S) {
        float v = 0.0f;
        for (int i = 0; i < aim; ++i)
            v += w2[tid * aim + i] * hidden[i];
        cmap[(long long)b * S + tid] = sigmoid(v);
    }
}

__device__ void fdat_gram_scalar_impl(float *partial, const half *q, const half *k, int batch, int heads, int area) {
    __shared__ float sq[64 * 32];
    __shared__ float sk[64 * 32];
    const int split = blockIdx.x;
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int S = 32 * heads;
    const int start = int((long long)split * area / FDAT_CA_SPLITS);
    const int end = int((long long)(split + 1) * area / FDAT_CA_SPLITS);
    const half *q_src = q + (long long)b * area * S + head * 32;
    const half *k_src = k + (long long)b * area * S + head * 32;
    float acc[4] = {};
    float qn = 0.0f, kn = 0.0f;
    for (int pos = start; pos < end; pos += 64) {
        const int count = min(64, end - pos);
        for (int idx = tid; idx < count * 32; idx += 256) {
            const int t = idx >> 5, c = idx & 31;
            const long long at = (long long)(pos + t) * S + c;
            sq[idx] = __half2float(q_src[at]);
            sk[idx] = __half2float(k_src[at]);
        }
        __syncthreads();
        for (int m = 0; m < 4; ++m) {
            const int p = tid + m * 256;
            if (p < 900) {
                for (int t = 0; t < count; ++t)
                    acc[m] += sq[t * 32 + p / 30] * sk[t * 32 + p % 30];
            }
        }
        if (tid < 30) {
            for (int t = 0; t < count; ++t) {
                qn += sq[t * 32 + tid] * sq[t * 32 + tid];
                kn += sk[t * 32 + tid] * sk[t * 32 + tid];
            }
        }
        __syncthreads();
    }
    float *dst = partial + (((long long)b * heads + head) * FDAT_CA_SPLITS + split) * 960;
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

extern "C" __global__ void fdat_channel_softmax(float *attn, const float *partial, const float *temperature,
                                                int heads) {
    const int head = blockIdx.x / 30;
    const int i = blockIdx.x % 30;
    const int b = blockIdx.y;
    const int lane = threadIdx.x;
    float g = 0.0f, qn = 0.0f, kn = 0.0f;
    const float *p = partial + ((long long)b * heads + head) * FDAT_CA_SPLITS * 960;
    for (int s = 0; s < FDAT_CA_SPLITS; ++s, p += 960) {
        qn += p[900 + i];
        if (lane < 30) {
            kn += p[930 + lane];
            g += p[i * 30 + lane];
        }
    }
    qn = fmaxf(sqrtf(qn), 1e-12f);
    kn = fmaxf(sqrtf(kn), 1e-12f);
    const float score = lane < 30 ? g / (qn * kn) * temperature[head] : -inf_f();
    const float top = warp_max(score);
    const float e = lane < 30 ? __expf(score - top) : 0.0f;
    const float sum = warp_sum(e);
    if (lane < 30)
        attn[((long long)b * heads + head) * 900 + i * 30 + lane] = e / sum;
}


extern "C" __global__ void fdat_interact_spatial(void *x_out, const void *x_in, const float *proj,
                                                 const half *branch, const float *proj_b, const float *cmap,
                                                 const float *gamma, const float *beta, half *norm, int tokens,
                                                 int heads, int h, int w, int fp16) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int token = blockIdx.x * 8 + warp;
    if (token >= tokens)
        return;
    const int S = 32 * heads;
    const long long base = (long long)token * S + lane;
    const int batch = token / (h * w);
    float v[8] = {}, p[8] = {}, c[8] = {};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < heads) {
            const long long at = base + k * 32;
            const int slot = k * 32 + lane;
            v[k] = load_r(x_in, at, fp16);
            p[k] = proj[at] + proj_b[slot];
            c[k] = __half2float(branch[at]);
        }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < heads) {
            const long long at = base + k * 32;
            const int slot = k * 32 + lane;
            const float val = v[k] + p[k] * cmap[(long long)batch * S + slot] + c[k];
            store_r(x_out, at, val, fp16);
            v[k] = lane < 30 ? val : 0.0f;
        }
    }
    layernorm_write(v, heads, lane, gamma, beta, norm, base);
}

extern "C" __global__ void fdat_interact_channel(void *x_out, const void *x_in, const float *proj,
                                                 const half *branch, const float *proj_b, const float *gate,
                                                 const float *gamma, const float *beta, half *norm, int tokens,
                                                 int heads, int fp16) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int token = blockIdx.x * 8 + warp;
    if (token >= tokens)
        return;
    const int S = 32 * heads;
    const long long base = (long long)token * S + lane;
    float v[8] = {}, p[8] = {};
    float dot = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < heads) {
            const long long at = base + k * 32;
            const int slot = k * 32 + lane;
            v[k] = load_r(x_in, at, fp16);
            p[k] = proj[at] + proj_b[slot];
            dot += p[k] * gate[slot];
        }
    }
    const float map = sigmoid(warp_sum(dot));
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < heads) {
            const long long at = base + k * 32;
            const float val = v[k] + p[k] + __half2float(branch[at]) * map;
            store_r(x_out, at, val, fp16);
            v[k] = lane < 30 ? val : 0.0f;
        }
    }
    layernorm_write(v, heads, lane, gamma, beta, norm, base);
}
