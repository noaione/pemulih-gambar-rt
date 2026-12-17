// GateRV3 FP32 reference path kernels (session NHWC FP32 tensors and weights).
#pragma once
#include <hip/hip_runtime.h>
#include "../../common/fp32.hpp"

struct F32Op {
    const float* in[4];
    float* out;
    const float* wt[3];
    int c[4];
    int oc, h, w, n, ih, iw, kind, scratch;
};

constexpr int kBias = 18;

__device__ float mish_f32(float x) { return x * tanhf(log1pf(expf(x))); }
__device__ float sigmoid_f32(float x) { return 1.0f / (1.0f + expf(-x)); }

template<int kw, int kh, int offset>
__device__ float inception_band(const F32Op& o, int p, int x, int y, int c, int k, int band, int part) {
    float result = o.wt[1][part * band + k];
    const float* base = o.in[0] + (long long)p * o.c[0] + o.oc + c;
    #pragma unroll
    for (int dy = -kh / 2; dy <= kh / 2; ++dy) {
        if (y + dy < 0 || y + dy >= o.h) continue;
        #pragma unroll
        for (int dx = -kw / 2; dx <= kw / 2; ++dx) {
            if (x + dx < 0 || x + dx >= o.w) continue;
            const int tap = (dy + kh / 2) * kw + dx + kw / 2;
            result = fmaf(base[(long long)(dy * o.w + dx) * o.c[0]], o.wt[0][(offset + tap) * band + k], result);
        }
    }
    return result;
}

// One thread per output element (planar [N, 3, H, W] for Rgb, NHWC otherwise).
__device__ void ops_f32_body(const F32Op& o) {
    const int pixels = o.h * o.w;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (o.kind == 16) { // Rgb
        if (i >= (long long)o.n * 3 * pixels) return;
        const int p = int(i % pixels), nc = int(i / pixels);
        const int image = nc / 3, c = nc % 3;
        o.out[i] = fmaf(o.wt[0][c], o.in[1][i], o.in[0][(image * pixels + p) * o.c[0] + c]);
        return;
    }
    if (i >= (long long)o.n * pixels * o.oc) return;
    const int c = int(i % o.oc), p = int(i / o.oc);
    const int x = p % o.w, y = p / o.w % o.h;
    const float* a = o.in[0] + (long long)p * o.c[0];
    float v = 0.0f;
    switch (o.kind) {
    case 0: { // Pack: planar RGB into eight channels
        const int image = p / pixels;
        v = c < 3 ? o.in[0][(image * 3 + c) * pixels + p % pixels] : 0.0f;
        break;
    }
    case 3: { // Local gate: products of two grouped 3x3 convolutions over channel pairs
        const int C = o.oc, stride = 2 * C, e = c & ~1;
        float left = o.wt[1][c], right = o.wt[1][C + c];
        for (int dy = -1; dy <= 1; ++dy) {
            if (y + dy < 0 || y + dy >= o.h) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                if (x + dx < 0 || x + dx >= o.w) continue;
                const float* src = o.in[0] + (long long)(p + dy * o.w + dx) * stride;
                const float* k = o.wt[0] + ((dy + 1) * 3 + dx + 1) * 2 * stride;
                left = fmaf(src[e], k[c], left);
                left = fmaf(src[e + 1], k[stride + c], left);
                right = fmaf(src[C + e], k[C + c], right);
                right = fmaf(src[C + e + 1], k[stride + C + c], right);
            }
        }
        v = left * right;
        break;
    }
    case 5: { // LocalSkip
        const int image = p / pixels;
        v = fmaf(a[c] * o.in[1][image * o.c[1] + c], o.wt[0][c], o.in[2][(long long)p * o.c[2] + c]);
        break;
    }
    case 6: { // Inception: mish(g) * [identity | 3x3 | 1x11 | 11x1]
        // Remap so each warp covers a single part: identity elements, then each band's.
        const int band = o.oc / 12, identity = o.oc - 3 * band;
        const long long total = (long long)o.n * pixels;
        int q, cc, part = -1, k = 0;
        if (i < total * identity) {
            q = int(i / identity);
            cc = int(i % identity);
        } else {
            const long long j = i - total * identity;
            part = int(j / (total * band));
            const long long r = j % (total * band);
            q = int(r / band);
            k = int(r % band);
            cc = identity + part * band + k;
        }
        const int qx = q % o.w, qy = q / o.w % o.h;
        const float* g = o.in[0] + (long long)q * o.c[0];
        float value;
        if (part < 0)
            value = g[o.oc + cc];
        else if (part == 0)
            value = inception_band<3, 3, 0>(o, q, qx, qy, cc, k, band, 0);
        else if (part == 1)
            value = inception_band<11, 1, 9>(o, q, qx, qy, cc, k, band, 1);
        else
            value = inception_band<1, 11, 20>(o, q, qx, qy, cc, k, band, 2);
        o.out[(long long)q * o.oc + cc] = mish_f32(g[cc]) * value;
        return;
    }
    case 7: // GlobalSkip
        v = mish_f32(a[c]);
        if (o.in[1]) v = fmaf(v, o.wt[0][c], o.in[1][(long long)p * o.c[1] + c]);
        break;
    case 8: { // Space to depth: channel 4k + q reads channel k of the 2x2 cell
        const int q = c % 4, image = p / pixels;
        const int sy = 2 * y + q / 2, sx = 2 * x + q % 2;
        v = o.in[0][((long long)(image * o.ih + sy) * o.iw + sx) * o.c[0] + c / 4];
        break;
    }
    case 9: { // Concat
        int channel = c;
        for (int j = 0; j < 4 && o.in[j]; ++j) {
            if (channel < o.c[j]) {
                v = o.in[j][(long long)p * o.c[j] + channel];
                break;
            }
            channel -= o.c[j];
        }
        break;
    }
    case 10: // Silu
        v = a[c] * sigmoid_f32(a[c]);
        break;
    case 11: { // Span
        const float s = a[c];
        v = (s + o.in[1][(long long)p * o.c[1] + c]) * (sigmoid_f32(s) - 0.5f);
        break;
    }
    case 12: { // Depthwise 3x3 on the last oc input channels
        const int channel = o.c[0] - o.oc + c;
        v = o.wt[1][c];
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                if (x + dx < 0 || x + dx >= o.w || y + dy < 0 || y + dy >= o.h) continue;
                v = fmaf(o.in[0][(long long)(p + dy * o.w + dx) * o.c[0] + channel],
                         o.wt[0][c + ((dy + 1) * 3 + dx + 1) * o.oc], v);
            }
        break;
    }
    case 14: { // Gate: mish(g) * [identity | attention]
        const int identity = o.oc - o.c[1];
        const float value = c < identity ? a[o.oc + c] : o.in[1][(long long)p * o.c[1] + c - identity];
        v = mish_f32(a[c]) * value;
        break;
    }
    case 15: // Add
        v = a[c] + o.in[1][(long long)p * o.c[1] + c];
        break;
    case 17: { // Depth to space followed by a skip
        const int half_c = o.oc - o.c[1];
        if (c >= half_c) {
            v = o.in[1][(long long)p * o.c[1] + c - half_c];
        } else {
            const int image = p / pixels;
            const int src = (image * o.ih + y / 2) * o.iw + x / 2;
            v = o.in[0][(long long)src * o.c[0] + 4 * c + 2 * (y % 2) + x % 2];
        }
        break;
    }
    case kBias: // In-place convolution bias
        v = a[c] + o.wt[0][c];
        break;
    }
    o.out[i] = v;
}

// RMSNorm (kind 2), or a LocalSkip (5) / GlobalSkip (7) residual fused with the RMSNorm after
// it: the residual goes to in[3] and the norm to out, with norm weights in wt[1] and wt[2].
// One warp per pixel; at most 512 channels.
__device__ void rms_f32_body(const F32Op& o) {
    constexpr int steps = 16;
    const int lane = threadIdx.x % 32;
    const long long p = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (p >= (long long)o.n * o.h * o.w) return;
    const float* x = o.in[0] + p * o.oc;
    const bool fused = o.kind != 2;
    float values[steps];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < steps; ++i) {
        const int c = lane + 32 * i;
        if (c >= o.oc) break;
        float v = x[c];
        if (o.kind == 5) {
            const long long image = p / (o.h * o.w);
            v = fmaf(v * o.in[1][image * o.oc + c], o.wt[0][c], o.in[2][p * o.oc + c]);
        } else if (o.kind == 7) {
            v = mish_f32(v);
            if (o.in[1]) v = fmaf(v, o.wt[0][c], o.in[1][p * o.oc + c]);
        }
        if (fused) const_cast<float*>(o.in[3])[p * o.oc + c] = v;
        values[i] = v;
        sum = fmaf(v, v, sum);
    }
    for (int delta = 16; delta; delta /= 2) sum += __shfl_xor(sum, delta, 32);
    const float inverse = 1.0f / (sqrtf(sum / o.oc) + 1.0e-6f);
    const float* scale = fused ? o.wt[1] : o.wt[0];
    const float* shift = fused ? o.wt[2] : o.wt[1];
    #pragma unroll
    for (int i = 0; i < steps; ++i) {
        const int c = lane + 32 * i;
        if (c >= o.oc) break;
        o.out[p * o.oc + c] = fmaf(values[i] * inverse, scale[c], shift[c]);
    }
}

// Spatial mean into `out` [N, C]: blocks of 256 threads cover (image, 32 channels).
__device__ void mean_f32_body(const F32Op& o) {
    __shared__ float partial[8][33];
    const int image = blockIdx.y, c = blockIdx.x * 32 + threadIdx.x % 32, row = threadIdx.x / 32;
    const int pixels = o.ih * o.iw;
    float sum = 0.0f;
    if (c < o.oc)
        for (int p = row; p < pixels; p += 8) sum += o.in[0][((long long)image * pixels + p) * o.oc + c];
    partial[row][threadIdx.x % 32] = sum;
    __syncthreads();
    if (row != 0 || c >= o.oc) return;
    for (int j = 1; j < 8; ++j) sum += partial[j][threadIdx.x];
    o.out[image * o.oc + c] = sum / float(pixels);
}

// Channel projection of the means: one warp per (image, output channel).
__device__ void project_f32_body(const F32Op& o) {
    const int lane = threadIdx.x % 32;
    const int item = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (item >= o.n * o.oc) return;
    const int image = item / o.oc, c = item % o.oc;
    float sum = 0.0f;
    for (int k = lane; k < o.oc; k += 32) sum = fmaf(o.in[0][image * o.oc + k], o.wt[0][c * o.oc + k], sum);
    for (int delta = 16; delta; delta /= 2) sum += __shfl_xor(sum, delta, 32);
    if (lane == 0) o.out[image * o.oc + c] = sum + o.wt[1][c];
}

// Spatial attention with 32-wide heads over [q | k | v] (c[0] = 3 * oc): one block of 64
// threads per (image, head, 64 queries), one query per thread, online softmax.
__device__ void attention_f32_body(const F32Op& o) {
    constexpr int chunk = 64, dim = 32;
    __shared__ float keys[chunk][dim + 1];
    __shared__ float values[chunk][dim + 1];
    const int tokens = o.h * o.w, heads = o.oc / dim;
    const int blocks = (tokens + chunk - 1) / chunk;
    const int image = blockIdx.x / (blocks * heads);
    const int head = blockIdx.x / blocks % heads;
    const int lane = threadIdx.x;
    const int query = blockIdx.x % blocks * chunk + lane;
    const bool active = query < tokens;
    const int stride = o.c[0];
    const float* base = o.in[0] + (long long)image * tokens * stride + head * dim;
    float q[dim], acc[dim];
    for (int k = 0; k < dim; ++k) {
        q[k] = active ? base[(long long)query * stride + k] * 0.17677669529663687f : 0.0f;
        acc[k] = 0.0f;
    }
    float running = -__int_as_float(0x7f800000), denominator = 0.0f;
    for (int start = 0; start < tokens; start += chunk) {
        const int count = min(tokens - start, chunk);
        for (int i = lane; i < count * dim; i += chunk) {
            const float* token = base + (long long)(start + i / dim) * stride + i % dim;
            keys[i / dim][i % dim] = token[o.oc];
            values[i / dim][i % dim] = token[2 * o.oc];
        }
        __syncthreads();
        for (int j = 0; j < count; ++j) {
            float score = 0.0f;
            for (int k = 0; k < dim; ++k) score = fmaf(q[k], keys[j][k], score);
            const float next = fmaxf(running, score);
            const float factor = expf(running - next), weight = expf(score - next);
            denominator = fmaf(denominator, factor, weight);
            for (int k = 0; k < dim; ++k) acc[k] = fmaf(weight, values[j][k], acc[k] * factor);
            running = next;
        }
        __syncthreads();
    }
    if (!active) return;
    float* out = o.out + ((long long)image * tokens + query) * o.oc + head * dim;
    for (int k = 0; k < dim; ++k) out[k] = acc[k] / denominator;
}

// 3x3 convolution with 32 input and 32 output channels (OHWI weights), bias fused. One block
// per 16x32 pixels; each thread computes all 32 outputs of two pixels 16 rows apart. Input
// channels are staged eight at a time so the padded input tile and weights fit in shared memory.
__device__ void conv3x3_32_body(const F32Op& o) {
    constexpr int tw = 16, th = 32, hw = tw + 2, hh = th + 2, part = 8, stride = part + 1;
    __shared__ float input[hh * hw * stride];
    __shared__ float4 weights[9 * part * 8];
    const int tx = threadIdx.x % tw, ty = threadIdx.x / tw;
    const int x0 = blockIdx.x * tw, y0 = blockIdx.y * th, image = blockIdx.z;
    const float* x = o.in[0] + (long long)image * o.h * o.w * 32;
    float acc[2][32];
    #pragma unroll
    for (int c = 0; c < 32; ++c) acc[0][c] = acc[1][c] = o.wt[1] ? o.wt[1][c] : 0.0f;
    for (int base = 0; base < 32; base += part) {
        __syncthreads();
        for (int i = threadIdx.x; i < hh * hw * part; i += blockDim.x) {
            const int ci = i % part, pixel = i / part;
            const int gy = y0 + pixel / hw - 1, gx = x0 + pixel % hw - 1;
            const bool inside = gy >= 0 && gy < o.h && gx >= 0 && gx < o.w;
            input[pixel * stride + ci] = inside ? x[(gy * o.w + gx) * 32 + base + ci] : 0.0f;
        }
        float* w = reinterpret_cast<float*>(weights);
        for (int i = threadIdx.x; i < 9 * part * 32; i += blockDim.x) {
            const int ci = i % part, tap = i / part % 9, co = i / (part * 9);
            w[(tap * part + ci) * 32 + co] = o.wt[0][(co * 9 + tap) * 32 + base + ci];
        }
        __syncthreads();
        #pragma unroll 1
        for (int tap = 0; tap < 9; ++tap) {
            const float* top = input + ((ty + tap / 3) * hw + tx + tap % 3) * stride;
            const float* bottom = top + 16 * hw * stride;
            #pragma unroll
            for (int ci = 0; ci < part; ++ci) {
                const float a = top[ci], b = bottom[ci];
                const float4* wv = weights + (tap * part + ci) * 8;
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const float4 k = wv[q];
                    acc[0][4 * q] = fmaf(a, k.x, acc[0][4 * q]);
                    acc[0][4 * q + 1] = fmaf(a, k.y, acc[0][4 * q + 1]);
                    acc[0][4 * q + 2] = fmaf(a, k.z, acc[0][4 * q + 2]);
                    acc[0][4 * q + 3] = fmaf(a, k.w, acc[0][4 * q + 3]);
                    acc[1][4 * q] = fmaf(b, k.x, acc[1][4 * q]);
                    acc[1][4 * q + 1] = fmaf(b, k.y, acc[1][4 * q + 1]);
                    acc[1][4 * q + 2] = fmaf(b, k.z, acc[1][4 * q + 2]);
                    acc[1][4 * q + 3] = fmaf(b, k.w, acc[1][4 * q + 3]);
                }
            }
        }
    }
    const int gx = x0 + tx;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int gy = y0 + ty + 16 * r;
        if (gx >= o.w || gy >= o.h) continue;
        float4* out = reinterpret_cast<float4*>(o.out + ((long long)(image * o.h + gy) * o.w + gx) * 32);
        #pragma unroll
        for (int q = 0; q < 8; ++q)
            out[q] = make_float4(acc[r][4 * q], acc[r][4 * q + 1], acc[r][4 * q + 2], acc[r][4 * q + 3]);
    }
}


extern "C" __global__ void gaterv3_ops_f32(const F32Op *p) { ops_f32_body(*p); }
extern "C" __global__ void gaterv3_rms_f32(const F32Op *p) { rms_f32_body(*p); }
extern "C" __global__ void gaterv3_mean_f32(const F32Op *p) { mean_f32_body(*p); }
extern "C" __global__ void gaterv3_project_f32(const F32Op *p) { project_f32_body(*p); }
extern "C" __global__ void gaterv3_attention_f32(const F32Op *p) { attention_f32_body(*p); }
extern "C" __global__ void __launch_bounds__(256) gaterv3_conv3x3_32_f32(const F32Op *p) { conv3x3_32_body(*p); }
