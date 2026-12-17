// MoSR HIP pointwise/depthwise/upsample kernels for the NHWC half path.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

namespace {

__device__ __forceinline__ float fast_mish(float value) {
    if (value > 20.f)
        return value;
    const float e = __expf(value), n = e * (e + 2.f);
    return value * __fdividef(n, n + 2.f);
}

__device__ __forceinline__ float fast_sigmoid(float value) { return 1.f / (1.f + __expf(-value)); }

__device__ __forceinline__ float warp_sum(float sum) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
        sum += __shfl_xor(sum, offset, 32);
    return sum;
}

__device__ __forceinline__ float value_of(float v) { return v; }
__device__ __forceinline__ float value_of(half v) { return __half2float(v); }
__device__ __forceinline__ void write_value(float *out, size_t idx, float v) { out[idx] = v; }
__device__ __forceinline__ void write_value(half *out, size_t idx, float v) { out[idx] = __float2half_rn(v); }

template <class Rgb>
__device__ void pack_rgb_nhwc_impl(half *out, const Rgb *in, int h, int w, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;
    const int c = idx & 7, pixel = idx >> 3;
    if (c >= 3) {
        out[idx] = __float2half_rn(0.f);
        return;
    }
    const int hw = h * w, n = pixel / hw, p = pixel % hw;
    out[idx] = __float2half_rn(value_of(in[(size_t(n) * 3 + c) * hw + p]));
}

__device__ void plain_gate_vec8(half *gated, const half *projected, const float *fc1_bias, int dim, int hidden,
                                int fc1_stride, int gated_stride, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;
    const int groups = (hidden - dim) >> 3;
    const int g_idx = idx % groups, pixel = idx / groups;
    const int c = g_idx << 3;
    const half *row_in = projected + size_t(pixel) * fc1_stride;
    const uint4 g_u = *reinterpret_cast<const uint4 *>(row_in + c);
    const uint4 v_u = *reinterpret_cast<const uint4 *>(row_in + hidden + c);
    const half2 *g_h = reinterpret_cast<const half2 *>(&g_u);
    const half2 *v_h = reinterpret_cast<const half2 *>(&v_u);
    uint4 out_u;
    half2 *out_h = reinterpret_cast<half2 *>(&out_u);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 gf = __half22float2(g_h[j]);
        const float2 vf = __half22float2(v_h[j]);
        const int cj = c + 2 * j;
        out_h[j] = __floats2half2_rn(fast_mish(gf.x + fc1_bias[cj]) * (vf.x + fc1_bias[hidden + cj]),
                                     fast_mish(gf.y + fc1_bias[cj + 1]) * (vf.y + fc1_bias[hidden + cj + 1]));
    }
    *reinterpret_cast<uint4 *>(gated + size_t(pixel) * gated_stride + c) = out_u;
}

__device__ void plain_gate_generic(half *gated, const half *projected, const float *fc1_bias, int dim, int hidden,
                                   int fc1_stride, int gated_stride, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;
    const int plain = hidden - dim;
    const int c = idx % plain, pixel = idx / plain;
    const half *row_in = projected + size_t(pixel) * fc1_stride;
    const float g = __half2float(row_in[c]) + fc1_bias[c];
    const float v = __half2float(row_in[hidden + c]) + fc1_bias[hidden + c];
    gated[size_t(pixel) * gated_stride + c] = __float2half_rn(fast_mish(g) * v);
    if (c == 0 && gated_stride > hidden) {
        for (int pad = hidden; pad < gated_stride; ++pad)
            gated[size_t(pixel) * gated_stride + pad] = __float2half_rn(0.f);
    }
}

template <int FixedK>
__device__ void dw_gate_8ch(half *gated, const half *projected, const float *fc1_bias, const float *dw_weight,
                            const float *dw_bias, int dim, int hidden, int fc1_stride, int gated_stride, int h, int w,
                            int tiles_x) {
    constexpr int radius = FixedK >> 1;
    constexpr int smem_w = 16 + 2 * radius;
    __shared__ float4 smem[smem_w * smem_w * 2];
    const int tile_idx = blockIdx.x;
    const int tx_tile = tile_idx % tiles_x;
    const int ty_tile = tile_idx / tiles_x;
    const int ch0 = blockIdx.y << 3;
    const int image = blockIdx.z;
    const int tid = threadIdx.x;
    const int tx = tid & 15, ty = tid >> 4;
    const int y0 = ty_tile * 16 - radius;
    const int x0 = tx_tile * 16 - radius;
    const int in_ch0 = 2 * hidden - dim + ch0;
    const int g_ch0 = (hidden - dim) + ch0;
    float b[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
        b[j] = fc1_bias[in_ch0 + j];
    for (int i = tid; i < smem_w * smem_w; i += 256) {
        const int sy = i / smem_w, sx = i % smem_w;
        const int gy = y0 + sy, gx = x0 + sx;
        float4 lo = make_float4(0.f, 0.f, 0.f, 0.f), hi = make_float4(0.f, 0.f, 0.f, 0.f);
        if (unsigned(gy) < unsigned(h) && unsigned(gx) < unsigned(w)) {
            const size_t pix = (size_t(image) * h + gy) * w + gx;
            const uint4 raw = *reinterpret_cast<const uint4 *>(projected + pix * fc1_stride + in_ch0);
            const half2 *hp = reinterpret_cast<const half2 *>(&raw);
            const float2 f0 = __half22float2(hp[0]), f1 = __half22float2(hp[1]);
            const float2 f2 = __half22float2(hp[2]), f3 = __half22float2(hp[3]);
            lo = make_float4(f0.x + b[0], f0.y + b[1], f1.x + b[2], f1.y + b[3]);
            hi = make_float4(f2.x + b[4], f2.y + b[5], f3.x + b[6], f3.y + b[7]);
        }
        smem[2 * i] = lo;
        smem[2 * i + 1] = hi;
    }
    __syncthreads();
    const int y = ty_tile * 16 + ty, x = tx_tile * 16 + tx;
    if (y >= h || x >= w)
        return;
    constexpr int taps = FixedK * FixedK;
    float acc[8] = {};
    const float *wp = dw_weight + size_t(ch0) * taps;
#pragma unroll 1
    for (int ky = 0; ky < FixedK; ++ky) {
        const float4 *row = smem + ((ty + ky) * smem_w + tx) * 2;
#pragma unroll 1
        for (int kx = 0; kx < FixedK; ++kx) {
            const float4 s0 = row[2 * kx], s1 = row[2 * kx + 1];
            const int tap = ky * FixedK + kx;
            acc[0] = fmaf(wp[0 * taps + tap], s0.x, acc[0]);
            acc[1] = fmaf(wp[1 * taps + tap], s0.y, acc[1]);
            acc[2] = fmaf(wp[2 * taps + tap], s0.z, acc[2]);
            acc[3] = fmaf(wp[3 * taps + tap], s0.w, acc[3]);
            acc[4] = fmaf(wp[4 * taps + tap], s1.x, acc[4]);
            acc[5] = fmaf(wp[5 * taps + tap], s1.y, acc[5]);
            acc[6] = fmaf(wp[6 * taps + tap], s1.z, acc[6]);
            acc[7] = fmaf(wp[7 * taps + tap], s1.w, acc[7]);
        }
    }
    const size_t pix = (size_t(image) * h + y) * w + x;
    const uint4 g_raw = *reinterpret_cast<const uint4 *>(projected + pix * fc1_stride + g_ch0);
    const half2 *g_h = reinterpret_cast<const half2 *>(&g_raw);
    uint4 out_u;
    half2 *out_h = reinterpret_cast<half2 *>(&out_u);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 gf = __half22float2(g_h[j]);
        const int c0 = 2 * j, c1 = 2 * j + 1;
        out_h[j] = __floats2half2_rn(
            fast_mish(gf.x + fc1_bias[g_ch0 + c0]) * (acc[c0] + dw_bias[ch0 + c0]),
            fast_mish(gf.y + fc1_bias[g_ch0 + c1]) * (acc[c1] + dw_bias[ch0 + c1]));
    }
    *reinterpret_cast<uint4 *>(gated + pix * gated_stride + g_ch0) = out_u;
}

__device__ void dw_gate_generic(half *gated, const half *projected, const float *fc1_bias, const float *dw_weight,
                                const float *dw_bias, int dim, int hidden, int fc1_stride, int gated_stride, int ksize,
                                int h, int w, int tiles_x) {
    __shared__ float4 smem[46 * 46];
    const int tile_idx = blockIdx.x;
    const int tx_tile = tile_idx % tiles_x, ty_tile = tile_idx / tiles_x;
    const int ch0 = blockIdx.y * 4, image = blockIdx.z;
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int radius = ksize >> 1, smem_w = 16 + 2 * radius;
    const int y0 = ty_tile * 16 - radius, x0 = tx_tile * 16 - radius;
    const int in_ch0 = 2 * hidden - dim + ch0, g_ch0 = (hidden - dim) + ch0;
    const float b0 = fc1_bias[in_ch0], b1 = fc1_bias[in_ch0 + 1], b2 = fc1_bias[in_ch0 + 2],
                b3 = fc1_bias[in_ch0 + 3];
    for (int i = tid; i < smem_w * smem_w; i += 256) {
        const int sy = i / smem_w, sx = i % smem_w;
        const int gy = y0 + sy, gx = x0 + sx;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (unsigned(gy) < unsigned(h) && unsigned(gx) < unsigned(w)) {
            const size_t pix = (size_t(image) * h + gy) * w + gx;
            const half *p = projected + pix * fc1_stride + in_ch0;
            v = make_float4(__half2float(p[0]) + b0, __half2float(p[1]) + b1, __half2float(p[2]) + b2,
                            __half2float(p[3]) + b3);
        }
        smem[i] = v;
    }
    __syncthreads();
    const int y = ty_tile * 16 + ty, x = tx_tile * 16 + tx;
    if (y >= h || x >= w)
        return;
    const int taps = ksize * ksize;
    const float *w0 = dw_weight + size_t(ch0) * taps, *w1 = dw_weight + size_t(ch0 + 1) * taps,
                *w2 = dw_weight + size_t(ch0 + 2) * taps, *w3 = dw_weight + size_t(ch0 + 3) * taps;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int ky = 0; ky < ksize; ++ky) {
        const float4 *row = smem + (ty + ky) * smem_w + tx;
        for (int kx = 0; kx < ksize; ++kx) {
            const float4 s = row[kx];
            const int tap = ky * ksize + kx;
            a0 = fmaf(w0[tap], s.x, a0);
            a1 = fmaf(w1[tap], s.y, a1);
            a2 = fmaf(w2[tap], s.z, a2);
            a3 = fmaf(w3[tap], s.w, a3);
        }
    }
    a0 += dw_bias[ch0];
    a1 += dw_bias[ch0 + 1];
    a2 += dw_bias[ch0 + 2];
    a3 += dw_bias[ch0 + 3];
    const size_t pix = (size_t(image) * h + y) * w + x;
    const half *p = projected + pix * fc1_stride + g_ch0;
    half *o = gated + pix * gated_stride + g_ch0;
    o[0] = __float2half_rn(fast_mish(__half2float(p[0]) + fc1_bias[g_ch0]) * a0);
    o[1] = __float2half_rn(fast_mish(__half2float(p[1]) + fc1_bias[g_ch0 + 1]) * a1);
    o[2] = __float2half_rn(fast_mish(__half2float(p[2]) + fc1_bias[g_ch0 + 2]) * a2);
    o[3] = __float2half_rn(fast_mish(__half2float(p[3]) + fc1_bias[g_ch0 + 3]) * a3);
}

// k7 depthwise gate: 32-channel blocks, 16x8 output tiles, coalesced channel
// chunks for input/output transactions, transposed FP32 weights in LDS.
__device__ void dw_gate_k7_group32(half *gated, const half *projected, const float *fc1_bias,
                                   const float *dw_weight, const float *dw_bias, int dim, int hidden, int fc1_stride,
                                   int gated_stride, int h, int w, int tiles_x) {
    constexpr int FixedK = 7;
    constexpr int radius = FixedK >> 1;
    constexpr int tile_w = 16, tile_h = 8;
    constexpr int halo_w = tile_w + 2 * radius, halo_h = tile_h + 2 * radius;
    constexpr int halo_pix = halo_w * halo_h;
    constexpr int taps = FixedK * FixedK;
    constexpr int group_ch = 32, group_chunks = 4;
    __shared__ __align__(16) half smem[halo_pix * group_ch];
    __shared__ __align__(16) float ws[taps * group_ch];
    const int tile_idx = blockIdx.x;
    const int tx_tile = tile_idx % tiles_x;
    const int ty_tile = tile_idx / tiles_x;
    const int ch_group = blockIdx.y * group_ch;
    if (ch_group >= dim)
        return;
    const int chunks_here = min(group_chunks, (dim - ch_group) / 8);
    const int image = blockIdx.z;
    const int tid = threadIdx.x;
    const int chunk = tid & 3;
    const int pix_lane = tid >> 2;
    const int y0 = ty_tile * tile_h - radius;
    const int x0 = tx_tile * tile_w - radius;
    const int in_ch0 = 2 * hidden - dim + ch_group;
    const int g_ch0 = (hidden - dim) + ch_group;
    for (int i = tid; i < taps * group_ch; i += 256) {
        const int tap = i / group_ch, c = i - tap * group_ch;
        const int ch = ch_group + c;
        float v = 0.f;
        if (c < chunks_here * 8 && ch < dim)
            v = dw_weight[size_t(ch) * taps + tap];
        ws[i] = v;
    }
    for (int i = tid; i < halo_pix * group_chunks; i += 256) {
        const int pix = i >> 2, chk = i & 3;
        const int sy = pix / halo_w, sx = pix - sy * halo_w;
        const int gy = y0 + sy, gx = x0 + sx;
        uint4 value{};
        if (chk < chunks_here && unsigned(gy) < unsigned(h) && unsigned(gx) < unsigned(w)) {
            const size_t gpix = (size_t(image) * h + gy) * w + gx;
            const uint4 raw = *reinterpret_cast<const uint4 *>(
                projected + gpix * fc1_stride + in_ch0 + chk * 8);
            const half2 *hp = reinterpret_cast<const half2 *>(&raw);
            uint4 biased;
            half2 *bh = reinterpret_cast<half2 *>(&biased);
            const float *bc = fc1_bias + in_ch0 + chk * 8;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(hp[j]);
                bh[j] = __floats2half2_rn(f.x + bc[2 * j], f.y + bc[2 * j + 1]);
            }
            value = biased;
        }
        *reinterpret_cast<uint4 *>(smem + pix * group_ch + chk * 8) = value;
    }
    __syncthreads();
    if (chunk >= chunks_here)
        return;
    const int px = tx_tile * tile_w, py = ty_tile * tile_h;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int lp = it * 64 + pix_lane;
        const int ly = lp >> 4, lx = lp & 15;
        const int y = py + ly, x = px + lx;
        float acc[8] = {};
        for (int ky = 0; ky < FixedK; ++ky) {
#pragma unroll 1
            for (int kx = 0; kx < FixedK; ++kx) {
                const int pix = (ly + ky) * halo_w + (lx + kx);
                const uint4 raw = *reinterpret_cast<const uint4 *>(smem + pix * group_ch + chunk * 8);
                const half2 *hp = reinterpret_cast<const half2 *>(&raw);
                const float2 f0 = __half22float2(hp[0]), f1 = __half22float2(hp[1]);
                const float2 f2 = __half22float2(hp[2]), f3 = __half22float2(hp[3]);
                const int tap = ky * FixedK + kx;
                const float4 *w4 = reinterpret_cast<const float4 *>(ws + tap * group_ch + chunk * 8);
                const float4 w0 = w4[0], w1 = w4[1];
                acc[0] = fmaf(w0.x, f0.x, acc[0]);
                acc[1] = fmaf(w0.y, f0.y, acc[1]);
                acc[2] = fmaf(w0.z, f1.x, acc[2]);
                acc[3] = fmaf(w0.w, f1.y, acc[3]);
                acc[4] = fmaf(w1.x, f2.x, acc[4]);
                acc[5] = fmaf(w1.y, f2.y, acc[5]);
                acc[6] = fmaf(w1.z, f3.x, acc[6]);
                acc[7] = fmaf(w1.w, f3.y, acc[7]);
            }
        }
        if (y >= h || x >= w)
            continue;
        const size_t gpix = (size_t(image) * h + y) * w + x;
        const uint4 graw =
            *reinterpret_cast<const uint4 *>(projected + gpix * fc1_stride + g_ch0 + chunk * 8);
        const half2 *gh = reinterpret_cast<const half2 *>(&graw);
        uint4 out_u;
        half2 *oh = reinterpret_cast<half2 *>(&out_u);
        const int cbase = ch_group + chunk * 8;
        const float *gb = fc1_bias + g_ch0 + chunk * 8;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 gf = __half22float2(gh[j]);
            const int c0 = 2 * j, c1 = 2 * j + 1;
            oh[j] = __floats2half2_rn(fast_mish(gf.x + gb[c0]) * (acc[c0] + dw_bias[cbase + c0]),
                                      fast_mish(gf.y + gb[c1]) * (acc[c1] + dw_bias[cbase + c1]));
        }
        *reinterpret_cast<uint4 *>(gated + gpix * gated_stride + g_ch0 + chunk * 8) = out_u;
    }
}

// k17 depthwise gate: 16-channel blocks, 16x16 output tiles, half input+bias
// and half transposed weights in LDS to fit with good occupancy.
__device__ void dw_gate_k17_group16(half *gated, const half *projected, const float *fc1_bias,
                                    const float *dw_weight, const float *dw_bias, int dim, int hidden, int fc1_stride,
                                    int gated_stride, int h, int w, int tiles_x) {
    constexpr int FixedK = 17;
    constexpr int radius = FixedK >> 1;
    constexpr int smem_w = 16 + 2 * radius;
    constexpr int halo_pix = smem_w * smem_w;
    constexpr int taps = FixedK * FixedK;
    constexpr int group_ch = 16, group_chunks = 2;
    __shared__ __align__(16) half in_s[halo_pix * group_ch];
    __shared__ __align__(16) half ws[taps * group_ch];
    const int tile_idx = blockIdx.x;
    const int tx_tile = tile_idx % tiles_x;
    const int ty_tile = tile_idx / tiles_x;
    const int ch_group = blockIdx.y * group_ch;
    if (ch_group >= dim)
        return;
    const int chunks_here = min(group_chunks, (dim - ch_group) / 8);
    const int image = blockIdx.z;
    const int tid = threadIdx.x;
    const int chunk = tid & 1;
    const int lp = tid >> 1;
    const int lx = lp & 15;
    const int ly_pair = lp >> 4;
    const int y0 = ty_tile * 16 - radius, x0 = tx_tile * 16 - radius;
    const int in_ch0 = 2 * hidden - dim + ch_group;
    const int g_ch0 = (hidden - dim) + ch_group;
    for (int i = tid; i < taps * group_ch; i += 256) {
        const int tap = i / group_ch, c = i - tap * group_ch;
        const int ch = ch_group + c;
        const float v = (c < chunks_here * 8 && ch < dim) ? dw_weight[size_t(ch) * taps + tap] : 0.f;
        ws[i] = __float2half_rn(v);
    }
    for (int i = tid; i < halo_pix * group_chunks; i += 256) {
        const int pix = i >> 1, chk = i & 1;
        const int sy = pix / smem_w, sx = pix - sy * smem_w;
        const int gy = y0 + sy, gx = x0 + sx;
        uint4 out{};
        if (chk < chunks_here && unsigned(gy) < unsigned(h) && unsigned(gx) < unsigned(w)) {
            const size_t gpix = (size_t(image) * h + gy) * w + gx;
            const uint4 raw =
                *reinterpret_cast<const uint4 *>(projected + gpix * fc1_stride + in_ch0 + chk * 8);
            const half2 *hp = reinterpret_cast<const half2 *>(&raw);
            uint4 val;
            half2 *oh = reinterpret_cast<half2 *>(&val);
            const float *bc = fc1_bias + in_ch0 + chk * 8;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(hp[j]);
                oh[j] = __floats2half2_rn(f.x + bc[2 * j], f.y + bc[2 * j + 1]);
            }
            out = val;
        }
        *reinterpret_cast<uint4 *>(in_s + pix * group_ch + chk * 8) = out;
    }
    __syncthreads();
    if (chunk >= chunks_here)
        return;
    const int x = tx_tile * 16 + lx;
    const int out_y0 = ty_tile * 16 + ly_pair * 2;
    if (x >= w || out_y0 >= h)
        return;
    half2 h_acc0[4], h_acc1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        h_acc0[j] = __floats2half2_rn(0.f, 0.f);
        h_acc1[j] = __floats2half2_rn(0.f, 0.f);
    }
    const half *col_base = in_s + (ly_pair * 2) * smem_w * group_ch + chunk * 8;
    for (int kx = 0; kx < FixedK; ++kx) {
        const half *col = col_base + (lx + kx) * group_ch;
        uint4 cur = *reinterpret_cast<const uint4 *>(col);
#pragma unroll 1
        for (int ky = 0; ky < FixedK; ++ky) {
            const uint4 nxt = *reinterpret_cast<const uint4 *>(col + (ky + 1) * smem_w * group_ch);
            const uint4 wu =
                *reinterpret_cast<const uint4 *>(ws + (ky * FixedK + kx) * group_ch + chunk * 8);
            const half2 *c_h = reinterpret_cast<const half2 *>(&cur);
            const half2 *n_h = reinterpret_cast<const half2 *>(&nxt);
            const half2 *w_h = reinterpret_cast<const half2 *>(&wu);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                h_acc0[j] = __hfma2(w_h[j], c_h[j], h_acc0[j]);
                h_acc1[j] = __hfma2(w_h[j], n_h[j], h_acc1[j]);
            }
            cur = nxt;
        }
    }
    float acc0[8], acc1[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f0 = __half22float2(h_acc0[j]);
        const float2 f1 = __half22float2(h_acc1[j]);
        acc0[2 * j] = f0.x;
        acc0[2 * j + 1] = f0.y;
        acc1[2 * j] = f1.x;
        acc1[2 * j + 1] = f1.y;
    }
    const int cbase = ch_group + chunk * 8;
    const float *gb = fc1_bias + g_ch0 + chunk * 8;
    {
        const size_t gpix = (size_t(image) * h + out_y0) * w + x;
        const uint4 graw =
            *reinterpret_cast<const uint4 *>(projected + gpix * fc1_stride + g_ch0 + chunk * 8);
        const half2 *gh = reinterpret_cast<const half2 *>(&graw);
        uint4 out_u;
        half2 *oh = reinterpret_cast<half2 *>(&out_u);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 gf = __half22float2(gh[j]);
            const int c0 = 2 * j, c1 = 2 * j + 1;
            oh[j] = __floats2half2_rn(fast_mish(gf.x + gb[c0]) * (acc0[c0] + dw_bias[cbase + c0]),
                                      fast_mish(gf.y + gb[c1]) * (acc0[c1] + dw_bias[cbase + c1]));
        }
        *reinterpret_cast<uint4 *>(gated + gpix * gated_stride + g_ch0 + chunk * 8) = out_u;
    }
    const int out_y1 = out_y0 + 1;
    if (out_y1 < h) {
        const size_t gpix = (size_t(image) * h + out_y1) * w + x;
        const uint4 graw =
            *reinterpret_cast<const uint4 *>(projected + gpix * fc1_stride + g_ch0 + chunk * 8);
        const half2 *gh = reinterpret_cast<const half2 *>(&graw);
        uint4 out_u;
        half2 *oh = reinterpret_cast<half2 *>(&out_u);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 gf = __half22float2(gh[j]);
            const int c0 = 2 * j, c1 = 2 * j + 1;
            oh[j] = __floats2half2_rn(fast_mish(gf.x + gb[c0]) * (acc1[c0] + dw_bias[cbase + c0]),
                                      fast_mish(gf.y + gb[c1]) * (acc1[c1] + dw_bias[cbase + c1]));
        }
        *reinterpret_cast<uint4 *>(gated + gpix * gated_stride + g_ch0 + chunk * 8) = out_u;
    }
}

__device__ void mish_bias_residual(half *state, const half *fc2_out, const float *fc2_bias, int dim, int pairs) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pairs)
        return;
    const int c = 2 * (idx % (dim / 2));
    const float2 f = __half22float2(reinterpret_cast<const half2 *>(fc2_out)[idx]);
    const float2 s = __half22float2(reinterpret_cast<const half2 *>(state)[idx]);
    reinterpret_cast<half2 *>(state)[idx] =
        __floats2half2_rn(fast_mish(f.x + fc2_bias[c]) + (s.x - 0.5f),
                          fast_mish(f.y + fc2_bias[c + 1]) + (s.y - 0.5f));
}

__device__ void mish_bias_inplace(half *buf, const float *bias, int channels, int pairs) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pairs)
        return;
    const int c = 2 * (idx % (channels / 2));
    const float2 v = __half22float2(reinterpret_cast<const half2 *>(buf)[idx]);
    reinterpret_cast<half2 *>(buf)[idx] =
        __floats2half2_rn(fast_mish(v.x + bias[c]), fast_mish(v.y + bias[c + 1]));
}

__device__ void add_bias_impl(half *buf, const float *bias, int channels, int pairs) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pairs)
        return;
    const int c = 2 * (idx % (channels / 2));
    const float2 v = __half22float2(reinterpret_cast<const half2 *>(buf)[idx]);
    reinterpret_cast<half2 *>(buf)[idx] = __floats2half2_rn(v.x + bias[c], v.y + bias[c + 1]);
}

__device__ void bias_norm(half *state, half *norm_out, const float *stem_bias, const float *norm_weight,
                          const float *norm_bias, int dim, int pixels) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= pixels)
        return;
    half *row_state = state + size_t(warp) * dim;
    half *row_norm = norm_out + size_t(warp) * dim;
    float2 vals[4];
    float sum = 0.f;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int c = 2 * lane + step * 64;
        if (c >= dim)
            break;
        const float2 s = __half22float2(*reinterpret_cast<const half2 *>(row_state + c));
        const half2 h = __floats2half2_rn(s.x + stem_bias[c], s.y + stem_bias[c + 1]);
        *reinterpret_cast<half2 *>(row_state + c) = h;
        vals[step] = __half22float2(h);
        sum += vals[step].x + vals[step].y;
    }
    const float mean = warp_sum(sum) / float(dim);
    float var = 0.f;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int c = 2 * lane + step * 64;
        if (c >= dim)
            break;
        const float d0 = vals[step].x - mean, d1 = vals[step].y - mean;
        var = fmaf(d0, d0, fmaf(d1, d1, var));
    }
    const float inv = rsqrtf(warp_sum(var) / float(dim) + 1e-6f);
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int c = 2 * lane + step * 64;
        if (c >= dim)
            break;
        const float n0 = (vals[step].x - mean) * inv, n1 = (vals[step].y - mean) * inv;
        *reinterpret_cast<half2 *>(row_norm + c) =
            __floats2half2_rn(fmaf(n0, norm_weight[c], norm_bias[c]), fmaf(n1, norm_weight[c + 1], norm_bias[c + 1]));
    }
}

__device__ void mish_residual_norm(half *state, half *norm_out, const half *fc2_out, const float *fc2_bias,
                                   const float *norm_weight, const float *norm_bias, int dim, int pixels) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= pixels)
        return;
    half *row_state = state + size_t(warp) * dim;
    const half *row_fc2 = fc2_out + size_t(warp) * dim;
    half *row_norm = norm_out + size_t(warp) * dim;
    float2 vals[4];
    float sum = 0.f;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int c = 2 * lane + step * 64;
        if (c >= dim)
            break;
        const float2 f = __half22float2(*reinterpret_cast<const half2 *>(row_fc2 + c));
        const float2 s = __half22float2(*reinterpret_cast<const half2 *>(row_state + c));
        const half2 h = __floats2half2_rn(fast_mish(f.x + fc2_bias[c]) + (s.x - 0.5f),
                                          fast_mish(f.y + fc2_bias[c + 1]) + (s.y - 0.5f));
        *reinterpret_cast<half2 *>(row_state + c) = h;
        vals[step] = __half22float2(h);
        sum += vals[step].x + vals[step].y;
    }
    const float mean = warp_sum(sum) / float(dim);
    float var = 0.f;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int c = 2 * lane + step * 64;
        if (c >= dim)
            break;
        const float d0 = vals[step].x - mean, d1 = vals[step].y - mean;
        var = fmaf(d0, d0, fmaf(d1, d1, var));
    }
    const float inv = rsqrtf(warp_sum(var) / float(dim) + 1e-6f);
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int c = 2 * lane + step * 64;
        if (c >= dim)
            break;
        const float n0 = (vals[step].x - mean) * inv, n1 = (vals[step].y - mean) * inv;
        *reinterpret_cast<half2 *>(row_norm + c) =
            __floats2half2_rn(fmaf(n0, norm_weight[c], norm_bias[c]), fmaf(n1, norm_weight[c + 1], norm_bias[c + 1]));
    }
}

__device__ void combine_body_shortcut(half *state, const float *tail2_bias, const half *sc_main, const half *sc_11,
                                      const float *sc_11_bias, int dim, int pairs) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pairs)
        return;
    const int c = 2 * (idx % (dim / 2));
    const float2 body = __half22float2(reinterpret_cast<const half2 *>(state)[idx]);
    const float2 scm = __half22float2(reinterpret_cast<const half2 *>(sc_main)[idx]);
    const float2 sc11 = __half22float2(reinterpret_cast<const half2 *>(sc_11)[idx]);
    const float r0 = (body.x + tail2_bias[c]) + ((scm.x + (sc11.x + sc_11_bias[c])) - 0.5f);
    const float r1 = (body.y + tail2_bias[c + 1]) + ((scm.y + (sc11.y + sc_11_bias[c + 1])) - 0.5f);
    reinterpret_cast<half2 *>(state)[idx] = __floats2half2_rn(r0, r1);
}

template <class Rgb>
__device__ void gps_shuffle_impl(Rgb *out, const half *in, const float *bias, int out_ch, int scale, int h, int w,
                                 int ensemble, int in_stride, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;
    const int oh = h * scale, ow = w * scale;
    const int ox = idx % ow, oy = (idx / ow) % oh, oc = (idx / (ow * oh)) % out_ch, n = idx / (ow * oh * out_ch);
    const int iy = oy / scale, ix = ox / scale;
    const int c_sub = (oc * scale + (oy % scale)) * scale + (ox % scale);
    const int plane = out_ch * scale * scale;
    const size_t pix = (size_t(n) * h + iy) * w + ix;
    const half *row = in + pix * in_stride;
    float sum = 0.f;
    for (int k = 0; k < ensemble; ++k) {
        const int ch = k * plane + c_sub;
        sum += __half2float(row[ch]) + bias[ch];
    }
    write_value(out, idx, ensemble > 1 ? sum / float(ensemble) : sum);
}

__device__ void dysample_impl(half *sampled, const half *state, const half *offset, const float *offset_bias,
                              const half *scope, int offset_stride, int dim, int groups, int scale, int h, int w,
                              int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;
    const int group_ch = dim / groups;
    const int oh = h * scale, ow = w * scale;
    const int g = idx % groups, out_pix = idx / groups;
    const int ox = out_pix % ow, oy = (out_pix / ow) % oh, n = out_pix / (ow * oh);
    const int iy = oy / scale, ix = ox / scale, sy = oy % scale, sx = ox % scale;
    const int sub = sy * scale + sx;
    const int scale2 = scale * scale;
    const int x_ch = g * scale2 + sub, y_ch = (groups + g) * scale2 + sub;
    const size_t in_pix = (size_t(n) * h + iy) * w + ix;
    const float off_x = __half2float(offset[in_pix * offset_stride + x_ch]) + offset_bias[x_ch];
    const float scp_x = fast_sigmoid(__half2float(scope[in_pix * offset_stride + x_ch]));
    const float off_y = __half2float(offset[in_pix * offset_stride + y_ch]) + offset_bias[y_ch];
    const float scp_y = fast_sigmoid(__half2float(scope[in_pix * offset_stride + y_ch]));
    const float init_x = (float(sx) - 0.5f * float(scale - 1)) / float(scale);
    const float init_y = (float(sy) - 0.5f * float(scale - 1)) / float(scale);
    const float dx = off_x * scp_x * 0.5f + init_x;
    const float dy = off_y * scp_y * 0.5f + init_y;
    const float ux = fminf(fmaxf(float(ix) + dx, 0.f), float(w - 1));
    const float uy = fminf(fmaxf(float(iy) + dy, 0.f), float(h - 1));
    const int x0 = int(floorf(ux)), y0 = int(floorf(uy));
    const int x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
    const float wx = ux - float(x0), wy = uy - float(y0);
    const float w00 = (1.f - wy) * (1.f - wx), w01 = (1.f - wy) * wx;
    const float w10 = wy * (1.f - wx), w11 = wy * wx;
    const size_t base = size_t(n) * h * w;
    const half *p00 = state + (base + size_t(y0) * w + x0) * dim + g * group_ch;
    const half *p01 = state + (base + size_t(y0) * w + x1) * dim + g * group_ch;
    const half *p10 = state + (base + size_t(y1) * w + x0) * dim + g * group_ch;
    const half *p11 = state + (base + size_t(y1) * w + x1) * dim + g * group_ch;
    half *dst = sampled + size_t(out_pix) * dim + g * group_ch;
    if ((group_ch & 1) == 0) {
        for (int k = 0; k < group_ch; k += 2) {
            const float2 a00 = __half22float2(*reinterpret_cast<const half2 *>(p00 + k));
            const float2 a01 = __half22float2(*reinterpret_cast<const half2 *>(p01 + k));
            const float2 a10 = __half22float2(*reinterpret_cast<const half2 *>(p10 + k));
            const float2 a11 = __half22float2(*reinterpret_cast<const half2 *>(p11 + k));
            const float2 val = {
                w00 * a00.x + w01 * a01.x + w10 * a10.x + w11 * a11.x,
                w00 * a00.y + w01 * a01.y + w10 * a10.y + w11 * a11.y,
            };
            *reinterpret_cast<half2 *>(dst + k) = __floats2half2_rn(val.x, val.y);
        }
    } else {
        for (int k = 0; k < group_ch; ++k) {
            const float val = w00 * __half2float(p00[k]) + w01 * __half2float(p01[k]) +
                              w10 * __half2float(p10[k]) + w11 * __half2float(p11[k]);
            dst[k] = __float2half_rn(val);
        }
    }
}

template <class Rgb>
__device__ void unpack_rgb_impl(Rgb *out, const half *in, const float *bias, int out_ch, int in_stride, int oh,
                                int ow, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;
    const size_t hw = size_t(oh) * ow;
    const int p = idx % hw, c = (idx / hw) % out_ch, n = idx / (hw * out_ch);
    const size_t pix = size_t(n) * hw + p;
    write_value(out, idx, __half2float(in[pix * in_stride + c]) + bias[c]);
}

} // namespace

extern "C" __global__ void pack_rgb_nhwc_f32(half *out, const float *in, int h, int w, int total) {
    pack_rgb_nhwc_impl(out, in, h, w, total);
}
extern "C" __global__ void pack_rgb_nhwc_f16(half *out, const half *in, int h, int w, int total) {
    pack_rgb_nhwc_impl(out, in, h, w, total);
}
extern "C" __global__ void plain_gate_nhwc_vec8(half *gated, const half *projected, const float *bias, int dim,
                                                int hidden, int fs, int gs, int total) {
    plain_gate_vec8(gated, projected, bias, dim, hidden, fs, gs, total);
}
extern "C" __global__ void plain_gate_nhwc(half *gated, const half *projected, const float *bias, int dim,
                                           int hidden, int fs, int gs, int total) {
    plain_gate_generic(gated, projected, bias, dim, hidden, fs, gs, total);
}
extern "C" __global__ void __launch_bounds__(256) dw_gate_nhwc_8ch_k7(half *gated, const half *projected,
                                                                    const float *fc1_bias,
                                               const float *dw_weight, const float *dw_bias, int dim, int hidden,
                                               int fs, int gs, int h, int w, int tiles_x) {
    dw_gate_k7_group32(gated, projected, fc1_bias, dw_weight, dw_bias, dim, hidden, fs, gs, h, w, tiles_x);
}
extern "C" __global__ void __launch_bounds__(256) dw_gate_nhwc_8ch_k17(half *gated, const half *projected,
                                                                     const float *fc1_bias,
                                                const float *dw_weight, const float *dw_bias, int dim, int hidden,
                                                int fs, int gs, int h, int w, int tiles_x) {
    dw_gate_k17_group16(gated, projected, fc1_bias, dw_weight, dw_bias, dim, hidden, fs, gs, h, w, tiles_x);
}
extern "C" __global__ void __launch_bounds__(256) dw_gate_nhwc(half *gated, const half *projected,
                                                             const float *fc1_bias,
                                        const float *dw_weight, const float *dw_bias, int dim, int hidden, int fs,
                                        int gs, int ksize, int h, int w, int tiles_x) {
    dw_gate_generic(gated, projected, fc1_bias, dw_weight, dw_bias, dim, hidden, fs, gs, ksize, h, w, tiles_x);
}
extern "C" __global__ void mish_bias_residual_nhwc(half *state, const half *fc2_out, const float *fc2_bias, int dim,
                                                   int pairs) {
    mish_bias_residual(state, fc2_out, fc2_bias, dim, pairs);
}
extern "C" __global__ void mish_bias_inplace_nhwc(half *buf, const float *bias, int channels, int pairs) {
    mish_bias_inplace(buf, bias, channels, pairs);
}
extern "C" __global__ void add_bias_nhwc(half *buf, const float *bias, int channels, int pairs) {
    add_bias_impl(buf, bias, channels, pairs);
}
extern "C" __global__ void bias_norm_nhwc(half *state, half *norm_out, const float *stem_bias,
                                          const float *norm_weight, const float *norm_bias, int dim, int pixels) {
    bias_norm(state, norm_out, stem_bias, norm_weight, norm_bias, dim, pixels);
}
extern "C" __global__ void mish_residual_norm_nhwc(half *state, half *norm_out, const half *fc2_out,
                                                   const float *fc2_bias, const float *norm_weight,
                                                   const float *norm_bias, int dim, int pixels) {
    mish_residual_norm(state, norm_out, fc2_out, fc2_bias, norm_weight, norm_bias, dim, pixels);
}
extern "C" __global__ void combine_body_shortcut_nhwc(half *state, const float *tail2_bias, const half *sc_main,
                                                      const half *sc_11, const float *sc_11_bias, int dim,
                                                      int pairs) {
    combine_body_shortcut(state, tail2_bias, sc_main, sc_11, sc_11_bias, dim, pairs);
}
extern "C" __global__ void gps_shuffle_nhwc_f32(float *out, const half *in, const float *bias, int out_ch, int scale,
                                                int h, int w, int ensemble, int in_stride, int total) {
    gps_shuffle_impl(out, in, bias, out_ch, scale, h, w, ensemble, in_stride, total);
}
extern "C" __global__ void gps_shuffle_nhwc_f16(half *out, const half *in, const float *bias, int out_ch, int scale,
                                                int h, int w, int ensemble, int in_stride, int total) {
    gps_shuffle_impl(out, in, bias, out_ch, scale, h, w, ensemble, in_stride, total);
}
extern "C" __global__ void dysample_nhwc(half *sampled, const half *state, const half *offset,
                                         const float *offset_bias, const half *scope, int offset_stride, int dim,
                                         int groups, int scale, int h, int w, int total) {
    dysample_impl(sampled, state, offset, offset_bias, scope, offset_stride, dim, groups, scale, h, w, total);
}
extern "C" __global__ void unpack_rgb_nhwc_f32(float *out, const half *in, const float *bias, int out_ch,
                                               int in_stride, int oh, int ow, int total) {
    unpack_rgb_impl(out, in, bias, out_ch, in_stride, oh, ow, total);
}
extern "C" __global__ void unpack_rgb_nhwc_f16(half *out, const half *in, const float *bias, int out_ch,
                                               int in_stride, int oh, int ow, int total) {
    unpack_rgb_impl(out, in, bias, out_ch, in_stride, oh, ow, total);
}
