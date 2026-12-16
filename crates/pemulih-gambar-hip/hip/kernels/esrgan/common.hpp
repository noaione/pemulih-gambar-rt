// Shared ESRGAN HIP helpers: packing, copies, residuals, upsample, unpack.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

namespace {

__device__ __forceinline__ int reflect_index(int idx, int len) {
    if (idx < len)
        return idx;
    if (len <= 1)
        return 0;
    const int period = 2 * (len - 1);
    int folded = idx % period;
    if (folded < 0)
        folded += period;
    return folded < len ? folded : period - folded;
}

template <typename T>
__device__ void pack_unshuffle_nhwc_impl(half *out, const T *in, int n, int h, int w, int hb, int wb, int sf,
                                         int in_lanes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n * hb * wb * in_lanes;
    if (idx >= total)
        return;
    const int c_out = idx % in_lanes;
    const int pix = idx / in_lanes;
    const int xb = pix % wb;
    const int yb = (pix / wb) % hb;
    const int batch = pix / (wb * hb);
    const int sf2 = sf * sf;
    const int in_nc = 3 * sf2;
    if (c_out >= in_nc) {
        out[idx] = __float2half_rn(0.0f);
        return;
    }
    const int c = c_out / sf2;
    const int rem = c_out - c * sf2;
    const int dy = rem / sf;
    const int dx = rem - dy * sf;
    const int sy = reflect_index(yb * sf + dy, h);
    const int sx = reflect_index(xb * sf + dx, w);
    const size_t src_idx = ((size_t(batch) * 3 + c) * h + sy) * w + sx;
    if constexpr (sizeof(T) == 2) {
        out[idx] = in[src_idx];
    } else {
        out[idx] = __float2half_rn(in[src_idx]);
    }
}

template <typename T>
__device__ void unpack_rgb_impl(T *out, const half *src, const float *bias, int n, int out_h, int out_w, int full_h,
                                int full_w, int rgb_lanes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int hw_out = out_h * out_w;
    const int total = n * hw_out;
    if (idx >= total)
        return;
    const int p = idx % hw_out;
    const int ox = p % out_w;
    const int oy = p / out_w;
    const int batch = idx / hw_out;
    const size_t src_pix = (size_t(batch) * full_h + oy) * full_w + ox;
    const uint2 raw = *reinterpret_cast<const uint2 *>(src + src_pix * rgb_lanes);
    const half2 *h2 = reinterpret_cast<const half2 *>(&raw);
    const float2 rg = __half22float2(h2[0]);
    float r = rg.x;
    float g = rg.y;
    float b = __half2float(__low2half(h2[1]));
    if (bias != nullptr) {
        r += bias[0];
        g += bias[1];
        b += bias[2];
    }
    const size_t out_base = size_t(batch) * 3 * hw_out + p;
    if constexpr (sizeof(T) == 2) {
        out[out_base] = __float2half_rn(r);
        out[out_base + hw_out] = __float2half_rn(g);
        out[out_base + size_t(hw_out) * 2] = __float2half_rn(b);
    } else {
        out[out_base] = r;
        out[out_base + hw_out] = g;
        out[out_base + size_t(hw_out) * 2] = b;
    }
}

} // namespace

extern "C" __global__ void pack_unshuffle_nhwc_f16(half *out, const half *in, int n, int h, int w, int hb, int wb,
                                                   int sf, int in_lanes) {
    pack_unshuffle_nhwc_impl<half>(out, in, n, h, w, hb, wb, sf, in_lanes);
}

extern "C" __global__ void pack_unshuffle_nhwc_f32(half *out, const float *in, int n, int h, int w, int hb, int wb,
                                                   int sf, int in_lanes) {
    pack_unshuffle_nhwc_impl<float>(out, in, n, h, w, hb, wb, sf, in_lanes);
}

extern "C" __global__ void copy_nhwc(half *dst, int dst_stride, int dst_offset, const half *src, int src_stride,
                                     int src_offset, int copy_ch, int pixels) {
    const int vecs = copy_ch >> 3;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pixels * vecs)
        return;
    const int p = idx / vecs;
    const int c = (idx - p * vecs) << 3;
    const uint4 *s = reinterpret_cast<const uint4 *>(src + size_t(p) * src_stride + src_offset + c);
    uint4 *d = reinterpret_cast<uint4 *>(dst + size_t(p) * dst_stride + dst_offset + c);
    *d = *s;
}

extern "C" __global__ void rdb_residual(half *state, int state_stride, const half *conv5, int conv5_stride,
                                        int channels, int pixels) {
    const int vecs = channels >> 3;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pixels * vecs)
        return;
    const int p = idx / vecs;
    const int c = (idx - p * vecs) << 3;
    uint4 *s = reinterpret_cast<uint4 *>(state + size_t(p) * state_stride + c);
    const uint4 raw_s = *s;
    const uint4 raw_c = *reinterpret_cast<const uint4 *>(conv5 + size_t(p) * conv5_stride + c);
    const half2 *hs = reinterpret_cast<const half2 *>(&raw_s);
    const half2 *hc = reinterpret_cast<const half2 *>(&raw_c);
    uint4 out;
    half2 *ho = reinterpret_cast<half2 *>(&out);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 sv = __half22float2(hs[i]);
        const float2 cv = __half22float2(hc[i]);
        ho[i] = __floats2half2_rn(fmaf(0.2f, cv.x, sv.x), fmaf(0.2f, cv.y, sv.y));
    }
    *s = out;
}

extern "C" __global__ void rrdb_residual(half *rrdb, const half *state, int state_stride, int channels,
                                         int pixels) {
    const int vecs = channels >> 3;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pixels * vecs)
        return;
    const int p = idx / vecs;
    const int c = (idx - p * vecs) << 3;
    uint4 *rr = reinterpret_cast<uint4 *>(rrdb + size_t(p) * channels + c);
    const uint4 raw_rr = *rr;
    const uint4 raw_s = *reinterpret_cast<const uint4 *>(state + size_t(p) * state_stride + c);
    const half2 *hrr = reinterpret_cast<const half2 *>(&raw_rr);
    const half2 *hs = reinterpret_cast<const half2 *>(&raw_s);
    uint4 out;
    half2 *ho = reinterpret_cast<half2 *>(&out);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 rv = __half22float2(hrr[i]);
        const float2 sv = __half22float2(hs[i]);
        ho[i] = __floats2half2_rn(fmaf(0.2f, sv.x, rv.x), fmaf(0.2f, sv.y, rv.y));
    }
    *rr = out;
}

extern "C" __global__ void add_nhwc(half *dst, const half *add, int channels, int pixels) {
    const int vecs = channels >> 3;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pixels * vecs)
        return;
    const int p = idx / vecs;
    const int c = (idx - p * vecs) << 3;
    uint4 *d = reinterpret_cast<uint4 *>(dst + size_t(p) * channels + c);
    const uint4 raw_d = *d;
    const uint4 raw_a = *reinterpret_cast<const uint4 *>(add + size_t(p) * channels + c);
    const half2 *hd = reinterpret_cast<const half2 *>(&raw_d);
    const half2 *ha = reinterpret_cast<const half2 *>(&raw_a);
    uint4 out;
    half2 *ho = reinterpret_cast<half2 *>(&out);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 dv = __half22float2(hd[i]);
        const float2 av = __half22float2(ha[i]);
        ho[i] = __floats2half2_rn(dv.x + av.x, dv.y + av.y);
    }
    *d = out;
}

extern "C" __global__ void nearest2x_nhwc(half *dst, const half *src, int n, int h, int w, int channels) {
    const int vecs = channels >> 3;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int pixels = n * h * w;
    if (idx >= pixels * vecs)
        return;
    const int p = idx / vecs;
    const int c = (idx - p * vecs) << 3;
    const int x = p % w;
    const int y = (p / w) % h;
    const int batch = p / (w * h);
    const int oh = h * 2;
    const int ow = w * 2;
    const uint4 val = *reinterpret_cast<const uint4 *>(src + size_t(p) * channels + c);
    const size_t base = (size_t(batch) * oh + size_t(y) * 2) * ow + size_t(x) * 2;
    *reinterpret_cast<uint4 *>(dst + base * channels + c) = val;
    *reinterpret_cast<uint4 *>(dst + (base + 1) * channels + c) = val;
    *reinterpret_cast<uint4 *>(dst + (base + ow) * channels + c) = val;
    *reinterpret_cast<uint4 *>(dst + (base + ow + 1) * channels + c) = val;
}

extern "C" __global__ void unpack_rgb_nhwc_f16(half *out, const half *src, const float *bias, int n, int out_h,
                                               int out_w, int full_h, int full_w, int rgb_lanes) {
    unpack_rgb_impl<half>(out, src, bias, n, out_h, out_w, full_h, full_w, rgb_lanes);
}

extern "C" __global__ void unpack_rgb_nhwc_f32(float *out, const half *src, const float *bias, int n, int out_h,
                                               int out_w, int full_h, int full_w, int rgb_lanes) {
    unpack_rgb_impl<float>(out, src, bias, n, out_h, out_w, full_h, full_w, rgb_lanes);
}
