#include <cuda_fp16.h>
#include "../../common/tensor_core.cuh"
#include "winograd.cuh"
#include "tail.cuh"
#include "trunk.cuh"

__device__ __forceinline__ int reflect_index(int idx, int len) {
    if (idx < len) return idx;
    if (len <= 1) return 0;
    const int period = 2 * (len - 1);
    int folded = idx % period;
    if (folded < 0) folded += period;
    return folded < len ? folded : period - folded;
}

extern "C" __global__ void fill_noise_f16(half* out, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) out[idx] = __float2half_rn(hash_noise_float(idx));
}

extern "C" __global__ void fill_noise_f32(float* out, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) out[idx] = hash_noise_float(idx);
}

template<typename T>
__device__ void pack_unshuffle_nhwc_impl(half* out, const T* in, int n, int h, int w, int hb, int wb, int sf,
                                         int in_lanes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n * hb * wb * in_lanes;
    if (idx >= total) return;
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

extern "C" __global__ void pack_unshuffle_nhwc_f16(half* out, const half* in, int n, int h, int w, int hb, int wb,
                                                   int sf, int in_lanes) {
    pack_unshuffle_nhwc_impl<half>(out, in, n, h, w, hb, wb, sf, in_lanes);
}

extern "C" __global__ void pack_unshuffle_nhwc_f32(half* out, const float* in, int n, int h, int w, int hb, int wb,
                                                   int sf, int in_lanes) {
    pack_unshuffle_nhwc_impl<float>(out, in, n, h, w, hb, wb, sf, in_lanes);
}

extern "C" __global__ void pack_unshuffle_nchw_f32(float* out, const float* in, int n, int h, int w, int hb, int wb,
                                                   int sf) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int sf2 = sf * sf;
    const int in_nc = 3 * sf2;
    const int hw_b = hb * wb;
    const int total = n * in_nc * hw_b;
    if (idx >= total) return;
    const int p = idx % hw_b;
    const int xb = p % wb;
    const int yb = p / wb;
    const int plane = idx / hw_b;
    const int c_out = plane % in_nc;
    const int batch = plane / in_nc;
    const int c = c_out / sf2;
    const int rem = c_out - c * sf2;
    const int dy = rem / sf;
    const int dx = rem - dy * sf;
    const int sy = reflect_index(yb * sf + dy, h);
    const int sx = reflect_index(xb * sf + dx, w);
    out[idx] = in[((size_t(batch) * 3 + c) * h + sy) * w + sx];
}

extern "C" __global__ void add_bias_nhwc(half* buf, const float* bias, int channels, int total_vec8) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vec8) return;
    const int c = (idx % (channels >> 3)) << 3;
    uint4* vec = reinterpret_cast<uint4*>(buf);
    uint4 raw = vec[idx];
    half2* h2 = reinterpret_cast<half2*>(&raw);
    const float4 b0 = *reinterpret_cast<const float4*>(bias + c);
    const float4 b1 = *reinterpret_cast<const float4*>(bias + c + 4);
    float2 v0 = __half22float2(h2[0]);
    float2 v1 = __half22float2(h2[1]);
    float2 v2 = __half22float2(h2[2]);
    float2 v3 = __half22float2(h2[3]);
    h2[0] = __floats2half2_rn(v0.x + b0.x, v0.y + b0.y);
    h2[1] = __floats2half2_rn(v1.x + b0.z, v1.y + b0.w);
    h2[2] = __floats2half2_rn(v2.x + b1.x, v2.y + b1.y);
    h2[3] = __floats2half2_rn(v3.x + b1.z, v3.y + b1.w);
    vec[idx] = raw;
}

extern "C" __global__ void add_bias_nchw_f32(float* buf, const float* bias, int channels, int hw, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = (idx / hw) % channels;
    buf[idx] += bias[c];
}

__device__ __forceinline__ float leaky_relu_02(float v) {
    return v >= 0.0f ? v : 0.2f * v;
}

extern "C" __global__ void bias_leakyrelu_nhwc(half* dst, const half* src, const float* bias, int dst_stride,
                                               int dst_offset, int src_stride, int channels, int pixels) {
    const int vec_ch = channels >> 3;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pixels * vec_ch) return;
    const int p = idx / vec_ch;
    const int c = (idx - p * vec_ch) << 3;
    uint4 raw = *reinterpret_cast<const uint4*>(src + size_t(p) * src_stride + c);
    half2* h2 = reinterpret_cast<half2*>(&raw);
    float2 v0 = __half22float2(h2[0]);
    float2 v1 = __half22float2(h2[1]);
    float2 v2 = __half22float2(h2[2]);
    float2 v3 = __half22float2(h2[3]);
    if (bias != nullptr) {
        const float4 b0 = *reinterpret_cast<const float4*>(bias + c);
        const float4 b1 = *reinterpret_cast<const float4*>(bias + c + 4);
        v0.x += b0.x;
        v0.y += b0.y;
        v1.x += b0.z;
        v1.y += b0.w;
        v2.x += b1.x;
        v2.y += b1.y;
        v3.x += b1.z;
        v3.y += b1.w;
    }
    h2[0] = __floats2half2_rn(leaky_relu_02(v0.x), leaky_relu_02(v0.y));
    h2[1] = __floats2half2_rn(leaky_relu_02(v1.x), leaky_relu_02(v1.y));
    h2[2] = __floats2half2_rn(leaky_relu_02(v2.x), leaky_relu_02(v2.y));
    h2[3] = __floats2half2_rn(leaky_relu_02(v3.x), leaky_relu_02(v3.y));
    *reinterpret_cast<uint4*>(dst + size_t(p) * dst_stride + dst_offset + c) = raw;
}

extern "C" __global__ void bias_leakyrelu_nchw_f32(float* buf, const float* bias, int channels, int hw, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = (idx / hw) % channels;
    const float v = buf[idx] + bias[c];
    buf[idx] = v >= 0.0f ? v : 0.2f * v;
}

extern "C" __global__ void copy_strided_nhwc(half* dst, int dst_stride, int dst_offset, const half* src, int src_stride,
                                             int src_offset, int copy_ch, int pixels) {
    const int vecs = copy_ch >> 3;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pixels * vecs) return;
    const int p = idx / vecs;
    const int c = (idx - p * vecs) << 3;
    const uint4* s = reinterpret_cast<const uint4*>(src + size_t(p) * src_stride + src_offset + c);
    uint4* d = reinterpret_cast<uint4*>(dst + size_t(p) * dst_stride + dst_offset + c);
    *d = *s;
}

extern "C" __global__ void rdb_residual_nhwc(half* rdb_x, int rdb_stride, half* cat_dst, int cat_stride,
                                             const half* conv5_out, const float* conv5_bias, int nf, int pixels) {
    const int vec_ch = nf >> 3;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pixels * vec_ch) return;
    const int p = idx / vec_ch;
    const int c = (idx - p * vec_ch) << 3;
    uint4* r_u4 = reinterpret_cast<uint4*>(rdb_x + size_t(p) * rdb_stride + c);
    const uint4 r_raw = *r_u4;
    const uint4 c5_raw = *reinterpret_cast<const uint4*>(conv5_out + size_t(p) * nf + c);
    const half2* r_h2 = reinterpret_cast<const half2*>(&r_raw);
    const half2* c5_h2 = reinterpret_cast<const half2*>(&c5_raw);
    float2 rx0 = __half22float2(r_h2[0]);
    float2 rx1 = __half22float2(r_h2[1]);
    float2 rx2 = __half22float2(r_h2[2]);
    float2 rx3 = __half22float2(r_h2[3]);
    float2 c0 = __half22float2(c5_h2[0]);
    float2 c1 = __half22float2(c5_h2[1]);
    float2 c2 = __half22float2(c5_h2[2]);
    float2 c3 = __half22float2(c5_h2[3]);
    if (conv5_bias != nullptr) {
        const float4 b0 = *reinterpret_cast<const float4*>(conv5_bias + c);
        const float4 b1 = *reinterpret_cast<const float4*>(conv5_bias + c + 4);
        c0.x += b0.x;
        c0.y += b0.y;
        c1.x += b0.z;
        c1.y += b0.w;
        c2.x += b1.x;
        c2.y += b1.y;
        c3.x += b1.z;
        c3.y += b1.w;
    }
    uint4 out_raw;
    half2* out_h2 = reinterpret_cast<half2*>(&out_raw);
    out_h2[0] = __floats2half2_rn(fmaf(0.2f, c0.x, rx0.x), fmaf(0.2f, c0.y, rx0.y));
    out_h2[1] = __floats2half2_rn(fmaf(0.2f, c1.x, rx1.x), fmaf(0.2f, c1.y, rx1.y));
    out_h2[2] = __floats2half2_rn(fmaf(0.2f, c2.x, rx2.x), fmaf(0.2f, c2.y, rx2.y));
    out_h2[3] = __floats2half2_rn(fmaf(0.2f, c3.x, rx3.x), fmaf(0.2f, c3.y, rx3.y));
    *r_u4 = out_raw;
    if (cat_dst != nullptr) {
        *reinterpret_cast<uint4*>(cat_dst + size_t(p) * cat_stride + c) = out_raw;
    }
}

extern "C" __global__ void rrdb_residual_nhwc(half* rrdb_x, half* cat_dst, int cat_stride, const half* rdb_x,
                                              int rdb_stride, const half* conv5_out, const float* conv5_bias, int nf,
                                              int pixels) {
    const int vec_ch = nf >> 3;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pixels * vec_ch) return;
    const int p = idx / vec_ch;
    const int c = (idx - p * vec_ch) << 3;
    uint4* rr_u4 = reinterpret_cast<uint4*>(rrdb_x + size_t(p) * nf + c);
    const uint4 rr_raw = *rr_u4;
    const uint4 r_raw = *reinterpret_cast<const uint4*>(rdb_x + size_t(p) * rdb_stride + c);
    const uint4 c5_raw = *reinterpret_cast<const uint4*>(conv5_out + size_t(p) * nf + c);
    const half2* rr_h2 = reinterpret_cast<const half2*>(&rr_raw);
    const half2* r_h2 = reinterpret_cast<const half2*>(&r_raw);
    const half2* c5_h2 = reinterpret_cast<const half2*>(&c5_raw);
    float2 rrx0 = __half22float2(rr_h2[0]);
    float2 rrx1 = __half22float2(rr_h2[1]);
    float2 rrx2 = __half22float2(rr_h2[2]);
    float2 rrx3 = __half22float2(rr_h2[3]);
    float2 rx0 = __half22float2(r_h2[0]);
    float2 rx1 = __half22float2(r_h2[1]);
    float2 rx2 = __half22float2(r_h2[2]);
    float2 rx3 = __half22float2(r_h2[3]);
    float2 c0 = __half22float2(c5_h2[0]);
    float2 c1 = __half22float2(c5_h2[1]);
    float2 c2 = __half22float2(c5_h2[2]);
    float2 c3 = __half22float2(c5_h2[3]);
    if (conv5_bias != nullptr) {
        const float4 b0 = *reinterpret_cast<const float4*>(conv5_bias + c);
        const float4 b1 = *reinterpret_cast<const float4*>(conv5_bias + c + 4);
        c0.x += b0.x;
        c0.y += b0.y;
        c1.x += b0.z;
        c1.y += b0.w;
        c2.x += b1.x;
        c2.y += b1.y;
        c3.x += b1.z;
        c3.y += b1.w;
    }
    uint4 out_raw;
    half2* out_h2 = reinterpret_cast<half2*>(&out_raw);
    out_h2[0] = __floats2half2_rn(fmaf(0.2f, fmaf(0.2f, c0.x, rx0.x), rrx0.x),
                                   fmaf(0.2f, fmaf(0.2f, c0.y, rx0.y), rrx0.y));
    out_h2[1] = __floats2half2_rn(fmaf(0.2f, fmaf(0.2f, c1.x, rx1.x), rrx1.x),
                                   fmaf(0.2f, fmaf(0.2f, c1.y, rx1.y), rrx1.y));
    out_h2[2] = __floats2half2_rn(fmaf(0.2f, fmaf(0.2f, c2.x, rx2.x), rrx2.x),
                                   fmaf(0.2f, fmaf(0.2f, c2.y, rx2.y), rrx2.y));
    out_h2[3] = __floats2half2_rn(fmaf(0.2f, fmaf(0.2f, c3.x, rx3.x), rrx3.x),
                                   fmaf(0.2f, fmaf(0.2f, c3.y, rx3.y), rrx3.y));
    *rr_u4 = out_raw;
    if (cat_dst != nullptr) {
        *reinterpret_cast<uint4*>(cat_dst + size_t(p) * cat_stride + c) = out_raw;
    }
}

extern "C" __global__ void rdb_residual_nchw_f32(float* dst, const float* rdb_in, const float* conv5_out,
                                                 const float* conv5_bias, int nf, int hw, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = (idx / hw) % nf;
    dst[idx] = rdb_in[idx] + 0.2f * (conv5_out[idx] + conv5_bias[c]);
}

extern "C" __global__ void rrdb_residual_nchw_f32(float* rrdb_x, const float* rdb_x, const float* conv5_out,
                                                  const float* conv5_bias, int nf, int hw, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = (idx / hw) % nf;
    const float rdb3 = rdb_x[idx] + 0.2f * (conv5_out[idx] + conv5_bias[c]);
    rrdb_x[idx] += 0.2f * rdb3;
}

extern "C" __global__ void body_shortcut_nhwc(half* dst, const half* fea, const half* conv_body_out,
                                              const float* conv_body_bias, int nf, int pixels) {
    const int vec_ch = nf >> 3;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pixels * vec_ch) return;
    const int p = idx / vec_ch;
    const int c = (idx - p * vec_ch) << 3;
    const uint4 f_raw = *reinterpret_cast<const uint4*>(fea + size_t(p) * nf + c);
    const uint4 b_raw = *reinterpret_cast<const uint4*>(conv_body_out + size_t(p) * nf + c);
    const half2* f_h2 = reinterpret_cast<const half2*>(&f_raw);
    const half2* b_h2 = reinterpret_cast<const half2*>(&b_raw);
    float2 f0 = __half22float2(f_h2[0]);
    float2 f1 = __half22float2(f_h2[1]);
    float2 f2 = __half22float2(f_h2[2]);
    float2 f3 = __half22float2(f_h2[3]);
    float2 d0 = __half22float2(b_h2[0]);
    float2 d1 = __half22float2(b_h2[1]);
    float2 d2 = __half22float2(b_h2[2]);
    float2 d3 = __half22float2(b_h2[3]);
    if (conv_body_bias != nullptr) {
        const float4 cb0 = *reinterpret_cast<const float4*>(conv_body_bias + c);
        const float4 cb1 = *reinterpret_cast<const float4*>(conv_body_bias + c + 4);
        d0.x += cb0.x;
        d0.y += cb0.y;
        d1.x += cb0.z;
        d1.y += cb0.w;
        d2.x += cb1.x;
        d2.y += cb1.y;
        d3.x += cb1.z;
        d3.y += cb1.w;
    }
    uint4 out_raw;
    half2* out_h2 = reinterpret_cast<half2*>(&out_raw);
    out_h2[0] = __floats2half2_rn(f0.x + d0.x, f0.y + d0.y);
    out_h2[1] = __floats2half2_rn(f1.x + d1.x, f1.y + d1.y);
    out_h2[2] = __floats2half2_rn(f2.x + d2.x, f2.y + d2.y);
    out_h2[3] = __floats2half2_rn(f3.x + d3.x, f3.y + d3.y);
    *reinterpret_cast<uint4*>(dst + size_t(p) * nf + c) = out_raw;
}

extern "C" __global__ void body_shortcut_nchw_f32(float* dst, const float* fea, const float* conv_body_out,
                                                  const float* conv_body_bias, int nf, int hw, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = (idx / hw) % nf;
    dst[idx] = fea[idx] + (conv_body_out[idx] + conv_body_bias[c]);
}

extern "C" __global__ void nearest2x_nhwc(half* dst, const half* src, int n, int h, int w, int nf) {
    const int vecs = nf >> 3;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int pixels = n * h * w;
    if (idx >= pixels * vecs) return;
    const int p = idx / vecs;
    const int c = (idx - p * vecs) << 3;
    const int x = p % w;
    const int y = (p / w) % h;
    const int batch = p / (w * h);
    const int oh = h * 2;
    const int ow = w * 2;
    const uint4 val = *reinterpret_cast<const uint4*>(src + size_t(p) * nf + c);
    const size_t base = (size_t(batch) * oh + size_t(y) * 2) * ow + size_t(x) * 2;
    *reinterpret_cast<uint4*>(dst + base * nf + c) = val;
    *reinterpret_cast<uint4*>(dst + (base + 1) * nf + c) = val;
    *reinterpret_cast<uint4*>(dst + (base + ow) * nf + c) = val;
    *reinterpret_cast<uint4*>(dst + (base + ow + 1) * nf + c) = val;
}

extern "C" __global__ void nearest2x_nchw_f32(float* dst, const float* src, int planes, int h, int w) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int oh = h * 2;
    const int ow = w * 2;
    const int total = planes * oh * ow;
    if (idx >= total) return;
    const int ox = idx % ow;
    const int oy = (idx / ow) % oh;
    const int plane = idx / (ow * oh);
    dst[idx] = src[(size_t(plane) * h + (oy >> 1)) * w + (ox >> 1)];
}

template<typename T>
__device__ void unpack_rgb_nhwc_impl(T* out, const half* src, const float* bias, int n, int out_h, int out_w,
                                       int full_h, int full_w, int rgb_lanes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int hw_out = out_h * out_w;
    const int total = n * hw_out;
    if (idx >= total) return;
    const int p = idx % hw_out;
    const int ox = p % out_w;
    const int oy = p / out_w;
    const int batch = idx / hw_out;
    const size_t src_pix = (size_t(batch) * full_h + oy) * full_w + ox;
    const uint2 raw = *reinterpret_cast<const uint2*>(src + src_pix * rgb_lanes);
    const half2* h2 = reinterpret_cast<const half2*>(&raw);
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

extern "C" __global__ void unpack_rgb_nhwc_f16(half* out, const half* src, const float* bias, int n, int out_h,
                                               int out_w, int full_h, int full_w, int rgb_lanes) {
    unpack_rgb_nhwc_impl<half>(out, src, bias, n, out_h, out_w, full_h, full_w, rgb_lanes);
}

extern "C" __global__ void unpack_rgb_nhwc_f32(float* out, const half* src, const float* bias, int n, int out_h,
                                               int out_w, int full_h, int full_w, int rgb_lanes) {
    unpack_rgb_nhwc_impl<float>(out, src, bias, n, out_h, out_w, full_h, full_w, rgb_lanes);
}

extern "C" __global__ void crop_nchw_f32(float* out, const float* src, const float* bias, int n, int out_h, int out_w,
                                         int full_h, int full_w) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int hw_out = out_h * out_w;
    const int total = n * 3 * hw_out;
    if (idx >= total) return;
    const int p = idx % hw_out;
    const int ox = p % out_w;
    const int oy = p / out_w;
    const int plane = idx / hw_out;
    const int c = plane % 3;
    const int batch = plane / 3;
    out[idx] = src[((size_t(batch) * 3 + c) * full_h + oy) * full_w + ox] + bias[c];
}
