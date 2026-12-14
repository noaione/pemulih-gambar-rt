#include <cuda_fp16.h>
#include "../../common/tensor_core.cuh"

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

extern "C" __global__ void add_bias_nhwc(half* buf, const float* bias, int channels, int total_half2) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_half2) return;
    const int c2 = (idx % (channels >> 1)) << 1;
    half2* vec = reinterpret_cast<half2*>(buf);
    float2 v = __half22float2(vec[idx]);
    v.x += bias[c2];
    v.y += bias[c2 + 1];
    vec[idx] = __floats2half2_rn(v.x, v.y);
}

extern "C" __global__ void add_bias_nchw_f32(float* buf, const float* bias, int channels, int hw, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = (idx / hw) % channels;
    buf[idx] += bias[c];
}

extern "C" __global__ void bias_leakyrelu_nhwc(half* dst, const half* src, const float* bias, int dst_stride,
                                               int dst_offset, int src_stride, int channels, int pixels) {
    const int vec_ch = channels >> 1;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pixels * vec_ch) return;
    const int p = idx / vec_ch;
    const int c2 = (idx - p * vec_ch) << 1;
    const half2* src_h2 = reinterpret_cast<const half2*>(src + size_t(p) * src_stride + c2);
    half2* dst_h2 = reinterpret_cast<half2*>(dst + size_t(p) * dst_stride + dst_offset + c2);
    float2 v = __half22float2(*src_h2);
    if (bias != nullptr) {
        v.x += bias[c2];
        v.y += bias[c2 + 1];
    }
    v.x = v.x >= 0.0f ? v.x : 0.2f * v.x;
    v.y = v.y >= 0.0f ? v.y : 0.2f * v.y;
    *dst_h2 = __floats2half2_rn(v.x, v.y);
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
    const int vec_ch = nf >> 1;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pixels * vec_ch) return;
    const int p = idx / vec_ch;
    const int c2 = (idx - p * vec_ch) << 1;
    half2* r_h2 = reinterpret_cast<half2*>(rdb_x + size_t(p) * rdb_stride + c2);
    const half2* c5_h2 = reinterpret_cast<const half2*>(conv5_out + size_t(p) * nf + c2);
    float2 rx = __half22float2(*r_h2);
    float2 c5 = __half22float2(*c5_h2);
    if (conv5_bias != nullptr) {
        c5.x += conv5_bias[c2];
        c5.y += conv5_bias[c2 + 1];
    }
    const float2 out = make_float2(rx.x + 0.2f * c5.x, rx.y + 0.2f * c5.y);
    const half2 packed = __floats2half2_rn(out.x, out.y);
    *r_h2 = packed;
    if (cat_dst != nullptr) {
        *reinterpret_cast<half2*>(cat_dst + size_t(p) * cat_stride + c2) = packed;
    }
}

extern "C" __global__ void rrdb_residual_nhwc(half* rrdb_x, half* cat_dst, int cat_stride, const half* rdb_x,
                                              int rdb_stride, const half* conv5_out, const float* conv5_bias, int nf,
                                              int pixels) {
    const int vec_ch = nf >> 1;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pixels * vec_ch) return;
    const int p = idx / vec_ch;
    const int c2 = (idx - p * vec_ch) << 1;
    half2* rr_h2 = reinterpret_cast<half2*>(rrdb_x + size_t(p) * nf + c2);
    const half2* r_h2 = reinterpret_cast<const half2*>(rdb_x + size_t(p) * rdb_stride + c2);
    const half2* c5_h2 = reinterpret_cast<const half2*>(conv5_out + size_t(p) * nf + c2);
    float2 rrx = __half22float2(*rr_h2);
    float2 rx = __half22float2(*r_h2);
    float2 c5 = __half22float2(*c5_h2);
    if (conv5_bias != nullptr) {
        c5.x += conv5_bias[c2];
        c5.y += conv5_bias[c2 + 1];
    }
    const float2 rdb3 = make_float2(rx.x + 0.2f * c5.x, rx.y + 0.2f * c5.y);
    const float2 out = make_float2(rrx.x + 0.2f * rdb3.x, rrx.y + 0.2f * rdb3.y);
    const half2 packed = __floats2half2_rn(out.x, out.y);
    *rr_h2 = packed;
    if (cat_dst != nullptr) {
        *reinterpret_cast<half2*>(cat_dst + size_t(p) * cat_stride + c2) = packed;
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
    const int vec_ch = nf >> 1;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pixels * vec_ch) return;
    const int p = idx / vec_ch;
    const int c2 = (idx - p * vec_ch) << 1;
    const half2* f_h2 = reinterpret_cast<const half2*>(fea + size_t(p) * nf + c2);
    const half2* b_h2 = reinterpret_cast<const half2*>(conv_body_out + size_t(p) * nf + c2);
    float2 f = __half22float2(*f_h2);
    float2 b = __half22float2(*b_h2);
    if (conv_body_bias != nullptr) {
        b.x += conv_body_bias[c2];
        b.y += conv_body_bias[c2 + 1];
    }
    *reinterpret_cast<half2*>(dst + size_t(p) * nf + c2) = __floats2half2_rn(f.x + b.x, f.y + b.y);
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
    const int total = n * 3 * hw_out;
    if (idx >= total) return;
    const int p = idx % hw_out;
    const int ox = p % out_w;
    const int oy = p / out_w;
    const int plane = idx / hw_out;
    const int c = plane % 3;
    const int batch = plane / 3;
    const size_t src_pix = (size_t(batch) * full_h + oy) * full_w + ox;
    float v = __half2float(src[src_pix * rgb_lanes + c]);
    if (bias != nullptr) v += bias[c];
    if constexpr (sizeof(T) == 2) {
        out[idx] = __float2half_rn(v);
    } else {
        out[idx] = v;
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
