// ESRGAN FP32 reference path helpers: NCHW RGB I/O -> NHWC FP32 activations.
#include <hip/hip_runtime.h>
#include "../../common/fp32.hpp"

namespace {

__device__ __forceinline__ int esrgan_reflect(int idx, int len) {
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

} // namespace

extern "C" __global__ void esrgan_pack_unshuffle_f32(float *out, const float *in, int n, int h, int w, int hb, int wb,
                                                     int sf, int in_lanes) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(n) * hb * wb * in_lanes;
    if (idx >= total)
        return;
    const int c_out = static_cast<int>(idx % in_lanes);
    const long long pix = idx / in_lanes;
    const int xb = static_cast<int>(pix % wb);
    const int yb = static_cast<int>((pix / wb) % hb);
    const int batch = static_cast<int>(pix / (static_cast<long long>(wb) * hb));
    const int sf2 = sf * sf;
    const int in_nc = 3 * sf2;
    if (c_out >= in_nc) {
        out[idx] = 0.0f;
        return;
    }
    const int c = c_out / sf2;
    const int rem = c_out - c * sf2;
    const int dy = rem / sf;
    const int dx = rem - dy * sf;
    const int sy = esrgan_reflect(yb * sf + dy, h);
    const int sx = esrgan_reflect(xb * sf + dx, w);
    const long long src = ((static_cast<long long>(batch) * 3 + c) * h + sy) * w + sx;
    out[idx] = in[src];
}

extern "C" __global__ void esrgan_unpack_rgb_f32(float *out, const float *src, const float *bias, int n, int out_h,
                                                 int out_w, int full_h, int full_w, int rgb_stride) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long hw_out = static_cast<long long>(out_h) * out_w;
    const long long total = static_cast<long long>(n) * hw_out;
    if (idx >= total)
        return;
    const int p = static_cast<int>(idx % hw_out);
    const int ox = p % out_w;
    const int oy = p / out_w;
    const int batch = static_cast<int>(idx / hw_out);
    const long long src_pix = (static_cast<long long>(batch) * full_h + oy) * full_w + ox;
    const float *values = src + src_pix * rgb_stride;
    float r = values[0], g = values[1], b = values[2];
    if (bias) {
        r += bias[0];
        g += bias[1];
        b += bias[2];
    }
    const long long base = static_cast<long long>(batch) * 3 * hw_out + p;
    out[base] = r;
    out[base + hw_out] = g;
    out[base + hw_out * 2] = b;
}

extern "C" __global__ void esrgan_copy_nhwc_f32(float *dst, int dst_stride, int dst_offset, const float *src,
                                                int src_stride, int src_offset, int channels, int pixels) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(pixels) * channels;
    if (idx >= total)
        return;
    const int c = static_cast<int>(idx % channels);
    const int p = static_cast<int>(idx / channels);
    dst[static_cast<long long>(p) * dst_stride + dst_offset + c] =
        src[static_cast<long long>(p) * src_stride + src_offset + c];
}

extern "C" __global__ void esrgan_residual_f32(float *out, int out_stride, int out_offset, const float *conv,
                                               int conv_stride, int conv_offset, const float *residual,
                                               int residual_stride, int residual_offset, int channels, int pixels,
                                               float scale) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(pixels) * channels;
    if (idx >= total)
        return;
    const int c = static_cast<int>(idx % channels);
    const int p = static_cast<int>(idx / channels);
    const float value = residual[static_cast<long long>(p) * residual_stride + residual_offset + c] +
                        scale * conv[static_cast<long long>(p) * conv_stride + conv_offset + c];
    out[static_cast<long long>(p) * out_stride + out_offset + c] = value;
}

extern "C" __global__ void esrgan_rrdb_f32(float *rrdb, const float *residual, int residual_stride,
                                           const float *conv, int conv_stride, int channels, int pixels) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(pixels) * channels;
    if (idx >= total)
        return;
    const int c = static_cast<int>(idx % channels);
    const int p = static_cast<int>(idx / channels);
    const float value = rrdb[idx] + 0.2f * (residual[static_cast<long long>(p) * residual_stride + c] +
                                            0.2f * conv[static_cast<long long>(p) * conv_stride + c]);
    rrdb[idx] = value;
}

extern "C" __global__ void esrgan_add_f32(float *dst, const float *add, int channels, int pixels) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(pixels) * channels;
    if (idx < total)
        dst[idx] += add[idx];
}

extern "C" __global__ void esrgan_nearest2x_f32(float *dst, const float *src, int n, int h, int w, int channels) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(n) * h * w * channels;
    if (idx >= total)
        return;
    const int c = static_cast<int>(idx % channels);
    const int p = static_cast<int>(idx / channels);
    const int x = p % w;
    const int y = (p / w) % h;
    const int batch = p / (w * h);
    const int oh = h * 2, ow = w * 2;
    const float value = src[static_cast<long long>(p) * channels + c];
    const long long base = (static_cast<long long>(batch) * oh + static_cast<long long>(y) * 2) * ow +
                           static_cast<long long>(x) * 2;
    dst[base * channels + c] = value;
    dst[(base + 1) * channels + c] = value;
    dst[(base + ow) * channels + c] = value;
    dst[(base + ow + 1) * channels + c] = value;
}
