// MoSR FP32 reference path kernels (NHWC FP32 activations, NCHW FP32 RGB I/O).
#include <hip/hip_runtime.h>
#include "../../common/fp32.hpp"

namespace {

__device__ __forceinline__ float mish_exact(float x) {
    return x * tanhf(x > 20.0f ? x : log1pf(expf(x)));
}

__device__ __forceinline__ float sigmoid_exact(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float mosr_fp32_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor(value, offset, 32);
    return value;
}

} // namespace

extern "C" __global__ void mosr_pack_rgb_f32(float *out, const float *in, int h, int w, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;
    const int pixel = idx / 3;
    const int c = idx - pixel * 3;
    const int hw = h * w;
    const int n = pixel / hw;
    const int p = pixel - n * hw;
    out[idx] = in[(static_cast<long long>(n) * 3 + c) * hw + p];
}

extern "C" __global__ void mosr_bias_norm_f32(float *state, float *norm_out, const float *weight, const float *bias,
                                              int dim, int pixels) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= pixels)
        return;
    const float *row = state + static_cast<long long>(warp) * dim;
    float sum = 0.0f;
    for (int c = lane; c < dim; c += 32)
        sum += row[c];
    const float mean = mosr_fp32_warp_sum(sum) / static_cast<float>(dim);
    float var = 0.0f;
    for (int c = lane; c < dim; c += 32) {
        const float d = row[c] - mean;
        var = fmaf(d, d, var);
    }
    const float denominator = sqrtf(mosr_fp32_warp_sum(var) / static_cast<float>(dim) + 1e-6f);
    for (int c = lane; c < dim; c += 32) {
        const float normalized = (row[c] - mean) / denominator;
        norm_out[static_cast<long long>(warp) * dim + c] = fmaf(normalized, weight[c], bias[c]);
    }
}

extern "C" __global__ void mosr_gate_f32(float *gated, const float *projected, const float *dw_weight,
                                         const float *dw_bias, int dim, int hidden, int ksize, int h, int w,
                                         int pixels) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(pixels) * hidden;
    if (idx >= total)
        return;
    const int pixel = static_cast<int>(idx / hidden);
    const int c = static_cast<int>(idx % hidden);
    const int plain = hidden - dim;
    const float *row = projected + static_cast<long long>(pixel) * (2 * hidden);
    if (c < plain) {
        gated[idx] = mish_exact(row[c]) * row[hidden + c];
        return;
    }
    const int ch = c - plain;
    const int in_ch = 2 * hidden - dim + ch;
    const int area = h * w;
    const int n = pixel / area;
    const int local = pixel - n * area;
    const int y = local / w, x = local - y * w;
    const int radius = ksize / 2;
    const long long base = static_cast<long long>(n) * area;
    float acc = 0.0f;
    for (int ky = 0; ky < ksize; ++ky) {
        const int ny = y + ky - radius;
        if (ny < 0 || ny >= h)
            continue;
        for (int kx = 0; kx < ksize; ++kx) {
            const int nx = x + kx - radius;
            if (nx < 0 || nx >= w)
                continue;
            const long long np = base + ny * w + nx;
            acc = fmaf(projected[np * (2 * hidden) + in_ch],
                       dw_weight[static_cast<long long>(ch) * ksize * ksize + ky * ksize + kx], acc);
        }
    }
    acc += dw_bias[ch];
    gated[idx] = mish_exact(row[c]) * acc;
}

extern "C" __global__ void mosr_mish_residual_norm_f32(float *state, float *norm_out, const float *fc2_out,
                                                       const float *weight, const float *bias, int dim, int pixels) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= pixels)
        return;
    float *srow = state + static_cast<long long>(warp) * dim;
    const float *frow = fc2_out + static_cast<long long>(warp) * dim;
    float sum = 0.0f;
    for (int c = lane; c < dim; c += 32) {
        const float v = mish_exact(frow[c]) + (srow[c] - 0.5f);
        srow[c] = v;
        sum += v;
    }
    const float mean = mosr_fp32_warp_sum(sum) / static_cast<float>(dim);
    float var = 0.0f;
    for (int c = lane; c < dim; c += 32) {
        const float d = srow[c] - mean;
        var = fmaf(d, d, var);
    }
    const float denominator = sqrtf(mosr_fp32_warp_sum(var) / static_cast<float>(dim) + 1e-6f);
    for (int c = lane; c < dim; c += 32) {
        const float normalized = (srow[c] - mean) / denominator;
        norm_out[static_cast<long long>(warp) * dim + c] = fmaf(normalized, weight[c], bias[c]);
    }
}

extern "C" __global__ void mosr_mish_residual_f32(float *state, const float *fc2_out, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;
    state[idx] = mish_exact(fc2_out[idx]) + (state[idx] - 0.5f);
}

extern "C" __global__ void mosr_mish_inplace_f32(float *buf, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total)
        buf[idx] = mish_exact(buf[idx]);
}

extern "C" __global__ void mosr_combine_f32(float *state, const float *sc_main, const float *sc_11, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;
    state[idx] = state[idx] + (sc_main[idx] + sc_11[idx] - 0.5f);
}

extern "C" __global__ void mosr_dysample_f32(float *sampled, const float *state, const float *offset,
                                             const float *scope, int dim, int groups, int scale, int h, int w,
                                             int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;
    const int g = idx % groups;
    const int out_pix = idx / groups;
    const int oh = h * scale, ow = w * scale;
    const int ox = out_pix % ow, oy = (out_pix / ow) % oh, n = out_pix / (ow * oh);
    const int group_ch = dim / groups;
    const int iy = oy / scale, ix = ox / scale, sy = oy % scale, sx = ox % scale;
    const int scale2 = scale * scale;
    const int sub = sy * scale + sx;
    const int offset_ch = 2 * groups * scale2;
    const int x_ch = g * scale2 + sub;
    const int y_ch = (groups + g) * scale2 + sub;
    const long long in_pix = (static_cast<long long>(n) * h + iy) * w + ix;
    const float off_x = offset[in_pix * offset_ch + x_ch];
    const float scp_x = sigmoid_exact(scope[in_pix * offset_ch + x_ch]);
    const float off_y = offset[in_pix * offset_ch + y_ch];
    const float scp_y = sigmoid_exact(scope[in_pix * offset_ch + y_ch]);
    const float init_x = (float(sx) - 0.5f * float(scale - 1)) / float(scale);
    const float init_y = (float(sy) - 0.5f * float(scale - 1)) / float(scale);
    const float dx = off_x * scp_x * 0.5f + init_x;
    const float dy = off_y * scp_y * 0.5f + init_y;
    const float ux = fminf(fmaxf(float(ix) + dx, 0.0f), float(w - 1));
    const float uy = fminf(fmaxf(float(iy) + dy, 0.0f), float(h - 1));
    const int x0 = int(floorf(ux)), y0 = int(floorf(uy));
    const int x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
    const float wx = ux - float(x0), wy = uy - float(y0);
    const long long base = static_cast<long long>(n) * h * w;
    const float *p00 = state + (base + static_cast<long long>(y0) * w + x0) * dim + g * group_ch;
    const float *p01 = state + (base + static_cast<long long>(y0) * w + x1) * dim + g * group_ch;
    const float *p10 = state + (base + static_cast<long long>(y1) * w + x0) * dim + g * group_ch;
    const float *p11 = state + (base + static_cast<long long>(y1) * w + x1) * dim + g * group_ch;
    float *dst = sampled + static_cast<long long>(out_pix) * dim + g * group_ch;
    for (int c = 0; c < group_ch; ++c) {
        const float top = p00[c] + wx * (p01[c] - p00[c]);
        const float bot = p10[c] + wx * (p11[c] - p10[c]);
        dst[c] = top + wy * (bot - top);
    }
}

extern "C" __global__ void mosr_gps_shuffle_f32(float *out, const float *in, int scale, int h, int w, int ensemble,
                                                int in_stride, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;
    const int oh = h * scale, ow = w * scale;
    const int ox = idx % ow, oy = (idx / ow) % oh, oc = (idx / (ow * oh)) % 3;
    const int n = idx / (ow * oh * 3);
    const int iy = oy / scale, ix = ox / scale;
    const int c_sub = (oc * scale + (oy % scale)) * scale + (ox % scale);
    const int plane = 3 * scale * scale;
    const long long pix = (static_cast<long long>(n) * h + iy) * w + ix;
    const float *row = in + pix * in_stride;
    float sum = 0.0f;
    for (int k = 0; k < ensemble; ++k)
        sum += row[k * plane + c_sub];
    out[idx] = ensemble > 1 ? sum / float(ensemble) : sum;
}

extern "C" __global__ void mosr_unpack_rgb_f32(float *out, const float *in, int n, int area, int in_stride) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n * area;
    if (idx >= total)
        return;
    const int batch = idx / area;
    const int p = idx - batch * area;
    const float *row = in + static_cast<long long>(idx) * in_stride;
    out[(static_cast<long long>(batch) * 3 + 0) * area + p] = row[0];
    out[(static_cast<long long>(batch) * 3 + 1) * area + p] = row[1];
    out[(static_cast<long long>(batch) * 3 + 2) * area + p] = row[2];
}
