// MoESR FP32 reference path kernels (NHWC FP32 activations, NCHW FP32 RGB I/O).
#include <hip/hip_runtime.h>
#include "../../common/fp32.hpp"

namespace {

__device__ __forceinline__ float moesr_mish(float x) {
    return x * tanhf(x > 20.0f ? x : log1pf(expf(x)));
}

__device__ __forceinline__ float moesr_leaky(float x) { return x > 0.0f ? x : 0.1f * x; }

__device__ __forceinline__ float moesr_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor(value, offset, 32);
    return value;
}

} // namespace

extern "C" __global__ void moesr_pack_rgb_f32(float *out, const float *in, int h, int w, int ph, int pw, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;
    const int pixel = idx / 3, c = idx - pixel * 3;
    const int n = pixel / (ph * pw);
    int y = pixel / pw % ph, x = pixel % pw;
    if (y >= h)
        y = h - 2;
    if (x >= w)
        x = w - 2;
    out[idx] = in[(static_cast<long long>(n) * 3 + c) * h * w + y * w + x];
}

extern "C" __global__ void moesr_input_bias_norm_f32(float *state, float *initial, float *normalized,
                                                     const float *projected, const float *weight,
                                                     const float *norm_bias, int pixels) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= pixels)
        return;
    const long long base = static_cast<long long>(warp) * 64;
    const int c = 2 * lane;
    const float v0 = projected[base + c];
    const float v1 = projected[base + c + 1];
    initial[base + c] = v0;
    initial[base + c + 1] = v1;
    state[base + c] = v0;
    state[base + c + 1] = v1;
    const float mean = moesr_warp_sum(v0 + v1) / 64.0f;
    const float d0 = v0 - mean, d1 = v1 - mean;
    const float variance = moesr_warp_sum(d0 * d0 + d1 * d1) / 64.0f;
    const float denominator = sqrtf(variance + 1e-6f);
    normalized[base + c] = ((v0 - mean) / denominator) * weight[c] + norm_bias[c];
    normalized[base + c + 1] = ((v1 - mean) / denominator) * weight[c + 1] + norm_bias[c + 1];
}

extern "C" __global__ void moesr_residual_norm_f32(float *state, float *normalized, const float *projected,
                                                   const float *gamma, const float *weight, const float *norm_bias,
                                                   int pixels) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= pixels)
        return;
    const long long base = static_cast<long long>(warp) * 64;
    const int c = 2 * lane;
    const float v0 = fmaf(moesr_mish(projected[base + c]), gamma[c], state[base + c]);
    const float v1 = fmaf(moesr_mish(projected[base + c + 1]), gamma[c + 1], state[base + c + 1]);
    state[base + c] = v0;
    state[base + c + 1] = v1;
    const float mean = moesr_warp_sum(v0 + v1) / 64.0f;
    const float d0 = v0 - mean, d1 = v1 - mean;
    const float variance = moesr_warp_sum(d0 * d0 + d1 * d1) / 64.0f;
    const float denominator = sqrtf(variance + 1e-6f);
    normalized[base + c] = ((v0 - mean) / denominator) * weight[c] + norm_bias[c];
    normalized[base + c + 1] = ((v1 - mean) / denominator) * weight[c + 1] + norm_bias[c + 1];
}

extern "C" __global__ void moesr_gated_residual_f32(float *state, const float *projected, const float *gamma,
                                                    int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;
    const int c = idx & 63;
    state[idx] = fmaf(moesr_mish(projected[idx]), gamma[c], state[idx]);
}

extern "C" __global__ void moesr_reduce_norm_f32(float *reduced, float *normalized, const float *projected,
                                                 const float *weight, const float *norm_bias, int h, int w,
                                                 int pixels) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= pixels)
        return;
    const int n = warp / (h * w);
    const int local = warp - n * h * w;
    const int y = local / w, x = local - y * w;
    const int full_w = 2 * w;
    const long long base = static_cast<long long>(warp) * 64;
    float values[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int c = 2 * lane + j;
        const int in_ch = c / 4;
        const int sub = c & 3;
        const int fy = 2 * y + sub / 2;
        const int fx = 2 * x + sub % 2;
        const long long src_pix = (static_cast<long long>(n) * 2 * h + fy) * full_w + fx;
        const float v = moesr_leaky(projected[src_pix * 16 + in_ch]);
        values[j] = v;
        reduced[base + c] = v;
    }
    const float mean = moesr_warp_sum(values[0] + values[1]) / 64.0f;
    const float d0 = values[0] - mean, d1 = values[1] - mean;
    const float variance = moesr_warp_sum(d0 * d0 + d1 * d1) / 64.0f;
    const float denominator = sqrtf(variance + 1e-6f);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int c = 2 * lane + j;
        normalized[base + c] = ((values[j] - mean) / denominator) * weight[c] + norm_bias[c];
    }
}

extern "C" __global__ void moesr_gate_f32(float *gated, const float *projected, const float *square,
                                          const float *square_bias, const float *row, const float *row_bias,
                                          const float *column, const float *column_bias, int hidden, int h, int w,
                                          int pixels) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(pixels) * hidden;
    if (idx >= total)
        return;
    const int pixel = static_cast<int>(idx / hidden);
    const int c = static_cast<int>(idx % hidden);
    const int plain = hidden - 24;
    const float *in = projected + static_cast<long long>(pixel) * (2 * hidden);
    const float gate = in[c];
    float value;
    if (c < plain) {
        value = in[hidden + c];
    } else {
        const int branch = c - plain;
        const int type = branch / 8;
        const int local = branch & 7;
        const int radius_x = type == 0 ? 1 : type == 1 ? 5 : 0;
        const int radius_y = type == 0 ? 1 : type == 2 ? 5 : 0;
        const int width = 2 * radius_x + 1;
        const int taps = width * (2 * radius_y + 1);
        const float *filter = (type == 0 ? square : type == 1 ? row : column) + local * taps;
        const float offset = (type == 0 ? square_bias : type == 1 ? row_bias : column_bias)[local];
        const int in_ch = 2 * hidden - 24 + branch;
        const int area = h * w;
        const int n = pixel / area;
        const int pos = pixel - n * area;
        const int y = pos / w, x = pos - y * w;
        const long long batch_base = static_cast<long long>(n) * area;
        float acc = 0.0f;
        for (int ky = 0; ky < 2 * radius_y + 1; ++ky) {
            const int ny = y + ky - radius_y;
            if (ny < 0 || ny >= h)
                continue;
            for (int kx = 0; kx < width; ++kx) {
                const int nx = x + kx - radius_x;
                if (nx < 0 || nx >= w)
                    continue;
                const int tap = ky * width + kx;
                const long long np = batch_base + ny * w + nx;
                acc = fmaf(filter[tap], projected[np * (2 * hidden) + in_ch], acc);
            }
        }
        value = acc + offset;
    }
    gated[idx] = moesr_mish(gate) * value;
}

extern "C" __global__ void moesr_expand_residual_norm_f32(float *state, float *normalized, const float *projected,
                                                          const float *weight, const float *norm_bias, int h,
                                                          int w, int pixels) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= pixels)
        return;
    const int hh = h / 2, ww = w / 2;
    const int n = warp / (h * w);
    const int local = warp - n * h * w;
    const int x = local % w, y = local / w;
    const int sub = 2 * (y & 1) + (x & 1);
    const long long reduced_pix = (static_cast<long long>(n) * hh + y / 2) * ww + x / 2;
    const long long base = static_cast<long long>(warp) * 64;
    float values[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int c = 2 * lane + j;
        const float v = moesr_leaky(projected[reduced_pix * 256 + 4 * c + sub]) + state[base + c];
        values[j] = v;
        state[base + c] = v;
    }
    const float mean = moesr_warp_sum(values[0] + values[1]) / 64.0f;
    const float d0 = values[0] - mean, d1 = values[1] - mean;
    const float variance = moesr_warp_sum(d0 * d0 + d1 * d1) / 64.0f;
    const float denominator = sqrtf(variance + 1e-6f);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int c = 2 * lane + j;
        normalized[base + c] = ((values[j] - mean) / denominator) * weight[c] + norm_bias[c];
    }
}

extern "C" __global__ void moesr_expand_residual_add_f32(float *state, const float *initial, const float *projected,
                                                         int h, int w, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;
    const int c = idx & 63;
    const int pixel = idx / 64;
    const int hh = h / 2, ww = w / 2;
    const int n = pixel / (h * w);
    const int local = pixel - n * h * w;
    const int x = local % w, y = local / w;
    const int sub = 2 * (y & 1) + (x & 1);
    const long long reduced_pix = (static_cast<long long>(n) * hh + y / 2) * ww + x / 2;
    const float v = moesr_leaky(projected[reduced_pix * 256 + 4 * c + sub]) + state[idx];
    state[idx] = v + initial[idx];
}

extern "C" __global__ void moesr_output_rgb_f32(float *out, const float *projected, int out_h, int out_w, int ph,
                                                int pw, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;
    const int hw = out_h * out_w;
    const int p = idx % hw;
    const int plane = idx / hw;
    const int c = plane % 3, n = plane / 3;
    const int x = p % out_w, y = p / out_w;
    const int channel = 16 * c + 4 * (y & 3) + (x & 3);
    const long long src = (static_cast<long long>(n) * ph + y / 4) * pw + x / 4;
    out[idx] = projected[src * 48 + channel];
}
