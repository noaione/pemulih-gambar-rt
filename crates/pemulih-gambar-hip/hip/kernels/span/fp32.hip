// SPAN FP32 reference path kernels (NHWC FP32 activations, NCHW FP32 RGB I/O).
#include <hip/hip_runtime.h>
#include "../../common/fp32.hpp"

extern "C" __global__ void span_pack_rgb_f32(float *out, const float *in, int batch, int h, int w) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long pixels = static_cast<long long>(batch) * h * w;
    if (idx >= pixels * 3)
        return;
    const int c = static_cast<int>(idx % 3);
    const long long pixel = idx / 3;
    const int area = h * w;
    const int n = static_cast<int>(pixel / area);
    const int p = static_cast<int>(pixel - static_cast<long long>(n) * area);
    out[idx] = in[(static_cast<long long>(n) * 3 + c) * area + p];
}

extern "C" __global__ void span_gate_f32(float *out, const float *projection, const float *shortcut,
                                         int features, int pixels) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(pixels) * features;
    if (idx >= total)
        return;
    const float value = projection[idx];
    const float skip = shortcut[idx];
    out[idx] = (value + skip) * 0.5f * tanhf(0.5f * value);
}

extern "C" __global__ void span_mix_f32(float *out, const float *first, const float *weight, const float *bias,
                                        const float *second, const float *third, const float *fourth, int pixels) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(pixels) * 48;
    if (idx >= total)
        return;
    const int oc = static_cast<int>(idx % 48);
    const int pixel = static_cast<int>(idx / 48);
    const float *inputs[4] = {first, second, third, fourth};
    float sum = bias[oc];
    for (int g = 0; g < 4; ++g) {
        const float *src = inputs[g] + static_cast<long long>(pixel) * 48;
        const float *wrow = weight + oc * 192 + g * 48;
        for (int c = 0; c < 48; ++c)
            sum = fmaf(src[c], wrow[c], sum);
    }
    out[static_cast<long long>(pixel) * 48 + oc] = sum;
}

extern "C" __global__ void span_shuffle_f32(float *out, const float *in, int batch, int h, int w, int in_stride) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(batch) * 12 * h * w;
    if (idx >= total)
        return;
    const int area = h * w;
    const int p = static_cast<int>(idx % area);
    const long long plane = idx / area;
    const int lane = static_cast<int>(plane % 12);
    const int n = static_cast<int>(plane / 12);
    const int y = p / w, x = p - y * w;
    const float value = in[(static_cast<long long>(n) * area + p) * in_stride + lane];
    const int c = lane / 4;
    const int oy = 2 * y + ((lane >> 1) & 1);
    const int ox = 2 * x + (lane & 1);
    const int ow = 2 * w;
    const long long dst = ((static_cast<long long>(n) * 3 + c) * (2 * h) + oy) * ow + ox;
    out[dst] = value;
}
