// SMoSR FP32 reference path kernels (NHWC FP32 activations, NCHW FP32 RGB I/O).
#include <hip/hip_runtime.h>
#include "../../common/fp32.hpp"

namespace {

constexpr int smosr_context = 2;

__device__ __forceinline__ int smosr_reflect(int coord, int extent) {
    if (coord < 0)
        return -coord;
    return coord < extent ? coord : 2 * extent - coord - 2;
}

} // namespace

extern "C" __global__ void smosr_pack_f32(float *out, const float *in, int batch, int h, int w, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count)
        return;
    const int ph = h + 2 * smosr_context, pw = w + 2 * smosr_context;
    const int x_pad = idx % pw, y_pad = (idx / pw) % ph;
    const int n = idx / (pw * ph);
    const int y = smosr_reflect(y_pad - smosr_context, h);
    const int x = smosr_reflect(x_pad - smosr_context, w);
    const int area = h * w;
    float *dst = out + static_cast<long long>(idx) * 8;
    dst[0] = in[(static_cast<long long>(n) * 3 + 0) * area + y * w + x];
    dst[1] = in[(static_cast<long long>(n) * 3 + 1) * area + y * w + x];
    dst[2] = in[(static_cast<long long>(n) * 3 + 2) * area + y * w + x];
    for (int c = 3; c < 8; ++c)
        dst[c] = 0.0f;
}

extern "C" __global__ void smosr_gate_f32(float *out, const float *projection, const float *shortcut,
                                          const float *middle, int pixels) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(pixels) * 48;
    if (idx >= total)
        return;
    const int pixel = static_cast<int>(idx / 48);
    const int c = static_cast<int>(idx % 48);
    const float value = projection[static_cast<long long>(pixel) * 96 + c];
    const float gate = projection[static_cast<long long>(pixel) * 96 + 48 + c];
    float result = (value + shortcut[idx]) * tanhf(gate);
    if (middle)
        result += middle[idx];
    out[idx] = result;
}

extern "C" __global__ void smosr_concat_f32(float *out, const float *rgb, const float *body, int pixels) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(pixels) * 64;
    if (idx >= total)
        return;
    const int pixel = static_cast<int>(idx / 64);
    const int c = static_cast<int>(idx % 64);
    float value = 0.0f;
    if (c < 12)
        value = rgb[static_cast<long long>(pixel) * 16 + c];
    else if (c < 60)
        value = body[static_cast<long long>(pixel) * 48 + c - 12];
    out[idx] = value;
}

extern "C" __global__ void smosr_shuffle_f32(float *out, const float *in, int batch, int h, int w) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long oh = 2 * h, ow = 2 * w;
    const long long total = static_cast<long long>(batch) * 3 * oh * ow;
    if (idx >= total)
        return;
    const int x = static_cast<int>(idx % ow);
    const long long row = idx / ow;
    const int y = static_cast<int>(row % oh);
    const int plane = static_cast<int>(row / oh);
    const int c = plane % 3;
    const int n = plane / 3;
    const int lane = c * 4 + (y & 1) * 2 + (x & 1);
    const int ph = h + 2 * smosr_context, pw = w + 2 * smosr_context;
    const int py = y / 2 + smosr_context, px = x / 2 + smosr_context;
    const long long src_pixel = (static_cast<long long>(n) * ph + py) * pw + px;
    out[idx] = in[src_pixel * 16 + lane];
}
