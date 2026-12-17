// FiGSR FP32 reference path kernels (NHWC FP32 activations, NCHW FP32 RGB I/O).
#include <hip/hip_runtime.h>
#include "../../common/fp32.hpp"

namespace {

constexpr int figs_f32_border = 4;
constexpr int figs_f32_scale = 2;
constexpr int figs_f32_fourier = 8;
constexpr int figs_f32_hidden = 80;
constexpr int figs_f32_expansion = 160;

__device__ __forceinline__ float figs_gate(float g) { return g / (1.0f + expf(-g)); }

__device__ __forceinline__ int figs_reflected(int coord, int extent) {
    if (coord < 0)
        return -coord;
    return coord < extent ? coord : 2 * extent - coord - 2;
}

__device__ __forceinline__ float figs_gelu(float x) {
    return x * 0.5f * (1.0f + erff(x * 0.70710678118654752440f));
}

__device__ __forceinline__ float figs_normalize32_value(float value, float &sum) {
    sum = fmaf(value, value, sum);
    return value;
}

} // namespace

extern "C" __global__ void figsr_f32_pack_rgb(float *dst, const float *source, const float *statistics, int h, int w,
                                              int ph, int pw, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const int c = i % 8, pixel = i / 8;
    float normalized = 0.0f;
    if (c < 3) {
        const int x = figs_reflected(pixel % pw - figs_f32_border, w);
        const int y = figs_reflected(pixel / pw % ph - figs_f32_border, h);
        const int n = pixel / (ph * pw);
        const int j = ((n * 3 + c) * h + y) * w + x;
        normalized = (source[j] - statistics[c]) / statistics[c + 3];
    }
    dst[i] = normalized;
}

extern "C" __global__ void figsr_f32_rms_norm(float *dst, const float *source, const float *parameters, int pixels) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pixels * 32)
        return;
    const int pixel = idx / 32, lane = idx % 32;
    const float value = source[idx];
    float squared = value * value;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        squared += __shfl_xor(squared, offset, 32);
    const float norm = sqrtf(squared);
    const float denominator = fmaf(norm, parameters[2 * 32 + 1], parameters[2 * 32]);
    const float divided = value / denominator;
    dst[idx] = fmaf(divided, parameters[lane], parameters[32 + lane]);
}

extern "C" __global__ void figsr_f32_gate_identity(float *dst, const float *expanded, int pixels) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(pixels) * 48;
    if (idx >= total)
        return;
    const int p = static_cast<int>(idx / 48);
    const int c = static_cast<int>(idx % 48);
    const float gate = expanded[p * figs_f32_expansion + c];
    const float value = expanded[p * figs_f32_expansion + figs_f32_hidden + c];
    dst[p * figs_f32_hidden + c] = value * figs_gate(gate);
}

extern "C" __global__ void figsr_f32_extract_fourier(float *dst, const float *expanded, int area, int pixels) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pixels)
        return;
    const int n = p / area, local = p - n * area;
    for (int lane = 0; lane < figs_f32_fourier; ++lane)
        dst[(n * figs_f32_fourier + lane) * area + local] =
            expanded[p * figs_f32_expansion + figs_f32_expansion - 4 * figs_f32_fourier + lane];
}

extern "C" __global__ void figsr_f32_spectrum_norm(float *dst, const float2 *source, const float *parameters, int bins,
                                                   int pixels, float ortho) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pixels)
        return;
    const int n = p / bins, bin = p - n * bins;
    float values[16];
    float squared = 0.0f;
    for (int lane = 0; lane < 16; ++lane) {
        const int ch = lane < figs_f32_fourier ? lane : lane - figs_f32_fourier;
        const float2 bin_value = source[(n * figs_f32_fourier + ch) * bins + bin];
        const float raw = (lane < figs_f32_fourier ? bin_value.x : bin_value.y) * ortho;
        values[lane] = raw;
        squared = fmaf(raw, raw, squared);
    }
    const float norm = sqrtf(squared);
    const float denominator = fmaf(norm, parameters[2 * 16 + 1], parameters[2 * 16]);
    for (int lane = 0; lane < 16; ++lane)
        dst[p * 16 + lane] = fmaf(values[lane] / denominator, parameters[lane], parameters[16 + lane]);
}

extern "C" __global__ void figsr_f32_add_inplace(float *dst, const float *add, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        dst[i] += add[i];
}

extern "C" __global__ void figsr_f32_spectrum_gelu(float2 *dst, const float *source, int bins, int pixels) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(pixels) * figs_f32_fourier;
    if (idx >= total)
        return;
    const int p = static_cast<int>(idx / figs_f32_fourier);
    const int c = static_cast<int>(idx % figs_f32_fourier);
    const int n = p / bins, bin = p - n * bins;
    const float real = figs_gelu(source[p * 16 + 2 * c]);
    const float imag = figs_gelu(source[p * 16 + 2 * c + 1]);
    dst[(n * figs_f32_fourier + c) * bins + bin] = make_float2(real, imag);
}

extern "C" __global__ void figsr_f32_inverse_norm(float *values, const float *source, const float *parameters,
                                                  const float *expanded, int area, int pixels, float ortho) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pixels)
        return;
    const int n = p / area, local = p - n * area;
    float raw[figs_f32_fourier];
    float squared = 0.0f;
    for (int lane = 0; lane < figs_f32_fourier; ++lane) {
        raw[lane] = source[(n * figs_f32_fourier + lane) * area + local] * ortho;
        squared = fmaf(raw[lane], raw[lane], squared);
    }
    const float norm = sqrtf(squared);
    const float denominator = fmaf(norm, parameters[2 * figs_f32_fourier + 1], parameters[2 * figs_f32_fourier]);
    for (int lane = 0; lane < figs_f32_fourier; ++lane) {
        const int channel = figs_f32_hidden - 4 * figs_f32_fourier + lane;
        const float normalized =
            fmaf(raw[lane] / denominator, parameters[lane], parameters[figs_f32_fourier + lane]);
        const float gate = expanded[p * figs_f32_expansion + channel];
        values[p * figs_f32_hidden + channel] = normalized * figs_gate(gate);
    }
}

extern "C" __global__ void figsr_f32_split_spatial(float *dst, const float *expanded, int offset, int pixels) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(pixels) * 8;
    if (idx >= total)
        return;
    const int p = static_cast<int>(idx / 8), c = static_cast<int>(idx % 8);
    dst[p * 8 + c] = expanded[p * figs_f32_expansion + figs_f32_hidden + offset + c];
}

extern "C" __global__ void figsr_f32_gate_spatial(float *dst, const float *source, const float *expanded, int offset,
                                                  int pixels) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(pixels) * 8;
    if (idx >= total)
        return;
    const int p = static_cast<int>(idx / 8), c = static_cast<int>(idx % 8);
    const int lane = offset + c;
    const float gate = expanded[p * figs_f32_expansion + lane];
    dst[p * figs_f32_hidden + lane] = source[p * 8 + c] * figs_gate(gate);
}

extern "C" __global__ void figsr_f32_residual_norm(float *state, float *projected, const float *parameters,
                                                   int pixels) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pixels * 32)
        return;
    const int lane = idx % 32;
    const float value = projected[idx] + state[idx];
    state[idx] = value;
    float squared = value * value;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        squared += __shfl_xor(squared, offset, 32);
    const float norm = sqrtf(squared);
    const float denominator = fmaf(norm, parameters[2 * 32 + 1], parameters[2 * 32]);
    projected[idx] = fmaf(value / denominator, parameters[lane], parameters[32 + lane]);
}

extern "C" __global__ void figsr_f32_add_residual(float *state, const float *projected, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        state[i] += projected[i];
}

extern "C" __global__ void figsr_f32_copy(float *dst, const float *src, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        dst[i] = src[i];
}

extern "C" __global__ void figsr_f32_concat_tail(float *dst, const float *first, const float *second,
                                                 const float *third, int pixels) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pixels * 96)
        return;
    const int p = idx / 96, c = idx % 96;
    float value;
    if (c < 32)
        value = first[p * 32 + c];
    else if (c < 64)
        value = second[p * 32 + c - 32];
    else
        value = third[p * 32 + c - 64];
    dst[p * 96 + c] = value;
}

extern "C" __global__ void figsr_f32_shuffle_rgb(float *dst, const float *source, const float *statistics, int h,
                                                 int w, int ph, int pw, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const int x = i % (w * figs_f32_scale);
    const int row = i / (w * figs_f32_scale);
    const int y = row % (h * figs_f32_scale);
    const int c = row / (h * figs_f32_scale) % 3;
    const int n = row / (3 * h * figs_f32_scale);
    const int lane = c * figs_f32_scale * figs_f32_scale + (y % figs_f32_scale) * figs_f32_scale +
                     (x % figs_f32_scale);
    const int p = (n * ph + y / figs_f32_scale + figs_f32_border) * pw + x / figs_f32_scale + figs_f32_border;
    const float value = source[p * 16 + lane];
    dst[i] = value * statistics[c + 3] + statistics[c];
}
