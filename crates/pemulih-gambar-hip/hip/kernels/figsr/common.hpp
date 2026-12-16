// FiGSR HIP pointwise, spectral, and RGB kernels for the half-storage modes.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

namespace {

constexpr int border = 4, scale = 2, fourier = 8, hidden = 80, expansion = 2 * hidden;

__device__ __forceinline__ float round_half(float value, int fp16) {
    return fp16 ? __half2float(__float2half_rn(value)) : value;
}

__device__ __forceinline__ int reflected(int coordinate, int extent) {
    if (coordinate < 0)
        return -coordinate;
    return coordinate < extent ? coordinate : 2 * extent - coordinate - 2;
}

template <int C>
__device__ float normalize_half(float x, const float *parameters, int fp16) {
    const int lane = threadIdx.x % C;
    float squared = x * x;
#pragma unroll
    for (int offset = C / 2; offset; offset /= 2)
        squared += __shfl_xor(squared, offset, C);
    const float norm = round_half(sqrtf(squared), fp16);
    const float denominator =
        round_half(fmaf(norm, round_half(parameters[2 * C + 1], fp16), round_half(parameters[2 * C], fp16)),
                   fp16);
    const float divided = round_half(x / denominator, fp16);
    return fmaf(divided, round_half(parameters[lane], fp16), round_half(parameters[C + lane], fp16));
}

__device__ __forceinline__ float biased_half(half value, float bias, int fp16) {
    return round_half(__half2float(value) + round_half(bias, fp16), 1);
}

__device__ __forceinline__ float gate_value(const half *expanded, const float *bias, int pixel, int lane, int fp16) {
    const float g = biased_half(expanded[pixel * expansion + lane], bias[lane], fp16);
    return round_half(g / (1.f + expf(-g)), fp16);
}

} // namespace

extern "C" __global__ void pack_rgb(half *dst, const void *source, const float *statistics, int h, int w, int ph,
                                    int pw, int count, int fp16) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const int c = i % 8, pixel = i / 8;
    float normalized = 0.f;
    if (c < 3) {
        const int x = reflected(pixel % pw - border, w);
        const int y = reflected(pixel / pw % ph - border, h);
        const int n = pixel / (ph * pw);
        const int j = ((n * 3 + c) * h + y) * w + x;
        const float value = fp16 ? __half2float(static_cast<const half *>(source)[j])
                                 : static_cast<const float *>(source)[j];
        const float shifted = round_half(value - round_half(statistics[c], fp16), fp16);
        normalized = shifted / round_half(statistics[c + 3], fp16);
    }
    dst[i] = __float2half_rn(normalized);
}

extern "C" __global__ void bias_residual(half *dst, const half *convolution, const float *bias,
                                         const half *residual, int channels, int count, int fp16) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    float value = __half2float(convolution[i]) + round_half(bias[i % channels], fp16);
    if (residual != nullptr)
        value = round_half(value, fp16) + __half2float(residual[i]);
    dst[i] = __float2half_rn(value);
}

extern "C" __global__ void rms_norm(half *dst, const half *source, const float *parameters, int pixels, int fp16) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i / 32 >= pixels)
        return;
    dst[i] = __float2half_rn(normalize_half<32>(__half2float(source[i]), parameters, fp16));
}

extern "C" __global__ void residual_norm(half *state, half *projected, const float *bias, const float *parameters,
                                         int pixels, int fp16) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i / 32 >= pixels)
        return;
    const int lane = i % 32;
    const float projection = round_half(__half2float(projected[i]) + round_half(bias[lane], fp16), fp16);
    const float value = round_half(projection + __half2float(state[i]), 1);
    state[i] = __float2half_rn(value);
    projected[i] = __float2half_rn(normalize_half<32>(value, parameters, fp16));
}

extern "C" __global__ void copy_channels(half *dst, const half *source, int dst_stride, int source_stride,
                                         int dst_offset, int source_offset, int width, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const int pixel = i / width, channel = i % width;
    dst[pixel * dst_stride + dst_offset + channel] = source[pixel * source_stride + source_offset + channel];
}

extern "C" __global__ void extract_fourier_half(float *dst, const half *expanded, const float *bias, int area,
                                                int pixels, int fp16) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pixels * fourier)
        return;
    const int pixel = idx / fourier, lane = idx % fourier;
    constexpr int first = expansion - 4 * fourier;
    const int base = pixel / area * fourier * area + pixel % area;
    dst[base + lane * area] =
        round_half(biased_half(expanded[pixel * expansion + first + lane], bias[first + lane], fp16), 1);
}

extern "C" __global__ void split_spatial(half *dst, const half *expanded, const float *bias, int offset, int count,
                                         int fp16) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const int lane = hidden + offset + i % fourier;
    dst[i] = __float2half_rn(biased_half(expanded[i / fourier * expansion + lane], bias[lane], fp16));
}

extern "C" __global__ void gate_spatial(half *dst, const half *source, const float *bias, const half *expanded,
                                        const float *expanded_bias, int offset, int count, int fp16) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const int p = i / fourier, lane = offset + i % fourier;
    const float value = biased_half(source[i], bias[i % fourier], fp16);
    dst[p * hidden + lane] = __float2half_rn(value * gate_value(expanded, expanded_bias, p, lane, fp16));
}

extern "C" __global__ void spectrum_norm(half *dst, const float2 *source, const float *parameters, int bins,
                                         int pixels, float ortho, int fp16) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int p = i / (2 * fourier), lane = i % (2 * fourier);
    const bool active = p < pixels;
    float value = 0.f;
    if (active) {
        const float2 bin = source[(p / bins * fourier + lane % fourier) * bins + p % bins];
        value = round_half((lane < fourier ? bin.x : bin.y) * ortho, fp16);
    }
    const float normalized = normalize_half<2 * fourier>(value, parameters, fp16);
    if (active)
        dst[i] = __float2half_rn(normalized);
}

extern "C" __global__ void spectrum_gelu(float2 *dst, const half *source, const float *bias, int bins, int count,
                                         int fp16) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const int c = i / bins % fourier, p = i / (bins * fourier) * bins + i % bins;
    const int real = 2 * c, offset = p * 2 * fourier + real;
    const auto gelu = [&](int index) {
        const float x = round_half(__half2float(source[offset + index]) +
                                       round_half(bias[real + index], fp16),
                                   fp16);
        return round_half(x * 0.5f * (1.f + erff(x * 0.7071067811865475f)), fp16);
    };
    dst[i] = make_float2(gelu(0), gelu(1));
}

extern "C" __global__ void inverse_norm(half *dst, const float *source, const float *parameters,
                                        const half *expanded, const float *expanded_bias, int area, int pixels,
                                        float ortho, int fp16) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int p = i / fourier, lane = i % fourier;
    const bool active = p < pixels;
    float value = 0.f;
    if (active)
        value = round_half(source[(p / area * fourier + lane) * area + p % area] * ortho, fp16);
    const float normalized = round_half(normalize_half<fourier>(value, parameters, fp16), 1);
    if (active) {
        const int channel = hidden - 4 * fourier + lane;
        dst[p * hidden + channel] =
            __float2half_rn(normalized * gate_value(expanded, expanded_bias, p, channel, fp16));
    }
}

extern "C" __global__ void gate_identity(half *dst, const half *expanded, const float *bias, int count, int fp16) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    constexpr int channels = hidden - 4 * fourier;
    const int p = i / channels, lane = i % channels;
    const float value = biased_half(expanded[p * expansion + hidden + lane], bias[hidden + lane], fp16);
    dst[p * hidden + lane] = __float2half_rn(value * gate_value(expanded, bias, p, lane, fp16));
}

extern "C" __global__ void shuffle_rgb(void *dst, const half *source, const float *bias, const float *statistics, int h,
                                       int w, int ph, int pw, int count, int fp16) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const int x = i % (w * scale), row = i / (w * scale);
    const int y = row % (h * scale), c = row / (h * scale) % 3, n = row / (3 * h * scale);
    const int lane = c * scale * scale + y % scale * scale + x % scale;
    const int p = (n * ph + y / scale + border) * pw + x / scale + border;
    const float value = round_half(__half2float(source[p * 16 + lane]) + round_half(bias[lane], fp16), fp16);
    const float scaled = round_half(value * round_half(statistics[c + 3], fp16), fp16);
    const float shifted = scaled + round_half(statistics[c], fp16);
    if (fp16)
        static_cast<half *>(dst)[i] = __float2half_rn(shifted);
    else
        static_cast<float *>(dst)[i] = shifted;
}

extern "C" __global__ void depthwise_fpe(half *out, const half *in, const half *weight, int h, int w, int batch) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = batch * h * w * 16;
    if (idx >= total)
        return;
    const int c = idx % 16, pixel = idx / 16;
    const int n = pixel / (h * w), rem = pixel % (h * w), y = rem / w, x = rem % w;
    float acc = 0.f;
    for (int ky = -1; ky <= 1; ++ky) {
        const int yy = y + ky;
        if (yy < 0 || yy >= h)
            continue;
        for (int kx = -1; kx <= 1; ++kx) {
            const int xx = x + kx;
            if (xx < 0 || xx >= w)
                continue;
            const int tap = (ky + 1) * 3 + kx + 1;
            acc = fmaf(__half2float(in[((n * h + yy) * w + xx) * 16 + c]),
                       __half2float(weight[c * 9 + tap]), acc);
        }
    }
    out[idx] = __float2half_rn(acc);
}
