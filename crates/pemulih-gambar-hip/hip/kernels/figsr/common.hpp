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
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= pixels)
        return;
    constexpr int first = expansion - 4 * fourier;
    const uint4 raw = *reinterpret_cast<const uint4 *>(expanded + pixel * expansion + first);
    const half *src = reinterpret_cast<const half *>(&raw);
    const int base = pixel / area * fourier * area + pixel % area;
#pragma unroll
    for (int lane = 0; lane < fourier; ++lane)
        dst[base + lane * area] =
            round_half(biased_half(src[lane], bias[first + lane], fp16), 1);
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
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int pixels = count / fourier;
    if (idx >= pixels * 2)
        return;
    const int p = idx >> 1, c0 = (idx & 1) * 4;
    const uint2 s_raw = *reinterpret_cast<const uint2 *>(source + p * fourier + c0);
    const uint2 e_raw = *reinterpret_cast<const uint2 *>(expanded + p * expansion + offset + c0);
    const half *s_vals = reinterpret_cast<const half *>(&s_raw);
    const half *e_vals = reinterpret_cast<const half *>(&e_raw);
    uint2 out;
    half *dst_h = reinterpret_cast<half *>(&out);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int lane = offset + c0 + j;
        const float value = biased_half(s_vals[j], bias[c0 + j], fp16);
        const float g = biased_half(e_vals[j], expanded_bias[lane], fp16);
        const float gate = round_half(g / (1.f + expf(-g)), fp16);
        dst_h[j] = __float2half_rn(value * gate);
    }
    *reinterpret_cast<uint2 *>(dst + p * hidden + offset + c0) = out;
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
    constexpr int channels = hidden - 4 * fourier;
    constexpr int chunks = channels / 8;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int pixels = count / channels;
    if (idx >= pixels * chunks)
        return;
    const int p = idx / chunks, lane = (idx % chunks) * 8;
    const uint4 g_raw = *reinterpret_cast<const uint4 *>(expanded + p * expansion + lane);
    const uint4 v_raw = *reinterpret_cast<const uint4 *>(expanded + p * expansion + hidden + lane);
    const half *g_vals = reinterpret_cast<const half *>(&g_raw);
    const half *v_vals = reinterpret_cast<const half *>(&v_raw);
    uint4 out;
    half *dst_h = reinterpret_cast<half *>(&out);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int ch = lane + j;
        const float g = biased_half(g_vals[j], bias[ch], fp16);
        const float gate = round_half(g / (1.f + expf(-g)), fp16);
        const float value = biased_half(v_vals[j], bias[hidden + ch], fp16);
        dst_h[j] = __float2half_rn(value * gate);
    }
    *reinterpret_cast<uint4 *>(dst + p * hidden + lane) = out;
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
    __shared__ __align__(16) half ws[9][16];
    const int t = threadIdx.x;
    for (int i = t; i < 16 * 9; i += 256) {
        const int c = i / 9, tap = i % 9;
        ws[tap][c] = weight[c * 9 + tap];
    }
    __syncthreads();
    const int pixel = blockIdx.x * blockDim.x + t;
    const int total = batch * h * w;
    if (pixel >= total)
        return;
    const int n = pixel / (h * w), rem = pixel % (h * w), y = rem / w, x = rem % w;
    float acc[16] = {};
    for (int ky = -1; ky <= 1; ++ky) {
        const int yy = y + ky;
        if (yy < 0 || yy >= h)
            continue;
        for (int kx = -1; kx <= 1; ++kx) {
            const int xx = x + kx;
            if (xx < 0 || xx >= w)
                continue;
            const int tap = (ky + 1) * 3 + kx + 1;
            const uint4 w_raw = *reinterpret_cast<const uint4 *>(&ws[tap][0]);
            const uint4 w_hi = *reinterpret_cast<const uint4 *>(&ws[tap][8]);
            const half *wv = reinterpret_cast<const half *>(&w_raw);
            const half *wv_hi = reinterpret_cast<const half *>(&w_hi);
            const uint4 x_raw =
                *reinterpret_cast<const uint4 *>(in + ((size_t(n) * h + yy) * w + xx) * 16);
            const uint4 x_hi =
                *reinterpret_cast<const uint4 *>(in + ((size_t(n) * h + yy) * w + xx) * 16 + 8);
            const half *xv = reinterpret_cast<const half *>(&x_raw);
            const half *xv_hi = reinterpret_cast<const half *>(&x_hi);
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                const half xc = c < 8 ? xv[c] : xv_hi[c - 8];
                const half wc = c < 8 ? wv[c] : wv_hi[c - 8];
                acc[c] = fmaf(__half2float(xc), __half2float(wc), acc[c]);
            }
        }
    }
    half *dst = out + size_t(pixel) * 16;
    uint4 lo, hi;
    half *p0 = reinterpret_cast<half *>(&lo);
    half *p1 = reinterpret_cast<half *>(&hi);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        p0[c] = __float2half_rn(acc[c]);
        p1[c] = __float2half_rn(acc[c + 8]);
    }
    *reinterpret_cast<uint4 *>(dst) = lo;
    *reinterpret_cast<uint4 *>(dst + 8) = hi;
}
