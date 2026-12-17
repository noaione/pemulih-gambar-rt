// SPAN scalar/non-matmul HIP kernels for gfx10 and PGRT_HIP_VARIANT=no-matmul.
// FP32-accumulating convolution helpers from non_matmul.hpp.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "../../common/non_matmul.hpp"

namespace {

using pgrt_non_matmul::dot2;
using pgrt_non_matmul::half2_from_bits;

template <class T>
__device__ void pack_impl(half *output, const T *image, int area, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const T *source = image + static_cast<long long>(i / area) * 3 * area + i % area;
    const float r = static_cast<float>(source[0]);
    const float g = static_cast<float>(source[area]);
    const float b = static_cast<float>(source[2 * static_cast<long long>(area)]);
    const half2 rgb[4] = {__floats2half2_rn(r, g), __floats2half2_rn(b, 0.0f)};
    uint4 *target = reinterpret_cast<uint4 *>(output) + static_cast<long long>(i) * 2;
    target[0] = *reinterpret_cast<const uint4 *>(rgb);
    target[1] = make_uint4(0u, 0u, 0u, 0u);
}

// output = (value + shortcut) * (sigmoid(value) - 0.5) with the accumulator
// kept in FP32, matching the shared gate definition.
template <class T>
__device__ void conv_tail_impl(T *output, const half *input, const half *weight, const float *bias,
                               int h, int w, int batch) {
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    const int sites = batch * h * w;
    if (pixel >= sites)
        return;
    const int x = pixel % w;
    const int y = (pixel / w) % h;
    const int n = pixel / (h * w);
    const half *in = input + static_cast<long long>(pixel) * 48;
#pragma unroll
    for (int oc = 0; oc < 12; ++oc) {
        const float b = bias[oc];
        const half *wt = weight + oc * 9 * 48;
        float sum = 0.0f;
#pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
#pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                const int nx = x + dx, ny = y + dy;
                if (nx < 0 || nx >= w || ny < 0 || ny >= h)
                    continue;
                const int tap = (dy + 1) * 3 + dx + 1;
                const half *src = input + (static_cast<long long>((n * h + ny) * w + nx)) * 48;
                const half *wrow = wt + tap * 48;
#pragma unroll 4
                for (int c = 0; c < 48; ++c)
                    sum = fmaf(__half2float(src[c]), __half2float(wrow[c]), sum);
            }
        }
        const float value = sum + b;
        const int c = oc / 4;
        const int oy = 2 * y + ((oc >> 1) & 1);
        const int ox = 2 * x + (oc & 1);
        const long long dst =
            ((static_cast<long long>(n) * 3 + c) * (2 * h) + oy) * (2 * w) + ox;
        output[dst] = static_cast<T>(value);
    }
    (void)in;
}

// 3x3 convolution of `input` plus three 1x1 convolutions of 48-channel inputs,
// whose weights follow the nine spatial taps. This mirrors the merged SPAN
// conv_2/conv_cat kernel.
template <int BlockThreads = 128, int ThreadM = 4, int ThreadN = 4>
__device__ void conv_mix_impl(half *output, const half *input, const half *weight,
                              const float *bias, const half *second, const half *third,
                              const half *fourth, int h, int w, int batch) {
    constexpr int thread_m = ThreadM, thread_n = ThreadN;
    constexpr int tile_n = 8 * thread_n;
    constexpr int tile_m = (BlockThreads / 8) * thread_m;
    constexpr int k_tile = 64, k_pairs = k_tile / 2;
    constexpr int channels = 48, taps = 12;

    __shared__ __align__(16) half2 a_shared[k_pairs][tile_m + 1];
    __shared__ __align__(16) half2 b_shared[k_pairs][tile_n + 1];
    __shared__ int2 coords[tile_m];

    const int sites = batch * h * w;
    const int m_base = blockIdx.x * tile_m;
    if (m_base >= sites)
        return;
    const int t = threadIdx.x;
    const int tm = t / 8, tn = t % 8;
    const int m0 = m_base + tm * thread_m;
    const int n_local = tn * thread_n;

    if (t < tile_m) {
        const int pixel = m_base + t;
        if (pixel < sites)
            coords[t] = make_int2(pixel % w, (pixel / w) % h);
        else
            coords[t] = make_int2(-100, -100);
    }
    __syncthreads();

    const int channel_block = (channels + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int oc_start = static_cast<int>(blockIdx.y) * channel_block;
    const int oc_end = min(channels, oc_start + channel_block);
    const half *extras[3] = {second, third, fourth};

    for (int oc_base = oc_start; oc_base < oc_end; oc_base += tile_n) {
        float acc[thread_m][thread_n] = {};
#pragma unroll
        for (int tap = 0; tap < taps; ++tap) {
            const int dy = tap < 9 ? tap / 3 - 1 : 0;
            const int dx = tap < 9 ? tap % 3 - 1 : 0;
            for (int k0 = 0; k0 < channels; k0 += k_tile) {
                const int chunks = min(k_tile, channels - k0) / 8;
                for (int v = t; v < tile_m * chunks; v += BlockThreads) {
                    const int mi = v / chunks, ki = v % chunks;
                    const int global_m = m_base + mi;
                    const int k8 = k0 + ki * 8;
                    uint4 value{};
                    if (global_m < sites) {
                        if (tap < 9) {
                            const int2 coordinate = coords[mi];
                            const int nx = coordinate.x + dx, ny = coordinate.y + dy;
                            if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
                                const int source = global_m + dy * w + dx;
                                value = *reinterpret_cast<const uint4 *>(
                                    input + static_cast<long long>(source) * channels + k8);
                            }
                        } else {
                            value = *reinterpret_cast<const uint4 *>(
                                extras[tap - 9] + static_cast<long long>(global_m) * channels + k8);
                        }
                    }
                    a_shared[ki * 4][mi] = half2_from_bits(value.x);
                    a_shared[ki * 4 + 1][mi] = half2_from_bits(value.y);
                    a_shared[ki * 4 + 2][mi] = half2_from_bits(value.z);
                    a_shared[ki * 4 + 3][mi] = half2_from_bits(value.w);
                }
                for (int v = t; v < tile_n * chunks; v += BlockThreads) {
                    const int ni = v / chunks, ki = v % chunks;
                    const int oc = oc_base + ni;
                    const int k8 = k0 + ki * 8;
                    uint4 value{};
                    if (oc < channels)
                        value = *reinterpret_cast<const uint4 *>(
                            weight + (static_cast<long long>(oc) * taps + tap) * channels + k8);
                    b_shared[ki * 4][ni] = half2_from_bits(value.x);
                    b_shared[ki * 4 + 1][ni] = half2_from_bits(value.y);
                    b_shared[ki * 4 + 2][ni] = half2_from_bits(value.z);
                    b_shared[ki * 4 + 3][ni] = half2_from_bits(value.w);
                }
                __syncthreads();

                const int pairs = min(k_tile, channels - k0) / 2;
#pragma unroll 4
                for (int kk = 0; kk < pairs; ++kk) {
                    half2 a[thread_m];
                    half2 b[thread_n];
#pragma unroll
                    for (int i = 0; i < thread_m; ++i)
                        a[i] = a_shared[kk][tm * thread_m + i];
#pragma unroll
                    for (int j = 0; j < thread_n; ++j)
                        b[j] = b_shared[kk][tn * thread_n + j];
#pragma unroll
                    for (int i = 0; i < thread_m; ++i)
#pragma unroll
                        for (int j = 0; j < thread_n; ++j)
                            acc[i][j] = dot2(a[i], b[j], acc[i][j]);
                }
                __syncthreads();
            }
        }

#pragma unroll
        for (int i = 0; i < thread_m; ++i) {
            const int pixel = m0 + i;
            if (pixel >= sites)
                continue;
#pragma unroll
            for (int j = 0; j < thread_n; ++j) {
                const int oc = oc_base + n_local + j;
                if (oc >= oc_end)
                    continue;
                const float value = acc[i][j] + bias[oc];
                output[static_cast<long long>(pixel) * channels + oc] = __float2half_rn(value);
            }
        }
    }
}

} // namespace

extern "C" __global__ void __launch_bounds__(256) pack_f16(half *output, const half *image, int area, int count) {
    pack_impl(output, image, area, count);
}

extern "C" __global__ void __launch_bounds__(256) pack_f32(half *output, const float *image, int area, int count) {
    pack_impl(output, image, area, count);
}

extern "C" __global__ void __launch_bounds__(128) conv_rgb(half *output, const half *input, const half *weight,
                                    const float *bias, int h, int w, int batch) {
    pgrt_non_matmul::convolute<3, pgrt_non_matmul::Epilogue::None, 128, 4, 4, float>(
        output, input, weight, bias, h, w, 16, 16, 48, batch, nullptr);
}

extern "C" __global__ void __launch_bounds__(128) conv_silu(half *output, const half *input, const half *weight,
                                     const float *bias, int h, int w, int batch) {
    pgrt_non_matmul::convolute<3, pgrt_non_matmul::Epilogue::Silu, 128, 4, 4, float>(
        output, input, weight, bias, h, w, 48, 48, 48, batch, nullptr);
}

extern "C" __global__ void __launch_bounds__(128) conv_gate(half *output, const half *input, const half *weight,
                                     const float *bias, const half *shortcut, int h, int w,
                                     int batch) {
    pgrt_non_matmul::convolute<3, pgrt_non_matmul::Epilogue::SpanGate, 128, 4, 4, float>(
        output, input, weight, bias, h, w, 48, 48, 48, batch, shortcut);
}

extern "C" __global__ void __launch_bounds__(128) conv_mix(half *output, const half *input, const half *weight,
                                    const float *bias, const half *second, const half *third,
                                    const half *fourth, int h, int w, int batch) {
    conv_mix_impl(output, input, weight, bias, second, third, fourth, h, w, batch);
}

extern "C" __global__ void __launch_bounds__(256) conv_tail_f16(half *output, const half *input, const half *weight,
                                         const float *bias, int h, int w, int batch) {
    conv_tail_impl(output, input, weight, bias, h, w, batch);
}

extern "C" __global__ void __launch_bounds__(256) conv_tail_f32(float *output, const half *input, const half *weight,
                                         const float *bias, int h, int w, int batch) {
    conv_tail_impl(output, input, weight, bias, h, w, batch);
}

#include "../../tiling/kernels.hip"
#include "fp32.hip"
