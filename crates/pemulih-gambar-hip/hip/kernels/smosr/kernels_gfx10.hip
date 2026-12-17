// SMoSR scalar/non-matmul HIP kernels for gfx10 and PGRT_HIP_VARIANT=no-matmul.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "../../common/non_matmul.hpp"

namespace {

using pgrt_non_matmul::dot2;
using pgrt_non_matmul::half2_from_bits;

constexpr int features = 48;
constexpr int context = 2;

__device__ __forceinline__ int reflected(int coord, int extent) {
    if (coord < 0)
        return -coord;
    return coord < extent ? coord : 2 * extent - coord - 2;
}

template <class T>
__device__ __forceinline__ T cast_out(float value);
template <>
__device__ __forceinline__ half cast_out<half>(float value) {
    return __float2half_rn(value);
}
template <>
__device__ __forceinline__ float cast_out<float>(float value) {
    return value;
}

template <class T>
__device__ void stem_impl(half *input, half *rgb_skip, half *skip, const T *image, const half *rgb_weight,
                          const float *rgb_bias, const half *skip_weight, const float *skip_bias, int h, int w,
                          int count) {
    __shared__ __align__(16) half we[16 * 8 + features * 8];
    __shared__ float be[16 + features];
    for (int i = threadIdx.x; i < 16 * 8; i += blockDim.x)
        we[i] = rgb_weight[i];
    for (int i = threadIdx.x; i < features * 8; i += blockDim.x)
        we[16 * 8 + i] = skip_weight[i];
    if (threadIdx.x < 16)
        be[threadIdx.x] = rgb_bias[threadIdx.x];
    if (threadIdx.x < features)
        be[16 + threadIdx.x] = skip_bias[threadIdx.x];
    __syncthreads();

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const int padded_w = w + 2 * context, padded_h = h + 2 * context;
    const int x = reflected(i % padded_w - context, w);
    const int y = reflected(i / padded_w % padded_h - context, h);
    const int n = i / padded_w / padded_h;
    const long long plane = static_cast<long long>(h) * w;
    const T *source = image + (static_cast<long long>(n) * 3 * h + y) * w + x;
    const float r = static_cast<float>(source[0]);
    const float g = static_cast<float>(source[plane]);
    const float b = static_cast<float>(source[2 * plane]);
    const half2 rgb[4] = {__floats2half2_rn(r, g), __floats2half2_rn(b, 0.0f)};
    uint4 *lanes = reinterpret_cast<uint4 *>(input + static_cast<long long>(i) * 16);
    lanes[0] = *reinterpret_cast<const uint4 *>(rgb);
    lanes[1] = make_uint4(0u, 0u, 0u, 0u);

    float values[8];
    for (int group = 0; group < 2; ++group) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = group * 8 + j;
            const half *k = we + c * 8;
            values[j] = r * __half2float(k[0]) + g * __half2float(k[1]) + b * __half2float(k[2]) + be[c];
        }
        uint4 out;
        half2 *pairs = reinterpret_cast<half2 *>(&out);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            pairs[j] = __floats2half2_rn(values[2 * j], values[2 * j + 1]);
        *reinterpret_cast<uint4 *>(rgb_skip + static_cast<long long>(i) * 16 + group * 8) = out;
    }
    for (int group = 0; group < features / 8; ++group) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = group * 8 + j;
            const half *k = we + 16 * 8 + c * 8;
            values[j] = r * __half2float(k[0]) + g * __half2float(k[1]) + b * __half2float(k[2]) + be[16 + c];
        }
        uint4 out;
        half2 *pairs = reinterpret_cast<half2 *>(&out);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            pairs[j] = __floats2half2_rn(values[2 * j], values[2 * j + 1]);
        *reinterpret_cast<uint4 *>(skip + static_cast<long long>(i) * features + group * 8) = out;
    }
}

// Scalar 48 -> 96 gate projection with fused (value + shortcut) * tanh(gate).
__device__ void conv_gate_scalar(half *output, const half *input, const half *weight, const float *bias,
                                 const half *shortcut, const half *middle, int h, int w, int batch) {
    constexpr int block_threads = 128;
    constexpr int thread_m = 4, thread_n = 4;
    constexpr int tile_n = 8 * thread_n;
    constexpr int tile_m = (block_threads / 8) * thread_m;
    constexpr int k_tile = 64, k_pairs = k_tile / 2;
    constexpr int channels = 48, taps = 9;

    __shared__ __align__(16) half2 a_shared[k_pairs][tile_m + 1];
    __shared__ __align__(16) half2 bv_shared[k_pairs][tile_n + 1];
    __shared__ __align__(16) half2 bg_shared[k_pairs][tile_n + 1];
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
        coords[t] = pixel < sites ? make_int2(pixel % w, (pixel / w) % h) : make_int2(-100, -100);
    }
    __syncthreads();

    const int channel_block = (features + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int oc_start = static_cast<int>(blockIdx.y) * channel_block;
    const int oc_end = min(features, oc_start + channel_block);
    for (int oc_base = oc_start; oc_base < oc_end; oc_base += tile_n) {
        float acc[thread_m][thread_n] = {};
        float gate[thread_m][thread_n] = {};
#pragma unroll
        for (int tap = 0; tap < taps; ++tap) {
            const int dy = tap / 3 - 1, dx = tap % 3 - 1;
            for (int k0 = 0; k0 < channels; k0 += k_tile) {
                const int chunks = min(k_tile, channels - k0) / 8;
                for (int v = t; v < tile_m * chunks; v += block_threads) {
                    const int mi = v / chunks, ki = v % chunks;
                    const int global_m = m_base + mi;
                    const int k8 = k0 + ki * 8;
                    uint4 value{};
                    if (global_m < sites) {
                        const int2 c = coords[mi];
                        const int nx = c.x + dx, ny = c.y + dy;
                        if (nx >= 0 && nx < w && ny >= 0 && ny < h)
                            value = *reinterpret_cast<const uint4 *>(
                                input + static_cast<long long>(global_m + dy * w + dx) * channels + k8);
                    }
                    a_shared[ki * 4][mi] = half2_from_bits(value.x);
                    a_shared[ki * 4 + 1][mi] = half2_from_bits(value.y);
                    a_shared[ki * 4 + 2][mi] = half2_from_bits(value.z);
                    a_shared[ki * 4 + 3][mi] = half2_from_bits(value.w);
                }
                for (int v = t; v < tile_n * chunks; v += block_threads) {
                    const int ni = v / chunks, ki = v % chunks;
                    const int oc = oc_base + ni;
                    const int k8 = k0 + ki * 8;
                    uint4 value{}, gvalue{};
                    if (oc < features) {
                        value = *reinterpret_cast<const uint4 *>(
                            weight + (static_cast<long long>(oc) * taps + tap) * channels + k8);
                        gvalue = *reinterpret_cast<const uint4 *>(
                            weight + (static_cast<long long>(oc + features) * taps + tap) * channels + k8);
                    }
                    bv_shared[ki * 4][ni] = half2_from_bits(value.x);
                    bv_shared[ki * 4 + 1][ni] = half2_from_bits(value.y);
                    bv_shared[ki * 4 + 2][ni] = half2_from_bits(value.z);
                    bv_shared[ki * 4 + 3][ni] = half2_from_bits(value.w);
                    bg_shared[ki * 4][ni] = half2_from_bits(gvalue.x);
                    bg_shared[ki * 4 + 1][ni] = half2_from_bits(gvalue.y);
                    bg_shared[ki * 4 + 2][ni] = half2_from_bits(gvalue.z);
                    bg_shared[ki * 4 + 3][ni] = half2_from_bits(gvalue.w);
                }
                __syncthreads();
                const int pairs = min(k_tile, channels - k0) / 2;
#pragma unroll 4
                for (int kk = 0; kk < pairs; ++kk) {
                    half2 a[thread_m], b[thread_n], bg[thread_n];
#pragma unroll
                    for (int i = 0; i < thread_m; ++i)
                        a[i] = a_shared[kk][tm * thread_m + i];
#pragma unroll
                    for (int j = 0; j < thread_n; ++j) {
                        b[j] = bv_shared[kk][tn * thread_n + j];
                        bg[j] = bg_shared[kk][tn * thread_n + j];
                    }
#pragma unroll
                    for (int i = 0; i < thread_m; ++i)
#pragma unroll
                        for (int j = 0; j < thread_n; ++j) {
                            acc[i][j] = dot2(a[i], b[j], acc[i][j]);
                            gate[i][j] = dot2(a[i], bg[j], gate[i][j]);
                        }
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
                const long long index = static_cast<long long>(pixel) * features + oc;
                const float value = acc[i][j] + bias[oc] + __half2float(shortcut[index]);
                const float g = gate[i][j] + bias[features + oc];
                float result = value * tanhf(g);
                if (middle)
                    result += __half2float(middle[index]);
                output[index] = __float2half_rn(result);
            }
        }
    }
}

template <class T>
__device__ void conv_tail_scalar(T *output, const half *body, const half *rgb, const half *weight,
                                 const float *bias, int h, int w, int batch) {
    const int sites = batch * h * w;
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= sites)
        return;
    const int x = pixel % w, y = (pixel / w) % h, n = pixel / (h * w);
    const int pw = w + 2 * context, ph = h + 2 * context;
    const int cx = x + context, cy = y + context;
    for (int oc = 0; oc < 12; ++oc) {
        float sum = bias[oc];
        for (int tap = 0; tap < 9; ++tap) {
            const int dy = tap / 3 - 1, dx = tap % 3 - 1;
            const int ny = cy + dy, nx = cx + dx;
            if (ny < 0 || ny >= ph || nx < 0 || nx >= pw)
                continue;
            const long long src_pixel = (static_cast<long long>(n) * ph + ny) * pw + nx;
            const half *wrow = weight + (oc * 9 + tap) * 64;
            for (int c = 0; c < 48; ++c)
                sum = fmaf(__half2float(body[src_pixel * features + c]), __half2float(wrow[c]), sum);
            for (int c = 0; c < 16; ++c)
                sum = fmaf(__half2float(rgb[src_pixel * 16 + c]), __half2float(wrow[48 + c]), sum);
        }
        const int channel = oc / 4;
        const long long dst = ((static_cast<long long>(n) * 3 + channel) * (2 * h) + 2 * y + ((oc >> 1) & 1)) *
                                  (2 * w) +
                              2 * x + (oc & 1);
        output[dst] = cast_out<T>(sum);
    }
}

} // namespace

extern "C" __global__ void __launch_bounds__(256) stem_f16(half *input, half *rgb_skip, half *skip, const half *image,
                                    const half *rgb_weight, const float *rgb_bias, const half *skip_weight,
                                    const float *skip_bias, int h, int w, int count) {
    stem_impl(input, rgb_skip, skip, image, rgb_weight, rgb_bias, skip_weight, skip_bias, h, w, count);
}

extern "C" __global__ void __launch_bounds__(256) stem_f32(half *input, half *rgb_skip, half *skip, const float *image,
                                    const half *rgb_weight, const float *rgb_bias, const half *skip_weight,
                                    const float *skip_bias, int h, int w, int count) {
    stem_impl(input, rgb_skip, skip, image, rgb_weight, rgb_bias, skip_weight, skip_bias, h, w, count);
}

extern "C" __global__ void __launch_bounds__(128) conv_rgb_silu(half *output, const half *input, const half *weight, const float *bias,
                                         int h, int w, int batch) {
    pgrt_non_matmul::convolute<3, pgrt_non_matmul::Epilogue::Silu, 128, 4, 4, float>(
        output, input, weight, bias, h, w, 16, 16, features, batch, nullptr);
}

extern "C" __global__ void __launch_bounds__(128) conv_silu(half *output, const half *input, const half *weight, const float *bias, int h,
                                     int w, int batch) {
    pgrt_non_matmul::convolute<3, pgrt_non_matmul::Epilogue::Silu, 128, 4, 4, float>(
        output, input, weight, bias, h, w, features, features, features, batch, nullptr);
}

extern "C" __global__ void __launch_bounds__(128) conv(half *output, const half *input, const half *weight, const float *bias, int h,
                                int w, int batch) {
    pgrt_non_matmul::convolute<3, pgrt_non_matmul::Epilogue::None, 128, 4, 4, float>(
        output, input, weight, bias, h, w, features, features, features, batch, nullptr);
}

extern "C" __global__ void __launch_bounds__(128) conv_gate(half *output, const half *input, const half *weight, const float *bias,
                                     const half *shortcut, const half *middle, int h, int w, int batch) {
    conv_gate_scalar(output, input, weight, bias, shortcut, middle, h, w, batch);
}

extern "C" __global__ void __launch_bounds__(128) conv_tail_f16(half *output, const half *body, const half *rgb, const half *weight,
                                         const float *bias, int h, int w, int batch) {
    conv_tail_scalar(output, body, rgb, weight, bias, h, w, batch);
}

extern "C" __global__ void __launch_bounds__(128) conv_tail_f32(float *output, const half *body, const half *rgb, const half *weight,
                                         const float *bias, int h, int w, int batch) {
    conv_tail_scalar(output, body, rgb, weight, bias, h, w, batch);
}

#include "../../tiling/kernels.hip"
#include "fp32.hip"
