#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

// Tiled FP16-input, FP32-accumulating fallback operations for HIP targets without
// matrix cores. Other model kernels can include this header and wrap `convolute`
// with their own exported kernel names and epilogues.

namespace pgrt_non_matmul {

enum class Epilogue { None, Silu, Span };

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ float dot2(half2 a, half2 b, float c) {
    return amd_mixed_dot(a, b, c, false);
}

__device__ __forceinline__ half2 half2_from_bits(unsigned int bits) {
    return __builtin_bit_cast(half2, bits);
}

template <Epilogue Post>
__device__ __forceinline__ float apply_epilogue(float value, int pixel, int oc, int cout, const half *skip) {
    if constexpr (Post == Epilogue::Silu) {
        return value * sigmoid(value);
    } else if constexpr (Post == Epilogue::Span) {
        const float rounded = __half2float(__float2half_rn(value));
        const float residual = __half2float(skip[static_cast<long long>(pixel) * cout + oc]);
        return (rounded + residual) * (sigmoid(rounded) - 0.5f);
    } else {
        return value;
    }
}

template <int Filter, Epilogue Post>
__device__ void convolute(half *output, const half *input, const half *weight, const half *bias,
                          int h, int w, int stride, int cin, int cout, int batch, const half *skip) {
    constexpr int block_threads = 128;
    constexpr int tile_m = 64, tile_n = 32;
    constexpr int thread_m = 4, thread_n = 4;
    constexpr int k_tile = 64, k_pairs = k_tile / 2;
    constexpr int k_chunks = k_tile / 8;
    constexpr int taps = Filter * Filter;

    // Store K as pairs of half values for direct dot2 consumption. Four adjacent
    // pixels/channels are contiguous, so each kk step is one 16-byte LDS load per
    // operand. The four-half2 padding keeps rows 16-byte aligned.
    __shared__ __align__(16) half2 a_shared[k_pairs][tile_m + 4];
    __shared__ __align__(16) half2 b_shared[k_pairs][tile_n + 4];
    __shared__ int2 coords[tile_m];

    const int sites = batch * h * w;
    const int m_base = blockIdx.x * tile_m;
    if (m_base >= sites)
        return;
    const int t = threadIdx.x;
    const int tm = t / 8, tn = t % 8;
    const int m0 = m_base + tm * thread_m;
    const int n_local = tn * thread_n;

    if constexpr (Filter == 3) {
        if (t < tile_m) {
            const int pixel = m_base + t;
            if (pixel < sites)
                coords[t] = make_int2(pixel % w, (pixel / w) % h);
            else
                coords[t] = make_int2(-100, -100);
        }
        __syncthreads();
    }

    // The launch grid uses one block of channels per tile; derive its width from
    // gridDim.y so the same entry points work with 16-, 32-, and 96-channel blocks.
    const int channel_block = (cout + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int oc_start = static_cast<int>(blockIdx.y) * channel_block;
    const int oc_end = min(cout, oc_start + channel_block);

    for (int oc_base = oc_start; oc_base < oc_end; oc_base += tile_n) {
        float acc[thread_m][thread_n] = {};
#pragma unroll
        for (int tap = 0; tap < taps; ++tap) {
            const int dy = Filter == 3 ? tap / 3 - 1 : 0;
            const int dx = Filter == 3 ? tap % 3 - 1 : 0;
            for (int k0 = 0; k0 < cin; k0 += k_tile) {
                for (int v = t; v < tile_m * k_chunks; v += block_threads) {
                    const int mi = v / k_chunks, ki = v % k_chunks;
                    const int global_m = m_base + mi;
                    const int k8 = k0 + ki * 8;
                    uint4 value{};
                    if (global_m < sites && k8 < cin) {
                        bool valid = true;
                        int source = global_m;
                        if constexpr (Filter == 3) {
                            const int2 coordinate = coords[mi];
                            const int nx = coordinate.x + dx, ny = coordinate.y + dy;
                            valid = nx >= 0 && nx < w && ny >= 0 && ny < h;
                            source = global_m + dy * w + dx;
                        }
                        if (valid)
                            value = *reinterpret_cast<const uint4 *>(
                                input + static_cast<long long>(source) * stride + k8);
                    }
                    a_shared[ki * 4][mi] = half2_from_bits(value.x);
                    a_shared[ki * 4 + 1][mi] = half2_from_bits(value.y);
                    a_shared[ki * 4 + 2][mi] = half2_from_bits(value.z);
                    a_shared[ki * 4 + 3][mi] = half2_from_bits(value.w);
                }
                for (int v = t; v < tile_n * k_chunks; v += block_threads) {
                    const int ni = v / k_chunks, ki = v % k_chunks;
                    const int oc = oc_base + ni;
                    const int k8 = k0 + ki * 8;
                    uint4 value{};
                    if (oc < cout && k8 < cin)
                        value = *reinterpret_cast<const uint4 *>(
                            weight + (static_cast<long long>(oc) * taps + tap) * cin + k8);
                    b_shared[ki * 4][ni] = half2_from_bits(value.x);
                    b_shared[ki * 4 + 1][ni] = half2_from_bits(value.y);
                    b_shared[ki * 4 + 2][ni] = half2_from_bits(value.z);
                    b_shared[ki * 4 + 3][ni] = half2_from_bits(value.w);
                }
                __syncthreads();

                const int pairs = min(k_tile, cin - k0) / 2;
#pragma unroll 4
                for (int kk = 0; kk < pairs; ++kk) {
                    const uint4 av = *reinterpret_cast<const uint4 *>(&a_shared[kk][tm * thread_m]);
                    const uint4 bv = *reinterpret_cast<const uint4 *>(&b_shared[kk][tn * thread_n]);
                    const half2 a[thread_m] = {half2_from_bits(av.x), half2_from_bits(av.y),
                                               half2_from_bits(av.z), half2_from_bits(av.w)};
                    const half2 b[thread_n] = {half2_from_bits(bv.x), half2_from_bits(bv.y),
                                               half2_from_bits(bv.z), half2_from_bits(bv.w)};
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
                float value = acc[i][j];
                if (bias)
                    value += __half2float(bias[oc]);
                value = apply_epilogue<Post>(value, pixel, oc, cout, skip);
                output[static_cast<long long>(pixel) * cout + oc] = __float2half_rn(value);
            }
        }
    }
}

} // namespace pgrt_non_matmul
