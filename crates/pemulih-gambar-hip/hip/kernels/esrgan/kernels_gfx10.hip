// ESRGAN scalar/non-matmul HIP kernels for gfx10 and PGRT_HIP_VARIANT=no-matmul.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "common.hpp"

namespace {

__device__ __forceinline__ half2 h2_from_bits(unsigned int bits) { return __builtin_bit_cast(half2, bits); }

} // namespace

template <int Mode>
__device__ void conv3x3_scalar(half *output, const half *input, const half *weight, const float *bias, int h, int w,
                               int batch, int in_stride, int cin, int cout, int out_stride, int out_offset,
                               int post, const half *residual, int residual_stride, float scale, half *rrdb,
                               int rrdb_stride) {
    constexpr int block_threads = 128;
    constexpr int thread_m = 4, thread_n = 4;
    constexpr int tile_n = 8 * thread_n;
    constexpr int tile_m = (block_threads / 8) * thread_m;
    constexpr int k_tile = 64, k_pairs = k_tile / 2;
    __shared__ __align__(16) half2 a_shared[k_pairs][tile_m + 1];
    __shared__ __align__(16) half2 b_shared[k_pairs][tile_n + 1];
    __shared__ int2 coords[tile_m];

    const int sites = batch * h * w;
    const int m_base = blockIdx.x * tile_m;
    if (m_base >= sites)
        return;
    const int t = threadIdx.x;
    const int tm = t / 8, tn = t % 8;
    const int n_local = tn * thread_n;
    if (t < tile_m) {
        const int pixel = m_base + t;
        coords[t] = pixel < sites ? make_int2(pixel % w, (pixel / w) % h) : make_int2(-100, -100);
    }
    __syncthreads();

    const int channel_block = (cout + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int oc_start = static_cast<int>(blockIdx.y) * channel_block;
    const int oc_end = min(cout, oc_start + channel_block);
    for (int oc_base = oc_start; oc_base < oc_end; oc_base += tile_n) {
        float acc[thread_m][thread_n] = {};
#pragma unroll
        for (int tap = 0; tap < 9; ++tap) {
            const int dy = tap / 3 - 1, dx = tap % 3 - 1;
            for (int k0 = 0; k0 < cin; k0 += k_tile) {
                const int chunks = min(k_tile, cin - k0) / 8;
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
                                input + static_cast<long long>(global_m + dy * w + dx) * in_stride + k8);
                    }
                    a_shared[ki * 4][mi] = h2_from_bits(value.x);
                    a_shared[ki * 4 + 1][mi] = h2_from_bits(value.y);
                    a_shared[ki * 4 + 2][mi] = h2_from_bits(value.z);
                    a_shared[ki * 4 + 3][mi] = h2_from_bits(value.w);
                }
                for (int v = t; v < tile_n * chunks; v += block_threads) {
                    const int ni = v / chunks, ki = v % chunks;
                    const int oc = oc_base + ni;
                    const int k8 = k0 + ki * 8;
                    uint4 value{};
                    if (oc < cout)
                        value = *reinterpret_cast<const uint4 *>(
                            weight + (static_cast<long long>(oc) * 9 + tap) * cin + k8);
                    b_shared[ki * 4][ni] = h2_from_bits(value.x);
                    b_shared[ki * 4 + 1][ni] = h2_from_bits(value.y);
                    b_shared[ki * 4 + 2][ni] = h2_from_bits(value.z);
                    b_shared[ki * 4 + 3][ni] = h2_from_bits(value.w);
                }
                __syncthreads();
                const int pairs = min(k_tile, cin - k0) / 2;
#pragma unroll 4
                for (int kk = 0; kk < pairs; ++kk) {
                    half2 a[thread_m], b[thread_n];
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
                            acc[i][j] = amd_mixed_dot(a[i], b[j], acc[i][j], false);
                }
                __syncthreads();
            }
        }
#pragma unroll
        for (int i = 0; i < thread_m; ++i) {
            const int pixel = m_base + tm * thread_m + i;
            if (pixel >= sites)
                continue;
#pragma unroll
            for (int j = 0; j < thread_n; ++j) {
                const int oc = oc_base + n_local + j;
                if (oc >= oc_end)
                    continue;
                float value = acc[i][j];
                if (bias)
                    value += bias[oc];
                const long long pixel_off = static_cast<long long>(pixel);
                if constexpr (Mode == 0) {
                    if (post == 1 && value < 0.0f)
                        value *= 0.2f;
                    output[pixel_off * out_stride + out_offset + oc] = __float2half_rn(value);
                } else {
                    value = __half2float(residual[pixel_off * residual_stride + oc]) + scale * value;
                    if constexpr (Mode == 2) {
                        half *rp = rrdb + pixel_off * rrdb_stride + oc;
                        value = __half2float(*rp) + 0.2f * value;
                        *rp = __float2half_rn(value);
                    } else {
                        output[pixel_off * out_stride + out_offset + oc] = __float2half_rn(value);
                    }
                }
            }
        }
    }
}

#define ESRGAN_CONV(N)                                                                                         \
    extern "C" __global__ void conv3x3_##N(                                                                    \
        half *output, const half *input, const half *weight, const float *bias, int h, int w, int batch,       \
        int in_stride, int cin, int cout, int out_stride, int out_offset, int post) {                          \
        conv3x3_scalar<0>(output, input, weight, bias, h, w, batch, in_stride, cin, cout, out_stride,          \
                          out_offset, post, nullptr, 0, 0.0f, nullptr, 0);                                     \
    }                                                                                                          \
    extern "C" __global__ void conv3x3_res_##N(                                                                \
        half *output, const half *input, const half *weight, const float *bias, int h, int w, int batch,       \
        int in_stride, int cin, int cout, int out_stride, int out_offset, const half *residual,                \
        int residual_stride, float scale) {                                                                    \
        conv3x3_scalar<1>(output, input, weight, bias, h, w, batch, in_stride, cin, cout, out_stride,          \
                          out_offset, 0, residual, residual_stride, scale, nullptr, 0);                        \
    }                                                                                                          \
    extern "C" __global__ void conv3x3_rrdb_##N(                                                               \
        const half *input, const half *weight, const float *bias, int h, int w, int batch, int in_stride,      \
        int cin, int cout, const half *residual, int residual_stride, float scale, half *rrdb,                 \
        int rrdb_stride) {                                                                                     \
        conv3x3_scalar<2>(nullptr, input, weight, bias, h, w, batch, in_stride, cin, cout, 0, 0, 0,            \
                          residual, residual_stride, scale, rrdb, rrdb_stride);                                \
    }
ESRGAN_CONV(1)
ESRGAN_CONV(2)
ESRGAN_CONV(3)
ESRGAN_CONV(4)
ESRGAN_CONV(5)
ESRGAN_CONV(6)
ESRGAN_CONV(7)
ESRGAN_CONV(8)
#undef ESRGAN_CONV

#include "../../tiling/kernels.hip"
#include "fp32.hip"
