// GFISRv2 scalar/non-matmul HIP kernels for gfx10 and PGRT_HIP_VARIANT=no-matmul.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "common.hpp"

namespace {

__device__ __forceinline__ half2 gfisrv2_h2_from_bits(unsigned int bits) {
    return __builtin_bit_cast(half2, bits);
}

} // namespace

extern "C" __global__ void gfisrv2_conv3(half *output, const half *input, const half *weight, int h, int w,
                                          int cin, int cout, int batch) {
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
                                input + static_cast<long long>(global_m + dy * w + dx) * cin + k8);
                    }
                    a_shared[ki * 4][mi] = gfisrv2_h2_from_bits(value.x);
                    a_shared[ki * 4 + 1][mi] = gfisrv2_h2_from_bits(value.y);
                    a_shared[ki * 4 + 2][mi] = gfisrv2_h2_from_bits(value.z);
                    a_shared[ki * 4 + 3][mi] = gfisrv2_h2_from_bits(value.w);
                }
                for (int v = t; v < tile_n * chunks; v += block_threads) {
                    const int ni = v / chunks, ki = v % chunks;
                    const int oc = oc_base + ni;
                    const int k8 = k0 + ki * 8;
                    uint4 value{};
                    if (oc < cout)
                        value = *reinterpret_cast<const uint4 *>(
                            weight + (static_cast<long long>(oc) * 9 + tap) * cin + k8);
                    b_shared[ki * 4][ni] = gfisrv2_h2_from_bits(value.x);
                    b_shared[ki * 4 + 1][ni] = gfisrv2_h2_from_bits(value.y);
                    b_shared[ki * 4 + 2][ni] = gfisrv2_h2_from_bits(value.z);
                    b_shared[ki * 4 + 3][ni] = gfisrv2_h2_from_bits(value.w);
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
                output[static_cast<long long>(pixel) * cout + oc] = __float2half_rn(acc[i][j]);
            }
        }
    }
}

extern "C" __global__ void gfisrv2_spectral_proj_unpack_f16(float2 *spectrum, const half *in, const half *weight,
                                                             const float *bias, int bins, int tiles_per_image,
                                                             int batch) {
    (void)tiles_per_image;
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(batch) * bins * 30;
    if (idx >= total)
        return;
    const int kpair = static_cast<int>(idx % 30);
    const long long pixel = idx / 30;
    const int image = static_cast<int>(pixel / bins);
    const int bin = static_cast<int>(pixel % bins);
    const half2 *inp = reinterpret_cast<const half2 *>(in + pixel * 64);
    float re = 0.0f, im = 0.0f;
#pragma unroll
    for (int which = 0; which < 2; ++which) {
        const int oc = 2 * kpair + which;
        const half2 *row = reinterpret_cast<const half2 *>(weight + static_cast<long long>(oc) * 64);
        float acc = 0.0f;
#pragma unroll 4
        for (int k = 0; k < 30; ++k)
            acc = amd_mixed_dot(row[k], inp[k], acc, false);
        const float v = gfisrv2::gelu(acc + bias[oc]);
        if (which == 0)
            re = v;
        else
            im = v;
    }
    spectrum[(static_cast<long long>(image) * 30 + kpair) * bins + bin] = make_float2(re, im);
}

#include "../../tiling/kernels.hip"
