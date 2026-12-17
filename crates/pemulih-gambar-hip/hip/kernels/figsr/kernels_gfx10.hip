// FiGSR scalar/non-matmul HIP kernels for gfx10 and PGRT_HIP_VARIANT=no-matmul.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "common.hpp"
#include "../../common/non_matmul.hpp"

namespace {

__device__ __forceinline__ half2 figs_h2_from_bits(unsigned int bits) {
    return __builtin_bit_cast(half2, bits);
}

} // namespace

extern "C" __global__ void figsr_conv_h_generic(half *output, const half *input, const half *weight, int h, int w,
                                                int kh, int kw, int stride, int cin, int cout, int batch) {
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
    const int taps = kh * kw;
    for (int oc_base = oc_start; oc_base < oc_end; oc_base += tile_n) {
        float acc[thread_m][thread_n] = {};
        for (int tap = 0; tap < taps; ++tap) {
            const int dy = tap / kw - kh / 2, dx = tap % kw - kw / 2;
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
                                input + static_cast<long long>(global_m + dy * w + dx) * stride + k8);
                    }
                    a_shared[ki * 4][mi] = figs_h2_from_bits(value.x);
                    a_shared[ki * 4 + 1][mi] = figs_h2_from_bits(value.y);
                    a_shared[ki * 4 + 2][mi] = figs_h2_from_bits(value.z);
                    a_shared[ki * 4 + 3][mi] = figs_h2_from_bits(value.w);
                }
                for (int v = t; v < tile_n * chunks; v += block_threads) {
                    const int ni = v / chunks, ki = v % chunks;
                    const int oc = oc_base + ni;
                    const int k8 = k0 + ki * 8;
                    uint4 value{};
                    if (oc < oc_end)
                        value = *reinterpret_cast<const uint4 *>(
                            weight + (static_cast<long long>(oc) * taps + tap) * cin + k8);
                    b_shared[ki * 4][ni] = figs_h2_from_bits(value.x);
                    b_shared[ki * 4 + 1][ni] = figs_h2_from_bits(value.y);
                    b_shared[ki * 4 + 2][ni] = figs_h2_from_bits(value.z);
                    b_shared[ki * 4 + 3][ni] = figs_h2_from_bits(value.w);
                }
                __syncthreads();
                const int pairs = min(k_tile, cin - k0) / 2;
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

extern "C" __global__ void __launch_bounds__(256) figsr_conv_h(half *output, const half *input, const half *weight, int h, int w, int kh,
                                        int kw, int stride, int cin, int cout, int batch) {
    pgrt_non_matmul::convolve_halo(output, input, weight, h, w, batch, stride, cin, cout, cout, 0, kh, kw);
}

extern "C" __global__ void __launch_bounds__(256) figsr_conv_h_w64(half *output, const half *input, const half *weight, int h, int w,
                                            int stride, int cin, int local_cout, int full_cout, int out_offset,
                                            int batch) {
    pgrt_non_matmul::convolve_halo_w64(output, input, weight, h, w, batch, stride, cin, local_cout, full_cout,
                                       out_offset, 3, 3);
}

extern "C" __global__ void __launch_bounds__(256) figsr_conv_h_off(half *output, const half *input, const half *weight, int h, int w,
                                            int stride, int cin, int local_cout, int full_cout, int out_offset,
                                            int batch) {
    pgrt_non_matmul::convolve_halo(output, input, weight, h, w, batch, stride, cin, local_cout, full_cout,
                                   out_offset, 3, 3);
}

// FiGSR spatial convolutions (8 channels, 13x13 / 1x17 / 17x1): the 32x16 halo
// lives in LDS and the small filter weights stream through the read-only cache.
extern "C" __global__ void __launch_bounds__(256) figsr_conv_spatial(half *output, const half *input, const half *weight, int h, int w,
                                              int kh, int kw, int stride, int cin, int cout, int batch) {
    constexpr int tile_w = 32, tile_h = 16;
    constexpr int max_halo_pix = 44 * 28;
    constexpr int k_pairs = 4;
    __shared__ __align__(16) half2 a_shared[k_pairs][max_halo_pix + 1];
    const int tiles_x = (w + tile_w - 1) / tile_w;
    const int tile_idx = blockIdx.x;
    const int tx_tile = tile_idx % tiles_x, ty_tile = tile_idx / tiles_x;
    const int image = blockIdx.z, t = threadIdx.x;
    const int ry = kh >> 1, rx = kw >> 1, taps = kh * kw;
    const int hw = tile_w + 2 * rx, hh = tile_h + 2 * ry, halo_pix = hw * hh;
    const int px0 = tx_tile * tile_w, py0 = ty_tile * tile_h;
    for (int i = t; i < halo_pix; i += 256) {
        const int sy = i / hw, sx = i - sy * hw;
        const int gy = py0 + sy - ry, gx = px0 + sx - rx;
        uint4 value{};
        if (unsigned(gy) < unsigned(h) && unsigned(gx) < unsigned(w)) {
            const size_t gpix = (size_t(image) * h + gy) * w + gx;
            value = *reinterpret_cast<const uint4 *>(input + gpix * stride);
        }
        a_shared[0][i] = figs_h2_from_bits(value.x);
        a_shared[1][i] = figs_h2_from_bits(value.y);
        a_shared[2][i] = figs_h2_from_bits(value.z);
        a_shared[3][i] = figs_h2_from_bits(value.w);
    }
    __syncthreads();
    const int ly = t >> 4, lx0 = (t & 15) * 2;
    float acc[2][8] = {};
    for (int ky = 0; ky < kh; ++ky) {
        for (int kx = 0; kx < kw; ++kx) {
            const int tap = ky * kw + kx;
            half2 wgt[4][8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint4 raw{};
                if (j < cout)
                    raw = *reinterpret_cast<const uint4 *>(
                        weight + (static_cast<long long>(j) * taps + tap) * cin);
                wgt[0][j] = figs_h2_from_bits(raw.x);
                wgt[1][j] = figs_h2_from_bits(raw.y);
                wgt[2][j] = figs_h2_from_bits(raw.z);
                wgt[3][j] = figs_h2_from_bits(raw.w);
            }
            const int base = (ly + ky) * hw + lx0 + kx;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                half2 av[4];
#pragma unroll
                for (int kk = 0; kk < k_pairs; ++kk)
                    av[kk] = a_shared[kk][base + i];
#pragma unroll
                for (int kk = 0; kk < k_pairs; ++kk) {
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc[i][j] = amd_mixed_dot(av[kk], wgt[kk][j], acc[i][j], false);
                }
            }
        }
    }
    const int y = py0 + ly;
    if (y >= h)
        return;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int x = px0 + lx0 + i;
        if (x >= w)
            continue;
        const size_t pixel = (size_t(image) * h + y) * w + x;
        uint4 packed;
        half *p = reinterpret_cast<half *>(&packed);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            p[j] = __float2half_rn(acc[i][j]);
        if (cout == 8) {
            *reinterpret_cast<uint4 *>(output + pixel * cout) = packed;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (j < cout)
                    output[pixel * cout + j] = p[j];
        }
    }
    (void)batch;
}

// Fused split + spatial convolution + gate for the scalar path: reads the
// expanded channels directly, computes the spatial convolution, then applies
// bias+gate into the values buffer without intermediate spectral buffers.
extern "C" __global__ void __launch_bounds__(256) figsr_conv_spatial_fused(half *dst, const half *expanded, const half *weight,
                                                    const float *filter_bias, const float *expanded_bias, int h,
                                                    int w, int kh, int kw, int offset, int fp16, int batch) {
    constexpr int tile_w = 32, tile_h = 16;
    constexpr int max_halo_pix = 44 * 28;
    constexpr int k_pairs = 4;
    __shared__ __align__(16) half2 a_shared[k_pairs][max_halo_pix + 1];
    const int tiles_x = (w + tile_w - 1) / tile_w;
    const int tile_idx = blockIdx.x;
    const int tx_tile = tile_idx % tiles_x, ty_tile = tile_idx / tiles_x;
    const int image = blockIdx.z, t = threadIdx.x;
    const int ry = kh >> 1, rx = kw >> 1, taps = kh * kw;
    const int hw = tile_w + 2 * rx, hh = tile_h + 2 * ry, halo_pix = hw * hh;
    const int px0 = tx_tile * tile_w, py0 = ty_tile * tile_h;
    const int split_first = hidden + offset;
    for (int i = t; i < halo_pix; i += 256) {
        const int sy = i / hw, sx = i - sy * hw;
        const int gy = py0 + sy - ry, gx = px0 + sx - rx;
        half vals[8] = {};
        if (unsigned(gy) < unsigned(h) && unsigned(gx) < unsigned(w)) {
            const size_t gpix = (size_t(image) * h + gy) * w + gx;
            const uint4 raw = *reinterpret_cast<const uint4 *>(expanded + gpix * expansion + split_first);
            const half *src = reinterpret_cast<const half *>(&raw);
#pragma unroll
            for (int j = 0; j < 8; ++j)
                vals[j] = __float2half_rn(biased_half(src[j], expanded_bias[split_first + j], fp16));
        }
        const half2 *pairs = reinterpret_cast<const half2 *>(vals);
        a_shared[0][i] = pairs[0];
        a_shared[1][i] = pairs[1];
        a_shared[2][i] = pairs[2];
        a_shared[3][i] = pairs[3];
    }
    __syncthreads();
    const int ly = t >> 4, lx0 = (t & 15) * 2;
    float acc[2][8] = {};
    for (int ky = 0; ky < kh; ++ky) {
        for (int kx = 0; kx < kw; ++kx) {
            const int tap = ky * kw + kx;
            half2 wgt[4][8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint4 raw = *reinterpret_cast<const uint4 *>(
                    weight + (static_cast<long long>(j) * taps + tap) * 8);
                wgt[0][j] = figs_h2_from_bits(raw.x);
                wgt[1][j] = figs_h2_from_bits(raw.y);
                wgt[2][j] = figs_h2_from_bits(raw.z);
                wgt[3][j] = figs_h2_from_bits(raw.w);
            }
            const int base = (ly + ky) * hw + lx0 + kx;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                half2 av[4];
#pragma unroll
                for (int kk = 0; kk < k_pairs; ++kk)
                    av[kk] = a_shared[kk][base + i];
#pragma unroll
                for (int kk = 0; kk < k_pairs; ++kk) {
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc[i][j] = amd_mixed_dot(av[kk], wgt[kk][j], acc[i][j], false);
                }
            }
        }
    }
    const int y = py0 + ly;
    if (y >= h)
        return;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int x = px0 + lx0 + i;
        if (x >= w)
            continue;
        const size_t pixel = (size_t(image) * h + y) * w + x;
        const uint4 gate_raw = *reinterpret_cast<const uint4 *>(expanded + pixel * expansion + offset);
        const half *gate_src = reinterpret_cast<const half *>(&gate_raw);
        uint4 packed;
        half *out_h = reinterpret_cast<half *>(&packed);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const half conv_h = __float2half_rn(acc[i][j]);
            const float value = biased_half(conv_h, filter_bias[j], fp16);
            const float g = biased_half(gate_src[j], expanded_bias[offset + j], fp16);
            const float gate = round_half(g / (1.f + expf(-g)), fp16);
            out_h[j] = __float2half_rn(value * gate);
        }
        *reinterpret_cast<uint4 *>(dst + pixel * hidden + offset) = packed;
    }
    (void)batch;
}

#include "../../tiling/kernels.hip"
#include "fp32.hip"
