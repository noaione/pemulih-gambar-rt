// MoESR HIP kernels (RDNA3/RDNA4 WMMA path).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "../../common/wmma.hpp"
#include "common.hpp"

namespace {

constexpr int wave = 32;
constexpr int tile_h = 16, tile_w = 16;
constexpr int halo_w_max = tile_w + 2, halo_h_max = tile_h + 2;
constexpr int halo_pixels = halo_w_max * halo_h_max;

using pgrt_wmma::Float8;
using pgrt_wmma::Half8;
using pgrt_wmma::Operand;

__device__ __forceinline__ void store8(half *ptr, Float8 values) {
    *reinterpret_cast<uint4 *>(ptr) = __builtin_bit_cast(uint4, __builtin_convertvector(values, Half8));
}

template <int OutTiles, bool FusedGate = false>
__device__ void conv_wmma(half *output, const half *input, const half *weight, int h, int w, int batch,
                          int in_stride, int cin, int cout, int out_stride, int out_offset, int ksize,
                          const float *bias = nullptr, half *gated = nullptr, int gated_stride = 0,
                          int branch_channels = 0, int total_channels = 0) {
    constexpr int rows = OutTiles * 16;
    constexpr int max_chunk_stride = 40;
    __shared__ __align__(16) half in_shared[halo_pixels * max_chunk_stride];
    __shared__ __align__(16) half w_shared[rows * max_chunk_stride];
    const int lane = threadIdx.x % wave;
    const int wy = threadIdx.x / wave;
    const int p = lane % 16;
    const int k_start = pgrt_wmma::operand_start(lane);
    const int base_x = blockIdx.x * tile_w, base_y = blockIdx.y * tile_h, n = blockIdx.z;
    const int radius = ksize >> 1;
    const int hw = tile_w + 2 * radius, hh = tile_h + 2 * radius;
    const int taps = ksize * ksize;
    (void)batch;

    Float8 accum[OutTiles]{};
    for (int k_base = 0; k_base < cin; k_base += 32) {
        const int k_chunk = min(32, cin - k_base);
        const int chunks = k_chunk / 8;
        const int lds_stride = (chunks | 1) * 8;
        for (int i = threadIdx.x; i < hw * hh * chunks; i += blockDim.x) {
            const int chunk = i % chunks, pix = i / chunks;
            const int hx = pix % hw, hy = pix / hw;
            const int gx = base_x + hx - radius, gy = base_y + hy - radius;
            uint4 value{};
            if (gx >= 0 && gx < w && gy >= 0 && gy < h) {
                const long long source = (static_cast<long long>(n) * h + gy) * w + gx;
                value = *reinterpret_cast<const uint4 *>(input + source * in_stride + k_base + chunk * 8);
            }
            *reinterpret_cast<uint4 *>(in_shared + pix * lds_stride + chunk * 8) = value;
        }
        for (int tap = 0; tap < taps; ++tap) {
            const int dy = tap / ksize - radius;
            const int dx = tap % ksize - radius;
            for (int i = threadIdx.x; i < rows * chunks; i += blockDim.x) {
                const int oc = i / chunks, chunk = i % chunks;
                uint4 value{};
                if (oc < cout)
                    value = *reinterpret_cast<const uint4 *>(
                        weight + (static_cast<long long>(oc) * taps + tap) * cin + k_base + chunk * 8);
                *reinterpret_cast<uint4 *>(w_shared + oc * lds_stride + chunk * 8) = value;
            }
            __syncthreads();
            const half *src = in_shared + ((wy + radius + dy) * hw + (p + radius + dx)) * lds_stride;
#pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                if (kk >= k_chunk)
                    break;
                const int k = kk + k_start;
                const int remaining = k_chunk - k;
                const Operand b = remaining > 0 ? pgrt_wmma::load(src + k, remaining) : Operand{};
#pragma unroll
                for (int oi = 0; oi < OutTiles; ++oi) {
                    const int oc = oi * 16 + p;
                    const Operand a = oc < cout && remaining > 0
                                          ? pgrt_wmma::load(w_shared + oc * lds_stride + k, remaining)
                                          : Operand{};
                    accum[oi] = pgrt_wmma::mma(a, b, accum[oi]);
                }
            }
            __syncthreads();
        }
    }
    const int x = base_x + p, y = base_y + wy;
    if (x >= w || y >= h)
        return;
    const int pixel = (n * h + y) * w + x;
#pragma unroll
    for (int oi = 0; oi < OutTiles; ++oi) {
        const int oc = oi * 16 + lane / 16 * 8;
        accum[oi] = pgrt_wmma::contiguous_rows(accum[oi], lane);
        if (oc >= cout)
            continue;
        if constexpr (FusedGate) {
            const Half8 raw = __builtin_convertvector(accum[oi], Half8);
            const int goc = out_offset + oc;
            if (goc < branch_channels) {
                *reinterpret_cast<uint4 *>(output + size_t(pixel) * out_stride + goc) =
                    __builtin_bit_cast(uint4, raw);
            } else {
                const int off = goc >> 1;
                const float r0 = fast_mish(static_cast<float>(raw[0]) + bias[goc]) *
                                 (static_cast<float>(raw[4]) + bias[goc + 4]);
                const float r1 = fast_mish(static_cast<float>(raw[1]) + bias[goc + 1]) *
                                 (static_cast<float>(raw[5]) + bias[goc + 5]);
                const float r2 = fast_mish(static_cast<float>(raw[2]) + bias[goc + 2]) *
                                 (static_cast<float>(raw[6]) + bias[goc + 6]);
                const float r3 = fast_mish(static_cast<float>(raw[3]) + bias[goc + 3]) *
                                 (static_cast<float>(raw[7]) + bias[goc + 7]);
                const half2 p01 = __floats2half2_rn(r0, r1);
                const half2 p23 = __floats2half2_rn(r2, r3);
                const uint2 packed = {__builtin_bit_cast(unsigned int, p01),
                                      __builtin_bit_cast(unsigned int, p23)};
                half *dst = gated + size_t(pixel) * gated_stride + off;
                if (goc + 8 == total_channels && off + 4 < gated_stride) {
                    const uint4 padded = {packed.x, packed.y, 0u, 0u};
                    *reinterpret_cast<uint4 *>(dst) = padded;
                } else {
                    *reinterpret_cast<uint2 *>(dst) = packed;
                }
            }
        } else {
            store8(output + size_t(pixel) * out_stride + out_offset + oc, accum[oi]);
        }
    }
}

} // namespace

#define MOESR_CONV(N)                                                                                    \
    extern "C" __global__ void __launch_bounds__(512) moesr_conv_##N(half *output, const half *input, const half *weight,       \
                                             int h, int w, int batch, int in_stride, int cin, int cout, \
                                             int out_stride, int out_offset, int ksize) {               \
        conv_wmma<N>(output, input, weight, h, w, batch, in_stride, cin, cout, out_stride, out_offset,  \
                     ksize);                                                                            \
    }
MOESR_CONV(1)
MOESR_CONV(2)
MOESR_CONV(3)
MOESR_CONV(4)
MOESR_CONV(5)
MOESR_CONV(6)
MOESR_CONV(7)
MOESR_CONV(8)
#undef MOESR_CONV

#define MOESR_EXPAND_CONV(N)                                                                             \
    extern "C" __global__ void __launch_bounds__(512) moesr_expand_conv_##N(                                                    \
        half *output, const half *input, const half *weight, const float *bias, half *gated, int h,      \
        int w, int batch, int in_stride, int cin, int cout, int out_stride, int out_offset, int ksize,   \
        int gated_stride, int branch_channels, int total_channels) {                                     \
        conv_wmma<N, true>(output, input, weight, h, w, batch, in_stride, cin, cout, out_stride,         \
                           out_offset, ksize, bias, gated, gated_stride, branch_channels,                \
                           total_channels);                                                              \
    }
MOESR_EXPAND_CONV(1)
MOESR_EXPAND_CONV(2)
MOESR_EXPAND_CONV(3)
MOESR_EXPAND_CONV(4)
MOESR_EXPAND_CONV(5)
MOESR_EXPAND_CONV(6)
MOESR_EXPAND_CONV(7)
MOESR_EXPAND_CONV(8)
#undef MOESR_EXPAND_CONV

#include "../../tiling/kernels.hip"
#include "fp32.hip"
