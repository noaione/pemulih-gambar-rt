// MoSR HIP kernels (RDNA3/RDNA4 WMMA path).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "../../common/wmma.hpp"
#include "common.hpp"

namespace {

constexpr int wave = 32;
constexpr int tile_w = 32, tile_h = 16;
constexpr int max_halo_w = tile_w + 2, max_halo_h = tile_h + 2;
constexpr int max_halo_pixels = max_halo_w * max_halo_h;

using pgrt_wmma::Float8;
using pgrt_wmma::Half8;
using pgrt_wmma::Operand;

__device__ __forceinline__ void store8(half *ptr, Float8 values) {
    *reinterpret_cast<uint4 *>(ptr) = __builtin_bit_cast(uint4, __builtin_convertvector(values, Half8));
}

template <int OutTiles>
__device__ void conv_wmma(half *output, const half *input, const half *weight, int h, int w, int batch,
                          int in_stride, int cin, int cout, int out_stride, int out_offset, int ksize) {
    constexpr int rows = OutTiles * 16;
    constexpr int max_chunk_stride = 40;
    __shared__ __align__(16) half in_shared[max_halo_pixels * max_chunk_stride];
    __shared__ __align__(16) half w_shared[2][rows * max_chunk_stride];
    const int lane = threadIdx.x % wave;
    const int wy = threadIdx.x / wave;
    const int p = lane % 16;
    const int k_start = pgrt_wmma::operand_start(lane);
    const int base_x = blockIdx.x * tile_w, base_y = blockIdx.y * tile_h, n = blockIdx.z;
    const int radius = ksize >> 1;
    const int hw = tile_w + 2 * radius, hh = tile_h + 2 * radius;
    const int taps = ksize * ksize;
    (void)batch;

    Float8 accum[2][OutTiles]{};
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
        const int weight_count = rows * chunks;
        const int wi = threadIdx.x;
        if (wi < weight_count) {
            const int oc = wi / chunks, chunk = wi % chunks;
            uint4 value{};
            if (oc < cout)
                value = *reinterpret_cast<const uint4 *>(weight + (static_cast<long long>(oc) * taps) * cin +
                                                         k_base + chunk * 8);
            *reinterpret_cast<uint4 *>(w_shared[0] + oc * lds_stride + chunk * 8) = value;
        }
        __syncthreads();
        int cur = 0;
        for (int tap = 0; tap < taps; ++tap) {
            const int dy = tap / ksize - radius;
            const int dx = tap % ksize - radius;
            const bool has_next = tap + 1 < taps && wi < weight_count;
            int next_oc = 0, next_chunk = 0;
            uint4 next{};
            if (has_next) {
                next_oc = wi / chunks;
                next_chunk = wi % chunks;
                if (next_oc < cout)
                    next = *reinterpret_cast<const uint4 *>(
                        weight + (static_cast<long long>(next_oc) * taps + tap + 1) * cin + k_base +
                        next_chunk * 8);
            }
            const int y = base_y + wy;
            if (y < h) {
                const half *src0 = in_shared + ((wy + radius + dy) * hw + (p + radius + dx)) * lds_stride;
                const half *src1 = src0 + 16 * lds_stride;
#pragma unroll
                for (int kk = 0; kk < 32; kk += 16) {
                    if (kk >= k_chunk)
                        break;
                    const int k = kk + k_start;
                    const int remaining = k_chunk - k;
                    const Operand b0 = remaining > 0 ? pgrt_wmma::load(src0 + k, remaining) : Operand{};
                    const Operand b1 = remaining > 0 ? pgrt_wmma::load(src1 + k, remaining) : Operand{};
#pragma unroll
                    for (int oi = 0; oi < OutTiles; ++oi) {
                        const int oc = oi * 16 + p;
                        const Operand a = oc < cout && remaining > 0
                                              ? pgrt_wmma::load(w_shared[cur] + oc * lds_stride + k, remaining)
                                              : Operand{};
                        accum[0][oi] = pgrt_wmma::mma(a, b0, accum[0][oi]);
                        accum[1][oi] = pgrt_wmma::mma(a, b1, accum[1][oi]);
                    }
                }
            }
            if (tap + 1 < taps) {
                if (has_next)
                    *reinterpret_cast<uint4 *>(w_shared[cur ^ 1] + next_oc * lds_stride + next_chunk * 8) = next;
                __syncthreads();
                cur ^= 1;
            }
        }
        __syncthreads();
    }
    const int y = base_y + wy;
    if (y >= h)
        return;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int x = base_x + 16 * m + p;
        if (x >= w)
            continue;
        const int pixel = (n * h + y) * w + x;
#pragma unroll
        for (int oi = 0; oi < OutTiles; ++oi) {
            const int oc = oi * 16 + lane / 16 * 8;
            Float8 values = pgrt_wmma::contiguous_rows(accum[m][oi], lane);
            if (oc >= cout)
                continue;
            store8(output + pixel * out_stride + out_offset + oc, values);
        }
    }
}

} // namespace

#define MOSR_CONV(N)                                                                                    \
    extern "C" __global__ void __launch_bounds__(512) mosr_conv_##N(half *output, const half *input, const half *weight,       \
                                             int h, int w, int batch, int in_stride, int cin, int cout, \
                                             int out_stride, int out_offset, int ksize) {               \
        conv_wmma<N>(output, input, weight, h, w, batch, in_stride, cin, cout, out_stride, out_offset,  \
                     ksize);                                                                            \
    }
MOSR_CONV(1)
MOSR_CONV(2)
MOSR_CONV(3)
MOSR_CONV(4)
#undef MOSR_CONV

#include "../../tiling/kernels.hip"
#include "fp32.hip"
