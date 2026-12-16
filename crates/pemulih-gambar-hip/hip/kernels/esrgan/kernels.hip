// ESRGAN HIP kernels (RDNA3/RDNA4 WMMA path).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "../../common/wmma.hpp"
#include "common.hpp"

namespace {

constexpr int wave = 32;
constexpr int tile_h = 16, tile_w = 16;
constexpr int halo_w = tile_w + 2, halo_h = tile_h + 2;
constexpr int halo_pixels = halo_w * halo_h;

using pgrt_wmma::Float8;
using pgrt_wmma::Half8;
using pgrt_wmma::Operand;

__device__ __forceinline__ void store8(half *ptr, Float8 values) {
    *reinterpret_cast<uint4 *>(ptr) = __builtin_bit_cast(uint4, __builtin_convertvector(values, Half8));
}

template <int OutTiles>
__device__ void conv3x3_wmma(half *output, const half *input, const half *weight, const float *bias, int h, int w,
                             int batch, int in_stride, int cin, int cout, int out_stride, int out_offset,
                             int post) {
    constexpr int rows = OutTiles * 16;
    constexpr int max_chunk_stride = 40;
    __shared__ __align__(16) half in_shared[halo_pixels * max_chunk_stride];
    __shared__ __align__(16) half w_shared[rows * max_chunk_stride];
    const int lane = threadIdx.x % wave;
    const int wy = threadIdx.x / wave;
    const int p = lane % 16;
    const int k_start = pgrt_wmma::operand_start(lane);
    const int base_x = blockIdx.x * tile_w, base_y = blockIdx.y * tile_h, n = blockIdx.z;
    (void)batch;

    Float8 accum[OutTiles]{};
    for (int k_base = 0; k_base < cin; k_base += 32) {
        const int k_chunk = min(32, cin - k_base);
        const int chunks = k_chunk / 8;
        const int lds_stride = (chunks | 1) * 8;
        for (int i = threadIdx.x; i < halo_pixels * chunks; i += blockDim.x) {
            const int chunk = i % chunks, pix = i / chunks;
            const int hx = pix % halo_w, hy = pix / halo_w;
            const int gx = base_x + hx - 1, gy = base_y + hy - 1;
            uint4 value{};
            if (gx >= 0 && gx < w && gy >= 0 && gy < h) {
                const long long source = (static_cast<long long>(n) * h + gy) * w + gx;
                value = *reinterpret_cast<const uint4 *>(input + source * in_stride + k_base + chunk * 8);
            }
            *reinterpret_cast<uint4 *>(in_shared + pix * lds_stride + chunk * 8) = value;
        }
#pragma unroll
        for (int tap = 0; tap < 9; ++tap) {
            const int dy = tap / 3 - 1;
            const int dx = tap % 3 - 1;
            for (int i = threadIdx.x; i < rows * chunks; i += blockDim.x) {
                const int oc = i / chunks, chunk = i % chunks;
                uint4 value{};
                if (oc < cout)
                    value = *reinterpret_cast<const uint4 *>(
                        weight + (static_cast<long long>(oc) * 9 + tap) * cin + k_base + chunk * 8);
                *reinterpret_cast<uint4 *>(w_shared + oc * lds_stride + chunk * 8) = value;
            }
            __syncthreads();
            const half *src = in_shared + ((wy + 1 + dy) * halo_w + (p + 1 + dx)) * lds_stride;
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
        Float8 values = accum[oi];
        if (bias) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
                values[j] += bias[oc + j];
        }
        if (post == 1) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
                values[j] = values[j] >= 0.0f ? values[j] : 0.2f * values[j];
        }
        store8(output + pixel * out_stride + out_offset + oc, values);
    }
}

} // namespace

#define ESRGAN_CONV(N)                                                                                    \
    extern "C" __global__ void conv3x3_##N(half *output, const half *input, const half *weight,         \
                                            const float *bias, int h, int w, int batch, int in_stride,    \
                                            int cin, int cout, int out_stride, int out_offset, int post) { \
        conv3x3_wmma<N>(output, input, weight, bias, h, w, batch, in_stride, cin, cout, out_stride,      \
                        out_offset, post);                                                                \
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
