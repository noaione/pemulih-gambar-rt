// ESRGAN HIP kernels (RDNA3/RDNA4 WMMA path).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "../../common/wmma.hpp"
#include "common.hpp"

namespace {

constexpr int wave = 32;
constexpr int tile_w = 32, tile_h = 16;
constexpr int halo_w = tile_w + 2, halo_h = tile_h + 2;
constexpr int halo_pixels = halo_w * halo_h;

using pgrt_wmma::Float8;
using pgrt_wmma::Half8;
using pgrt_wmma::Operand;

__device__ __forceinline__ void store8(half *ptr, Float8 values) {
    *reinterpret_cast<uint4 *>(ptr) = __builtin_bit_cast(uint4, __builtin_convertvector(values, Half8));
}

__device__ __forceinline__ Float8 load8(const half *ptr) {
    return __builtin_convertvector(pgrt_wmma::load_vector(ptr), Float8);
}

// Mode 0: plain conv (+ optional bias, optional 0.2 LeakyReLU).
// Mode 1: plain conv + optional bias, then residual + scale * conv.
// Mode 2: plain conv + optional bias, then rrdb + 0.2 * (residual + scale * conv).
template <int OutTiles, int Mode>
__device__ void conv3x3_wmma(half *output, const half *input, const half *weight, const float *bias, int h, int w,
                             int batch, int in_stride, int cin, int cout, int out_stride, int out_offset,
                             int post, const half *residual, int residual_stride, float scale, half *rrdb,
                             int rrdb_stride) {
    constexpr int rows = OutTiles * 16;
    constexpr bool compact_halo = OutTiles >= 7;
    constexpr int in_max_stride = compact_halo ? 32 : 40;
    constexpr int w_max_stride = 40;
    __shared__ __align__(16) half in_shared[halo_pixels * in_max_stride];
    __shared__ __align__(16) half w_shared[2][rows * w_max_stride];
    const int lane = threadIdx.x % wave;
    const int wy = threadIdx.x / wave;
    const int p = lane % 16;
    const int k_start = pgrt_wmma::operand_start(lane);
    const int base_x = blockIdx.x * tile_w, base_y = blockIdx.y * tile_h, n = blockIdx.z;
    (void)batch;

    Float8 accum[2][OutTiles]{};
    for (int k_base = 0; k_base < cin; k_base += 32) {
        const int k_chunk = min(32, cin - k_base);
        const int chunks = k_chunk / 8;
        const int in_lds_stride = compact_halo ? chunks * 8 : (chunks | 1) * 8;
        const int w_lds_stride = (chunks | 1) * 8;
        for (int i = threadIdx.x; i < halo_pixels * chunks; i += blockDim.x) {
            const int chunk = i % chunks, pix = i / chunks;
            const int hx = pix % halo_w, hy = pix / halo_w;
            const int gx = base_x + hx - 1, gy = base_y + hy - 1;
            uint4 value{};
            if (gx >= 0 && gx < w && gy >= 0 && gy < h) {
                const long long source = (static_cast<long long>(n) * h + gy) * w + gx;
                value = *reinterpret_cast<const uint4 *>(input + source * in_stride + k_base + chunk * 8);
            }
            *reinterpret_cast<uint4 *>(in_shared + pix * in_lds_stride + chunk * 8) = value;
        }
        const int weight_count = rows * chunks;
        const int wi = threadIdx.x;
        if (wi < weight_count) {
            const int oc = wi / chunks, chunk = wi % chunks;
            uint4 value{};
            if (oc < cout)
                value = *reinterpret_cast<const uint4 *>(weight + (static_cast<long long>(oc) * 9) * cin + k_base +
                                                         chunk * 8);
            *reinterpret_cast<uint4 *>(w_shared[0] + oc * w_lds_stride + chunk * 8) = value;
        }
        __syncthreads();
        int cur = 0;
#pragma unroll
        for (int tap = 0; tap < 9; ++tap) {
            const int dy = tap / 3 - 1;
            const int dx = tap % 3 - 1;
            const bool has_next = tap + 1 < 9 && wi < weight_count;
            int next_oc = 0, next_chunk = 0;
            uint4 next{};
            if (has_next) {
                next_oc = wi / chunks;
                next_chunk = wi % chunks;
                if (next_oc < cout)
                    next = *reinterpret_cast<const uint4 *>(
                        weight + (static_cast<long long>(next_oc) * 9 + tap + 1) * cin + k_base + next_chunk * 8);
            }
            const int y = base_y + wy;
            if (y < h) {
                const half *src0 = in_shared + ((wy + 1 + dy) * halo_w + (p + 1 + dx)) * in_lds_stride;
                const half *src1 = src0 + 16 * in_lds_stride;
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
                                              ? pgrt_wmma::load(w_shared[cur] + oc * w_lds_stride + k, remaining)
                                              : Operand{};
                        accum[0][oi] = pgrt_wmma::mma(a, b0, accum[0][oi]);
                        accum[1][oi] = pgrt_wmma::mma(a, b1, accum[1][oi]);
                    }
                }
            }
            if (tap + 1 < 9) {
                if (has_next)
                    *reinterpret_cast<uint4 *>(w_shared[cur ^ 1] + next_oc * w_lds_stride + next_chunk * 8) = next;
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
            if (bias) {
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    values[j] += bias[oc + j];
            }
            if constexpr (Mode == 0) {
                if (post == 1) {
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        values[j] = values[j] >= 0.0f ? values[j] : 0.2f * values[j];
                }
                store8(output + pixel * out_stride + out_offset + oc, values);
            } else {
                const Float8 rv = load8(residual + pixel * residual_stride + oc);
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    values[j] = rv[j] + scale * values[j];
                if constexpr (Mode == 2) {
                    half *rp = rrdb + pixel * rrdb_stride + oc;
                    const Float8 rr = load8(rp);
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        values[j] = rr[j] + 0.2f * values[j];
                    store8(rp, values);
                } else {
                    store8(output + pixel * out_stride + out_offset + oc, values);
                }
            }
        }
    }
}

__device__ __forceinline__ Operand load_upconv_weight(const half *stage, int row, int kg, int hpart) {
    const int bit = (row >> 1) & 3;
#if defined(__GFX11__)
    (void)hpart;
    const int c0 = (kg * 2) ^ bit;
    const int c1 = (kg * 2 + 1) ^ bit;
    const Half8 lo = __builtin_bit_cast(Half8, *reinterpret_cast<const uint4 *>(stage + (row * 4 + c0) * 8));
    const Half8 hi = __builtin_bit_cast(Half8, *reinterpret_cast<const uint4 *>(stage + (row * 4 + c1) * 8));
    Operand values;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        values[i] = lo[i];
        values[8 + i] = hi[i];
    }
    return values;
#else
    const int chunk = kg * 2 + hpart;
    const int phys = chunk ^ bit;
    return __builtin_bit_cast(Operand, *reinterpret_cast<const uint4 *>(stage + (row * 4 + phys) * 8));
#endif
}

template <class T>
__device__ __forceinline__ T esrgan_cast(float value);
template <>
__device__ __forceinline__ half esrgan_cast<half>(float value) {
    return __float2half_rn(value);
}
template <>
__device__ __forceinline__ float esrgan_cast<float>(float value) {
    return value;
}

__device__ void upconv_nearest2x_leaky_f16_impl(half *dst, const half *src, const half *w_up,
                                                 const float *bias, int n, int h, int w) {
    constexpr int tile_h = 8, tile_w = 8;
    constexpr int halo_w = tile_w + 2, halo_h = tile_h + 2;
    constexpr int halo_pix = halo_w * halo_h;
    constexpr int in_stride = 72;
    __shared__ __align__(16) half in_shared[halo_pix * in_stride];
    __shared__ __align__(16) half w_shared[2][2048];
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int p = lane % 16;
    const int hpart = lane / 16;
    const int k_start = pgrt_wmma::operand_start(lane);
    const int bx0 = blockIdx.x * tile_w;
    const int by0 = blockIdx.y * tile_h;
    const int batch = blockIdx.z;
    if (batch >= n)
        return;
    const half *src_batch = src + (long long)batch * h * w * 64;
    for (int i = tid; i < halo_pix * 8; i += 128) {
        const int chunk = i & 7;
        const int pix = i >> 3;
        const int sy = pix / halo_w, sx = pix % halo_w;
        const int gy = by0 + sy - 1, gx = bx0 + sx - 1;
        uint4 value{};
        if (unsigned(gy) < unsigned(h) && unsigned(gx) < unsigned(w))
            value = *reinterpret_cast<const uint4 *>(src_batch + ((long long)gy * w + gx) * 64 + chunk * 8);
        *reinterpret_cast<uint4 *>(in_shared + pix * in_stride + chunk * 8) = value;
    }
    const int m = warp * 16 + p;
    const int ly = m >> 3, lx = m & 7;
    const int taps = 4;
    for (int q = 0; q < 4; ++q) {
        const int dy = q >> 1, dx = q & 1;
        const half *w_q = w_up + (long long)q * 8 * 2048;
        for (int i = tid; i < 256; i += 128) {
            const uint4 value = *reinterpret_cast<const uint4 *>(w_q + i * 8);
            *reinterpret_cast<uint4 *>(w_shared[0] + i * 8) = value;
        }
        __syncthreads();
        Float8 accum[4]{};
        for (int s = 0; s < 8; ++s) {
            const int cur = s & 1, next_buf = cur ^ 1;
            if (s + 1 < 8) {
                const half *w_next = w_q + (s + 1) * 2048;
                for (int i = tid; i < 256; i += 128) {
                    const uint4 value = *reinterpret_cast<const uint4 *>(w_next + i * 8);
                    *reinterpret_cast<uint4 *>(w_shared[next_buf] + i * 8) = value;
                }
            }
            const int tap = s >> 1;
            const int ty = tap >> 1, tx = tap & 1;
            const int ko_half = s & 1;
            const int pix = (ly + dy + ty) * halo_w + (lx + dx + tx);
            const int channel_base = ko_half * 32;
#pragma unroll
            for (int kg = 0; kg < 2; ++kg) {
                const int channel = channel_base + kg * 16 + k_start;
                const Operand b =
                    pgrt_wmma::load(in_shared + pix * in_stride + channel, 16 - k_start);
#pragma unroll
                for (int oi = 0; oi < 4; ++oi) {
                    const Operand a = load_upconv_weight(w_shared[cur], oi * 16 + p, kg, hpart);
                    accum[oi] = pgrt_wmma::mma(a, b, accum[oi]);
                }
            }
            if (s + 1 < 8)
                __syncthreads();
        }
        const int out_h = 2 * h, out_w = 2 * w;
        const int gy = 2 * (by0 + ly) + dy;
        const int gx = 2 * (bx0 + lx) + dx;
        half *dst_batch = dst + (long long)batch * out_h * out_w * 64;
#pragma unroll
        for (int oi = 0; oi < 4; ++oi) {
            Float8 values = pgrt_wmma::contiguous_rows(accum[oi], lane);
            const int oc = oi * 16 + hpart * 8;
            if (gy < out_h && gx < out_w) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float v = values[j] + bias[oc + j];
                    values[j] = v >= 0.0f ? v : 0.2f * v;
                }
                store8(dst_batch + ((long long)gy * out_w + gx) * 64 + oc, values);
            }
        }
        if (q + 1 < 4)
            __syncthreads();
    }
}

template <class T>
__device__ void hr_conv1_unpack_impl(T *out, const half *src, const half *w_hr1, const float *bias,
                                     int src_row, int rows, int out_h, int out_w, int full_h, int full_w) {
    constexpr int tile_h = 4, tile_w = 16;
    constexpr int halo_w = tile_w + 2, halo_h = tile_h + 2;
    constexpr int halo_pix = halo_w * halo_h;
    constexpr int in_stride = 72;
    __shared__ __align__(16) half in_shared[halo_pix * in_stride];
    __shared__ __align__(16) uint4 w_panels[36 * 32];
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int p = lane % 16;
    const int hpart = lane / 16;
    const int k_start = pgrt_wmma::operand_start(lane);
    const int bx0 = blockIdx.x * tile_w;
    const int by0 = blockIdx.y * tile_h;
    for (int i = tid; i < halo_pix * 8; i += 128) {
        const int chunk = i & 7;
        const int pix = i >> 3;
        const int sy = pix / halo_w, sx = pix % halo_w;
        const int gy = src_row + by0 + sy - 1;
        const int gx = bx0 + sx - 1;
        uint4 value{};
        if (unsigned(gy) < unsigned(full_h) && unsigned(gx) < unsigned(full_w))
            value = *reinterpret_cast<const uint4 *>(src + ((long long)gy * full_w + gx) * 64 + chunk * 8);
        *reinterpret_cast<uint4 *>(in_shared + pix * in_stride + chunk * 8) = value;
    }
    for (int idx = tid; idx < 36 * 32; idx += 128) {
        const int panel = idx >> 5;
        const int i = idx & 31;
        uint4 value{};
        if (i < 16)
            value = *reinterpret_cast<const uint4 *>(w_hr1 + panel * 128 + i * 8);
        w_panels[idx] = value;
    }
    __syncthreads();
    const int row = by0 + warp;
    Float8 accum{};
    for (int tap = 0; tap < 9; ++tap) {
        const int ky = tap / 3, kx = tap % 3;
        const int pix = (warp + ky) * halo_w + (p + kx);
#pragma unroll
        for (int ko = 0; ko < 4; ++ko) {
            const uint4 *panel = w_panels + (tap * 4 + ko) * 32;
            const Operand a = pgrt_wmma::panel_load(panel, p, k_start / 8);
            const Operand b = pgrt_wmma::load(in_shared + pix * in_stride + ko * 16 + k_start,
                                              16 - k_start);
            accum = pgrt_wmma::mma(a, b, accum);
        }
    }
    accum = pgrt_wmma::contiguous_rows(accum, lane);
    const int x = bx0 + p;
    if (hpart != 0 || row >= rows || x >= out_w)
        return;
    const size_t hw = (size_t)out_h * out_w;
    const float *b = bias;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float bv = b ? b[c] : 0.0f;
        out[(size_t)c * hw + (size_t)row * out_w + x] = esrgan_cast<T>(accum[c] + bv);
    }
}

} // namespace

#define ESRGAN_CONV(N)                                                                                         \
    extern "C" __global__ void __launch_bounds__(512) conv3x3_##N(                                             \
        half *output, const half *input, const half *weight, const float *bias, int h, int w, int batch,       \
        int in_stride, int cin, int cout, int out_stride, int out_offset, int post) {                          \
        conv3x3_wmma<N, 0>(output, input, weight, bias, h, w, batch, in_stride, cin, cout, out_stride,         \
                           out_offset, post, nullptr, 0, 0.0f, nullptr, 0);                                    \
    }                                                                                                          \
    extern "C" __global__ void __launch_bounds__(512) conv3x3_res_##N(                                         \
        half *output, const half *input, const half *weight, const float *bias, int h, int w, int batch,       \
        int in_stride, int cin, int cout, int out_stride, int out_offset, const half *residual,                \
        int residual_stride, float scale) {                                                                    \
        conv3x3_wmma<N, 1>(output, input, weight, bias, h, w, batch, in_stride, cin, cout, out_stride,         \
                           out_offset, 0, residual, residual_stride, scale, nullptr, 0);                       \
    }                                                                                                          \
    extern "C" __global__ void __launch_bounds__(512) conv3x3_rrdb_##N(                                        \
        const half *input, const half *weight, const float *bias, int h, int w, int batch, int in_stride,      \
        int cin, int cout, const half *residual, int residual_stride, float scale, half *rrdb,                 \
        int rrdb_stride) {                                                                                     \
        conv3x3_wmma<N, 2>(nullptr, input, weight, bias, h, w, batch, in_stride, cin, cout, 0, 0, 0,           \
                           residual, residual_stride, scale, rrdb, rrdb_stride);                               \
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

extern "C" __global__ void __launch_bounds__(128) upconv_nearest2x_leaky_f16(
    half *dst, const half *src, const half *w_up, const float *bias, int n, int h, int w) {
    upconv_nearest2x_leaky_f16_impl(dst, src, w_up, bias, n, h, w);
}

extern "C" __global__ void __launch_bounds__(128) hr_conv1_unpack_f16(
    half *out, const half *src, const half *w_hr1, const float *bias, int src_row, int rows,
    int out_h, int out_w, int full_h, int full_w) {
    hr_conv1_unpack_impl<half>(out, src, w_hr1, bias, src_row, rows, out_h, out_w, full_h, full_w);
}

extern "C" __global__ void __launch_bounds__(128) hr_conv1_unpack_f32(
    float *out, const half *src, const half *w_hr1, const float *bias, int src_row, int rows,
    int out_h, int out_w, int full_h, int full_w) {
    hr_conv1_unpack_impl<float>(out, src, w_hr1, bias, src_row, rows, out_h, out_w, full_h, full_w);
}

#include "../../tiling/kernels.hip"
#include "fp32.hip"
