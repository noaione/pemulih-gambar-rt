// FiGSR HIP kernels (RDNA3/RDNA4 WMMA convolutions plus shared pointwise kernels).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "../../common/wmma.hpp"
#include "common.hpp"

namespace {

using pgrt_wmma::Float8;
using pgrt_wmma::Half8;
using pgrt_wmma::Operand;

template <int OutTiles>
__device__ void project_lds_impl(half *output, const half *input, const half *weight, int rows, int stride, int cin,
                                 int cout) {
    constexpr int panel = 64, filters = OutTiles * 16, block_threads = 128;
    __shared__ uint4 stage[panel / 16][filters * 2];
    const int t = threadIdx.x, lane = t % 32, k_half = pgrt_wmma::operand_start(lane);
    const int p = lane % 16;
    const int tile = (blockIdx.x * blockDim.x + t) / 32;
    const int pixel = tile * 16 + p;
    const int base = blockIdx.y * filters;
    Float8 accum[OutTiles]{};
#pragma unroll 1
    for (int k = 0; k < cin; k += panel) {
        const int parts = min(panel, cin - k) / 16;
        for (int i = t; i < filters * parts; i += block_threads) {
            const int oc_local = i % filters, part = i / filters;
            const int oc = base + oc_local;
            const int global_k = k + part * 16;
            uint4 lo{}, hi{};
            if (oc < cout) {
                const auto *src = reinterpret_cast<const uint4 *>(weight + size_t(oc) * cin + global_k);
                lo = src[0];
                hi = src[1];
            }
            pgrt_wmma::panel_store(stage[part], oc_local, 0, lo);
            pgrt_wmma::panel_store(stage[part], oc_local, 1, hi);
        }
        __syncthreads();
        for (int part = 0; part < parts; ++part) {
            const int channel = k + part * 16 + k_half;
            const Operand b = pixel < rows
                                  ? pgrt_wmma::load(input + size_t(pixel) * stride + channel, 16 - k_half)
                                  : Operand{};
#pragma unroll
            for (int oi = 0; oi < OutTiles; ++oi) {
                accum[oi] = pgrt_wmma::mma(pgrt_wmma::panel_load(stage[part], oi * 16 + p, k_half / 8), b, accum[oi]);
            }
        }
        if (k + panel < cin)
            __syncthreads();
    }
    if (pixel >= rows)
        return;
#pragma unroll
    for (int oi = 0; oi < OutTiles; ++oi) {
        const int oc = base + oi * 16 + lane / 16 * 8;
        accum[oi] = pgrt_wmma::contiguous_rows(accum[oi], lane);
        if (oc >= cout)
            continue;
        *reinterpret_cast<uint4 *>(output + size_t(pixel) * cout + oc) =
            __builtin_bit_cast(uint4, __builtin_convertvector(accum[oi], Half8));
    }
}

template <int OutTiles>
__device__ void conv3_lds_impl(half *output, const half *input, const half *weight, int h, int w, int stride,
                               int cin, int cout, int batch) {
    constexpr int panel = 64, filters = OutTiles * 16, block_threads = 512;
    __shared__ uint4 stage[panel / 16][filters * 2];
    const int t = threadIdx.x, lane = t % 32, k_half = pgrt_wmma::operand_start(lane);
    const int p = lane % 16, wy = t / 32;
    const int out_blocks = (cout + filters - 1) / filters;
    const int n = blockIdx.z / out_blocks;
    const int out_base = (blockIdx.z % out_blocks) * filters;
    const int base_x = blockIdx.x * 16, base_y = blockIdx.y * 16;
    const int x = base_x + p, y = base_y + wy;
    const bool out_valid = x < w && y < h;
    (void)batch;
    Float8 accum[OutTiles]{};
#pragma unroll 1
    for (int dy = 0; dy < 3; ++dy) {
#pragma unroll 1
        for (int dx = 0; dx < 3; ++dx) {
            const int tap = dy * 3 + dx;
            const int sy = y + dy - 1, sx = x + dx - 1;
            const bool valid = out_valid && sy >= 0 && sy < h && sx >= 0 && sx < w;
            const int source = valid ? (n * h + sy) * w + sx : 0;
            for (int k = 0; k < cin; k += panel) {
                const int parts = min(panel, cin - k) / 16;
                for (int i = t; i < filters * parts; i += block_threads) {
                    const int oc_local = i % filters, part = i / filters;
                    const int oc = out_base + oc_local;
                    const int global_k = k + part * 16;
                    uint4 lo{}, hi{};
                    if (oc < cout) {
                        const auto *src = reinterpret_cast<const uint4 *>(
                            weight + (size_t(oc) * 9 + tap) * cin + global_k);
                        lo = src[0];
                        hi = src[1];
                    }
                    pgrt_wmma::panel_store(stage[part], oc_local, 0, lo);
                    pgrt_wmma::panel_store(stage[part], oc_local, 1, hi);
                }
                __syncthreads();
                for (int part = 0; part < parts; ++part) {
                    const int channel = k + part * 16 + k_half;
                    const int remaining = 16 - k_half;
                    const Operand b =
                        valid ? pgrt_wmma::load(input + size_t(source) * stride + channel, remaining) : Operand{};
#pragma unroll
                    for (int oi = 0; oi < OutTiles; ++oi) {
                        accum[oi] = pgrt_wmma::mma(pgrt_wmma::panel_load(stage[part], oi * 16 + p, k_half / 8), b, accum[oi]);
                    }
                }
                if (!(tap == 8 && k + panel >= cin))
                    __syncthreads();
            }
        }
    }
    if (!out_valid)
        return;
    const int pixel = (n * h + y) * w + x;
#pragma unroll
    for (int oi = 0; oi < OutTiles; ++oi) {
        const int oc = out_base + oi * 16 + lane / 16 * 8;
        accum[oi] = pgrt_wmma::contiguous_rows(accum[oi], lane);
        if (oc >= cout)
            continue;
        *reinterpret_cast<uint4 *>(output + size_t(pixel) * cout + oc) =
            __builtin_bit_cast(uint4, __builtin_convertvector(accum[oi], Half8));
    }
}

template <int OutTiles>
__device__ void conv_direct_impl(half *output, const half *input, const half *weight, int h, int w, int kh, int kw,
                                 int stride, int cin, int cout, int batch) {
    const int lane = threadIdx.x % 32;
    const int p = lane % 16;
    const int k_start = pgrt_wmma::operand_start(lane);
    const int tile = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int sites = batch * h * w;
    if (tile * 16 >= sites)
        return;
    const int pixel = tile * 16 + p;
    const int ix = pixel % w, iy = (pixel / w) % h;
    const int base = blockIdx.y * (OutTiles * 16);
    const int taps = kh * kw;
    Float8 accum[OutTiles]{};
#pragma unroll 1
    for (int dy = 0; dy < kh; ++dy) {
#pragma unroll 1
        for (int dx = 0; dx < kw; ++dx) {
            const int tap = dy * kw + dx;
            const int sy = iy + dy - kh / 2, sx = ix + dx - kw / 2;
            const bool valid = pixel < sites && sy >= 0 && sy < h && sx >= 0 && sx < w;
            const int source = pixel + (dy - kh / 2) * w + dx - kw / 2;
            for (int k0 = 0; k0 < cin; k0 += 16) {
                const int k = k0 + k_start;
                const int remaining = cin - k;
                const Operand b = valid && remaining > 0
                                      ? pgrt_wmma::load(input + size_t(source) * stride + k, remaining)
                                      : Operand{};
#pragma unroll
                for (int oi = 0; oi < OutTiles; ++oi) {
                    const int oc = base + oi * 16 + p;
                    const Operand a = oc < cout && remaining > 0
                                          ? pgrt_wmma::load(weight + (size_t(oc) * taps + tap) * cin + k, remaining)
                                          : Operand{};
                    accum[oi] = pgrt_wmma::mma(a, b, accum[oi]);
                }
            }
        }
    }
    if (pixel >= sites)
        return;
#pragma unroll
    for (int oi = 0; oi < OutTiles; ++oi) {
        const int oc = base + oi * 16 + lane / 16 * 8;
        accum[oi] = pgrt_wmma::contiguous_rows(accum[oi], lane);
        if (oc >= cout)
            continue;
        *reinterpret_cast<uint4 *>(output + size_t(pixel) * cout + oc) =
            __builtin_bit_cast(uint4, __builtin_convertvector(accum[oi], Half8));
    }
}

__device__ void conv8_halo_impl(half *output, const half *input, const half *weight, int h, int w, int kh, int kw,
                                int batch) {
    constexpr int tile_h = 64, tile_w = 16, rows_per_wave = 4, max_halo_h = 80, max_halo_w = 32, cin = 8;
    __shared__ __align__(16) half in_shared[max_halo_h * max_halo_w * cin];
    const int tid = threadIdx.x, lane = tid % 32, wy = tid / 32, p = lane % 16;
    const int k_start = pgrt_wmma::operand_start(lane);
    const int base_x = blockIdx.x * tile_w, base_y = blockIdx.y * tile_h, n = blockIdx.z;
    const int hw = tile_w + kw - 1, hh = tile_h + kh - 1;
    const int radius_x = kw / 2, radius_y = kh / 2;
    for (int i = tid; i < hw * hh; i += blockDim.x) {
        const int hx = i % hw, hy = i / hw;
        const int gx = base_x + hx - radius_x, gy = base_y + hy - radius_y;
        uint4 value{};
        if (gx >= 0 && gx < w && gy >= 0 && gy < h) {
            const size_t source = (size_t(n) * h + gy) * w + gx;
            value = *reinterpret_cast<const uint4 *>(input + source * cin);
        }
        *reinterpret_cast<uint4 *>(in_shared + i * cin) = value;
    }
    __syncthreads();
    const int taps = kh * kw;
    Float8 accum[rows_per_wave]{};
    for (int ky = 0; ky < kh; ++ky) {
        for (int kx = 0; kx < kw; ++kx) {
            const int tap = ky * kw + kx;
            const int oc = p;
            const Operand a = oc < cin && cin - k_start > 0
                                  ? pgrt_wmma::load(weight + (size_t(oc) * taps + tap) * cin + k_start, cin - k_start)
                                  : Operand{};
#pragma unroll
            for (int r = 0; r < rows_per_wave; ++r) {
                const half *src = in_shared + ((wy * rows_per_wave + r + ky) * hw + (p + kx)) * cin;
                const Operand b = pgrt_wmma::load(src + k_start, cin - k_start);
                accum[r] = pgrt_wmma::mma(a, b, accum[r]);
            }
        }
    }
    const int x = base_x + p;
#pragma unroll
    for (int r = 0; r < rows_per_wave; ++r) {
        const int y = base_y + wy * rows_per_wave + r;
        if (x >= w || y >= h)
            continue;
        const int pixel = (n * h + y) * w + x;
        accum[r] = pgrt_wmma::contiguous_rows(accum[r], lane);
        const int oc = lane / 16 * 8;
        if (oc >= cin)
            continue;
        *reinterpret_cast<uint4 *>(output + size_t(pixel) * cin + oc) =
            __builtin_bit_cast(uint4, __builtin_convertvector(accum[r], Half8));
    }
}

__device__ void conv8_fused_impl(half *values, const half *expanded, const half *weight,
                                 const float *filter_bias, const float *expand_bias, int value_offset,
                                 int h, int w, int kh, int kw, int batch, int fp16) {
    constexpr int tile_h = 64, tile_w = 16, rows_per_wave = 4, max_halo_h = 80, max_halo_w = 32;
    constexpr int feats = hidden, exp_stride = expansion, cin = 8;
    __shared__ __align__(16) half in_shared[max_halo_h * max_halo_w * cin];
    const int tid = threadIdx.x, lane = tid % 32, wy = tid / 32, p = lane % 16;
    const int half_wave = lane / 16;
    const int base_x = blockIdx.x * tile_w, base_y = blockIdx.y * tile_h, n = blockIdx.z;
    const int hw = tile_w + kw - 1, hh = tile_h + kh - 1;
    const int radius_x = kw / 2, radius_y = kh / 2;
    const int value_channel = hidden + value_offset;
    for (int i = tid; i < hw * hh; i += blockDim.x) {
        const int hx = i % hw, hy = i / hw;
        const int gx = base_x + hx - radius_x, gy = base_y + hy - radius_y;
        uint4 value{};
        if (gx >= 0 && gx < w && gy >= 0 && gy < h) {
            const size_t source = (size_t(n) * h + gy) * w + gx;
            const uint4 raw = *reinterpret_cast<const uint4 *>(expanded + source * exp_stride + value_channel);
            const half *src = reinterpret_cast<const half *>(&raw);
            Half8 converted;
#pragma unroll
            for (int c = 0; c < 8; ++c)
                converted[c] = __float2half_rn(biased_half(src[c], expand_bias[value_channel + c], fp16));
            value = __builtin_bit_cast(uint4, converted);
        }
        *reinterpret_cast<uint4 *>(in_shared + i * cin) = value;
    }
    __syncthreads();
    const int taps = kh * kw;
    Float8 accum[rows_per_wave]{};
    int tap = 0, cur_y = 0, cur_x = 0;
    while (tap < taps) {
        int next_x = cur_x + 1, next_y = cur_y;
        if (next_x >= kw) {
            next_x = 0;
            ++next_y;
        }
        const bool has_next = tap + 1 < taps;
        const int oc = p;
        const bool weight_valid = oc < cin;
        Operand a{};
        if (weight_valid) {
            const half *w_lo = weight + (size_t(oc) * taps + tap) * cin;
            const half *w_hi = w_lo + cin;
#if defined(__GFX11__)
            const Half8 lo = pgrt_wmma::load_vector(w_lo);
            Half8 hi{};
            if (has_next)
                hi = pgrt_wmma::load_vector(w_hi);
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                a[c] = lo[c];
                a[8 + c] = hi[c];
            }
#else
            if (half_wave == 0)
                a = pgrt_wmma::load_vector(w_lo);
            else if (has_next)
                a = pgrt_wmma::load_vector(w_hi);
#endif
        }
#pragma unroll
        for (int r = 0; r < rows_per_wave; ++r) {
            const int row = wy * rows_per_wave + r;
            const half *src_lo = in_shared + ((row + cur_y) * hw + (p + cur_x)) * cin;
            const half *src_hi = in_shared + ((row + next_y) * hw + (p + next_x)) * cin;
            Operand b{};
#if defined(__GFX11__)
            const Half8 lo = pgrt_wmma::load_vector(src_lo);
            Half8 hi{};
            if (has_next)
                hi = pgrt_wmma::load_vector(src_hi);
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                b[c] = lo[c];
                b[8 + c] = hi[c];
            }
#else
            if (half_wave == 0)
                b = pgrt_wmma::load_vector(src_lo);
            else if (has_next)
                b = pgrt_wmma::load_vector(src_hi);
#endif
            accum[r] = pgrt_wmma::mma(a, b, accum[r]);
        }
        tap += 2;
        cur_y = next_y;
        cur_x = next_x + 1;
        if (cur_x >= kw) {
            cur_x = 0;
            ++cur_y;
        }
    }
    const int x = base_x + p;
#pragma unroll
    for (int r = 0; r < rows_per_wave; ++r) {
        const int y = base_y + wy * rows_per_wave + r;
        accum[r] = pgrt_wmma::contiguous_rows(accum[r], lane);
        if (half_wave != 0 || x >= w || y >= h)
            continue;
        const int pixel = (n * h + y) * w + x;
        const Half8 raw = __builtin_convertvector(accum[r], Half8);
        Half8 result;
        const uint4 expanded_raw =
            *reinterpret_cast<const uint4 *>(expanded + size_t(pixel) * exp_stride + value_offset);
        const half *gate_src = reinterpret_cast<const half *>(&expanded_raw);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float value = biased_half(raw[c], filter_bias[c], fp16);
            const float g = biased_half(gate_src[c], expand_bias[value_offset + c], fp16);
            const float gate = round_half(g / (1.f + expf(-g)), fp16);
            result[c] = __float2half_rn(value * gate);
        }
        *reinterpret_cast<uint4 *>(values + size_t(pixel) * feats + value_offset) =
            __builtin_bit_cast(uint4, result);
    }
}

} // namespace

#define FIGSR_PROJ(N)                                                                                     \
    extern "C" __global__ void __launch_bounds__(128) figsr_proj_lds_h_##N(half *out, const half *input, const half *weight,     \
                                                    int rows, int stride, int cin, int cout) {            \
        project_lds_impl<N>(out, input, weight, rows, stride, cin, cout);                                 \
    }
#define FIGSR_CONV3(N)                                                                                    \
    extern "C" __global__ void __launch_bounds__(512) figsr_conv3_lds_h_##N(half *out, const half *input, const half *weight,    \
                                                     int h, int w, int stride, int cin, int cout,         \
                                                     int batch) {                                         \
        conv3_lds_impl<N>(out, input, weight, h, w, stride, cin, cout, batch);                            \
    }
#define FIGSR_DIRECT(N)                                                                                   \
    extern "C" __global__ void __launch_bounds__(128) figsr_conv_direct_h_##N(half *out, const half *input, const half *weight,  \
                                                       int h, int w, int kh, int kw, int stride, int cin, \
                                                       int cout, int batch) {                             \
        conv_direct_impl<N>(out, input, weight, h, w, kh, kw, stride, cin, cout, batch);                  \
    }
FIGSR_PROJ(1)
FIGSR_PROJ(2)
FIGSR_PROJ(3)
FIGSR_PROJ(4)
FIGSR_PROJ(5)
FIGSR_PROJ(6)
FIGSR_PROJ(7)
FIGSR_PROJ(8)
FIGSR_CONV3(1)
FIGSR_CONV3(2)
FIGSR_CONV3(3)
FIGSR_CONV3(4)
FIGSR_CONV3(5)
FIGSR_CONV3(6)
FIGSR_CONV3(7)
FIGSR_CONV3(8)
FIGSR_DIRECT(1)
FIGSR_DIRECT(2)
FIGSR_DIRECT(3)
FIGSR_DIRECT(4)
FIGSR_DIRECT(5)
FIGSR_DIRECT(6)
FIGSR_DIRECT(7)
FIGSR_DIRECT(8)
extern "C" __global__ void __launch_bounds__(512) figsr_conv8_halo_h(half *out, const half *input, const half *weight, int h, int w, int kh,
                                              int kw, int batch) {
    conv8_halo_impl(out, input, weight, h, w, kh, kw, batch);
}
#undef FIGSR_PROJ
#undef FIGSR_CONV3
#undef FIGSR_DIRECT

extern "C" __global__ void __launch_bounds__(512) figsr_conv8_fused_h(
    half *values, const half *expanded, const half *weight, const float *filter_bias,
    const float *expand_bias, int value_offset, int h, int w, int kh, int kw, int batch, int fp16) {
    conv8_fused_impl(values, expanded, weight, filter_bias, expand_bias, value_offset, h, w, kh, kw,
                     batch, fp16);
}

#include "../../tiling/kernels.hip"
#include "fp32.hip"
