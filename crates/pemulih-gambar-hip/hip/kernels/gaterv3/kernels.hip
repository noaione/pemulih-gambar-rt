#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "../../common/wmma.hpp"

__device__ half2 __hmax2(half2 a, half2 b) { return __halves2half2(__hmax(a.x, b.x), __hmax(a.y, b.y)); }
#define __shfl_xor_sync(mask, value, delta) __shfl_xor(value, delta, 32)
#include "../../../../pemulih-gambar-cuda/cuda/kernels/gaterv3/kernels.cu"
#undef __shfl_xor_sync

namespace {

constexpr int threads = 256;
constexpr int wave = 32;

using pgrt_wmma::Float8;
using pgrt_wmma::Half8;
using pgrt_wmma::Operand;

__device__ void store8(half *ptr, Float8 values) {
    *reinterpret_cast<uint4 *>(ptr) = __builtin_bit_cast(uint4, __builtin_convertvector(values, Half8));
}

enum class Epilogue { None, Silu, Span };

template <Epilogue Post>
__device__ void store_conv(half *output, const half *bias, const half *skip, int pixel, int cout, int oc,
                           Float8 values) {
    if (bias)
        values += __builtin_convertvector(pgrt_wmma::load_vector(bias + oc), Float8);
    if constexpr (Post == Epilogue::Silu) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float value = values[j];
            values[j] = value * sigmoid(value);
        }
    } else if constexpr (Post == Epilogue::Span) {
        const Float8 residual =
            __builtin_convertvector(pgrt_wmma::load_vector(skip + pixel * cout + oc), Float8);
        const Half8 rounded = __builtin_convertvector(values, Half8);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float value = rounded[j];
            values[j] = (value + residual[j]) * (sigmoid(value) - 0.5f);
        }
    }
    store8(output + pixel * cout + oc, values);
}

template <int Filter, int OutTiles, int StaticCin = 0, Epilogue Post = Epilogue::None>
__device__ void convolute_rdna(half *output, const half *input, const half *weight, const half *bias, int h,
                               int w, int stride, int channels, int cout, int batch, const half *skip) {
    constexpr int taps = Filter * Filter;
    const int lane = threadIdx.x % wave;
    const int tile = (blockIdx.x * blockDim.x + threadIdx.x) / wave;
    const int p = lane % 16;
    const int k_start = pgrt_wmma::operand_start(lane);
    const int k_stride = StaticCin ? StaticCin : channels;
    const int sites = batch * h * w;
    const int pixel = tile * 16 + p;
    if (tile * 16 >= sites)
        return;
    const int ix = pixel % w;
    const int iy = (pixel / w) % h;

    const int cout_base = blockIdx.y * (OutTiles * 16);
    Float8 accum[OutTiles]{};
#pragma unroll
    for (int dy = 0; dy < Filter; ++dy) {
#pragma unroll
        for (int dx = 0; dx < Filter; ++dx) {
            const int tap = dy * Filter + dx;
            const int source = Filter == 1 ? pixel : pixel + (dy - 1) * w + dx - 1;
            const int y = iy + dy - 1;
            const bool valid =
                Filter == 1 ? pixel < sites
                            : pixel < sites && y >= 0 && y < h && ix + dx - 1 >= 0 && ix + dx - 1 < w;
#pragma unroll
            for (int k0 = 0; k0 < k_stride; k0 += 16) {
                const int k = k0 + k_start;
                const int remaining = k_stride - k;
                const Operand b = valid && remaining > 0
                                      ? pgrt_wmma::load(input + source * stride + k, remaining)
                                      : Operand{};
#pragma unroll
                for (int oi = 0; oi < OutTiles; ++oi) {
                    const int oc = cout_base + oi * 16 + p;
                    const Operand a =
                        oc < cout && remaining > 0
                            ? pgrt_wmma::load(weight + (oc * taps + tap) * k_stride + k, remaining)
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
        const int oc = cout_base + oi * 16 + lane / 16 * 8;
        // A is the filter matrix, so rows of the result are output channels.
        // Interleave them on RDNA3 before masking a partial output tile.
        accum[oi] = pgrt_wmma::contiguous_rows(accum[oi], lane);
        if (oc >= cout)
            continue;
        store_conv<Post>(output, bias, skip, pixel, cout, oc, accum[oi]);
    }
}

// Four waves share a weight panel while processing consecutive pixel tiles.
template <int OutTiles>
__device__ void convolute_pointwise_lds(half *output, const half *input, const half *weight,
                                        const half *bias, int h, int w, int stride, int channels, int cout,
                                        int batch) {
    constexpr int panel = 128, filters = OutTiles * 16, block_threads = 128;
    __shared__ uint4 stage[panel / 16][filters * 2];
    const int t = threadIdx.x, lane = t % 32, k_half = pgrt_wmma::operand_start(lane);
    const int p = lane % 16;
    const int tile = (blockIdx.x * blockDim.x + t) / wave;
    const int sites = batch * h * w;
    const int pixel = tile * 16 + p;
    const int cout_base = blockIdx.y * filters;
    Float8 accum[OutTiles]{};
    for (int k = 0; k < channels; k += panel) {
        const int parts = min(panel, channels - k) / 16;
        for (int i = t; i < filters * parts; i += block_threads) {
            const int oc_local = i % filters, part = i / filters;
            const int oc = cout_base + oc_local;
            const int global_k = k + part * 16;
            uint4 lo{}, hi{};
            if (oc < cout && global_k < channels) {
                const auto *src =
                    reinterpret_cast<const uint4 *>(weight + oc * channels + global_k);
                lo = src[0];
                hi = src[1];
            }
            pgrt_wmma::panel_store(stage[part], oc_local, 0, lo);
            pgrt_wmma::panel_store(stage[part], oc_local, 1, hi);
        }
        __syncthreads();
        for (int part = 0; part < parts; ++part) {
            const int channel = k + part * 16 + k_half;
            const Operand b = pixel < sites
                                  ? pgrt_wmma::load(input + pixel * stride + channel, 16 - k_half)
                                  : Operand{};
#pragma unroll
            for (int oi = 0; oi < OutTiles; ++oi) {
                accum[oi] = pgrt_wmma::mma(pgrt_wmma::panel_load(stage[part], oi * 16 + p, k_half / 8), b, accum[oi]);
            }
        }
        if (k + panel < channels)
            __syncthreads();
    }
    if (pixel >= sites)
        return;
#pragma unroll
    for (int oi = 0; oi < OutTiles; ++oi) {
        const int oc = cout_base + oi * 16 + lane / 16 * 8;
        if (oc >= cout)
            continue;
        store_conv<Epilogue::None>(output, bias, nullptr, pixel, cout, oc,
                                   pgrt_wmma::contiguous_rows(accum[oi], lane));
    }
}

// Four waves share the 34-by-4 input halo of a 32-by-2 output tile.
template <Epilogue Post>
__device__ void convolve_halo_128(half *output, const half *input, const half *weight, const half *bias,
                                  const half *skip) {
    constexpr int side = 128, channels = 32, tile_w = 32, tile_h = 2;
    constexpr int halo_w = tile_w + 2, halo_h = tile_h + 2;
    __shared__ uint4 halo[halo_h][2][halo_w][2];

    const int first_x = blockIdx.x % (side / tile_w) * tile_w;
    const int first_row = blockIdx.x / (side / tile_w) * tile_h;
    const int first_y = first_row % side;
    const int t = threadIdx.x, lane = t % wave, warp = t / wave;
    const int p = lane % 16, k_start = pgrt_wmma::operand_start(lane);
    const int wx = warp % 2 * 16 + p, wy = warp / 2;

    for (int i = t; i < halo_w * halo_h * 4; i += 128) {
        const int c8 = i % 4, hx = i / 4 % halo_w, hy = i / (4 * halo_w);
        const int x = first_x + hx - 1, y = first_y + hy - 1;
        uint4 value{};
        if (x >= 0 && x < side && y >= 0 && y < side) {
            const int pixel = (first_row + hy - 1) * side + x;
            value = *reinterpret_cast<const uint4 *>(input + pixel * channels + c8 * 8);
        }
        halo[hy][c8 / 2][hx][c8 % 2] = value;
    }
    __syncthreads();

    Float8 accum[2]{};
#pragma unroll
    for (int dy = 0; dy < 3; ++dy) {
        const int y = first_y + wy + dy - 1;
        if (y < 0 || y >= side)
            continue;
#pragma unroll
        for (int dx = 0; dx < 3; ++dx) {
            const int tap = dy * 3 + dx;
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                const auto *x = reinterpret_cast<const half *>(halo[wy + dy][part][wx + dx]);
                const Operand b = pgrt_wmma::load(x + k_start, 16 - k_start);
#pragma unroll
                for (int oi = 0; oi < 2; ++oi) {
                    const int oc = oi * 16 + p;
                    const auto *w = weight + (oc * 9 + tap) * channels + part * 16;
                    accum[oi] = pgrt_wmma::mma(pgrt_wmma::load(w + k_start, 16 - k_start), b, accum[oi]);
                }
            }
        }
    }
    const int pixel = (first_row + wy) * side + first_x + wx;
#pragma unroll
    for (int oi = 0; oi < 2; ++oi) {
        const int oc = oi * 16 + lane / 16 * 8;
        store_conv<Post>(output, bias, skip, pixel, channels, oc,
                         pgrt_wmma::contiguous_rows(accum[oi], lane));
    }
}

template <int C, int W>
__device__ void inception_bands(half2 *out, const half2 *in, const half2 *weight, const half2 *bias,
                                int pixels) {
    constexpr int hidden = C * 3 / 4, stride = C * 3 / 2, band = C / 16;
    constexpr int identity = hidden - 3 * band;
    const int identity_blocks = (pixels * identity + threads - 1) / threads;
    const int band_blocks = (pixels * band + threads - 1) / threads;
    const int group = blockIdx.x;
    if (group < identity_blocks) {
        const int i = group * threads + threadIdx.x;
        if (i >= pixels * identity)
            return;
        const int pixel = i / identity, c = i % identity;
        const auto g = __half22float2(in[pixel * stride + c]);
        const auto v = __half22float2(in[pixel * stride + hidden + c]);
        out[pixel * hidden + c] = __floats2half2_rn(mish(g.x) * v.x, mish(g.y) * v.y);
        return;
    }

    const int branch = (group - identity_blocks) / band_blocks;
    const int i = (group - identity_blocks) % band_blocks * threads + threadIdx.x;
    if (i >= pixels * band)
        return;
    const int pixel = i / band, bc = i % band;
    const int c = identity + branch * band + bc;
    const int x = pixel % W, y = pixel / W % W;
    float2 value = __half22float2(bias[branch * band + bc]);
    const auto dot = [&](int offset, int tap) {
        const auto a = __half22float2(in[(pixel + offset) * stride + hidden + c]);
        const auto b = __half22float2(weight[tap * band + bc]);
        value.x = fmaf(a.x, b.x, value.x);
        value.y = fmaf(a.y, b.y, value.y);
    };
    if (branch == 0) {
#pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
#pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                if (x + dx >= 0 && x + dx < W && y + dy >= 0 && y + dy < W)
                    dot(dy * W + dx, (dy + 1) * 3 + dx + 1);
            }
        }
    } else if (branch == 1) {
#pragma unroll
        for (int j = -5; j <= 5; ++j) {
            if (x + j >= 0 && x + j < W)
                dot(j, 14 + j);
        }
    } else {
#pragma unroll
        for (int j = -5; j <= 5; ++j) {
            if (y + j >= 0 && y + j < W)
                dot(j * W, 25 + j);
        }
    }
    const auto g = __half22float2(in[pixel * stride + c]);
    out[pixel * hidden + c] = __floats2half2_rn(mish(g.x) * value.x, mish(g.y) * value.y);
}

template <Epilogue Post>
__device__ void convolve_halo_dynamic_32(half *output, const half *input, const half *weight,
                                         const half *bias, int h, int w, int stride, const half *skip) {
    constexpr int channels = 32, tile_w = 32, tile_h = 2;
    constexpr int halo_w = tile_w + 2, halo_h = tile_h + 2;
    __shared__ uint4 halo[halo_h][2][halo_w][2];
    const int tiles_x = (w + tile_w - 1) / tile_w;
    const int tiles_y = (h + tile_h - 1) / tile_h;
    const int tile = blockIdx.x;
    const int tx = tile % tiles_x, ty = (tile / tiles_x) % tiles_y;
    const int image = tile / (tiles_x * tiles_y);
    const int base_x = tx * tile_w, base_y = ty * tile_h;
    const int t = threadIdx.x, lane = t % wave, warp = t / wave;
    const int p = lane % 16, k_start = pgrt_wmma::operand_start(lane);
    const int wx = warp % 2 * 16 + p, wy = warp / 2;
    for (int i = t; i < halo_w * halo_h * 4; i += 128) {
        const int c8 = i % 4, hx = i / 4 % halo_w, hy = i / (4 * halo_w);
        const int x = base_x + hx - 1, y = base_y + hy - 1;
        uint4 value{};
        if (x >= 0 && x < w && y >= 0 && y < h) {
            const long long pixel = (static_cast<long long>(image) * h + y) * w + x;
            value = *reinterpret_cast<const uint4 *>(input + pixel * stride + c8 * 8);
        }
        halo[hy][c8 / 2][hx][c8 % 2] = value;
    }
    __syncthreads();
    Float8 accum[2]{};
#pragma unroll
    for (int dy = 0; dy < 3; ++dy) {
#pragma unroll
        for (int dx = 0; dx < 3; ++dx) {
            const int tap = dy * 3 + dx;
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                const half *src = reinterpret_cast<const half *>(halo[wy + dy][part][wx + dx]);
                const Operand b = pgrt_wmma::load(src + k_start, 16 - k_start);
#pragma unroll
                for (int oi = 0; oi < 2; ++oi) {
                    const int oc = oi * 16 + p;
                    const half *wt = weight + (oc * 9 + tap) * channels + part * 16;
                    accum[oi] = pgrt_wmma::mma(pgrt_wmma::load(wt + k_start, 16 - k_start), b, accum[oi]);
                }
            }
        }
    }
    const int x = base_x + wx, y = base_y + wy;
    const bool valid = x < w && y < h;
    const int pixel = valid ? (image * h + y) * w + x : 0;
#pragma unroll
    for (int oi = 0; oi < 2; ++oi) {
        const int oc = oi * 16 + lane / 16 * 8;
        accum[oi] = pgrt_wmma::contiguous_rows(accum[oi], lane);
        if (valid)
            store_conv<Post>(output, bias, skip, pixel, channels, oc, accum[oi]);
    }
}

__device__ void concat_conv1x1_32_impl(half *output, const half *x0, const half *x1, const half *x2,
                                       const half *x3, const half *weight, const half *bias, int pixels) {
    const int lane = threadIdx.x % wave, warp = threadIdx.x / wave;
    const int p = lane % 16, k_start = pgrt_wmma::operand_start(lane);
    const int pixel = (blockIdx.x * 8 + warp) * 16 + p;
    const half *inputs[4] = {x0, x1, x2, x3};
    Float8 accum[2]{};
#pragma unroll
    for (int k16 = 0; k16 < 8; ++k16) {
        const int source = k16 >> 1, sub = k16 & 1;
        const Operand b =
            pixel < pixels
                ? pgrt_wmma::load(inputs[source] + static_cast<long long>(pixel) * 32 + sub * 16 + k_start,
                                  16 - k_start)
                : Operand{};
#pragma unroll
        for (int oi = 0; oi < 2; ++oi) {
            const int oc = oi * 16 + p;
            const Operand a = pgrt_wmma::load(weight + static_cast<long long>(oc) * 128 + k16 * 16 + k_start,
                                              16 - k_start);
            accum[oi] = pgrt_wmma::mma(a, b, accum[oi]);
        }
    }
    if (pixel >= pixels)
        return;
#pragma unroll
    for (int oi = 0; oi < 2; ++oi) {
        const int oc = oi * 16 + lane / 16 * 8;
        accum[oi] = pgrt_wmma::contiguous_rows(accum[oi], lane);
        store_conv<Epilogue::None>(output, bias, nullptr, pixel, 32, oc, accum[oi]);
    }
}

} // namespace

// Four waves share a weight panel while processing consecutive pixel tiles.
extern "C" __global__ void __launch_bounds__(128) conv1x1_512_2560_lds(half *out, const half *input, const half *weight,
                                                const half *bias, int pixels, int stride) {
    constexpr int cin = 512, cout = 2560, panel = 128, filters = 32, block_threads = 128;
    __shared__ uint4 stage[panel / 16][filters * 2];
    const int t = threadIdx.x, lane = t % 32, k_half = pgrt_wmma::operand_start(lane);
    const int pixel = blockIdx.x * 64 + t / 32 * 16 + lane % 16;
    const int base = blockIdx.y * filters;
    Float8 accum[2]{};
#pragma unroll 1
    for (int k = 0; k < cin; k += panel) {
        for (int i = t; i < filters * (panel / 16); i += block_threads) {
            const int oc = i % filters, part = i / filters;
            const auto *src = reinterpret_cast<const uint4 *>(weight + (base + oc) * cin + k + part * 16);
            pgrt_wmma::panel_store(stage[part], oc, 0, src[0]);
            pgrt_wmma::panel_store(stage[part], oc, 1, src[1]);
        }
        __syncthreads();
#pragma unroll
        for (int part = 0; part < panel / 16; ++part) {
            const int channel = k + part * 16 + k_half;
            const Operand b =
                pixel < pixels ? pgrt_wmma::load(input + pixel * stride + channel, 16 - k_half) : Operand{};
#pragma unroll
            for (int tile = 0; tile < 2; ++tile) {
                const Operand a =
                    pgrt_wmma::panel_load(stage[part], tile * 16 + lane % 16, k_half / 8);
                accum[tile] = pgrt_wmma::mma(a, b, accum[tile]);
            }
        }
        if (k + panel < cin)
            __syncthreads();
    }

    if (pixel >= pixels)
        return;
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        const int oc = base + tile * 16 + lane / 16 * 8;
        auto values = pgrt_wmma::contiguous_rows(accum[tile], lane);
        if (bias)
            values += __builtin_convertvector(pgrt_wmma::load_vector(bias + oc), Float8);
        store8(out + pixel * cout + oc, values);
    }
}

extern "C" __global__ void __launch_bounds__(128) mean_project_batch1(half *out, const float *partial, const half *weight,
                                               const half *bias, int pixels, int channels, int chunks) {
    // Replicate the small vector of half-rounded means to let multiple
    // workgroups project four output channels each.
    const int first = blockIdx.x * 4;
    mean_project_group<128>(out, partial, weight, bias, pixels, channels, chunks, 0, first, first + 4);
}

// Stable names for lookup through hipModuleGetFunction.
#define HALO_DYNAMIC(NAME, POST)                                                                          \
    extern "C" __global__ void __launch_bounds__(128) NAME(half *y, const half *x, const half *weights,      \
                                                            const half *bias, int h, int w, int stride, int,   \
                                                            int, int, const half *skip) {                      \
        convolve_halo_dynamic_32<Epilogue::POST>(y, x, weights, bias, h, w, stride, skip);                  \
    }
HALO_DYNAMIC(conv3x3_32_32_halo_dynamic, None)
HALO_DYNAMIC(conv3x3_32_32_halo_silu_dynamic, Silu)
HALO_DYNAMIC(conv3x3_32_32_halo_span_dynamic, Span)
#undef HALO_DYNAMIC

extern "C" __global__ void __launch_bounds__(256) concat_conv1x1_32(
    half *y, const half *x0, const half *x1, const half *x2, const half *x3, const half *weight,
    const half *bias, int pixels) {
    concat_conv1x1_32_impl(y, x0, x1, x2, x3, weight, bias, pixels);
}

#define CONV(NAME, FILTER, TILES, CIN, POST)                                                                 \
    extern "C" __global__ void __launch_bounds__(128) NAME(half *y, const half *x, const half *weights, const half *bias, int h,    \
                                    int w, int stride, int cin, int cout, int batch, const half *skip) {     \
        convolute_rdna<FILTER, TILES, CIN, Epilogue::POST>(y, x, weights, bias, h, w, stride, cin, cout,     \
                                                           batch, skip);                                     \
    }
CONV(conv1x1_16, 1, 1, 0, None)
CONV(conv1x1_32, 1, 2, 0, None)
extern "C" __global__ void __launch_bounds__(128) conv1x1_32_lds(half *y, const half *x, const half *weights, const half *bias,
                                          int h, int w, int stride, int cin, int cout, int batch,
                                          const half *) {
    convolute_pointwise_lds<2>(y, x, weights, bias, h, w, stride, cin, cout, batch);
}
// Keep the two input fragments in registers across all six output tiles.
CONV(conv1x1_32_96, 1, 6, 32, None)
CONV(conv3x3_16, 3, 1, 0, None)
CONV(conv3x3_32, 3, 2, 0, None)
CONV(conv3x3_32_32, 3, 2, 32, None)
CONV(conv3x3_32_32_silu, 3, 2, 32, Silu)
CONV(conv3x3_32_32_span, 3, 2, 32, Span)
#undef CONV

#define HALO(NAME, POST)                                                                                     \
    extern "C" __global__ void __launch_bounds__(128) NAME(half *y, const half *x, const half *weights, const half *bias, int, int, \
                                    int, int, int, int, const half *skip) {                                  \
        convolve_halo_128<Epilogue::POST>(y, x, weights, bias, skip);                                        \
    }
HALO(conv3x3_32_32_halo, None)
HALO(conv3x3_32_32_halo_silu, Silu)
HALO(conv3x3_32_32_halo_span, Span)
#undef HALO

#define INCEPTION(C, W)                                                                                      \
    extern "C" __global__ void __launch_bounds__(256) inception_bands##C(half2 *y, const half2 *x, const half2 *weights,            \
                                                  const half2 *bias, int pixels) {                           \
        inception_bands<C, W>(y, x, weights, bias, pixels);                                                  \
    }
INCEPTION(32, 128)
INCEPTION(64, 64)
INCEPTION(128, 32)
INCEPTION(256, 16)
#undef INCEPTION

template <int Square>
__device__ void depthwise_hip_spatial(half *out, const half *in, const half *weight, const half *bias,
                                      int stride, int total, int h = Square, int w = Square) {
    constexpr int channels = 1536, pairs = channels / 2;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total / 2)
        return;
    const int c2 = i % pairs, pixel = i / pairs;
    const int x = pixel % w, y = pixel / w % h;
    float2 v = __half22float2(reinterpret_cast<const half2 *>(bias)[c2]);
#pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
#pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            if (y + dy < 0 || y + dy >= h || x + dx < 0 || x + dx >= w)
                continue;
            const auto input = *reinterpret_cast<const half2 *>(
                in + (pixel + dy * w + dx) * stride + stride - channels + c2 * 2);
            const auto kernel = *reinterpret_cast<const half2 *>(
                weight + ((dy + 1) * 3 + dx + 1) * channels + c2 * 2);
            const float2 a = __half22float2(input), b = __half22float2(kernel);
            v.x = fmaf(a.x, b.x, v.x);
            v.y = fmaf(a.y, b.y, v.y);
        }
    }
    *reinterpret_cast<half2 *>(out + i * 2) = __floats2half2_rn(v.x, v.y);
}

extern "C" __global__ void __launch_bounds__(256) depthwise_hip(half *y, const half *x, const half *k, const half *b,
                                         int stride, int total) {
    depthwise_hip_spatial<8>(y, x, k, b, stride, total);
}
extern "C" __global__ void __launch_bounds__(256) depthwise_hip_dynamic(half *y, const half *x, const half *k, const half *b,
                                                 int stride, int h, int w, int total) {
    depthwise_hip_spatial<0>(y, x, k, b, stride, total, h, w);
}

extern "C" __global__ void __launch_bounds__(256) mean_partial_dynamic_hip(float *out, const half *in, int pixels,
                                                    int channels, int chunks) {
    __shared__ float2 partial[8][33];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int blocks = channels / 64;
    const int row = blockIdx.x / blocks;
    const int c2 = (blockIdx.x % blocks) * 32 + lane;
    const int image = row / chunks;
    const int start = row % chunks * 256;
    const half2 *pairs = reinterpret_cast<const half2 *>(in);
    const int row_pairs = channels / 2;
    float2 acc{0.f, 0.f};
    for (int p = start + warp; p < pixels && p < start + 256; p += 8) {
        const auto value = __half22float2(pairs[(image * pixels + p) * row_pairs + c2]);
        acc.x += value.x;
        acc.y += value.y;
    }
    partial[warp][lane] = acc;
    __syncthreads();
    if (!warp) {
        for (int i = 1; i < 8; ++i) {
            acc.x += partial[i][lane].x;
            acc.y += partial[i][lane].y;
        }
        reinterpret_cast<float2 *>(out)[row * row_pairs + c2] = acc;
    }
}

#include "../../tiling/kernels.hip"
#include "fp32.hip"
