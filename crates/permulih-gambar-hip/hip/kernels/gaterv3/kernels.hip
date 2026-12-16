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

template <int Filter, int OutTiles, int StaticCin = 0, Epilogue Post = Epilogue::None>
__device__ void convolute_rdna(half *output, const half *input, const half *weight, const half *bias, int h,
                               int w, int stride, int channels, int cout, int batch, const half *skip) {
    constexpr int taps = Filter * Filter;
    const int lane = threadIdx.x % wave;
    const int tile = (blockIdx.x * blockDim.x + threadIdx.x) / wave;
    const int p = lane % 16;
    const int k_start = pgrt_wmma::operand_start(lane);
    const int k_stride = StaticCin ? StaticCin : channels;
    int pixel;
    int x = 0;
    int row = 0;
    int tile_x = 0;
    if constexpr (Filter == 1) {
        pixel = tile * 16 + p;
        if (tile * 16 >= batch * h * w)
            return;
    } else {
        const int tiles_per_row = (w + 15) / 16;
        tile_x = tile % tiles_per_row * 16;
        row = tile / tiles_per_row;
        if (row >= batch * h)
            return;
        x = tile_x + p;
        pixel = row * w + x;
    }

    const int cout_base = blockIdx.y * (OutTiles * 16);
    Float8 accum[OutTiles]{};
#pragma unroll
    for (int dy = 0; dy < Filter; ++dy) {
        if constexpr (Filter == 3) {
            const int y = row % h + dy - 1;
            if (y < 0 || y >= h)
                continue;
        }
#pragma unroll
        for (int dx = 0; dx < Filter; ++dx) {
            const int tap = dy * Filter + dx;
            const int source = Filter == 1 ? pixel : pixel + (dy - 1) * w + dx - 1;
            const bool valid = Filter == 1 ? pixel < batch * h * w : x + dx - 1 >= 0 && x + dx - 1 < w;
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
    if (Filter == 1 ? pixel >= batch * h * w : x >= w)
        return;
#pragma unroll
    for (int oi = 0; oi < OutTiles; ++oi) {
        const int oc = cout_base + oi * 16 + lane / 16 * 8;
        // A is the filter matrix, so rows of the result are output channels.
        // Interleave them on RDNA3 before masking a partial output tile.
        accum[oi] = pgrt_wmma::contiguous_rows(accum[oi], lane);
        if (oc >= cout)
            continue;
        if (bias)
            accum[oi] += __builtin_convertvector(pgrt_wmma::load_vector(bias + oc), Float8);
        if constexpr (Post == Epilogue::Silu) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float value = accum[oi][j];
                accum[oi][j] = value * sigmoid(value);
            }
        } else if constexpr (Post == Epilogue::Span) {
            const Float8 residual =
                __builtin_convertvector(pgrt_wmma::load_vector(skip + pixel * cout + oc), Float8);
            const Half8 rounded = __builtin_convertvector(accum[oi], Half8);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float value = rounded[j];
                accum[oi][j] = (value + residual[j]) * (sigmoid(value) - 0.5f);
            }
        }
        store8(output + pixel * cout + oc, accum[oi]);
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

} // namespace

// Four waves share a weight panel while processing consecutive pixel tiles.
extern "C" __global__ void conv1x1_512_2560_lds(half *out, const half *input, const half *weight,
                                                const half *bias, int pixels, int stride) {
    constexpr int cin = 512, cout = 2560, panel = 128, filters = 32, block_threads = 128;
    __shared__ uint4 stage[panel / 16][filters][2];
    const int t = threadIdx.x, lane = t % 32, k_half = pgrt_wmma::operand_start(lane);
    const int pixel = blockIdx.x * 64 + t / 32 * 16 + lane % 16;
    const int base = blockIdx.y * filters;
    Float8 accum[2]{};
#pragma unroll 1
    for (int k = 0; k < cin; k += panel) {
        for (int i = t; i < filters * (panel / 16); i += block_threads) {
            const int oc = i % filters, part = i / filters;
            const auto *src = reinterpret_cast<const uint4 *>(weight + (base + oc) * cin + k + part * 16);
            stage[part][oc][0] = src[0];
            stage[part][oc][1] = src[1];
        }
        __syncthreads();
#pragma unroll
        for (int part = 0; part < panel / 16; ++part) {
            const int channel = k + part * 16 + k_half;
            const Operand b =
                pixel < pixels ? pgrt_wmma::load(input + pixel * stride + channel, 16 - k_half) : Operand{};
#pragma unroll
            for (int tile = 0; tile < 2; ++tile) {
                const auto *src = reinterpret_cast<const half *>(stage[part][tile * 16 + lane % 16]);
                accum[tile] = pgrt_wmma::mma(pgrt_wmma::load(src + k_half, 16 - k_half), b, accum[tile]);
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

extern "C" __global__ void mean_project_batch1(half *out, const float *partial, const half *weight,
                                               const half *bias, int pixels, int channels, int chunks) {
    // Replicate the small vector of half-rounded means to let multiple
    // workgroups project four output channels each.
    const int first = blockIdx.x * 4;
    mean_project_group<128>(out, partial, weight, bias, pixels, channels, chunks, 0, first, first + 4);
}

// Stable names for lookup through hipModuleGetFunction.
#define CONV(NAME, FILTER, TILES, CIN, POST)                                                                 \
    extern "C" __global__ void NAME(half *y, const half *x, const half *weights, const half *bias, int h,    \
                                    int w, int stride, int cin, int cout, int batch, const half *skip) {     \
        convolute_rdna<FILTER, TILES, CIN, Epilogue::POST>(y, x, weights, bias, h, w, stride, cin, cout,     \
                                                           batch, skip);                                     \
    }
CONV(conv1x1_16, 1, 1, 0, None)
CONV(conv1x1_32, 1, 2, 0, None)
// Keep the two input fragments in registers across all six output tiles.
CONV(conv1x1_32_96, 1, 6, 32, None)
CONV(conv3x3_16, 3, 1, 0, None)
CONV(conv3x3_32, 3, 2, 0, None)
CONV(conv3x3_32_32, 3, 2, 32, None)
CONV(conv3x3_32_32_silu, 3, 2, 32, Silu)
CONV(conv3x3_32_32_span, 3, 2, 32, Span)
#undef CONV

#define INCEPTION(C, W)                                                                                      \
    extern "C" __global__ void inception_bands##C(half2 *y, const half2 *x, const half2 *weights,            \
                                                  const half2 *bias, int pixels) {                           \
        inception_bands<C, W>(y, x, weights, bias, pixels);                                                  \
    }
INCEPTION(32, 128)
INCEPTION(64, 64)
INCEPTION(128, 32)
INCEPTION(256, 16)
#undef INCEPTION
