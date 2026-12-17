// GateRV3 HIP variant without matrix-core instructions, for gfx10 and similar targets.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

__device__ half2 __hmax2(half2 a, half2 b) {
    return __halves2half2(__hmax(a.x, b.x), __hmax(a.y, b.y));
}
#define __shfl_xor_sync(mask, value, delta) __shfl_xor(value, delta, 32)
#define PGRT_NO_MATMUL
#include "../../../../pemulih-gambar-cuda/cuda/kernels/gaterv3/kernels.cu"
#undef PGRT_NO_MATMUL
#undef __shfl_xor_sync
#include "../../common/non_matmul.hpp"

namespace {

constexpr int threads = 256;

template <int C, int W>
__device__ void inception_bands(half2 *out, const half2 *in, const half2 *weight, const half2 *bias,
                                int pixels) {
    constexpr int hidden = C * 3 / 4, stride = C * 3 / 2, band = C / 16;
    constexpr int identity = hidden - 3 * band;
    const int identity_blocks = (pixels * identity + threads - 1) / threads;
    const int band_blocks = (pixels * band + threads - 1) / threads;
    const int group = blockIdx.x;
    const int tid = threadIdx.x;
    if (group < identity_blocks) {
        const int i = group * threads + tid;
        if (i >= pixels * identity)
            return;
        const int pixel = i / identity, c = i % identity;
        const float2 g = __half22float2(in[pixel * stride + c]);
        const float2 v = __half22float2(in[pixel * stride + hidden + c]);
        out[pixel * hidden + c] = __floats2half2_rn(mish(g.x) * v.x, mish(g.y) * v.y);
        return;
    }

    if constexpr (C == 32) {
        constexpr int tile = 16, halo = 5, extent = tile + 2 * halo;
        constexpr int channels = 3 * band;
        constexpr int shared_stride = channels + 1;
        __shared__ __align__(16) half2 v_tile[extent][extent][shared_stride];
        __shared__ __align__(16) half2 g_tile[tile][tile][shared_stride];
        __shared__ __align__(16) half2 w_shared[31][band];
        __shared__ __align__(16) half2 b_shared[3][band];
        if (tid < 31 * band)
            w_shared[tid / band][tid % band] = weight[tid];
        if (tid < 3 * band)
            b_shared[tid / band][tid % band] = bias[tid];
        constexpr int tiles_per_row = W / tile;
        constexpr int tiles_per_image = tiles_per_row * tiles_per_row;
        const int block = group - identity_blocks;
        const int image = block / tiles_per_image;
        const int within = block - image * tiles_per_image;
        const int ty = within / tiles_per_row, tx = within % tiles_per_row;
        const int base_x = tx * tile, base_y = ty * tile;
        const int image_base = image * W * W;

        constexpr int v_total = extent * extent * channels;
        for (int i = tid; i < v_total; i += threads) {
            const int pixel_index = i / channels, ch = i % channels;
            const int ly = pixel_index / extent, lx = pixel_index % extent;
            const int gy = base_y + ly - halo, gx = base_x + lx - halo;
            half2 value = __floats2half2_rn(0.0f, 0.0f);
            if (gy >= 0 && gy < W && gx >= 0 && gx < W) {
                const int pixel = image_base + gy * W + gx;
                value = in[pixel * stride + hidden + identity + ch];
            }
            v_tile[ly][lx][ch] = value;
        }
        constexpr int g_total = tile * tile * channels;
        for (int i = tid; i < g_total; i += threads) {
            const int pixel_index = i / channels, ch = i % channels;
            const int ly = pixel_index / tile, lx = pixel_index % tile;
            const int pixel = image_base + (base_y + ly) * W + base_x + lx;
            g_tile[ly][lx][ch] = in[pixel * stride + identity + ch];
        }
        __syncthreads();

        constexpr int total = tile * tile;
        for (int pixel_index = tid; pixel_index < total; pixel_index += threads) {
            const int ly = pixel_index / tile, lx = pixel_index % tile;
            const int pixel = image_base + (base_y + ly) * W + base_x + lx;
            const int x = base_x + lx, y = base_y + ly;
            for (int branch = 0; branch < 3; ++branch) {
                for (int bc = 0; bc < band; ++bc) {
                    const int ch = branch * band + bc;
                    float2 value = __half22float2(b_shared[branch][bc]);
                    const auto dot = [&](int sy, int sx, int tap) {
                        const half2 av = v_tile[ly + halo + sy][lx + halo + sx][ch];
                        const half2 bv = w_shared[tap][bc];
                        const float2 a = __half22float2(av), b = __half22float2(bv);
                        value.x = fmaf(a.x, b.x, value.x);
                        value.y = fmaf(a.y, b.y, value.y);
                    };
                    if (branch == 0) {
#pragma unroll
                        for (int dy = -1; dy <= 1; ++dy)
#pragma unroll
                            for (int dx = -1; dx <= 1; ++dx)
                                if (x + dx >= 0 && x + dx < W && y + dy >= 0 && y + dy < W)
                                    dot(dy, dx, (dy + 1) * 3 + dx + 1);
                    } else if (branch == 1) {
#pragma unroll
                        for (int j = -5; j <= 5; ++j)
                            if (x + j >= 0 && x + j < W)
                                dot(0, j, 14 + j);
                    } else {
#pragma unroll
                        for (int j = -5; j <= 5; ++j)
                            if (y + j >= 0 && y + j < W)
                                dot(j, 0, 25 + j);
                    }
                    const float2 g = __half22float2(g_tile[ly][lx][ch]);
                    out[pixel * hidden + identity + ch] =
                        __floats2half2_rn(mish(g.x) * value.x, mish(g.y) * value.y);
                }
            }
        }
        return;
    }

    const int branch = (group - identity_blocks) / band_blocks;
    const int i = (group - identity_blocks) % band_blocks * threads + tid;
    if (i >= pixels * band)
        return;
    const int pixel = i / band, bc = i % band;
    const int c = identity + branch * band + bc;
    const int x = pixel % W, y = pixel / W % W;
    float2 value = __half22float2(bias[branch * band + bc]);
    const auto dot = [&](int offset, int tap) {
        const float2 a = __half22float2(in[(pixel + offset) * stride + hidden + c]);
        const float2 b = __half22float2(weight[tap * band + bc]);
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
    const float2 g = __half22float2(in[pixel * stride + c]);
    out[pixel * hidden + c] = __floats2half2_rn(mish(g.x) * value.x, mish(g.y) * value.y);
}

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

} // namespace

// Scalar attention for the fixed 64-token 16-head latent grid.
extern "C" __global__ void attention(half *out, const half *in) {
    __shared__ __align__(32) half q[64 * 32], k[64 * 32], v[64 * 32], p[64 * 64];
    __shared__ __align__(32) float scores[64 * 64];
    const int head = blockIdx.x % 16, n = blockIdx.x / 16;
    const int t = threadIdx.x, warp = t / 32;
    for (int i = t; i < 64 * 32; i += threads) {
        const int index = (n * 64 + i / 32) * 1536 + head * 32 + i % 32;
        q[i] = in[index];
        k[i] = in[index + 512];
        v[i] = in[index + 1024];
    }
    __syncthreads();
    for (int i = t; i < 64 * 64; i += threads) {
        const int query = i / 64, key = i % 64;
        float sum = 0.0f;
        for (int c = 0; c < 32; ++c)
            sum = fmaf(__half2float(q[query * 32 + c]), __half2float(k[key * 32 + c]), sum);
        scores[i] = sum;
    }
    __syncthreads();
    const int lane = t % 32;
    for (int query = warp; query < 64; query += threads / 32)
        attention_softmax(p, scores, query, lane);
    __syncthreads();
    for (int i = t; i < 64 * 32; i += threads) {
        const int query = i / 32, channel = i % 32;
        float sum = 0.0f;
        for (int key = 0; key < 64; ++key)
            sum = fmaf(__half2float(p[query * 64 + key]), __half2float(v[key * 32 + channel]), sum);
        out[(n * 64 + query) * 512 + head * 32 + channel] = __float2half_rn(sum);
    }
}

extern "C" __global__ void conv1x1_512_2560_lds(half *y, const half *x, const half *weights,
                                                const half *bias, int sites, int stride) {
    pgrt_non_matmul::convolute<1, pgrt_non_matmul::Epilogue::None, 256>(
        y, x, weights, bias, 1, 1, stride, 512, 2560, sites, nullptr);
}

extern "C" __global__ void mean_project_batch1(half *out, const float *partial, const half *weight,
                                               const half *bias, int pixels, int channels, int chunks) {
    const int first = blockIdx.x * 4;
    mean_project_group<128>(out, partial, weight, bias, pixels, channels, chunks, 0, first, first + 4);
}

extern "C" __global__ void __launch_bounds__(128) mean_project_split_hip(
    half *out, const float *partial, const half *weight, const half *bias,
    int pixels, int channels, int chunks) {
    const int groups = (channels + 3) / 4;
    const int image = blockIdx.x / groups;
    const int first = (blockIdx.x % groups) * 4;
    const int end = first + 4 < channels ? first + 4 : channels;
    mean_project_group<128>(out, partial, weight, bias, pixels, channels, chunks, image, first, end);
}

extern "C" __global__ void __launch_bounds__(128) mean_project_split8_hip(
    half *out, const float *partial, const half *weight, const half *bias,
    int pixels, int channels, int chunks) {
    const int groups = (channels + 7) / 8;
    const int image = blockIdx.x / groups;
    const int first = (blockIdx.x % groups) * 8;
    const int end = first + 8 < channels ? first + 8 : channels;
    mean_project_group<128>(out, partial, weight, bias, pixels, channels, chunks, image, first, end);
}

extern "C" __global__ void depthwise_hip(half *y, const half *x, const half *k, const half *b,
                                         int stride, int total) {
    depthwise_hip_spatial<8>(y, x, k, b, stride, total);
}

extern "C" __global__ void depthwise_hip_dynamic(half *y, const half *x, const half *k, const half *b,
                                                 int stride, int h, int w, int total) {
    depthwise_hip_spatial<0>(y, x, k, b, stride, total, h, w);
}

extern "C" __global__ void mean_partial_dynamic_hip(float *out, const half *in, int pixels,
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

#define GFX10_CONV_N(NAME, FILTER, POST, TN)                                                             \
    extern "C" __global__ void NAME(half *y, const half *x, const half *weights, const half *bias, int h, \
                                    int w, int stride, int cin, int cout, int batch, const half *skip) { \
        pgrt_non_matmul::convolute<FILTER, pgrt_non_matmul::Epilogue::POST, 256, 4, TN>(                  \
            y, x, weights, bias, h, w, stride, cin, cout, batch, skip);                                  \
    }
#define GFX10_CONV(NAME, FILTER, POST) GFX10_CONV_N(NAME, FILTER, POST, 4)
GFX10_CONV_N(conv1x1_16, 1, None, 1)
GFX10_CONV(conv1x1_32, 1, None)
GFX10_CONV(conv1x1_32_lds, 1, None)
GFX10_CONV(conv1x1_32_96, 1, None)
GFX10_CONV_N(conv3x3_16, 3, None, 1)
GFX10_CONV(conv3x3_32, 3, None)
GFX10_CONV(conv3x3_32_32, 3, None)
GFX10_CONV(conv3x3_32_32_silu, 3, Silu)
GFX10_CONV(conv3x3_32_32_span, 3, Span)
GFX10_CONV(conv3x3_32_32_halo, 3, None)
GFX10_CONV(conv3x3_32_32_halo_silu, 3, Silu)
GFX10_CONV(conv3x3_32_32_halo_span, 3, Span)
#undef GFX10_CONV
#undef GFX10_CONV_N

#define GFX10_WINOGRAD(NAME, POST)                                                                       \
    extern "C" __global__ void NAME(half *y, const half *x, const half *weights, const half *bias, int h, \
                                    int w, int stride, int, int cout, int batch, const half *skip) {    \
        pgrt_non_matmul::winograd32<32, pgrt_non_matmul::Epilogue::POST>(y, x, weights, bias, h, w, stride, \
                                                                         cout, batch, skip);            \
    }
GFX10_WINOGRAD(winograd32, None)
GFX10_WINOGRAD(winograd32_silu, Silu)
GFX10_WINOGRAD(winograd32_span, Span)
#undef GFX10_WINOGRAD

#define INCEPTION(C, W)                                                                                  \
    extern "C" __global__ void inception_bands##C(half2 *y, const half2 *x, const half2 *weights,        \
                                                  const half2 *bias, int pixels) {                       \
        inception_bands<C, W>(y, x, weights, bias, pixels);                                              \
    }
INCEPTION(32, 128)
INCEPTION(64, 64)
INCEPTION(128, 32)
INCEPTION(256, 16)
#undef INCEPTION

#include "fp32.hip"
