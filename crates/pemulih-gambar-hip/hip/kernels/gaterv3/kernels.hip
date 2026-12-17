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

enum class Epilogue { None, Silu, Span, GlobalSkip, Gate };

template <Epilogue Post>
__device__ void store_conv(half *output, const half *bias, const half *skip, int pixel, int cout, int oc,
                           Float8 values, const half *extra = nullptr, int extra_stride = 0) {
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
    } else if constexpr (Post == Epilogue::GlobalSkip) {
        const Half8 rounded = __builtin_convertvector(values, Half8);
        Float8 g{}, s{};
        if (skip) {
            g = __builtin_convertvector(pgrt_wmma::load_vector(extra + oc), Float8);
            s = __builtin_convertvector(pgrt_wmma::load_vector(skip + size_t(pixel) * cout + oc), Float8);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float m = mish(float(rounded[j]));
            values[j] = skip ? fmaf(m, g[j], s[j]) : m;
        }
    } else if constexpr (Post == Epilogue::Gate) {
        const Half8 rounded = __builtin_convertvector(values, Half8);
        const Float8 g = __builtin_convertvector(
            pgrt_wmma::load_vector(extra + size_t(pixel) * extra_stride + 256 + oc), Float8);
        Float8 gated;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            gated[j] = mish(g[j]) * float(rounded[j]);
        store8(output + size_t(pixel) * 768 + 256 + oc, gated);
        if (oc < 256) {
            const Float8 g0 = __builtin_convertvector(
                pgrt_wmma::load_vector(extra + size_t(pixel) * extra_stride + oc), Float8);
            const Float8 v0 = __builtin_convertvector(
                pgrt_wmma::load_vector(extra + size_t(pixel) * extra_stride + 768 + oc), Float8);
            Float8 out0;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                out0[j] = mish(g0[j]) * v0[j];
            store8(output + size_t(pixel) * 768 + oc, out0);
        }
        return;
    }
    store8(output + size_t(pixel) * cout + oc, values);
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
template <int OutTiles, Epilogue Post = Epilogue::None>
__device__ void convolute_pointwise_lds(half *output, const half *input, const half *weight,
                                        const half *bias, int h, int w, int stride, int channels, int cout,
                                        int batch, const half *skip = nullptr, const half *extra = nullptr,
                                        int extra_stride = 0) {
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
        store_conv<Post>(output, bias, skip, pixel, cout, oc,
                         pgrt_wmma::contiguous_rows(accum[oi], lane), extra, extra_stride);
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

template <int C, int W, int TileH, int TileW>
__device__ void inception_bands_tiled(half2 *out, const half2 *in, const half2 *weight, const half2 *bias,
                                      int) {
    constexpr int hidden = C * 3 / 4, stride = C * 3 / 2, band = C / 16;
    constexpr int spatial_ch = 3 * band;
    constexpr int identity = hidden - spatial_ch;
    constexpr int halo = 5;
    constexpr int ext_h = TileH + 2 * halo;
    constexpr int ext_w = TileW + 2 * halo;
    constexpr int v_pad = spatial_ch | 1;
    union Shared {
        half2 v_tile[ext_h][ext_w][v_pad];
        float2 s_out[TileH][TileW][spatial_ch];
    };
    __shared__ __align__(16) Shared smem;
    __shared__ __align__(16) half2 w_shared[31][band];
    __shared__ __align__(16) half2 b_shared[3][band];

    const int tid = threadIdx.x;
    if (tid < 31 * band)
        w_shared[tid / band][tid % band] = weight[tid];
    if (tid < 3 * band)
        b_shared[tid / band][tid % band] = bias[tid];

    constexpr int tiles_x = W / TileW;
    constexpr int tiles_y = W / TileH;
    constexpr int tiles_img = tiles_x * tiles_y;
    const int image = blockIdx.x / tiles_img;
    const int rem = blockIdx.x % tiles_img;
    const int ty = rem / tiles_x;
    const int tx = rem % tiles_x;
    const int base_x = tx * TileW;
    const int base_y = ty * TileH;
    const int image_base = image * W * W;

    constexpr int v_total = ext_h * ext_w * spatial_ch;
    for (int i = tid; i < v_total; i += threads) {
        const int ch = i % spatial_ch;
        const int pix = i / spatial_ch;
        const int ly = pix / ext_w;
        const int lx = pix % ext_w;
        const int gy = base_y + ly - halo;
        const int gx = base_x + lx - halo;
        half2 val = __floats2half2_rn(0.0f, 0.0f);
        if (gy >= 0 && gy < W && gx >= 0 && gx < W)
            val = in[(image_base + gy * W + gx) * stride + hidden + identity + ch];
        smem.v_tile[ly][lx][ch] = val;
    }
    __syncthreads();

    constexpr int tile_pixels = TileH * TileW;
    constexpr int parts = tile_pixels == threads ? 1 : 2;
    constexpr int ch_per_part = spatial_ch / parts;
    const int part = parts == 1 ? 0 : (tid / tile_pixels);
    const int pix_local = parts == 1 ? tid : (tid % tile_pixels);
    const int ly = pix_local / TileW;
    const int lx = pix_local % TileW;
    const int x = base_x + lx;
    const int y = base_y + ly;
    const int ch_start = part * ch_per_part;

    float2 vals[ch_per_part];
    for (int k = 0; k < ch_per_part; ++k) {
        const int ch = ch_start + k;
        const int branch = ch / band;
        const int bc = ch % band;
        float2 value = __half22float2(b_shared[branch][bc]);
        const auto dot = [&](int sy, int sx, int tap) {
            const float2 a = __half22float2(smem.v_tile[ly + halo + sy][lx + halo + sx][ch]);
            const float2 b = __half22float2(w_shared[tap][bc]);
            value.x = fmaf(a.x, b.x, value.x);
            value.y = fmaf(a.y, b.y, value.y);
        };
        if (branch == 0) {
#pragma unroll
            for (int dy = -1; dy <= 1; ++dy) {
#pragma unroll
                for (int dx = -1; dx <= 1; ++dx) {
                    if (x + dx >= 0 && x + dx < W && y + dy >= 0 && y + dy < W)
                        dot(dy, dx, (dy + 1) * 3 + dx + 1);
                }
            }
        } else if (branch == 1) {
#pragma unroll
            for (int j = -5; j <= 5; ++j) {
                if (x + j >= 0 && x + j < W)
                    dot(0, j, 14 + j);
            }
        } else {
#pragma unroll
            for (int j = -5; j <= 5; ++j) {
                if (y + j >= 0 && y + j < W)
                    dot(j, 0, 25 + j);
            }
        }
        vals[k] = value;
    }
    __syncthreads();

    for (int k = 0; k < ch_per_part; ++k)
        smem.s_out[ly][lx][ch_start + k] = vals[k];
    __syncthreads();

    constexpr int out_total = tile_pixels * hidden;
    for (int i = tid; i < out_total; i += threads) {
        const int c = i % hidden;
        const int pix = i / hidden;
        const int oy = pix / TileW;
        const int ox = pix % TileW;
        const int pixel = image_base + (base_y + oy) * W + base_x + ox;
        const float2 g = __half22float2(in[pixel * stride + c]);
        const float2 v = c < identity ? __half22float2(in[pixel * stride + hidden + c])
                                      : smem.s_out[oy][ox][c - identity];
        out[pixel * hidden + c] = __floats2half2_rn(mish(g.x) * v.x, mish(g.y) * v.y);
    }
}

template <int C, int W>
__device__ void inception_bands(half2 *out, const half2 *in, const half2 *weight, const half2 *bias,
                                int pixels) {
    if constexpr (C == 32) {
        inception_bands_tiled<32, 128, 16, 16>(out, in, weight, bias, pixels);
        return;
    } else if constexpr (C == 64) {
        inception_bands_tiled<64, 64, 8, 16>(out, in, weight, bias, pixels);
        return;
    }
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

// 2D-tiled 1x1 pointwise GEMM with double-buffered A (weight) and B (input) panels in LDS.
template <int WaveM, int WaveN, int TileM, int TileN, Epilogue Post = Epilogue::None>
__device__ void conv1x1_gemm_lds(half *output, const half *input, const half *weight, const half *bias,
                                 int sites, int stride, int cin, int cout, const half *skip = nullptr,
                                 const half *extra = nullptr, int extra_stride = 0) {
    constexpr int BK = 32;
    constexpr int BM = WaveM * TileM * 16;
    constexpr int BN = WaveN * TileN * 16;
    constexpr int block_threads = WaveM * WaveN * wave;
    constexpr int a_items = BN * (BK / 8);
    constexpr int b_items = BM * (BK / 8);
    constexpr int a_per_thread = (a_items + block_threads - 1) / block_threads;
    constexpr int b_per_thread = (b_items + block_threads - 1) / block_threads;

    __shared__ uint4 stage_a[2][BK / 16][BN * 2];
    __shared__ uint4 stage_b[2][BK / 16][BM * 2];

    const int t = threadIdx.x;
    const int lane = t % wave;
    const int warp = t / wave;
    const int p = lane % 16;
    const int k_half = pgrt_wmma::operand_start(lane);
    const int k_chunk = k_half / 8;
    const int warp_m = warp % WaveM;
    const int warp_n = warp / WaveM;
    const int m_block = blockIdx.x * BM;
    const int n_block = blockIdx.y * BN;
    const int m_warp = warp_m * (TileM * 16);
    const int n_warp = warp_n * (TileN * 16);

    auto load_a_regs = [&](uint4 (&regs)[a_per_thread], int k) {
#pragma unroll
        for (int s = 0; s < a_per_thread; ++s) {
            const int idx = t + s * block_threads;
            uint4 val{};
            if (idx < a_items) {
                const int chunk = idx & 1;
                const int part = (idx >> 1) & 1;
                const int oc_local = idx >> 2;
                const int oc = n_block + oc_local;
                const int gk = k + part * 16;
                if (oc < cout && gk < cin)
                    val = *reinterpret_cast<const uint4 *>(weight + size_t(oc) * cin + gk + chunk * 8);
            }
            regs[s] = val;
        }
    };
    auto store_a_lds = [&](int buf, const uint4 (&regs)[a_per_thread]) {
#pragma unroll
        for (int s = 0; s < a_per_thread; ++s) {
            const int idx = t + s * block_threads;
            if (idx < a_items) {
                const int chunk = idx & 1;
                const int part = (idx >> 1) & 1;
                const int oc_local = idx >> 2;
                pgrt_wmma::panel_store(stage_a[buf][part], oc_local, chunk, regs[s]);
            }
        }
    };
    auto load_b_regs = [&](uint4 (&regs)[b_per_thread], int k) {
#pragma unroll
        for (int s = 0; s < b_per_thread; ++s) {
            const int idx = t + s * block_threads;
            uint4 val{};
            if (idx < b_items) {
                const int chunk = idx & 1;
                const int part = (idx >> 1) & 1;
                const int m_local = idx >> 2;
                const int mg = m_block + m_local;
                const int gk = k + part * 16;
                if (mg < sites && gk < cin)
                    val = *reinterpret_cast<const uint4 *>(input + size_t(mg) * stride + gk + chunk * 8);
            }
            regs[s] = val;
        }
    };
    auto store_b_lds = [&](int buf, const uint4 (&regs)[b_per_thread]) {
#pragma unroll
        for (int s = 0; s < b_per_thread; ++s) {
            const int idx = t + s * block_threads;
            if (idx < b_items) {
                const int chunk = idx & 1;
                const int part = (idx >> 1) & 1;
                const int m_local = idx >> 2;
                pgrt_wmma::panel_store(stage_b[buf][part], m_local, chunk, regs[s]);
            }
        }
    };

    uint4 a_next[a_per_thread];
    uint4 b_next[b_per_thread];
    load_a_regs(a_next, 0);
    load_b_regs(b_next, 0);
    store_a_lds(0, a_next);
    store_b_lds(0, b_next);
    __syncthreads();

    Float8 accum[TileM][TileN]{};
    int cur = 0;
#pragma unroll 1
    for (int k = 0; k < cin; k += BK) {
        const bool has_next = (k + BK) < cin;
        if (has_next) {
            load_a_regs(a_next, k + BK);
            load_b_regs(b_next, k + BK);
        }
        const int parts = min(BK, cin - k) / 16;
#if defined(__GFX11__)
#pragma unroll 1
#else
#pragma unroll
#endif
        for (int part = 0; part < 2; ++part) {
            if (part >= parts)
                break;
            Operand b_frag[TileM];
#pragma unroll
            for (int mi = 0; mi < TileM; ++mi)
                b_frag[mi] = pgrt_wmma::panel_load(stage_b[cur][part], m_warp + mi * 16 + p, k_chunk);
#pragma unroll
            for (int ni = 0; ni < TileN; ++ni) {
                const Operand a_frag = pgrt_wmma::panel_load(stage_a[cur][part], n_warp + ni * 16 + p, k_chunk);
#pragma unroll
                for (int mi = 0; mi < TileM; ++mi)
                    accum[mi][ni] = pgrt_wmma::mma(a_frag, b_frag[mi], accum[mi][ni]);
            }
        }
        if (has_next) {
            store_a_lds(cur ^ 1, a_next);
            store_b_lds(cur ^ 1, b_next);
            __syncthreads();
            cur ^= 1;
        }
    }

#pragma unroll
    for (int mi = 0; mi < TileM; ++mi) {
        const int pixel = m_block + m_warp + mi * 16 + p;
#pragma unroll
        for (int ni = 0; ni < TileN; ++ni) {
            const int oc = n_block + n_warp + ni * 16 + lane / 16 * 8;
            const Float8 vals = pgrt_wmma::contiguous_rows(accum[mi][ni], lane);
            if (pixel < sites && oc < cout)
                store_conv<Post>(output, bias, skip, pixel, cout, oc, vals, extra, extra_stride);
        }
    }
}

__device__ void concat_conv1x1_32_impl(half *output, const half *x0, const half *x1, const half *x2,
                                       const half *x3, const half *weight, const half *bias, int pixels) {
    __shared__ uint4 stage_w[8][32 * 2];
    const int t = threadIdx.x;
    for (int i = t; i < 8 * 32 * 2; i += 256) {
        const int chunk = i & 1;
        const int k16 = (i >> 1) & 7;
        const int oc = i >> 4;
        const uint4 val = *reinterpret_cast<const uint4 *>(weight + size_t(oc) * 128 + k16 * 16 + chunk * 8);
        pgrt_wmma::panel_store(stage_w[k16], oc, chunk, val);
    }
    __syncthreads();

    const int lane = t % wave, warp = t / wave;
    const int p = lane % 16, k_start = pgrt_wmma::operand_start(lane);
    const int k_chunk = k_start / 8;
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
            const Operand a = pgrt_wmma::panel_load(stage_w[k16], oi * 16 + p, k_chunk);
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

// 8x8 spatial halo-tiled 3x3 convolution with double-buffered weight panels in LDS.
template <int WaveN>
__device__ void conv3x3_halo8x8_lds(half *output, const half *input, const half *weight, const half *bias,
                                    int h, int w, int stride, int cin, int cout, int batch) {
    constexpr int WaveM = 2;
    constexpr int TileM = 2, TileN = 2;
    constexpr int BN = WaveN * TileN * 16;
    constexpr int block_threads = WaveM * WaveN * wave;
    constexpr int halo_w = 10, halo_pixels = 100;
    constexpr int w_per_thread = (BN * 4) / block_threads;

    __shared__ uint4 in_halo[2][halo_pixels * 2];
    __shared__ uint4 w_stage[2][2][BN * 2];

    const int t = threadIdx.x;
    const int lane = t % wave;
    const int warp = t / wave;
    const int p = lane % 16;
    const int k_half = pgrt_wmma::operand_start(lane);
    const int k_chunk = k_half / 8;

    const int tiles_x = (w + 7) / 8;
    const int tiles_y = (h + 7) / 8;
    const int tiles_img = tiles_x * tiles_y;
    const int image = blockIdx.x / tiles_img;
    const int rem = blockIdx.x % tiles_img;
    const int ty = rem / tiles_x;
    const int tx = rem % tiles_x;
    const int base_x = tx * 8;
    const int base_y = ty * 8;
    const int n_block = blockIdx.y * BN;

    const int warp_m = warp % WaveM;
    const int warp_n = warp / WaveM;
    const int m_warp = warp_m * (TileM * 16);
    const int n_warp = warp_n * (TileN * 16);

    const int m0 = m_warp + p;
    const int m1 = m_warp + 16 + p;
    const int ly0 = m0 >> 3, lx0 = m0 & 7;
    const int ly1 = m1 >> 3, lx1 = m1 & 7;

    auto load_w_regs = [&](uint4 (&regs)[w_per_thread], int k_base, int tap) {
#pragma unroll
        for (int s = 0; s < w_per_thread; ++s) {
            const int idx = t + s * block_threads;
            const int chunk = idx & 1;
            const int part = (idx >> 1) & 1;
            const int oc_local = idx >> 2;
            const int oc = n_block + oc_local;
            uint4 val{};
            if (oc < cout)
                val = *reinterpret_cast<const uint4 *>(weight + (size_t(oc) * 9 + tap) * cin + k_base +
                                                        part * 16 + chunk * 8);
            regs[s] = val;
        }
    };
    auto store_w_lds = [&](int buf, const uint4 (&regs)[w_per_thread]) {
#pragma unroll
        for (int s = 0; s < w_per_thread; ++s) {
            const int idx = t + s * block_threads;
            const int chunk = idx & 1;
            const int part = (idx >> 1) & 1;
            const int oc_local = idx >> 2;
            pgrt_wmma::panel_store(w_stage[buf][part], oc_local, chunk, regs[s]);
        }
    };

    Float8 accum[2][2]{};
    const size_t img_offset = size_t(image) * h * w;
#pragma unroll 1
    for (int k_base = 0; k_base < cin; k_base += 32) {
        for (int i = t; i < halo_pixels * 4; i += block_threads) {
            const int chunk = i & 1;
            const int part = (i >> 1) & 1;
            const int pix = i >> 2;
            const int hy = pix / halo_w;
            const int hx = pix % halo_w;
            const int gy = base_y + hy - 1;
            const int gx = base_x + hx - 1;
            uint4 val{};
            if (unsigned(gy) < unsigned(h) && unsigned(gx) < unsigned(w)) {
                val = *reinterpret_cast<const uint4 *>(
                    input + (img_offset + size_t(gy) * w + gx) * stride + k_base + part * 16 + chunk * 8);
            }
            pgrt_wmma::panel_store(in_halo[part], pix, chunk, val);
        }
        uint4 w_regs[w_per_thread];
        load_w_regs(w_regs, k_base, 0);
        store_w_lds(0, w_regs);
        __syncthreads();

        int cur = 0;
#pragma unroll 1
        for (int tap = 0; tap < 9; ++tap) {
            if (tap + 1 < 9)
                load_w_regs(w_regs, k_base, tap + 1);
            const int dy = tap / 3;
            const int dx = tap % 3;
            const int hidx0 = (ly0 + dy) * halo_w + (lx0 + dx);
            const int hidx1 = (ly1 + dy) * halo_w + (lx1 + dx);
#if defined(__GFX11__)
#pragma unroll 1
#else
#pragma unroll
#endif
            for (int part = 0; part < 2; ++part) {
                const Operand b0 = pgrt_wmma::panel_load(in_halo[part], hidx0, k_chunk);
                const Operand b1 = pgrt_wmma::panel_load(in_halo[part], hidx1, k_chunk);
                {
                    const Operand a0 = pgrt_wmma::panel_load(w_stage[cur][part], n_warp + p, k_chunk);
                    accum[0][0] = pgrt_wmma::mma(a0, b0, accum[0][0]);
                    accum[1][0] = pgrt_wmma::mma(a0, b1, accum[1][0]);
                }
                {
                    const Operand a1 = pgrt_wmma::panel_load(w_stage[cur][part], n_warp + 16 + p, k_chunk);
                    accum[0][1] = pgrt_wmma::mma(a1, b0, accum[0][1]);
                    accum[1][1] = pgrt_wmma::mma(a1, b1, accum[1][1]);
                }
            }
            if (tap + 1 < 9) {
                store_w_lds(cur ^ 1, w_regs);
                __syncthreads();
                cur ^= 1;
            }
        }
        if (k_base + 32 < cin)
            __syncthreads();
    }

    (void)batch;
    const int gx0 = base_x + lx0, gy0 = base_y + ly0;
    const int gx1 = base_x + lx1, gy1 = base_y + ly1;
    const bool valid0 = gx0 < w && gy0 < h;
    const bool valid1 = gx1 < w && gy1 < h;
    const int pix0 = valid0 ? int(img_offset + size_t(gy0) * w + gx0) : 0;
    const int pix1 = valid1 ? int(img_offset + size_t(gy1) * w + gx1) : 0;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int oc = n_block + n_warp + ni * 16 + lane / 16 * 8;
        const Float8 v0 = pgrt_wmma::contiguous_rows(accum[0][ni], lane);
        const Float8 v1 = pgrt_wmma::contiguous_rows(accum[1][ni], lane);
        if (oc >= cout)
            continue;
        if (valid0)
            store_conv<Epilogue::None>(output, bias, nullptr, pix0, cout, oc, v0);
        if (valid1)
            store_conv<Epilogue::None>(output, bias, nullptr, pix1, cout, oc, v1);
    }
}

template <Epilogue Post = Epilogue::None>
__device__ void conv1x1_48_32_lds_impl(half *output, const half *input, const half *weight, const half *bias,
                                       int sites, int stride, const half *skip = nullptr,
                                       const half *extra = nullptr, int extra_stride = 0) {
    __shared__ uint4 stage_w[3][32 * 2];
    const int t = threadIdx.x;
    for (int i = t; i < 3 * 32 * 2; i += 128) {
        const int chunk = i & 1;
        const int k16 = (i >> 1) % 3;
        const int oc = i / 6;
        const uint4 val = *reinterpret_cast<const uint4 *>(weight + size_t(oc) * 48 + k16 * 16 + chunk * 8);
        pgrt_wmma::panel_store(stage_w[k16], oc, chunk, val);
    }
    __syncthreads();

    const int lane = t % wave, warp = t / wave;
    const int p = lane % 16, k_start = pgrt_wmma::operand_start(lane);
    const int k_chunk = k_start / 8;
    const int pixel = (blockIdx.x * 4 + warp) * 16 + p;
    Float8 accum[2]{};
#pragma unroll
    for (int k16 = 0; k16 < 3; ++k16) {
        const Operand b = pixel < sites
                              ? pgrt_wmma::load(input + size_t(pixel) * stride + k16 * 16 + k_start, 16 - k_start)
                              : Operand{};
#pragma unroll
        for (int oi = 0; oi < 2; ++oi) {
            const Operand a = pgrt_wmma::panel_load(stage_w[k16], oi * 16 + p, k_chunk);
            accum[oi] = pgrt_wmma::mma(a, b, accum[oi]);
        }
    }
#pragma unroll
    for (int oi = 0; oi < 2; ++oi) {
        const int oc = oi * 16 + lane / 16 * 8;
        const Float8 vals = pgrt_wmma::contiguous_rows(accum[oi], lane);
        if (pixel < sites)
            store_conv<Post>(output, bias, skip, pixel, 32, oc, vals, extra, extra_stride);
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

extern "C" __global__ void __launch_bounds__(256) gate_pool32_hip(
    half2 *out, float2 *partial, const half2 *in, const half2 *weights, const half2 *bias) {
    constexpr int groups = 16, pixels_per_step = 16, tile_edge = 8, halo = 1, halo_w = 10;
    __shared__ __align__(16) half2 in_tile[halo_w][halo_w][33];
    __shared__ __align__(16) half2 w_shared[9][64];
    __shared__ __align__(16) half2 b_shared[32];
    __shared__ float2 sums[pixels_per_step][groups];

    const int tid = threadIdx.x;
    const int tile_in_img = blockIdx.x % 256;
    const int image = blockIdx.x / 256;
    const int ty = tile_in_img / 16;
    const int tx = tile_in_img % 16;
    const int base_x = tx * tile_edge;
    const int base_y = ty * tile_edge;

    if (tid < 32)
        b_shared[tid] = bias[tid];
    for (int i = tid; i < 9 * 16; i += 256) {
        const int tap = i >> 4;
        const int c4 = i & 15;
        reinterpret_cast<uint4 *>(w_shared[tap])[c4] = reinterpret_cast<const uint4 *>(weights + tap * 64)[c4];
    }
    for (int i = tid; i < halo_w * halo_w * 8; i += 256) {
        const int c8 = i & 7;
        const int pix = i >> 3;
        const int hy = pix / halo_w;
        const int hx = pix % halo_w;
        const int gx = base_x + hx - halo;
        const int gy = base_y + hy - halo;
        uint4 val{};
        if (unsigned(gx) < 128u && unsigned(gy) < 128u) {
            const int pixel = (image * 128 + gy) * 128 + gx;
            val = reinterpret_cast<const uint4 *>(in + pixel * 32)[c8];
        }
        *reinterpret_cast<uint4 *>(&in_tile[hy][hx][c8 * 4]) = val;
    }
    __syncthreads();

    const int g = tid % groups;
    const int lane_pixel = tid / groups;
    float2 acc{0.f, 0.f};
    for (int p = lane_pixel; p < 64; p += pixels_per_step) {
        const int ly = p >> 3;
        const int lx = p & 7;
        const int gx = base_x + lx;
        const int gy = base_y + ly;
        const int pixel = (image * 128 + gy) * 128 + gx;
        float2 a = __half22float2(b_shared[g]);
        float2 b = __half22float2(b_shared[g + groups]);
#pragma unroll
        for (int ky = -1; ky <= 1; ++ky) {
#pragma unroll
            for (int kx = -1; kx <= 1; ++kx) {
                const int tap = (ky + 1) * 3 + kx + 1;
                const float2 left = __half22float2(in_tile[ly + 1 + ky][lx + 1 + kx][g]);
                const float2 right = __half22float2(in_tile[ly + 1 + ky][lx + 1 + kx][g + groups]);
                const float2 wa0 = __half22float2(w_shared[tap][g]);
                const float2 wa1 = __half22float2(w_shared[tap][32 + g]);
                const float2 wb0 = __half22float2(w_shared[tap][g + groups]);
                const float2 wb1 = __half22float2(w_shared[tap][32 + g + groups]);
                a.x = fmaf(left.y, wa1.x, fmaf(left.x, wa0.x, a.x));
                a.y = fmaf(left.y, wa1.y, fmaf(left.x, wa0.y, a.y));
                b.x = fmaf(right.y, wb1.x, fmaf(right.x, wb0.x, b.x));
                b.y = fmaf(right.y, wb1.y, fmaf(right.x, wb0.y, b.y));
            }
        }
        const half2 value = __floats2half2_rn(a.x * b.x, a.y * b.y);
        out[pixel * groups + g] = value;
        const float2 rounded = __half22float2(value);
        acc.x += rounded.x;
        acc.y += rounded.y;
    }
    sums[lane_pixel][g] = acc;
    __syncthreads();
    if (!lane_pixel) {
#pragma unroll
        for (int p = 1; p < pixels_per_step; ++p) {
            acc.x += sums[p][g].x;
            acc.y += sums[p][g].y;
        }
        partial[blockIdx.x * groups + g] = acc;
    }
}

template <int C, int W, int Chunk>
__device__ void gate_pool_hip(half2 *out, float2 *partial, const half2 *in, const half2 *weights,
                              const half2 *bias) {
    constexpr int groups = C / 2;
    constexpr int pixels_per_step = 256 / groups;
    __shared__ float2 sums[pixels_per_step][groups];
    const int tid = threadIdx.x;
    const int g = tid % groups;
    const int lane_pixel = tid / groups;
    const int base = blockIdx.x * Chunk;
    float2 acc{0.f, 0.f};
    for (int p = lane_pixel; p < Chunk; p += pixels_per_step) {
        const int pixel = base + p;
        const half2 value = local_gate_value<C, W>(in, weights, bias, pixel, g);
        out[pixel * groups + g] = value;
        const float2 rounded = __half22float2(value);
        acc.x += rounded.x;
        acc.y += rounded.y;
    }
    sums[lane_pixel][g] = acc;
    __syncthreads();
    if (!lane_pixel) {
#pragma unroll
        for (int p = 1; p < pixels_per_step; ++p) {
            acc.x += sums[p][g].x;
            acc.y += sums[p][g].y;
        }
        partial[blockIdx.x * groups + g] = acc;
    }
}

#define GATE_POOL_HIP(C, W, CHUNK)                                                                         \
    extern "C" __global__ void __launch_bounds__(256) gate_pool##C##_hip(                                  \
        half2 *y, float2 *p, const half2 *x, const half2 *k, const half2 *b) {                             \
        gate_pool_hip<C, W, CHUNK>(y, p, x, k, b);                                                         \
    }
GATE_POOL_HIP(64, 64, 64)
GATE_POOL_HIP(128, 32, 32)
GATE_POOL_HIP(256, 16, 16)
#undef GATE_POOL_HIP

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
extern "C" __global__ void __launch_bounds__(256) conv1x1_64x128_lds(
    half *y, const half *x, const half *weights, const half *bias, int h, int w, int stride, int cin,
    int cout, int batch, const half *) {
    conv1x1_gemm_lds<2, 4, 2, 2>(y, x, weights, bias, batch * h * w, stride, cin, cout);
}
extern "C" __global__ void __launch_bounds__(128) conv1x1_64x64_lds(
    half *y, const half *x, const half *weights, const half *bias, int h, int w, int stride, int cin,
    int cout, int batch, const half *) {
    conv1x1_gemm_lds<2, 2, 2, 2>(y, x, weights, bias, batch * h * w, stride, cin, cout);
}
extern "C" __global__ void __launch_bounds__(128) conv1x1_48_32_lds(
    half *y, const half *x, const half *weights, const half *bias, int h, int w, int stride, int, int,
    int batch, const half *) {
    conv1x1_48_32_lds_impl(y, x, weights, bias, batch * h * w, stride);
}
extern "C" __global__ void __launch_bounds__(256) conv1x1_64x128_lds_gskip(
    half *y, const half *x, const half *weights, const half *bias, int h, int w, int stride, int cin,
    int cout, int batch, const half *skip, const half *gamma, int) {
    conv1x1_gemm_lds<2, 4, 2, 2, Epilogue::GlobalSkip>(y, x, weights, bias, batch * h * w, stride, cin, cout,
                                                       skip, gamma);
}
extern "C" __global__ void __launch_bounds__(128) conv1x1_64x64_lds_gskip(
    half *y, const half *x, const half *weights, const half *bias, int h, int w, int stride, int cin,
    int cout, int batch, const half *skip, const half *gamma, int) {
    conv1x1_gemm_lds<2, 2, 2, 2, Epilogue::GlobalSkip>(y, x, weights, bias, batch * h * w, stride, cin, cout,
                                                       skip, gamma);
}
extern "C" __global__ void __launch_bounds__(128) conv1x1_32_lds_gskip(
    half *y, const half *x, const half *weights, const half *bias, int h, int w, int stride, int cin,
    int cout, int batch, const half *skip, const half *gamma, int) {
    convolute_pointwise_lds<2, Epilogue::GlobalSkip>(y, x, weights, bias, h, w, stride, cin, cout, batch,
                                                     skip, gamma);
}
extern "C" __global__ void __launch_bounds__(128) conv1x1_48_32_lds_gskip(
    half *y, const half *x, const half *weights, const half *bias, int h, int w, int stride, int, int,
    int batch, const half *skip, const half *gamma, int) {
    conv1x1_48_32_lds_impl<Epilogue::GlobalSkip>(y, x, weights, bias, batch * h * w, stride, skip, gamma);
}
extern "C" __global__ void __launch_bounds__(128) conv1x1_64x64_lds_gate(
    half *y, const half *x, const half *weights, const half *bias, int h, int w, int stride, int cin,
    int cout, int batch, const half *, const half *gate_in, int gate_stride) {
    conv1x1_gemm_lds<2, 2, 2, 2, Epilogue::Gate>(y, x, weights, bias, batch * h * w, stride, cin, cout,
                                                 nullptr, gate_in, gate_stride);
}
extern "C" __global__ void __launch_bounds__(128) conv1x1_32_lds_gate(
    half *y, const half *x, const half *weights, const half *bias, int h, int w, int stride, int cin,
    int cout, int batch, const half *, const half *gate_in, int gate_stride) {
    convolute_pointwise_lds<2, Epilogue::Gate>(y, x, weights, bias, h, w, stride, cin, cout, batch,
                                               nullptr, gate_in, gate_stride);
}
extern "C" __global__ void __launch_bounds__(256) conv3x3_halo8x8_128(
    half *y, const half *x, const half *weights, const half *bias, int h, int w, int stride, int cin,
    int cout, int batch, const half *) {
    conv3x3_halo8x8_lds<4>(y, x, weights, bias, h, w, stride, cin, cout, batch);
}
extern "C" __global__ void __launch_bounds__(128) conv3x3_halo8x8_64(
    half *y, const half *x, const half *weights, const half *bias, int h, int w, int stride, int cin,
    int cout, int batch, const half *) {
    conv3x3_halo8x8_lds<2>(y, x, weights, bias, h, w, stride, cin, cout, batch);
}
// Keep the two input fragments in registers across all output tiles.
CONV(conv1x1_32_64, 1, 4, 32, None)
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

extern "C" __global__ void __launch_bounds__(256) depthwise_attention_hip(
    half *out, const half *in, const half *dw_weight, const half *dw_bias, int in_stride) {
    __shared__ __align__(32) half q[64 * 32], k[64 * 32], v[64 * 32], p[64 * 64];
    union ScoresOrIn {
        float scores[64 * 64];
        half in_buf[3][64 * 32];
    };
    __shared__ __align__(32) ScoresOrIn smem;

    const int head = blockIdx.x % 16, n = blockIdx.x / 16;
    const int t = threadIdx.x, warp = t / 32;
    {
        const int pix = t >> 2, c8 = t & 3;
        const half *src =
            in + (size_t(n) * 64 + pix) * in_stride + (in_stride - 1536) + head * 32 + c8 * 8;
        reinterpret_cast<uint4 *>(smem.in_buf[0])[t] = *reinterpret_cast<const uint4 *>(src);
        reinterpret_cast<uint4 *>(smem.in_buf[1])[t] = *reinterpret_cast<const uint4 *>(src + 512);
        reinterpret_cast<uint4 *>(smem.in_buf[2])[t] = *reinterpret_cast<const uint4 *>(src + 1024);
    }
    __syncthreads();

    half *dst_arr[3] = {q, k, v};
    for (int i = t; i < 64 * 16; i += 256) {
        const int hc2 = i & 15, pix = i >> 4;
        const int x = pix & 7, y = pix >> 3;
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            const int ch2 = s * 256 + head * 16 + hc2;
            float2 acc = __half22float2(reinterpret_cast<const half2 *>(dw_bias)[ch2]);
#pragma unroll
            for (int dy = -1; dy <= 1; ++dy) {
#pragma unroll
                for (int dx = -1; dx <= 1; ++dx) {
                    if (unsigned(y + dy) >= 8u || unsigned(x + dx) >= 8u)
                        continue;
                    const half2 av =
                        reinterpret_cast<const half2 *>(smem.in_buf[s])[(pix + dy * 8 + dx) * 16 + hc2];
                    const half2 bv =
                        reinterpret_cast<const half2 *>(dw_weight)[((dy + 1) * 3 + dx + 1) * 768 + ch2];
                    const float2 a = __half22float2(av), b = __half22float2(bv);
                    acc.x = fmaf(a.x, b.x, acc.x);
                    acc.y = fmaf(a.y, b.y, acc.y);
                }
            }
            reinterpret_cast<half2 *>(dst_arr[s])[i] = __floats2half2_rn(acc.x, acc.y);
        }
    }
    __syncthreads();

    const int row = warp / 2 * 16;
    int col = warp % 2 * 32;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);
#pragma unroll
    for (int i = 0; i < 32; i += 16) {
        wmma::load_matrix_sync(a, q + row * 32 + i, 32);
        wmma::load_matrix_sync(b, k + col * 32 + i, 32);
        wmma::mma_sync(acc0, a, b, acc0);
        wmma::load_matrix_sync(b, k + (col + 16) * 32 + i, 32);
        wmma::mma_sync(acc1, a, b, acc1);
    }
    wmma::store_matrix_sync(smem.scores + row * 64 + col, acc0, 64, wmma::mem_row_major);
    wmma::store_matrix_sync(smem.scores + row * 64 + col + 16, acc1, 64, wmma::mem_row_major);
    __syncthreads();

    const int lane = t % 32;
    for (int query = warp; query < 64; query += 8)
        attention_softmax(p, smem.scores, query, lane);
    __syncthreads();

    col = warp % 2 * 16;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> value;
    wmma::fill_fragment(acc0, 0.0f);
#pragma unroll
    for (int i = 0; i < 64; i += 16) {
        wmma::load_matrix_sync(a, p + row * 64 + i, 64);
        wmma::load_matrix_sync(value, v + i * 32 + col, 32);
        wmma::mma_sync(acc0, a, value, acc0);
    }
    wmma::store_matrix_sync(smem.scores + row * 64 + col, acc0, 64, wmma::mem_row_major);
    __syncthreads();
    for (int i = t; i < 64 * 32; i += 256)
        out[(n * 64 + i / 32) * 512 + head * 32 + i % 32] = smem.scores[(i / 32) * 64 + i % 32];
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

#include "fp32.hip"
