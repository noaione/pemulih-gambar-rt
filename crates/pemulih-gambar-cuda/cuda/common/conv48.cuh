#pragma once

#include "tensor_core.cuh"

// Tensor Core 3x3 convolution of 48-channel NHWC FP16 features, shared by SMoSR and SPAN. Each block
// convolves one tile, and the kernel applies its own pointwise work to the accumulators. Define
// CONV48_TILE_H before including this to change the 8x16-pixel tile.

namespace {
constexpr int features = 48;
#ifndef CONV48_TILE_H
#define CONV48_TILE_H 8
#endif
constexpr int tile_h = CONV48_TILE_H;
constexpr int tile_w = 16;
constexpr int rows = 2; // runs of 16 pixels per warp
constexpr int threads = tile_h / rows * 32;
constexpr int halo_w = tile_w + 2;
constexpr int halo_pixels = (tile_h + 2) * halo_w;

__device__ __forceinline__ float silu_value(float x) { return x / (1.f + expf(-x)); }

// tanh with about 11 correct bits, from one hardware instruction.
__device__ __forceinline__ float tanh_fast(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

#ifndef CONV48_FAST_SILU
#define CONV48_FAST_SILU false
#endif
// SiLU, through `tanh_fast` if `Fast`.
template<bool Fast>
__device__ __forceinline__ float silu_as(float x) {
    return Fast ? 0.5f * x * (1.f + tanh_fast(0.5f * x)) : silu_value(x);
}

__device__ __forceinline__ float2 add(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }

__device__ __forceinline__ void store_pair(half* p, float2 v) {
    *reinterpret_cast<half2*>(p) = __floats2half2_rn(v.x, v.y);
}

// Every input channel of the tile plus its weights. 48-channel inputs stream one filter tap at a
// time through two buffers; the others hold all nine taps.
template<int Cin, int Cout>
struct Tile {
    static constexpr int taps = Cin == features ? 1 : 9;
    static constexpr int stage = taps * Cin * Cout;
    half pixels[halo_pixels * Cin];
    half weights[(taps == 9 ? 1 : 2) * stage];
};

// Stages the tile and its one-pixel halo as 16-channel planes; `extra` holds the last plane of the
// 64-channel tail input. `origin` is the input row and column of the first output pixel.
template<int Cin, int Cout>
__device__ __forceinline__ void load_pixels(Tile<Cin, Cout>& smem, const half* input, const half* extra, int h, int w,
                                           int origin = 0) {
    constexpr int chunks = Cin / 8;
    for (int i = threadIdx.x; i < halo_pixels * chunks; i += threads) {
        const int pixel = i / chunks, chunk = i % chunks, plane = chunk >> 1;
        const int y = blockIdx.y * tile_h + pixel / halo_w - 1 + origin;
        const int x = blockIdx.x * tile_w + pixel % halo_w - 1 + origin;
        const bool valid = y >= 0 && y < h && x >= 0 && x < w;
        const size_t p = (size_t(blockIdx.z) * h + y) * w + x;
        const half* source = Cin == 64 && plane == 3 ? extra + p * 16 + (chunk & 1) * 8
                                                     : input + p * (Cin == 64 ? features : Cin) + chunk * 8;
        copy_async(smem.pixels + plane * halo_pixels * 16 + swizzle16(pixel, chunk & 1), valid ? source : input, valid);
    }
}

template<int Cin, int Cout>
__device__ __forceinline__ void load_weights(Tile<Cin, Cout>& smem, const half* weight, int stage) {
    constexpr int size = Tile<Cin, Cout>::stage;
    for (int i = threadIdx.x; i < size / 8; i += threads)
        copy_async_always(smem.weights + (stage & 1) * size + i * 8, weight + stage * size + i * 8);
}

__device__ __forceinline__ void finish_loads() {
    cp_async_wait<0>();
    __syncthreads();
}

// Adds the products of one filter tap, the `t`th of its stage.
template<int Cin, int Cout, bool HalfAcc>
__device__ __forceinline__ void accumulate(Accumulator<HalfAcc> (&acc)[rows][Cout / 8], const Tile<Cin, Cout>& smem,
                                           int stage, int t, int tap) {
    constexpr int planes = Cin / 16;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int plane = 0; plane < planes; ++plane) {
        unsigned a[rows][4];
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            const int pixel = (warp * rows + r + tap / 3) * halo_w + (lane & 15) + tap % 3;
            load_matrix_x4(a[r], smem.pixels + plane * halo_pixels * 16 + swizzle16(pixel, lane >> 4));
        }
        const half* filter = smem.weights + (stage & 1) * Tile<Cin, Cout>::stage + (t * planes + plane) * Cout * 16;
#pragma unroll
        for (int g = 0; g < Cout / 16; ++g) {
            unsigned b[4];
            load_matrix_x4(b, filter + swizzle16(g * 16 + (lane >> 4) * 8 + (lane & 7), (lane >> 3) & 1));
#pragma unroll
            for (int r = 0; r < rows; ++r) {
                acc[r][g * 2].mma(a[r], b[0], b[1]);
                acc[r][g * 2 + 1].mma(a[r], b[2], b[3]);
            }
        }
    }
}

// 3x3 convolution of one tile.
template<int Cin, int Cout, bool HalfAcc>
__device__ __forceinline__ void convolve(Accumulator<HalfAcc> (&acc)[rows][Cout / 8], Tile<Cin, Cout>& smem,
                                         const half* input, const half* extra, const half* weight, int h, int w,
                                         int origin = 0) {
    constexpr int taps = Tile<Cin, Cout>::taps, stages = 9 / taps;
    load_pixels(smem, input, extra, h, w, origin);
    load_weights(smem, weight, 0);
    cp_async_commit();
    finish_loads();
#pragma unroll
    for (int stage = 0; stage < stages; ++stage) {
        if (stage + 1 < stages) {
            load_weights(smem, weight, stage + 1);
            cp_async_commit();
        }
#pragma unroll
        for (int t = 0; t < taps; ++t) accumulate(acc, smem, stage, t, stage * taps + t);
        if (stage + 1 < stages) finish_loads();
    }
}

// Calls emit(y, x, row, half_row) for each in-bounds pixel whose results this thread holds.
// Channels are 8 * accumulator + 2 * (lane & 3) and the next one.
template<typename Emit>
__device__ __forceinline__ void for_outputs(int h, int w, Emit emit) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int r = 0; r < rows; ++r) {
        const int y = blockIdx.y * tile_h + warp * rows + r;
#pragma unroll
        for (int half_row = 0; half_row < 2; ++half_row) {
            const int x = blockIdx.x * tile_w + half_row * 8 + (lane >> 2);
            if (y < h && x < w) emit(y, x, r, half_row);
        }
    }
}

// One lane's share of a 48-channel pixel, for 16- and 8-byte accesses: lane q of a quad holds
// channels 8 * q to 8 * q + 7 in v[0..3], and the 4 from last_channels(q) in v[4..5].
struct PixelPart {
    float2 v[6];
};

__device__ __forceinline__ int last_channels(int q) { return 32 + (q & 1) * 8 + (q >> 1) * 4; }

// Regroups a pixel's six accumulators. Every lane of the warp must take part.
template<bool HalfAcc>
__device__ __forceinline__ PixelPart gather_part(const Accumulator<HalfAcc>* acc, int half_row, int q) {
    PixelPart part;
    float2 first[4];
    gather_n8<HalfAcc>(first, acc, half_row, q);
#pragma unroll
    for (int i = 0; i < 4; ++i) part.v[i] = first[i];
    // Even lanes keep accumulator 4 and odd ones 5; each pair of lanes swaps the rest.
    const float2 a = acc[4].pair(half_row), b = acc[5].pair(half_row);
    const bool odd = q & 1;
    const float2 keep = odd ? b : a, send = odd ? a : b;
    const float2 got = make_float2(__shfl_xor_sync(0xffffffff, send.x, 1), __shfl_xor_sync(0xffffffff, send.y, 1));
    part.v[4] = odd ? got : keep;
    part.v[5] = odd ? keep : got;
    return part;
}

__device__ __forceinline__ PixelPart load_part(const half* pixel, int q) {
    const uint4 first = *reinterpret_cast<const uint4*>(pixel + q * 8);
    const uint2 last = *reinterpret_cast<const uint2*>(pixel + last_channels(q));
    PixelPart part;
#pragma unroll
    for (int i = 0; i < 4; ++i) part.v[i] = __half22float2(reinterpret_cast<const half2*>(&first)[i]);
#pragma unroll
    for (int i = 0; i < 2; ++i) part.v[4 + i] = __half22float2(reinterpret_cast<const half2*>(&last)[i]);
    return part;
}

__device__ __forceinline__ void add_bias(PixelPart& part, const float* bias, int q) {
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        const int c = i < 4 ? q * 8 + i * 2 : last_channels(q) + (i - 4) * 2;
        part.v[i] = add(part.v[i], *reinterpret_cast<const float2*>(bias + c));
    }
}

__device__ __forceinline__ void store_part(half* pixel, const PixelPart& part, int q) {
    uint4 first;
    uint2 last;
#pragma unroll
    for (int i = 0; i < 4; ++i) reinterpret_cast<half2*>(&first)[i] = __floats2half2_rn(part.v[i].x, part.v[i].y);
#pragma unroll
    for (int i = 0; i < 2; ++i)
        reinterpret_cast<half2*>(&last)[i] = __floats2half2_rn(part.v[4 + i].x, part.v[4 + i].y);
    *reinterpret_cast<uint4*>(pixel + q * 8) = first;
    *reinterpret_cast<uint2*>(pixel + last_channels(q)) = last;
}

// Calls emit(inside, offset, row, half_row, q) for every pixel of the tile, so that lanes can
// exchange values before skipping those out of bounds. `offset` is the pixel's in a 48-channel map.
template<typename Emit>
__device__ __forceinline__ void for_parts(int h, int w, Emit emit) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int r = 0; r < rows; ++r) {
        const int y = blockIdx.y * tile_h + warp * rows + r;
#pragma unroll
        for (int half_row = 0; half_row < 2; ++half_row) {
            const int x = blockIdx.x * tile_w + half_row * 8 + (lane >> 2);
            emit(y < h && x < w, ((size_t(blockIdx.z) * h + y) * w + x) * features, r, half_row, lane & 3);
        }
    }
}

// output = accumulated convolution + bias, through SiLU if set. FP32 accumulation is compute-bound
// and gains nothing from the wider writes.
template<bool Silu, bool HalfAcc>
__device__ __forceinline__ void store_outputs(const Accumulator<HalfAcc> (&acc)[rows][features / 8], half* output,
                                              const float* bias, int h, int w) {
    if constexpr (HalfAcc) {
        for_parts(h, w, [&](bool inside, size_t offset, int r, int half_row, int q) {
            PixelPart value = gather_part(acc[r], half_row, q);
            if (!inside) return;
            add_bias(value, bias, q);
            if (Silu) {
#pragma unroll
                for (int i = 0; i < 6; ++i)
                    value.v[i] = make_float2(silu_as<CONV48_FAST_SILU>(value.v[i].x), silu_as<CONV48_FAST_SILU>(value.v[i].y));
            }
            store_part(output + offset, value, q);
        });
        return;
    }
    for_outputs(h, w, [&](int y, int x, int r, int half_row) {
        half* pixel = output + ((size_t(blockIdx.z) * h + y) * w + x) * features;
#pragma unroll
        for (int g = 0; g < features / 8; ++g) {
            const int c = g * 8 + (threadIdx.x & 3) * 2;
            float2 v = add(acc[r][g].pair(half_row), *reinterpret_cast<const float2*>(bias + c));
            if (Silu) v = make_float2(silu_value(v.x), silu_value(v.y));
            store_pair(pixel + c, v);
        }
    });
}

template<int Cin, bool Silu, bool HalfAcc>
__device__ __forceinline__ void conv_impl(half* output, const half* input, const half* weight, const float* bias,
                                          int h, int w) {
    __shared__ Tile<Cin, features> smem;
    Accumulator<HalfAcc> acc[rows][features / 8];
    convolve(acc, smem, input, nullptr, weight, h, w);
    store_outputs<Silu>(acc, output, bias, h, w);
}
}
