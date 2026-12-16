#pragma once

#include "tensor_core.cuh"

// Tensor Core 3x3 convolution of 48-channel NHWC FP16 features, shared by SMoSR and SPAN. Each block
// convolves one 8x16-pixel tile, and the kernel applies its own pointwise work to the accumulators.

namespace {
constexpr int features = 48;
constexpr int tile_h = 8;
constexpr int tile_w = 16;
constexpr int rows = 2; // runs of 16 pixels per warp
constexpr int threads = tile_h / rows * 32;
constexpr int halo_w = tile_w + 2;
constexpr int halo_pixels = (tile_h + 2) * halo_w;

__device__ __forceinline__ float silu_value(float x) { return x / (1.f + expf(-x)); }

__device__ __forceinline__ float2 add(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }

__device__ __forceinline__ float2 load_pair(const half* p) {
    return __half22float2(*reinterpret_cast<const half2*>(p));
}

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

// 3x3 convolution of one 8x16-pixel tile. Inputs are staged as 16-channel planes; `extra` holds
// the last plane of the 64-channel tail input.
template<int Cin, int Cout, bool HalfAcc>
__device__ __forceinline__ void convolve(Accumulator<HalfAcc> (&acc)[rows][Cout / 8], Tile<Cin, Cout>& smem,
                                         const half* input, const half* extra, const half* weight, int h, int w) {
    using T = Tile<Cin, Cout>;
    constexpr int planes = Cin / 16;
    constexpr int stages = 9 / T::taps;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    for (int i = tid; i < halo_pixels * planes * 2; i += threads) {
        const int pixel = i / (planes * 2), chunk = i % (planes * 2), plane = chunk >> 1;
        const int y = blockIdx.y * tile_h + pixel / halo_w - 1, x = blockIdx.x * tile_w + pixel % halo_w - 1;
        const bool valid = y >= 0 && y < h && x >= 0 && x < w;
        const size_t p = (size_t(blockIdx.z) * h + y) * w + x;
        const half* source = Cin == 64 && plane == 3 ? extra + p * 16 + (chunk & 1) * 8
                                                     : input + p * (Cin == 64 ? features : Cin) + chunk * 8;
        copy_async(smem.pixels + plane * halo_pixels * 16 + swizzle16(pixel, chunk & 1), valid ? source : input, valid);
    }
    auto load_weights = [&](int stage) {
        for (int i = tid; i < T::stage / 8; i += threads)
            copy_async_always(smem.weights + (stage & 1) * T::stage + i * 8, weight + stage * T::stage + i * 8);
    };
    load_weights(0);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

#pragma unroll
    for (int stage = 0; stage < stages; ++stage) {
        if (stage + 1 < stages) {
            load_weights(stage + 1);
            cp_async_commit();
        }
#pragma unroll
        for (int t = 0; t < T::taps; ++t) {
            const int tap = stage * T::taps + t;
#pragma unroll
            for (int plane = 0; plane < planes; ++plane) {
                unsigned a[rows][4];
#pragma unroll
                for (int r = 0; r < rows; ++r) {
                    const int pixel = (warp * rows + r + tap / 3) * halo_w + (lane & 15) + tap % 3;
                    load_matrix_x4(a[r], smem.pixels + plane * halo_pixels * 16 + swizzle16(pixel, lane >> 4));
                }
                const half* filter = smem.weights + (stage & 1) * T::stage + (t * planes + plane) * Cout * 16;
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
        if (stage + 1 < stages) {
            cp_async_wait<0>();
            __syncthreads();
        }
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

template<int Cin, bool Silu, bool HalfAcc>
__device__ __forceinline__ void conv_impl(half* output, const half* input, const half* weight, const float* bias,
                                          int h, int w) {
    __shared__ Tile<Cin, features> smem;
    Accumulator<HalfAcc> acc[rows][features / 8];
    convolve(acc, smem, input, nullptr, weight, h, w);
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
}
