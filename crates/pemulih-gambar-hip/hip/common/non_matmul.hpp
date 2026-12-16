#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

// Tiled FP16-input, FP32-accumulating fallback operations for HIP targets without
// matrix cores. Other model kernels can include this header and wrap `convolute`
// with their own exported kernel names and epilogues.

namespace pgrt_non_matmul {

enum class Epilogue { None, Silu, Span };

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ float dot2(half2 a, half2 b, float c) {
    return amd_mixed_dot(a, b, c, false);
}

__device__ __forceinline__ half2 half2_from_bits(unsigned int bits) {
    return __builtin_bit_cast(half2, bits);
}

template <Epilogue Post>
__device__ __forceinline__ float apply_epilogue(float value, int pixel, int oc, int cout, const half *skip) {
    if constexpr (Post == Epilogue::Silu) {
        return value * sigmoid(value);
    } else if constexpr (Post == Epilogue::Span) {
        const float rounded = __half2float(__float2half_rn(value));
        const float residual = __half2float(skip[static_cast<long long>(pixel) * cout + oc]);
        return (rounded + residual) * (sigmoid(rounded) - 0.5f);
    } else {
        return value;
    }
}

template <int Filter, Epilogue Post>
__device__ void convolute(half *output, const half *input, const half *weight, const half *bias,
                          int h, int w, int stride, int cin, int cout, int batch, const half *skip) {
    constexpr int block_threads = 128;
    constexpr int tile_m = 64, tile_n = 32;
    constexpr int thread_m = 4, thread_n = 4;
    constexpr int k_tile = 64, k_pairs = k_tile / 2;
    constexpr int k_chunks = k_tile / 8;
    constexpr int taps = Filter * Filter;

    // Store K as pairs of half values for direct dot2 consumption. Four adjacent
    // pixels/channels are contiguous, so each kk step is one 16-byte LDS load per
    // operand. The four-half2 padding keeps rows 16-byte aligned.
    __shared__ __align__(16) half2 a_shared[k_pairs][tile_m + 4];
    __shared__ __align__(16) half2 b_shared[k_pairs][tile_n + 4];
    __shared__ int2 coords[tile_m];

    const int sites = batch * h * w;
    const int m_base = blockIdx.x * tile_m;
    if (m_base >= sites)
        return;
    const int t = threadIdx.x;
    const int tm = t / 8, tn = t % 8;
    const int m0 = m_base + tm * thread_m;
    const int n_local = tn * thread_n;

    if constexpr (Filter == 3) {
        if (t < tile_m) {
            const int pixel = m_base + t;
            if (pixel < sites)
                coords[t] = make_int2(pixel % w, (pixel / w) % h);
            else
                coords[t] = make_int2(-100, -100);
        }
        __syncthreads();
    }

    // The launch grid uses one block of channels per tile; derive its width from
    // gridDim.y so the same entry points work with 16-, 32-, and 96-channel blocks.
    const int channel_block = (cout + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int oc_start = static_cast<int>(blockIdx.y) * channel_block;
    const int oc_end = min(cout, oc_start + channel_block);

    for (int oc_base = oc_start; oc_base < oc_end; oc_base += tile_n) {
        float acc[thread_m][thread_n] = {};
#pragma unroll
        for (int tap = 0; tap < taps; ++tap) {
            const int dy = Filter == 3 ? tap / 3 - 1 : 0;
            const int dx = Filter == 3 ? tap % 3 - 1 : 0;
            for (int k0 = 0; k0 < cin; k0 += k_tile) {
                for (int v = t; v < tile_m * k_chunks; v += block_threads) {
                    const int mi = v / k_chunks, ki = v % k_chunks;
                    const int global_m = m_base + mi;
                    const int k8 = k0 + ki * 8;
                    uint4 value{};
                    if (global_m < sites && k8 < cin) {
                        bool valid = true;
                        int source = global_m;
                        if constexpr (Filter == 3) {
                            const int2 coordinate = coords[mi];
                            const int nx = coordinate.x + dx, ny = coordinate.y + dy;
                            valid = nx >= 0 && nx < w && ny >= 0 && ny < h;
                            source = global_m + dy * w + dx;
                        }
                        if (valid)
                            value = *reinterpret_cast<const uint4 *>(
                                input + static_cast<long long>(source) * stride + k8);
                    }
                    a_shared[ki * 4][mi] = half2_from_bits(value.x);
                    a_shared[ki * 4 + 1][mi] = half2_from_bits(value.y);
                    a_shared[ki * 4 + 2][mi] = half2_from_bits(value.z);
                    a_shared[ki * 4 + 3][mi] = half2_from_bits(value.w);
                }
                for (int v = t; v < tile_n * k_chunks; v += block_threads) {
                    const int ni = v / k_chunks, ki = v % k_chunks;
                    const int oc = oc_base + ni;
                    const int k8 = k0 + ki * 8;
                    uint4 value{};
                    if (oc < cout && k8 < cin)
                        value = *reinterpret_cast<const uint4 *>(
                            weight + (static_cast<long long>(oc) * taps + tap) * cin + k8);
                    b_shared[ki * 4][ni] = half2_from_bits(value.x);
                    b_shared[ki * 4 + 1][ni] = half2_from_bits(value.y);
                    b_shared[ki * 4 + 2][ni] = half2_from_bits(value.z);
                    b_shared[ki * 4 + 3][ni] = half2_from_bits(value.w);
                }
                __syncthreads();

                const int pairs = min(k_tile, cin - k0) / 2;
#pragma unroll 4
                for (int kk = 0; kk < pairs; ++kk) {
                    const uint4 av = *reinterpret_cast<const uint4 *>(&a_shared[kk][tm * thread_m]);
                    const uint4 bv = *reinterpret_cast<const uint4 *>(&b_shared[kk][tn * thread_n]);
                    const half2 a[thread_m] = {half2_from_bits(av.x), half2_from_bits(av.y),
                                               half2_from_bits(av.z), half2_from_bits(av.w)};
                    const half2 b[thread_n] = {half2_from_bits(bv.x), half2_from_bits(bv.y),
                                               half2_from_bits(bv.z), half2_from_bits(bv.w)};
#pragma unroll
                    for (int i = 0; i < thread_m; ++i)
#pragma unroll
                        for (int j = 0; j < thread_n; ++j)
                            acc[i][j] = dot2(a[i], b[j], acc[i][j]);
                }
                __syncthreads();
            }
        }

#pragma unroll
        for (int i = 0; i < thread_m; ++i) {
            const int pixel = m0 + i;
            if (pixel >= sites)
                continue;
#pragma unroll
            for (int j = 0; j < thread_n; ++j) {
                const int oc = oc_base + n_local + j;
                if (oc >= oc_end)
                    continue;
                float value = acc[i][j];
                if (bias)
                    value += __half2float(bias[oc]);
                value = apply_epilogue<Post>(value, pixel, oc, cout, skip);
                output[static_cast<long long>(pixel) * cout + oc] = __float2half_rn(value);
            }
        }
    }
}

template <int Cin, Epilogue Post>
__device__ void winograd32(half *output, const half *input, const half *weight, const half *bias,
                           int h, int w, int stride, int cout, int batch, const half *skip) {
    static_assert(Cin % 8 == 0);
    constexpr int in_pairs = Cin / 2;
    __shared__ __align__(16) half image_tile[4][4][4][in_pairs][4][2];
    __shared__ __align__(16) half2 weight_tile[2][in_pairs * 32];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int tiles_wide = (w + 1) / 2, tiles_high = (h + 1) / 2;
    const int tile_count = tiles_wide * tiles_high;
    const int total_tiles = batch * tile_count;
    const int tile0 = blockIdx.x * 16 + warp * 4;

    for (int step = 0; step < 2; ++step) {
        const int t = step * 2 + lane / 16;
        const int pair = lane % 16;
        const int tile = tile0 + t;
        if (tile >= total_tiles) {
#pragma unroll
            for (int y = 0; y < 4; ++y)
#pragma unroll
                for (int x = 0; x < 4; ++x)
                    *reinterpret_cast<half2 *>(&image_tile[warp][y][x][pair][t][0]) =
                        __floats2half2_rn(0.0f, 0.0f);
            continue;
        }
        const int image = tile / tile_count;
        const int rem = tile - image * tile_count;
        const int px = 2 * (rem % tiles_wide);
        const int py = 2 * (rem / tiles_wide);
        const half2 *in2 = reinterpret_cast<const half2 *>(input + pair * 2);
        const int stride2 = stride / 2;
        auto load = [&](int yy, int xx) -> float2 {
            const int y = py + yy - 1, x = px + xx - 1;
            if (y < 0 || y >= h || x < 0 || x >= w)
                return make_float2(0.0f, 0.0f);
            return __half22float2(
                in2[(static_cast<long long>(image) * h * w + static_cast<long long>(y) * w + x) *
                    stride2]);
        };
        float2 rows[4][4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float2 d0 = load(r, 0), d1 = load(r, 1), d2 = load(r, 2), d3 = load(r, 3);
            rows[r][0] = make_float2(d0.x - d2.x, d0.y - d2.y);
            rows[r][1] = make_float2(d1.x + d2.x, d1.y + d2.y);
            rows[r][2] = make_float2(d2.x - d1.x, d2.y - d1.y);
            rows[r][3] = make_float2(d1.x - d3.x, d1.y - d3.y);
        }
#pragma unroll
        for (int x = 0; x < 4; ++x) {
            *reinterpret_cast<half2 *>(&image_tile[warp][0][x][pair][t][0]) = __floats2half2_rn(
                rows[0][x].x - rows[2][x].x, rows[0][x].y - rows[2][x].y);
            *reinterpret_cast<half2 *>(&image_tile[warp][1][x][pair][t][0]) = __floats2half2_rn(
                rows[1][x].x + rows[2][x].x, rows[1][x].y + rows[2][x].y);
            *reinterpret_cast<half2 *>(&image_tile[warp][2][x][pair][t][0]) = __floats2half2_rn(
                rows[2][x].x - rows[1][x].x, rows[2][x].y - rows[1][x].y);
            *reinterpret_cast<half2 *>(&image_tile[warp][3][x][pair][t][0]) = __floats2half2_rn(
                rows[1][x].x - rows[3][x].x, rows[1][x].y - rows[3][x].y);
        }
    }
    __syncthreads();

    const half2 *weights = reinterpret_cast<const half2 *>(weight);
    // Fold the inverse Winograd transform into four output accumulators per tile
    // so the 16 transformed components do not need to be kept live simultaneously.
    float result[4][4] = {};
#pragma unroll 1
    for (int comp = 0; comp < 16; comp += 2) {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const uint4 *weight_base = reinterpret_cast<const uint4 *>(
                weights + (static_cast<long long>(blockIdx.y) * 16 + comp + q) * in_pairs * 32);
            const uint4 value = weight_base[threadIdx.x];
            weight_tile[q][threadIdx.x * 4] = half2_from_bits(value.x);
            weight_tile[q][threadIdx.x * 4 + 1] = half2_from_bits(value.y);
            weight_tile[q][threadIdx.x * 4 + 2] = half2_from_bits(value.z);
            weight_tile[q][threadIdx.x * 4 + 3] = half2_from_bits(value.w);
        }
        __syncthreads();
        const int y0 = comp / 4, x0 = comp % 4;
        const int y1 = (comp + 1) / 4, x1 = (comp + 1) % 4;
        float mv0[4] = {}, mv1[4] = {};
#pragma unroll 4
        for (int pair = 0; pair < in_pairs; ++pair) {
            const half2 wv0 = weight_tile[0][pair * 32 + lane];
            const half2 wv1 = weight_tile[1][pair * 32 + lane];
            const uint4 iv0 = *reinterpret_cast<const uint4 *>(&image_tile[warp][y0][x0][pair][0][0]);
            const uint4 iv1 = *reinterpret_cast<const uint4 *>(&image_tile[warp][y1][x1][pair][0][0]);
            mv0[0] = dot2(half2_from_bits(iv0.x), wv0, mv0[0]);
            mv0[1] = dot2(half2_from_bits(iv0.y), wv0, mv0[1]);
            mv0[2] = dot2(half2_from_bits(iv0.z), wv0, mv0[2]);
            mv0[3] = dot2(half2_from_bits(iv0.w), wv0, mv0[3]);
            mv1[0] = dot2(half2_from_bits(iv1.x), wv1, mv1[0]);
            mv1[1] = dot2(half2_from_bits(iv1.y), wv1, mv1[1]);
            mv1[2] = dot2(half2_from_bits(iv1.z), wv1, mv1[2]);
            mv1[3] = dot2(half2_from_bits(iv1.w), wv1, mv1[3]);
        }
        const float cy00 = y0 < 3 ? 1.0f : 0.0f;
        const float cy01 = y0 == 0 ? 0.0f : (y0 == 1 ? 1.0f : -1.0f);
        const float cx00 = x0 < 3 ? 1.0f : 0.0f;
        const float cx01 = x0 == 0 ? 0.0f : (x0 == 1 ? 1.0f : -1.0f);
        const float cy10 = y1 < 3 ? 1.0f : 0.0f;
        const float cy11 = y1 == 0 ? 0.0f : (y1 == 1 ? 1.0f : -1.0f);
        const float cx10 = x1 < 3 ? 1.0f : 0.0f;
        const float cx11 = x1 == 0 ? 0.0f : (x1 == 1 ? 1.0f : -1.0f);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            result[t][0] += mv0[t] * (cy00 * cx00) + mv1[t] * (cy10 * cx10);
            result[t][1] += mv0[t] * (cy00 * cx01) + mv1[t] * (cy10 * cx11);
            result[t][2] += mv0[t] * (cy01 * cx00) + mv1[t] * (cy11 * cx10);
            result[t][3] += mv0[t] * (cy01 * cx01) + mv1[t] * (cy11 * cx11);
        }
        __syncthreads();
    }

    const int oc = static_cast<int>(blockIdx.y) * 32 + lane;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int tile = tile0 + t;
        if (tile >= total_tiles)
            continue;
        const int image = tile / tile_count;
        const int rem = tile - image * tile_count;
        const int px = 2 * (rem % tiles_wide);
        const int py = 2 * (rem / tiles_wide);
#pragma unroll
        for (int dy = 0; dy < 2; ++dy) {
#pragma unroll
            for (int dx = 0; dx < 2; ++dx) {
                const int x = px + dx, y = py + dy;
                if (x >= w || y >= h || oc >= cout)
                    continue;
                const int pixel = (image * h + y) * w + x;
                float value = result[t][dy * 2 + dx];
                if (bias)
                    value += __half2float(bias[oc]);
                value = apply_epilogue<Post>(value, pixel, oc, cout, skip);
                output[static_cast<long long>(pixel) * cout + oc] = __float2half_rn(value);
            }
        }
    }
}

} // namespace pgrt_non_matmul
