#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

// Tiled FP16-input, FP32-accumulating fallback operations for HIP targets without
// matrix cores. Other model kernels can include this header and wrap `convolute`
// with their own exported kernel names and epilogues.

namespace pgrt_non_matmul {

enum class Epilogue { None, Silu, Span, SpanGate };

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ float dot2(half2 a, half2 b, float c) {
    return amd_mixed_dot(a, b, c, false);
}

__device__ __forceinline__ half2 half2_from_bits(unsigned int bits) {
    return __builtin_bit_cast(half2, bits);
}

__device__ __forceinline__ float bias_value(const half *bias, int index) {
    return __half2float(bias[index]);
}

__device__ __forceinline__ float bias_value(const float *bias, int index) {
    return bias[index];
}

template <Epilogue Post>
__device__ __forceinline__ float apply_epilogue(float value, int pixel, int oc, int cout, const half *skip) {
    if constexpr (Post == Epilogue::Silu) {
        return value * sigmoid(value);
    } else if constexpr (Post == Epilogue::Span) {
        const float rounded = __half2float(__float2half_rn(value));
        const float residual = __half2float(skip[static_cast<long long>(pixel) * cout + oc]);
        return (rounded + residual) * (sigmoid(rounded) - 0.5f);
    } else if constexpr (Post == Epilogue::SpanGate) {
        // SPAN's gate keeps the FP32 accumulator before adding the shortcut.
        const float residual = __half2float(skip[static_cast<long long>(pixel) * cout + oc]);
        return (value + residual) * 0.5f * tanhf(0.5f * value);
    } else {
        return value;
    }
}

template <int Filter, Epilogue Post, int BlockThreads = 128, int ThreadM = 4, int ThreadN = 4,
          class Bias = half>
__device__ void convolute(half *output, const half *input, const half *weight, const Bias *bias,
                          int h, int w, int stride, int cin, int cout, int batch, const half *skip) {
    constexpr int block_threads = BlockThreads;
    constexpr int thread_m = ThreadM, thread_n = ThreadN;
    constexpr int tile_n = 8 * thread_n;
    constexpr int tile_m = (block_threads / 8) * thread_m;
    constexpr int k_tile = 64, k_pairs = k_tile / 2;
    constexpr int taps = Filter * Filter;

    // Store K as pairs of half values for direct dot2 consumption. The odd row
    // strides keep staging stores conflict-free across the warp; compute reads
    // scalar half2 pairs, which benchmark as fast as vector LDS loads here.
    __shared__ __align__(16) half2 a_shared[k_pairs][tile_m + 1];
    __shared__ __align__(16) half2 b_shared[k_pairs][tile_n + 1];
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
                const int chunks = min(k_tile, cin - k0) / 8;
                for (int v = t; v < tile_m * chunks; v += block_threads) {
                    const int mi = v / chunks, ki = v % chunks;
                    const int global_m = m_base + mi;
                    const int k8 = k0 + ki * 8;
                    uint4 value{};
                    if (global_m < sites) {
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
                for (int v = t; v < tile_n * chunks; v += block_threads) {
                    const int ni = v / chunks, ki = v % chunks;
                    const int oc = oc_base + ni;
                    const int k8 = k0 + ki * 8;
                    uint4 value{};
                    if (oc < cout)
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
                    half2 a[thread_m], b[thread_n];
#pragma unroll
                    for (int i = 0; i < thread_m; ++i)
                        a[i] = a_shared[kk][tm * thread_m + i];
#pragma unroll
                    for (int j = 0; j < thread_n; ++j)
                        b[j] = b_shared[kk][tn * thread_n + j];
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
                    value += bias_value(bias, oc);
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
    constexpr int pair_groups = in_pairs / 4;
    __shared__ __align__(16) half image_tile[4][4][4][in_pairs][4][2];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int tiles_wide = (w + 1) / 2, tiles_high = (h + 1) / 2;
    const int tile_count = tiles_wide * tiles_high;
    const int total_tiles = batch * tile_count;
    const int tile0 = blockIdx.x * 16 + warp * 4;
    const int image0 = tile0 / tile_count;
    const int rem0 = tile0 - image0 * tile_count;
    const int row0 = rem0 / tiles_wide;
    const int col0 = rem0 - row0 * tiles_wide;
    auto tile_coords = [&](int offset, int &image, int &px, int &py) {
        int col = col0 + offset, row = row0;
        image = image0;
        if (col >= tiles_wide) {
            col -= tiles_wide;
            if (++row >= tiles_high) {
                row = 0;
                ++image;
            }
        }
        px = 2 * col;
        py = 2 * row;
    };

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
        int image, px, py;
        tile_coords(t, image, px, py);
        const half2 *in2 = reinterpret_cast<const half2 *>(input + pair * 2);
        const int stride2 = stride / 2;
        half2 rows[4][4];
        const bool interior = px >= 1 && px + 2 < w && py >= 1 && py + 2 < h;
        if (interior) {
            const half2 *base = in2 +
                ((static_cast<long long>(image) * h + (py - 1)) * w + (px - 1)) * stride2;
            const int row_step = w * stride2;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const half2 *pixel = base + r * row_step;
                const half2 d0 = pixel[0], d1 = pixel[stride2], d2 = pixel[2 * stride2],
                            d3 = pixel[3 * stride2];
                rows[r][0] = __hsub2(d0, d2);
                rows[r][1] = __hadd2(d1, d2);
                rows[r][2] = __hsub2(d2, d1);
                rows[r][3] = __hsub2(d1, d3);
            }
        } else {
            auto load = [&](int yy, int xx) -> half2 {
                const int y = py + yy - 1, x = px + xx - 1;
                if (y < 0 || y >= h || x < 0 || x >= w)
                    return __floats2half2_rn(0.0f, 0.0f);
                return in2[(static_cast<long long>(image) * h * w + static_cast<long long>(y) * w +
                            x) *
                           stride2];
            };
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const half2 d0 = load(r, 0), d1 = load(r, 1), d2 = load(r, 2), d3 = load(r, 3);
                rows[r][0] = __hsub2(d0, d2);
                rows[r][1] = __hadd2(d1, d2);
                rows[r][2] = __hsub2(d2, d1);
                rows[r][3] = __hsub2(d1, d3);
            }
        }
#pragma unroll
        for (int x = 0; x < 4; ++x) {
            *reinterpret_cast<half2 *>(&image_tile[warp][0][x][pair][t][0]) =
                __hsub2(rows[0][x], rows[2][x]);
            *reinterpret_cast<half2 *>(&image_tile[warp][1][x][pair][t][0]) =
                __hadd2(rows[1][x], rows[2][x]);
            *reinterpret_cast<half2 *>(&image_tile[warp][2][x][pair][t][0]) =
                __hsub2(rows[2][x], rows[1][x]);
            *reinterpret_cast<half2 *>(&image_tile[warp][3][x][pair][t][0]) =
                __hsub2(rows[1][x], rows[3][x]);
        }
    }
    __syncthreads();

    // Weights are laid out as [out_block][component][pair_group][out_local][4]
    // half2 pairs, so each lane streams its 8 input channels per group with one
    // 16-byte coalesced load. All blocks reuse the same small weight tensor from
    // cache, avoiding shared-memory weight staging and intra-component barriers.
    const uint4 *weights = reinterpret_cast<const uint4 *>(weight);
    // Fold the inverse Winograd transform into four output accumulators per tile
    // so the 16 transformed components do not need to be kept live simultaneously.
    float result[4][4] = {};
#pragma unroll
    for (int comp = 0; comp < 16; ++comp) {
        const int y = comp / 4, x = comp % 4;
        float mv[4] = {};
        const uint4 *weight_base =
            weights + (static_cast<long long>(blockIdx.y) * 16 + comp) * pair_groups * 32 + lane;
#pragma unroll 1
        for (int group = 0; group < pair_groups; ++group) {
            const uint4 wv = weight_base[group * 32];
            const half2 w[4] = {half2_from_bits(wv.x), half2_from_bits(wv.y),
                                half2_from_bits(wv.z), half2_from_bits(wv.w)};
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int pair = group * 4 + p;
                const uint4 iv = *reinterpret_cast<const uint4 *>(&image_tile[warp][y][x][pair][0][0]);
                mv[0] = dot2(half2_from_bits(iv.x), w[p], mv[0]);
                mv[1] = dot2(half2_from_bits(iv.y), w[p], mv[1]);
                mv[2] = dot2(half2_from_bits(iv.z), w[p], mv[2]);
                mv[3] = dot2(half2_from_bits(iv.w), w[p], mv[3]);
            }
        }
        const float cy0 = y < 3 ? 1.0f : 0.0f;
        const float cy1 = y == 0 ? 0.0f : (y == 1 ? 1.0f : -1.0f);
        const float cx0 = x < 3 ? 1.0f : 0.0f;
        const float cx1 = x == 0 ? 0.0f : (x == 1 ? 1.0f : -1.0f);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            result[t][0] += mv[t] * (cy0 * cx0);
            result[t][1] += mv[t] * (cy0 * cx1);
            result[t][2] += mv[t] * (cy1 * cx0);
            result[t][3] += mv[t] * (cy1 * cx1);
        }
    }

    const int oc = static_cast<int>(blockIdx.y) * 32 + lane;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int tile = tile0 + t;
        if (tile >= total_tiles)
            continue;
        int image, px, py;
        tile_coords(t, image, px, py);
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
