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

__device__ __forceinline__ void store_half4(half *output, size_t base, int out_offset, int oc, int cout,
                                            const float *values) {
    const size_t at = base + out_offset + oc;
    if (oc + 3 < cout && ((static_cast<size_t>(at) & 3u) == 0)) {
        uint2 packed;
        half2 *pairs = reinterpret_cast<half2 *>(&packed);
        pairs[0] = __floats2half2_rn(values[0], values[1]);
        pairs[1] = __floats2half2_rn(values[2], values[3]);
        *reinterpret_cast<uint2 *>(output + at) = packed;
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (oc + j < cout)
                output[at + j] = __float2half_rn(values[j]);
        }
    }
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

__device__ __forceinline__ int halo_weight_chunk_index(int row, int col_chunk) {
    return row * 32 + ((col_chunk ^ ((row >> 2) & 7)) << 2);
}

__device__ __forceinline__ int halo_weight_elem_index(int row, int col) {
    return row * 32 + (((col >> 2) ^ ((row >> 2) & 7)) << 2) + (col & 3);
}

// Halo-tiled scalar 1x1/3x3 convolution with double-buffered, bank-swizzled
// weight panels. Launch 256 threads with grid:
// [ceil(w/16)*ceil(h/8), ceil(cout/32), batch].
__device__ void convolve_halo(half *output, const half *input, const half *weight, int h, int w, int batch,
                              int in_stride, int cin, int cout, int out_stride, int out_offset, int kh, int kw) {
    constexpr int tile_w = 16, tile_h = 8;
    constexpr int halo_w_max = tile_w + 2, halo_h_max = tile_h + 2;
    constexpr int halo_pix_max = halo_w_max * halo_h_max;
    constexpr int k_pairs = 32, tile_n = 32;
    __shared__ __align__(16) half2 a_shared[k_pairs][halo_pix_max + 1];
    __shared__ __align__(16) half2 b_shared[2][k_pairs * tile_n];
    const int tiles_x = (w + tile_w - 1) / tile_w;
    const int tile_idx = blockIdx.x;
    const int tx_tile = tile_idx % tiles_x, ty_tile = tile_idx / tiles_x;
    const int image = blockIdx.z, t = threadIdx.x;
    const int tm = t / 8, tn = t % 8;
    const int ry = kh >> 1, rx = kw >> 1, taps = kh * kw;
    const int hw = tile_w + 2 * rx, hh = tile_h + 2 * ry, halo_pix = hw * hh;
    const int oc_start = static_cast<int>(blockIdx.y) * tile_n;
    const int px0 = tx_tile * tile_w, py0 = ty_tile * tile_h;
    const int ly = tm / 4, lx0 = (tm % 4) * 4;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < cin; k0 += 64) {
        const int k_here = min(64, cin - k0);
        const int chunks = k_here / 8, pairs_here = k_here / 2;
        for (int i = t; i < halo_pix * chunks; i += 256) {
            const int pix = i / chunks, chk = i % chunks;
            const int sy = pix / hw, sx = pix - sy * hw;
            const int gy = py0 + sy - ry, gx = px0 + sx - rx;
            uint4 value{};
            if (unsigned(gy) < unsigned(h) && unsigned(gx) < unsigned(w)) {
                const size_t gpix = (size_t(image) * h + gy) * w + gx;
                value = *reinterpret_cast<const uint4 *>(input + gpix * in_stride + k0 + chk * 8);
            }
            a_shared[chk * 4][pix] = half2_from_bits(value.x);
            a_shared[chk * 4 + 1][pix] = half2_from_bits(value.y);
            a_shared[chk * 4 + 2][pix] = half2_from_bits(value.z);
            a_shared[chk * 4 + 3][pix] = half2_from_bits(value.w);
        }
        const int weight_count = tile_n * chunks;
        const int wi = t;
        if (wi < weight_count) {
            const int ni = wi / chunks, chk = wi % chunks;
            const int oc = oc_start + ni;
            uint4 value{};
            if (oc < cout)
                value = *reinterpret_cast<const uint4 *>(weight + (static_cast<long long>(oc) * taps) * cin +
                                                         k0 + chk * 8);
            b_shared[0][halo_weight_elem_index(chk * 4, ni)] = half2_from_bits(value.x);
            b_shared[0][halo_weight_elem_index(chk * 4 + 1, ni)] = half2_from_bits(value.y);
            b_shared[0][halo_weight_elem_index(chk * 4 + 2, ni)] = half2_from_bits(value.z);
            b_shared[0][halo_weight_elem_index(chk * 4 + 3, ni)] = half2_from_bits(value.w);
        }
        __syncthreads();
        int cur = 0;
        for (int tap = 0; tap < taps; ++tap) {
            uint4 next{};
            int next_ni = 0, next_chk = 0;
            const bool has_next = tap + 1 < taps && wi < weight_count;
            if (has_next) {
                next_ni = wi / chunks;
                next_chk = wi % chunks;
                const int oc = oc_start + next_ni;
                if (oc < cout)
                    next = *reinterpret_cast<const uint4 *>(
                        weight + (static_cast<long long>(oc) * taps + tap + 1) * cin + k0 + next_chk * 8);
            }
            const int dy = tap / kw - ry, dx = tap % kw - rx;
            const int base = (ly + ry + dy) * hw + lx0 + rx + dx;
#pragma unroll 4
            for (int kk = 0; kk < pairs_here; ++kk) {
                const half2 *arow = &a_shared[kk][base];
                const half2 a0 = arow[0], a1 = arow[1], a2 = arow[2], a3 = arow[3];
                const uint4 bw = *reinterpret_cast<const uint4 *>(
                    &b_shared[cur][halo_weight_chunk_index(kk, tn)]);
                const half2 b0 = half2_from_bits(bw.x), b1 = half2_from_bits(bw.y);
                const half2 b2 = half2_from_bits(bw.z), b3 = half2_from_bits(bw.w);
                acc[0][0] = dot2(a0, b0, acc[0][0]);
                acc[0][1] = dot2(a0, b1, acc[0][1]);
                acc[0][2] = dot2(a0, b2, acc[0][2]);
                acc[0][3] = dot2(a0, b3, acc[0][3]);
                acc[1][0] = dot2(a1, b0, acc[1][0]);
                acc[1][1] = dot2(a1, b1, acc[1][1]);
                acc[1][2] = dot2(a1, b2, acc[1][2]);
                acc[1][3] = dot2(a1, b3, acc[1][3]);
                acc[2][0] = dot2(a2, b0, acc[2][0]);
                acc[2][1] = dot2(a2, b1, acc[2][1]);
                acc[2][2] = dot2(a2, b2, acc[2][2]);
                acc[2][3] = dot2(a2, b3, acc[2][3]);
                acc[3][0] = dot2(a3, b0, acc[3][0]);
                acc[3][1] = dot2(a3, b1, acc[3][1]);
                acc[3][2] = dot2(a3, b2, acc[3][2]);
                acc[3][3] = dot2(a3, b3, acc[3][3]);
            }
            if (tap + 1 < taps) {
                if (has_next) {
                    b_shared[cur ^ 1][halo_weight_elem_index(next_chk * 4, next_ni)] = half2_from_bits(next.x);
                    b_shared[cur ^ 1][halo_weight_elem_index(next_chk * 4 + 1, next_ni)] = half2_from_bits(next.y);
                    b_shared[cur ^ 1][halo_weight_elem_index(next_chk * 4 + 2, next_ni)] = half2_from_bits(next.z);
                    b_shared[cur ^ 1][halo_weight_elem_index(next_chk * 4 + 3, next_ni)] = half2_from_bits(next.w);
                }
                __syncthreads();
                cur ^= 1;
            }
        }
        __syncthreads();
    }
    const int y = py0 + ly, x0 = px0 + lx0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int x = x0 + i;
        if (x >= w || y >= h)
            continue;
        const size_t pixel = (size_t(image) * h + y) * w + x;
        const int oc = oc_start + tn * 4;
        if (oc < cout)
            store_half4(output, pixel * out_stride, out_offset, oc, cout, acc[i]);
    }
    (void)batch;
}

__device__ __forceinline__ int halo_weight64_chunk_index(int row, int col_chunk) {
    return row * 64 + ((col_chunk ^ ((row >> 2) & 15)) << 2);
}

__device__ __forceinline__ int halo_weight64_elem_index(int row, int col) {
    return row * 64 + (((col >> 2) ^ ((row >> 2) & 15)) << 2) + (col & 3);
}

// Halo-tiled scalar 1x1/3x3 convolution with 64-channel output blocks and
// double-buffered, bank-swizzled weight panels. Launch 256 threads with grid:
// [ceil(w/16)*ceil(h/8), ceil(cout/64), batch].
__device__ void convolve_halo_w64(half *output, const half *input, const half *weight, int h, int w, int batch,
                                  int in_stride, int cin, int cout, int out_stride, int out_offset, int kh, int kw) {
    constexpr int tile_w = 16, tile_h = 8;
    constexpr int halo_w_max = tile_w + 2, halo_h_max = tile_h + 2;
    constexpr int halo_pix_max = halo_w_max * halo_h_max;
    constexpr int k_pairs = 32, tile_n = 64;
    __shared__ __align__(16) half2 a_shared[k_pairs][halo_pix_max + 1];
    __shared__ __align__(16) half2 b_shared[2][k_pairs * tile_n];
    const int tiles_x = (w + tile_w - 1) / tile_w;
    const int tile_idx = blockIdx.x;
    const int tx_tile = tile_idx % tiles_x, ty_tile = tile_idx / tiles_x;
    const int image = blockIdx.z, t = threadIdx.x;
    const int tm = t / 8, tn = t % 8;
    const int ry = kh >> 1, rx = kw >> 1, taps = kh * kw;
    const int hw = tile_w + 2 * rx, hh = tile_h + 2 * ry, halo_pix = hw * hh;
    const int oc_start = static_cast<int>(blockIdx.y) * tile_n;
    const int px0 = tx_tile * tile_w, py0 = ty_tile * tile_h;
    const int ly = tm / 4, lx0 = (tm % 4) * 4;
    float acc[4][8] = {};
    for (int k0 = 0; k0 < cin; k0 += 64) {
        const int k_here = min(64, cin - k0);
        const int chunks = k_here / 8, pairs_here = k_here / 2;
        for (int i = t; i < halo_pix * chunks; i += 256) {
            const int pix = i / chunks, chk = i % chunks;
            const int sy = pix / hw, sx = pix - sy * hw;
            const int gy = py0 + sy - ry, gx = px0 + sx - rx;
            uint4 value{};
            if (unsigned(gy) < unsigned(h) && unsigned(gx) < unsigned(w)) {
                const size_t gpix = (size_t(image) * h + gy) * w + gx;
                value = *reinterpret_cast<const uint4 *>(input + gpix * in_stride + k0 + chk * 8);
            }
            a_shared[chk * 4][pix] = half2_from_bits(value.x);
            a_shared[chk * 4 + 1][pix] = half2_from_bits(value.y);
            a_shared[chk * 4 + 2][pix] = half2_from_bits(value.z);
            a_shared[chk * 4 + 3][pix] = half2_from_bits(value.w);
        }
        const int weight_count = tile_n * chunks;
        for (int wi = t; wi < weight_count; wi += 256) {
            const int ni = wi / chunks, chk = wi % chunks;
            const int oc = oc_start + ni;
            uint4 value{};
            if (oc < cout)
                value = *reinterpret_cast<const uint4 *>(weight + (static_cast<long long>(oc) * taps) * cin +
                                                         k0 + chk * 8);
            b_shared[0][halo_weight64_elem_index(chk * 4, ni)] = half2_from_bits(value.x);
            b_shared[0][halo_weight64_elem_index(chk * 4 + 1, ni)] = half2_from_bits(value.y);
            b_shared[0][halo_weight64_elem_index(chk * 4 + 2, ni)] = half2_from_bits(value.z);
            b_shared[0][halo_weight64_elem_index(chk * 4 + 3, ni)] = half2_from_bits(value.w);
        }
        __syncthreads();
        int cur = 0;
        for (int tap = 0; tap < taps; ++tap) {
            uint4 next0{}, next1{};
            int nni0 = 0, nchk0 = 0, nni1 = 0, nchk1 = 0;
            const bool has0 = tap + 1 < taps && t < weight_count;
            const bool has1 = tap + 1 < taps && t + 256 < weight_count;
            if (has0) {
                nni0 = t / chunks;
                nchk0 = t % chunks;
                const int oc = oc_start + nni0;
                if (oc < cout)
                    next0 = *reinterpret_cast<const uint4 *>(
                        weight + (static_cast<long long>(oc) * taps + tap + 1) * cin + k0 + nchk0 * 8);
            }
            if (has1) {
                nni1 = (t + 256) / chunks;
                nchk1 = (t + 256) % chunks;
                const int oc = oc_start + nni1;
                if (oc < cout)
                    next1 = *reinterpret_cast<const uint4 *>(
                        weight + (static_cast<long long>(oc) * taps + tap + 1) * cin + k0 + nchk1 * 8);
            }
            const int dy = tap / kw - ry, dx = tap % kw - rx;
            const int base = (ly + ry + dy) * hw + lx0 + rx + dx;
#pragma unroll 4
            for (int kk = 0; kk < pairs_here; ++kk) {
                const half2 *arow = &a_shared[kk][base];
                const half2 a0 = arow[0], a1 = arow[1], a2 = arow[2], a3 = arow[3];
                const uint4 bw0 = *reinterpret_cast<const uint4 *>(
                    &b_shared[cur][halo_weight64_chunk_index(kk, tn)]);
                const uint4 bw1 = *reinterpret_cast<const uint4 *>(
                    &b_shared[cur][halo_weight64_chunk_index(kk, tn + 8)]);
                const half2 bv[8] = {half2_from_bits(bw0.x), half2_from_bits(bw0.y), half2_from_bits(bw0.z),
                                     half2_from_bits(bw0.w), half2_from_bits(bw1.x), half2_from_bits(bw1.y),
                                     half2_from_bits(bw1.z), half2_from_bits(bw1.w)};
                const half2 av[4] = {a0, a1, a2, a3};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc[i][j] = dot2(av[i], bv[j], acc[i][j]);
            }
            if (tap + 1 < taps) {
                if (has0) {
                    b_shared[cur ^ 1][halo_weight64_elem_index(nchk0 * 4, nni0)] = half2_from_bits(next0.x);
                    b_shared[cur ^ 1][halo_weight64_elem_index(nchk0 * 4 + 1, nni0)] = half2_from_bits(next0.y);
                    b_shared[cur ^ 1][halo_weight64_elem_index(nchk0 * 4 + 2, nni0)] = half2_from_bits(next0.z);
                    b_shared[cur ^ 1][halo_weight64_elem_index(nchk0 * 4 + 3, nni0)] = half2_from_bits(next0.w);
                }
                if (has1) {
                    b_shared[cur ^ 1][halo_weight64_elem_index(nchk1 * 4, nni1)] = half2_from_bits(next1.x);
                    b_shared[cur ^ 1][halo_weight64_elem_index(nchk1 * 4 + 1, nni1)] = half2_from_bits(next1.y);
                    b_shared[cur ^ 1][halo_weight64_elem_index(nchk1 * 4 + 2, nni1)] = half2_from_bits(next1.z);
                    b_shared[cur ^ 1][halo_weight64_elem_index(nchk1 * 4 + 3, nni1)] = half2_from_bits(next1.w);
                }
                __syncthreads();
                cur ^= 1;
            }
        }
        __syncthreads();
    }
    const int y = py0 + ly, x0 = px0 + lx0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int x = x0 + i;
        if (x >= w || y >= h)
            continue;
        const size_t pixel = (size_t(image) * h + y) * w + x;
        const int oc0 = oc_start + tn * 4;
        const int oc1 = oc_start + 32 + tn * 4;
        if (oc0 < cout)
            store_half4(output, pixel * out_stride, out_offset, oc0, cout, acc[i]);
        if (oc1 < cout)
            store_half4(output, pixel * out_stride, out_offset, oc1, cout, acc[i] + 4);
    }
    (void)batch;
}

__device__ __forceinline__ int halo_weight16_chunk_index(int row, int col_chunk) {
    return row * 16 + ((col_chunk ^ ((row >> 2) & 3)) << 2);
}

__device__ __forceinline__ int halo_weight16_elem_index(int row, int col) {
    return row * 16 + (((col >> 2) ^ ((row >> 2) & 3)) << 2) + (col & 3);
}

// 16-channel output block variant for channel counts not divisible by 32.
__device__ void convolve_halo_n16(half *output, const half *input, const half *weight, int h, int w, int batch,
                                  int in_stride, int cin, int cout, int out_stride, int out_offset, int kh, int kw) {
    constexpr int tile_w = 16, tile_h = 16;
    constexpr int halo_w_max = tile_w + 2, halo_h_max = tile_h + 2;
    constexpr int halo_pix_max = halo_w_max * halo_h_max;
    constexpr int k_pairs = 32, tile_n = 16;
    __shared__ __align__(16) half2 a_shared[k_pairs][halo_pix_max + 1];
    __shared__ __align__(16) half2 b_shared[2][k_pairs * tile_n];
    const int tiles_x = (w + tile_w - 1) / tile_w;
    const int tile_idx = blockIdx.x;
    const int tx_tile = tile_idx % tiles_x, ty_tile = tile_idx / tiles_x;
    const int image = blockIdx.z, t = threadIdx.x;
    const int tn = t & 3, tm = t >> 2;
    const int ry = kh >> 1, rx = kw >> 1, taps = kh * kw;
    const int hw = tile_w + 2 * rx, hh = tile_h + 2 * ry, halo_pix = hw * hh;
    const int oc_start = static_cast<int>(blockIdx.y) * tile_n;
    const int px0 = tx_tile * tile_w, py0 = ty_tile * tile_h;
    const int ly = tm / 4, lx0 = (tm % 4) * 4;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < cin; k0 += 64) {
        const int k_here = min(64, cin - k0);
        const int chunks = k_here / 8, pairs_here = k_here / 2;
        for (int i = t; i < halo_pix * chunks; i += 256) {
            const int pix = i / chunks, chk = i % chunks;
            const int sy = pix / hw, sx = pix - sy * hw;
            const int gy = py0 + sy - ry, gx = px0 + sx - rx;
            uint4 value{};
            if (unsigned(gy) < unsigned(h) && unsigned(gx) < unsigned(w)) {
                const size_t gpix = (size_t(image) * h + gy) * w + gx;
                value = *reinterpret_cast<const uint4 *>(input + gpix * in_stride + k0 + chk * 8);
            }
            a_shared[chk * 4][pix] = half2_from_bits(value.x);
            a_shared[chk * 4 + 1][pix] = half2_from_bits(value.y);
            a_shared[chk * 4 + 2][pix] = half2_from_bits(value.z);
            a_shared[chk * 4 + 3][pix] = half2_from_bits(value.w);
        }
        const int weight_count = tile_n * chunks;
        if (t < weight_count) {
            const int ni = t / chunks, chk = t % chunks;
            const int oc = oc_start + ni;
            uint4 value{};
            if (oc < cout)
                value = *reinterpret_cast<const uint4 *>(weight + (static_cast<long long>(oc) * taps) * cin +
                                                         k0 + chk * 8);
            b_shared[0][halo_weight16_elem_index(chk * 4, ni)] = half2_from_bits(value.x);
            b_shared[0][halo_weight16_elem_index(chk * 4 + 1, ni)] = half2_from_bits(value.y);
            b_shared[0][halo_weight16_elem_index(chk * 4 + 2, ni)] = half2_from_bits(value.z);
            b_shared[0][halo_weight16_elem_index(chk * 4 + 3, ni)] = half2_from_bits(value.w);
        }
        __syncthreads();
        int cur = 0;
        for (int tap = 0; tap < taps; ++tap) {
            uint4 next{};
            int next_ni = 0, next_chk = 0;
            const bool has_next = tap + 1 < taps && t < weight_count;
            if (has_next) {
                next_ni = t / chunks;
                next_chk = t % chunks;
                const int oc = oc_start + next_ni;
                if (oc < cout)
                    next = *reinterpret_cast<const uint4 *>(
                        weight + (static_cast<long long>(oc) * taps + tap + 1) * cin + k0 + next_chk * 8);
            }
            const int dy = tap / kw - ry, dx = tap % kw - rx;
            const int base = (ly + ry + dy) * hw + lx0 + rx + dx;
#pragma unroll 4
            for (int kk = 0; kk < pairs_here; ++kk) {
                const half2 *arow = &a_shared[kk][base];
                const half2 a0 = arow[0], a1 = arow[1], a2 = arow[2], a3 = arow[3];
                const uint4 bw = *reinterpret_cast<const uint4 *>(
                    &b_shared[cur][halo_weight16_chunk_index(kk, tn)]);
                const half2 b0 = half2_from_bits(bw.x), b1 = half2_from_bits(bw.y);
                const half2 b2 = half2_from_bits(bw.z), b3 = half2_from_bits(bw.w);
                acc[0][0] = dot2(a0, b0, acc[0][0]);
                acc[0][1] = dot2(a0, b1, acc[0][1]);
                acc[0][2] = dot2(a0, b2, acc[0][2]);
                acc[0][3] = dot2(a0, b3, acc[0][3]);
                acc[1][0] = dot2(a1, b0, acc[1][0]);
                acc[1][1] = dot2(a1, b1, acc[1][1]);
                acc[1][2] = dot2(a1, b2, acc[1][2]);
                acc[1][3] = dot2(a1, b3, acc[1][3]);
                acc[2][0] = dot2(a2, b0, acc[2][0]);
                acc[2][1] = dot2(a2, b1, acc[2][1]);
                acc[2][2] = dot2(a2, b2, acc[2][2]);
                acc[2][3] = dot2(a2, b3, acc[2][3]);
                acc[3][0] = dot2(a3, b0, acc[3][0]);
                acc[3][1] = dot2(a3, b1, acc[3][1]);
                acc[3][2] = dot2(a3, b2, acc[3][2]);
                acc[3][3] = dot2(a3, b3, acc[3][3]);
            }
            if (tap + 1 < taps) {
                if (has_next) {
                    b_shared[cur ^ 1][halo_weight16_elem_index(next_chk * 4, next_ni)] = half2_from_bits(next.x);
                    b_shared[cur ^ 1][halo_weight16_elem_index(next_chk * 4 + 1, next_ni)] =
                        half2_from_bits(next.y);
                    b_shared[cur ^ 1][halo_weight16_elem_index(next_chk * 4 + 2, next_ni)] =
                        half2_from_bits(next.z);
                    b_shared[cur ^ 1][halo_weight16_elem_index(next_chk * 4 + 3, next_ni)] =
                        half2_from_bits(next.w);
                }
                __syncthreads();
                cur ^= 1;
            }
        }
        __syncthreads();
    }
    const int y = py0 + ly, x0 = px0 + lx0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int x = x0 + i;
        if (x >= w || y >= h)
            continue;
        const size_t pixel = (size_t(image) * h + y) * w + x;
        const int oc = oc_start + tn * 4;
        if (oc < cout)
            store_half4(output, pixel * out_stride, out_offset, oc, cout, acc[i]);
    }
    (void)batch;
}

} // namespace pgrt_non_matmul
