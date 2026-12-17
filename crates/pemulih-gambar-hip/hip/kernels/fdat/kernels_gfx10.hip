// FDAT scalar/non-matmul HIP kernels for gfx10 and PGRT_HIP_VARIANT=no-matmul.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "common.hpp"

extern "C" __global__ void fdat_gram(float *partial, const half *q, const half *k, int batch, int heads, int area) {
    fdat_gram_scalar_impl(partial, q, k, batch, heads, area);
}

namespace {

__device__ __forceinline__ half2 fdat_h2_from_bits(unsigned int bits) {
    return __builtin_bit_cast(half2, bits);
}

template <class OutT, bool Gelu>
__device__ void gemm_scalar(OutT *out, const half *in, const half *weight, int rows, int in_stride, int cin,
                            int cout, int out_stride, int accumulate) {
    constexpr int block_threads = 128;
    constexpr int thread_m = 4, thread_n = 4;
    constexpr int tile_n = 8 * thread_n;
    constexpr int tile_m = (block_threads / 8) * thread_m;
    constexpr int k_tile = 64, k_pairs = k_tile / 2;
    __shared__ __align__(16) half2 a_shared[k_pairs][tile_m + 1];
    __shared__ __align__(16) half2 b_shared[k_pairs][tile_n + 1];
    const int m_base = blockIdx.x * tile_m;
    if (m_base >= rows)
        return;
    const int t = threadIdx.x;
    const int tm = t / 8, tn = t % 8;
    const int n_local = tn * thread_n;
    const int channel_block = (cout + (int)gridDim.y - 1) / (int)gridDim.y;
    const int oc_start = (int)blockIdx.y * channel_block;
    const int oc_end = min(cout, oc_start + channel_block);
    for (int oc_base = oc_start; oc_base < oc_end; oc_base += tile_n) {
        float acc[thread_m][thread_n] = {};
        for (int k0 = 0; k0 < cin; k0 += k_tile) {
            const int chunks = min(k_tile, cin - k0) / 8;
            for (int v = t; v < tile_m * chunks; v += block_threads) {
                const int mi = v / chunks, ki = v % chunks;
                const int global_m = m_base + mi;
                const int k8 = k0 + ki * 8;
                uint4 value{};
                if (global_m < rows)
                    value = *reinterpret_cast<const uint4 *>(in + (long long)global_m * in_stride + k8);
                a_shared[ki * 4][mi] = fdat_h2_from_bits(value.x);
                a_shared[ki * 4 + 1][mi] = fdat_h2_from_bits(value.y);
                a_shared[ki * 4 + 2][mi] = fdat_h2_from_bits(value.z);
                a_shared[ki * 4 + 3][mi] = fdat_h2_from_bits(value.w);
            }
            for (int v = t; v < tile_n * chunks; v += block_threads) {
                const int ni = v / chunks, ki = v % chunks;
                const int oc = oc_base + ni;
                const int k8 = k0 + ki * 8;
                uint4 value{};
                if (oc < oc_end)
                    value = *reinterpret_cast<const uint4 *>(weight + (long long)oc * cin + k8);
                b_shared[ki * 4][ni] = fdat_h2_from_bits(value.x);
                b_shared[ki * 4 + 1][ni] = fdat_h2_from_bits(value.y);
                b_shared[ki * 4 + 2][ni] = fdat_h2_from_bits(value.z);
                b_shared[ki * 4 + 3][ni] = fdat_h2_from_bits(value.w);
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
                        acc[i][j] = amd_mixed_dot(a[i], b[j], acc[i][j], false);
            }
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < thread_m; ++i) {
            const int pixel = m_base + tm * thread_m + i;
            if (pixel >= rows)
                continue;
#pragma unroll
            for (int j = 0; j < thread_n; ++j) {
                const int oc = oc_base + n_local + j;
                if (oc >= oc_end)
                    continue;
                float value = acc[i][j];
                if constexpr (sizeof(OutT) == 2) {
                    if constexpr (Gelu)
                        value = gelu_half(value);
                    out[(long long)pixel * out_stride + oc] = __float2half_rn(value);
                } else {
                    float *dst = reinterpret_cast<float *>(out) + (long long)pixel * out_stride + oc;
                    if (accumulate)
                        value += *dst;
                    *dst = value;
                }
            }
        }
    }
}

__device__ void conv3_scalar(half *out, const half *in, const half *weight, int h, int w, int batch, int in_stride,
                             int cin, int cout, int out_stride) {
    constexpr int block_threads = 128;
    constexpr int thread_m = 4, thread_n = 4;
    constexpr int tile_n = 8 * thread_n;
    constexpr int tile_m = (block_threads / 8) * thread_m;
    constexpr int k_tile = 64, k_pairs = k_tile / 2;
    __shared__ __align__(16) half2 a_shared[k_pairs][tile_m + 1];
    __shared__ __align__(16) half2 b_shared[k_pairs][tile_n + 1];
    __shared__ int2 coords[tile_m];
    const int sites = batch * h * w;
    const int m_base = blockIdx.x * tile_m;
    if (m_base >= sites)
        return;
    const int t = threadIdx.x;
    const int tm = t / 8, tn = t % 8;
    const int n_local = tn * thread_n;
    if (t < tile_m) {
        const int pixel = m_base + t;
        coords[t] = pixel < sites ? make_int2(pixel % w, (pixel / w) % h) : make_int2(-100, -100);
    }
    __syncthreads();
    const int channel_block = (cout + (int)gridDim.y - 1) / (int)gridDim.y;
    const int oc_start = (int)blockIdx.y * channel_block;
    const int oc_end = min(cout, oc_start + channel_block);
    for (int oc_base = oc_start; oc_base < oc_end; oc_base += tile_n) {
        float acc[thread_m][thread_n] = {};
#pragma unroll
        for (int tap = 0; tap < 9; ++tap) {
            const int dy = tap / 3 - 1, dx = tap % 3 - 1;
            for (int k0 = 0; k0 < cin; k0 += k_tile) {
                const int chunks = min(k_tile, cin - k0) / 8;
                for (int v = t; v < tile_m * chunks; v += block_threads) {
                    const int mi = v / chunks, ki = v % chunks;
                    const int global_m = m_base + mi;
                    const int k8 = k0 + ki * 8;
                    uint4 value{};
                    if (global_m < sites) {
                        const int2 c = coords[mi];
                        const int nx = c.x + dx, ny = c.y + dy;
                        if (nx >= 0 && nx < w && ny >= 0 && ny < h)
                            value = *reinterpret_cast<const uint4 *>(
                                in + (long long)(global_m + dy * w + dx) * in_stride + k8);
                    }
                    a_shared[ki * 4][mi] = fdat_h2_from_bits(value.x);
                    a_shared[ki * 4 + 1][mi] = fdat_h2_from_bits(value.y);
                    a_shared[ki * 4 + 2][mi] = fdat_h2_from_bits(value.z);
                    a_shared[ki * 4 + 3][mi] = fdat_h2_from_bits(value.w);
                }
                for (int v = t; v < tile_n * chunks; v += block_threads) {
                    const int ni = v / chunks, ki = v % chunks;
                    const int oc = oc_base + ni;
                    const int k8 = k0 + ki * 8;
                    uint4 value{};
                    if (oc < oc_end)
                        value = *reinterpret_cast<const uint4 *>(
                            weight + ((long long)oc * 9 + tap) * cin + k8);
                    b_shared[ki * 4][ni] = fdat_h2_from_bits(value.x);
                    b_shared[ki * 4 + 1][ni] = fdat_h2_from_bits(value.y);
                    b_shared[ki * 4 + 2][ni] = fdat_h2_from_bits(value.z);
                    b_shared[ki * 4 + 3][ni] = fdat_h2_from_bits(value.w);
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
                            acc[i][j] = amd_mixed_dot(a[i], b[j], acc[i][j], false);
                }
                __syncthreads();
            }
        }
#pragma unroll
        for (int i = 0; i < thread_m; ++i) {
            const int pixel = m_base + tm * thread_m + i;
            if (pixel >= sites)
                continue;
#pragma unroll
            for (int j = 0; j < thread_n; ++j) {
                const int oc = oc_base + n_local + j;
                if (oc >= oc_end)
                    continue;
                out[(long long)pixel * out_stride + oc] = __float2half_rn(acc[i][j]);
            }
        }
    }
}

} // namespace


template <int OutTiles>
__device__ void gemm_pair_scalar(float *out, const half *in, const half *w0, const half *w1, int rows, int in_stride,
                                 int cin, int cout, int out_stride) {
    constexpr int block_threads = 128;
    constexpr int thread_m = 4, thread_n = 4;
    constexpr int tile_n = 8 * thread_n;
    constexpr int tile_m = (block_threads / 8) * thread_m;
    constexpr int k_tile = 64, k_pairs = k_tile / 2;
    __shared__ __align__(16) half2 a_shared[k_pairs][tile_m + 1];
    __shared__ __align__(16) half2 b_shared[k_pairs][tile_n + 1];
    const int m_base = blockIdx.x * tile_m;
    if (m_base >= rows)
        return;
    const int t = threadIdx.x;
    const int tm = t / 8, tn = t % 8;
    const int n_local = tn * thread_n;
    const int channel_block = (cout + (int)gridDim.y - 1) / (int)gridDim.y;
    const int oc_start = (int)blockIdx.y * channel_block;
    const int oc_end = min(cout, oc_start + channel_block);
    for (int oc_base = oc_start; oc_base < oc_end; oc_base += tile_n) {
        float acc[thread_m][thread_n] = {};
        for (int part = 0; part < 2; ++part) {
            const half *weight = part == 0 ? w0 : w1;
            const int in_off = part * cin;
            for (int k0 = 0; k0 < cin; k0 += k_tile) {
                const int chunks = min(k_tile, cin - k0) / 8;
                for (int v = t; v < tile_m * chunks; v += block_threads) {
                    const int mi = v / chunks, ki = v % chunks;
                    const int global_m = m_base + mi;
                    const int k8 = k0 + ki * 8;
                    uint4 value{};
                    if (global_m < rows)
                        value = *reinterpret_cast<const uint4 *>(
                            in + (long long)global_m * in_stride + in_off + k8);
                    a_shared[ki * 4][mi] = fdat_h2_from_bits(value.x);
                    a_shared[ki * 4 + 1][mi] = fdat_h2_from_bits(value.y);
                    a_shared[ki * 4 + 2][mi] = fdat_h2_from_bits(value.z);
                    a_shared[ki * 4 + 3][mi] = fdat_h2_from_bits(value.w);
                }
                for (int v = t; v < tile_n * chunks; v += block_threads) {
                    const int ni = v / chunks, ki = v % chunks;
                    const int oc = oc_base + ni;
                    const int k8 = k0 + ki * 8;
                    uint4 value{};
                    if (oc < oc_end)
                        value = *reinterpret_cast<const uint4 *>(weight + (long long)oc * cin + k8);
                    b_shared[ki * 4][ni] = fdat_h2_from_bits(value.x);
                    b_shared[ki * 4 + 1][ni] = fdat_h2_from_bits(value.y);
                    b_shared[ki * 4 + 2][ni] = fdat_h2_from_bits(value.z);
                    b_shared[ki * 4 + 3][ni] = fdat_h2_from_bits(value.w);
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
                            acc[i][j] = amd_mixed_dot(a[i], b[j], acc[i][j], false);
                }
                __syncthreads();
            }
        }
#pragma unroll
        for (int i = 0; i < thread_m; ++i) {
            const int pixel = m_base + tm * thread_m + i;
            if (pixel >= rows)
                continue;
#pragma unroll
            for (int j = 0; j < thread_n; ++j) {
                const int oc = oc_base + n_local + j;
                if (oc >= oc_end)
                    continue;
                out[(long long)pixel * out_stride + oc] = acc[i][j];
            }
        }
    }
}
extern "C" __global__ void fdat_gemm_h_4(half *out, const half *in, const half *weight, int rows,
                                      int in_stride, int cin, int cout, int out_stride) {
    gemm_scalar<half, false>(out, in, weight, rows, in_stride, cin, cout, out_stride, 0);
}

extern "C" __global__ void fdat_gemm_gelu_4(half *out, const half *in, const half *weight, int rows,
                                         int in_stride, int cin, int cout, int out_stride) {
    gemm_scalar<half, true>(out, in, weight, rows, in_stride, cin, cout, out_stride, 0);
}

extern "C" __global__ void fdat_gemm_f32_4(float *out, const half *in, const half *weight, int rows,
                                        int in_stride, int cin, int cout, int out_stride, int accumulate) {
    gemm_scalar<float, false>(out, in, weight, rows, in_stride, cin, cout, out_stride, accumulate);
}

extern "C" __global__ void fdat_gemm_f32_pair_4(float *out, const half *in, const half *w0,
                                             const half *w1, int rows, int in_stride, int cin, int cout,
                                             int out_stride) {
    gemm_pair_scalar<4>(out, in, w0, w1, rows, in_stride, cin, cout, out_stride);
}

extern "C" __global__ void fdat_gemm_h_6(half *out, const half *in, const half *weight, int rows,
                                      int in_stride, int cin, int cout, int out_stride) {
    gemm_scalar<half, false>(out, in, weight, rows, in_stride, cin, cout, out_stride, 0);
}

extern "C" __global__ void fdat_gemm_gelu_6(half *out, const half *in, const half *weight, int rows,
                                         int in_stride, int cin, int cout, int out_stride) {
    gemm_scalar<half, true>(out, in, weight, rows, in_stride, cin, cout, out_stride, 0);
}

extern "C" __global__ void fdat_gemm_f32_6(float *out, const half *in, const half *weight, int rows,
                                        int in_stride, int cin, int cout, int out_stride, int accumulate) {
    gemm_scalar<float, false>(out, in, weight, rows, in_stride, cin, cout, out_stride, accumulate);
}

extern "C" __global__ void fdat_gemm_f32_pair_6(float *out, const half *in, const half *w0,
                                             const half *w1, int rows, int in_stride, int cin, int cout,
                                             int out_stride) {
    gemm_pair_scalar<6>(out, in, w0, w1, rows, in_stride, cin, cout, out_stride);
}

extern "C" __global__ void fdat_gemm_h_8(half *out, const half *in, const half *weight, int rows,
                                      int in_stride, int cin, int cout, int out_stride) {
    gemm_scalar<half, false>(out, in, weight, rows, in_stride, cin, cout, out_stride, 0);
}

extern "C" __global__ void fdat_gemm_gelu_8(half *out, const half *in, const half *weight, int rows,
                                         int in_stride, int cin, int cout, int out_stride) {
    gemm_scalar<half, true>(out, in, weight, rows, in_stride, cin, cout, out_stride, 0);
}

extern "C" __global__ void fdat_gemm_f32_8(float *out, const half *in, const half *weight, int rows,
                                        int in_stride, int cin, int cout, int out_stride, int accumulate) {
    gemm_scalar<float, false>(out, in, weight, rows, in_stride, cin, cout, out_stride, accumulate);
}

extern "C" __global__ void fdat_gemm_f32_pair_8(float *out, const half *in, const half *w0,
                                             const half *w1, int rows, int in_stride, int cin, int cout,
                                             int out_stride) {
    gemm_pair_scalar<8>(out, in, w0, w1, rows, in_stride, cin, cout, out_stride);
}


extern "C" __global__ void fdat_conv3(half *out, const half *in, const half *weight, int h, int w, int batch,
                                      int in_stride, int cin, int cout, int out_stride) {
    conv3_scalar(out, in, weight, h, w, batch, in_stride, cin, cout, out_stride);
}


extern "C" __global__ void fdat_spatial_attn(half *q, const half *k, const half *v, const float *table, int batch,
                                             int h, int w, int S, int heads) {
    __shared__ float sk[64][32];
    __shared__ float sv[64][32];
    const int win = blockIdx.x;
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    const int columns = (w + 7) / 8;
    const int y0 = (win / columns) * 8;
    const int x0 = (win % columns) * 8;
    const int tid = threadIdx.x;
    for (int idx = tid; idx < 64 * 32; idx += 64) {
        const int t = idx >> 5;
        const int c = idx & 31;
        const int y = y0 + (t >> 3);
        const int x = x0 + (t & 7);
        float kv = 0.0f, vv = 0.0f;
        if (y < h && x < w) {
            const long long tok = ((long long)b * h + y) * w + x;
            const long long at = tok * S + head * 32 + c;
            kv = __half2float(k[at]);
            vv = __half2float(v[at]);
        }
        sk[t][c] = kv;
        sv[t][c] = vv;
    }
    __syncthreads();
    const int y = y0 + (tid >> 3);
    const int x = x0 + (tid & 7);
    if (y >= h || x >= w)
        return;
    const long long tok = ((long long)b * h + y) * w + x;
    const long long base = tok * S + head * 32;
    float qv[30] = {};
    float out[30] = {};
#pragma unroll
    for (int d = 0; d < 30; ++d)
        qv[d] = __half2float(q[base + d]);
    float score[64];
    float top = -inf_f();
    const float *bias = table + ((long long)head * 64 + tid) * 64;
    for (int j = 0; j < 64; ++j) {
        float dot = 0.0f;
#pragma unroll
        for (int d = 0; d < 30; ++d)
            dot += qv[d] * sk[j][d];
        score[j] = dot * FDAT_ATTN_SCALE + bias[j];
        top = fmaxf(top, score[j]);
    }
    float sum = 0.0f;
    for (int j = 0; j < 64; ++j) {
        score[j] = __expf(score[j] - top);
        sum += score[j];
    }
    for (int j = 0; j < 64; ++j) {
#pragma unroll
        for (int d = 0; d < 30; ++d)
            out[d] += score[j] * sv[j][d];
    }
    const float inv = 1.0f / sum;
#pragma unroll
    for (int d = 0; d < 30; ++d)
        q[base + d] = __float2half_rn(out[d] * inv);
    q[base + 30] = __float2half_rn(0.0f);
    q[base + 31] = __float2half_rn(0.0f);
}


extern "C" __global__ void fdat_channel_apply(half *out, const half *v, const float *attn, int batch, int heads,
                                              int area) {
    __shared__ float vs[128 * 32];
    __shared__ float as[900];
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int S = 32 * heads;
    const int base = blockIdx.x * 128;
    const int count = min(128, area - base);
    const float *am = attn + ((long long)b * heads + head) * 900;
    const half *src = v + ((long long)b * area + base) * S + head * 32;
    half *dst = out + ((long long)b * area + base) * S + head * 32;
    for (int idx = tid; idx < 900; idx += 256)
        as[idx] = am[idx];
    for (int idx = tid; idx < count * 32; idx += 256) {
        const int t = idx >> 5, c = idx & 31;
        vs[idx] = __half2float(src[(long long)t * S + c]);
    }
    __syncthreads();
    for (int t = tid >> 5; t < count; t += 8) {
        float val = 0.0f;
        if (lane < 30) {
            for (int j = 0; j < 30; ++j)
                val += as[lane * 30 + j] * vs[t * 32 + j];
        }
        dst[(long long)t * S + lane] = __float2half_rn(val);
    }
}

extern "C" __global__ void fdat_upsample_gelu(half *out, const half *in, const half *weight, const float *bias,
                                              int n, int h, int w, int slots) {
    const long long total = (long long)n * (2 * h) * (2 * w) * slots;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;
    const int slot = int(idx % slots);
    const long long out_pixel = idx / slots;
    const int ox = int(out_pixel % (2 * w));
    const long long rem = out_pixel / (2 * w);
    const int oy = int(rem % (2 * h));
    const int b = int(rem / (2 * h));
    const int py = oy & 1, px = ox & 1;
    const int iy = oy >> 1, ix = ox >> 1;
    const int phase = py * 2 + px;
    float acc = 0.0f;
#pragma unroll
    for (int ty = 0; ty < 2; ++ty) {
#pragma unroll
        for (int tx = 0; tx < 2; ++tx) {
            const int y = iy + py - 1 + ty;
            const int x = ix + px - 1 + tx;
            if (y < 0 || y >= h || x < 0 || x >= w)
                continue;
            const int matrix = phase * 4 + ty * 2 + tx;
            const half *row = weight + (long long)(matrix * slots + slot) * slots;
            const half *src = in + (((long long)b * h + y) * w + x) * slots;
            for (int k = 0; k < slots; k += 2) {
                const half2 a = *reinterpret_cast<const half2 *>(src + k);
                const half2 bb = *reinterpret_cast<const half2 *>(row + k);
                acc = amd_mixed_dot(a, bb, acc, false);
            }
        }
    }
    out[idx] = __float2half_rn(gelu_half(acc + bias[slot]));
}

extern "C" __global__ void fdat_upsample_rgb(half *out, const half *in, const half *weight, const float *bias, int n,
                                             int h, int w, int slots) {
    const long long total = (long long)n * (2 * h) * (2 * w);
    const long long pixel = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= total)
        return;
    const int ox = int(pixel % (2 * w));
    const long long rem = pixel / (2 * w);
    const int oy = int(rem % (2 * h));
    const int b = int(rem / (2 * h));
    const int py = oy & 1, px = ox & 1;
    const int iy = oy >> 1, ix = ox >> 1;
    float acc[3] = {};
#pragma unroll
    for (int ty = 0; ty < 2; ++ty) {
#pragma unroll
        for (int tx = 0; tx < 2; ++tx) {
            const int y = iy + py - 1 + ty;
            const int x = ix + px - 1 + tx;
            if (y < 0 || y >= h || x < 0 || x >= w)
                continue;
            const half *src = in + (((long long)b * h + y) * w + x) * slots;
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const int wrow = (((ty * 2 + py) * 3 + px + tx) * 2 + px) * 4 + c;
                const half *row = weight + (long long)wrow * slots;
                for (int k = 0; k < slots; k += 2) {
                    const half2 a = *reinterpret_cast<const half2 *>(src + k);
                    const half2 bb = *reinterpret_cast<const half2 *>(row + k);
                    acc[c] = amd_mixed_dot(a, bb, acc[c], false);
                }
            }
        }
    }
    half *dst = out + pixel * 8;
#pragma unroll
    for (int c = 0; c < 3; ++c)
        dst[c] = __float2half_rn(acc[c] + bias[c]);
#pragma unroll
    for (int c = 3; c < 8; ++c)
        dst[c] = __float2half_rn(0.0f);
}

#include "../../tiling/kernels.hip"
#include "fp32.hip"
