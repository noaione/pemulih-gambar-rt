// DAT2 scalar/non-matmul HIP kernels for gfx10 and PGRT_HIP_VARIANT=no-matmul.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "common.hpp"

namespace {

__device__ __forceinline__ half2 h2_from_bits(unsigned int bits) {
    return __builtin_bit_cast(half2, bits);
}

template <class OutT, bool Gelu>
__device__ void gemm_scalar(OutT *out, const half *in, const half *weight, const float *bias, int rows,
                            int in_stride, int cin, int cout, int out_stride, int accumulate) {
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
                a_shared[ki * 4][mi] = h2_from_bits(value.x);
                a_shared[ki * 4 + 1][mi] = h2_from_bits(value.y);
                a_shared[ki * 4 + 2][mi] = h2_from_bits(value.z);
                a_shared[ki * 4 + 3][mi] = h2_from_bits(value.w);
            }
            for (int v = t; v < tile_n * chunks; v += block_threads) {
                const int ni = v / chunks, ki = v % chunks;
                const int oc = oc_base + ni;
                const int k8 = k0 + ki * 8;
                uint4 value{};
                if (oc < oc_end)
                    value = *reinterpret_cast<const uint4 *>(weight + (long long)oc * cin + k8);
                b_shared[ki * 4][ni] = h2_from_bits(value.x);
                b_shared[ki * 4 + 1][ni] = h2_from_bits(value.y);
                b_shared[ki * 4 + 2][ni] = h2_from_bits(value.z);
                b_shared[ki * 4 + 3][ni] = h2_from_bits(value.w);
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
                float value = acc[i][j] + bias[oc];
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
                    a_shared[ki * 4][mi] = h2_from_bits(value.x);
                    a_shared[ki * 4 + 1][mi] = h2_from_bits(value.y);
                    a_shared[ki * 4 + 2][mi] = h2_from_bits(value.z);
                    a_shared[ki * 4 + 3][mi] = h2_from_bits(value.w);
                }
                for (int v = t; v < tile_n * chunks; v += block_threads) {
                    const int ni = v / chunks, ki = v % chunks;
                    const int oc = oc_base + ni;
                    const int k8 = k0 + ki * 8;
                    uint4 value{};
                    if (oc < oc_end)
                        value = *reinterpret_cast<const uint4 *>(
                            weight + ((long long)oc * 9 + tap) * cin + k8);
                    b_shared[ki * 4][ni] = h2_from_bits(value.x);
                    b_shared[ki * 4 + 1][ni] = h2_from_bits(value.y);
                    b_shared[ki * 4 + 2][ni] = h2_from_bits(value.z);
                    b_shared[ki * 4 + 3][ni] = h2_from_bits(value.w);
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

template <bool Shifted>
__device__ void spatial_attn_scalar(half *out, const half *qkv, const float *table, int n, int h, int w, int h_sp,
                                    int w_sp, int shift_y, int shift_x, int padded_h, int padded_w, int head_base) {
    __shared__ half ksh[256 * 32];
    __shared__ half vsh[256 * 32];
    __shared__ unsigned char regs[256];
    const int win = blockIdx.x;
    const int windows_w = padded_w / w_sp;
    const int y0 = (win / windows_w) * h_sp;
    const int x0 = (win - (win / windows_w) * windows_w) * w_sp;
    const int head_local = blockIdx.y;
    const int head_slot = (head_base + head_local) * 32;
    const int batch = blockIdx.z;
    if (batch >= n)
        return;
    const int tid = threadIdx.x;
    if constexpr (Shifted) {
        const int y_roll = y0 + tid / w_sp;
        const int x_roll = x0 + tid % w_sp;
        regs[tid] = static_cast<unsigned char>(
            attn_region(y_roll, padded_h, h_sp, shift_y) * 3 + attn_region(x_roll, padded_w, w_sp, shift_x));
    }
    const long long plane = (long long)n * h * w * 192;
    const half *qbase = qkv + (long long)batch * h * w * 192;
    const half *kbase = qbase + plane;
    const half *vbase = qbase + 2 * plane;
    {
        const int ky = tid / w_sp;
        const int kx = tid - ky * w_sp;
        int py = y0 + ky, px = x0 + kx;
        if constexpr (Shifted) {
            py += shift_y;
            px += shift_x;
            if (py >= padded_h)
                py -= padded_h;
            if (px >= padded_w)
                px -= padded_w;
        }
        const bool valid = py < h && px < w;
        const long long pix = (long long)py * w + px;
        for (int c = 0; c < 32; ++c) {
            if (valid && c < 30) {
                ksh[tid * 32 + c] = kbase[pix * 192 + head_slot + c];
                vsh[tid * 32 + c] = vbase[pix * 192 + head_slot + c];
            } else {
                ksh[tid * 32 + c] = __float2half_rn(0.0f);
                vsh[tid * 32 + c] = __float2half_rn(0.0f);
            }
        }
    }
    __syncthreads();
    const int qy = tid / w_sp;
    const int qx = tid - qy * w_sp;
    int py = y0 + qy, px = x0 + qx;
    if constexpr (Shifted) {
        py += shift_y;
        px += shift_x;
        if (py >= padded_h)
            py -= padded_h;
        if (px >= padded_w)
            px -= padded_w;
    }
    const bool valid_q = py < h && px < w;
    float qv[30];
    for (int d = 0; d < 30; ++d)
        qv[d] = 0.0f;
    if (valid_q) {
        const long long pix = (long long)py * w + px;
        for (int d = 0; d < 30; ++d)
            qv[d] = __half2float(qbase[pix * 192 + head_slot + d]);
    }
    const int tw = 2 * w_sp - 1;
    const int base_q = (qy + h_sp - 1) * tw + (qx + w_sp - 1);
    const unsigned char regq = Shifted ? regs[tid] : 0;
    float o[30];
    for (int d = 0; d < 30; ++d)
        o[d] = 0.0f;
    float m = -inf_f();
    float l = 0.0f;
    for (int j = 0; j < 256; ++j) {
        float dot = 0.0f;
        for (int d = 0; d < 30; ++d)
            dot += qv[d] * __half2float(ksh[j * 32 + d]);
        const int ky = j / w_sp;
        const int kx = j - ky * w_sp;
        const int idx = base_q - (ky * tw + kx);
        float score = dot * DAT2_ATTN_SCALE + table[(long long)idx * 3 + head_local];
        if constexpr (Shifted) {
            if (regq != regs[j])
                score -= 100.0f;
        }
        if (score > m) {
            const float alpha = expf(m - score);
            l *= alpha;
            for (int d = 0; d < 30; ++d)
                o[d] *= alpha;
            m = score;
        }
        const float pval = expf(score - m);
        l += pval;
        for (int d = 0; d < 30; ++d)
            o[d] += pval * __half2float(vsh[j * 32 + d]);
    }
    if (!valid_q)
        return;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    const long long pix = (long long)batch * h * w + (long long)py * w + px;
    half *dst = out + pix * 192 + head_slot;
    for (int d = 0; d < 30; ++d)
        dst[d] = __float2half_rn(o[d] * inv);
    dst[30] = __float2half_rn(0.0f);
    dst[31] = __float2half_rn(0.0f);
}

} // namespace

extern "C" __global__ void dat2_gemm_gelu_h(half *out, const half *in, const half *weight, const float *bias,
                                            int rows, int in_stride, int cin, int cout, int out_stride) {
    gemm_scalar<half, true>(out, in, weight, bias, rows, in_stride, cin, cout, out_stride, 0);
}

extern "C" __global__ void dat2_gemm_f32(float *out, const half *in, const half *weight, const float *bias,
                                         int rows, int in_stride, int cin, int cout, int out_stride,
                                         int accumulate) {
    gemm_scalar<float, false>(out, in, weight, bias, rows, in_stride, cin, cout, out_stride, accumulate);
}

extern "C" __global__ void dat2_qkv(half *out, const half *in, const half *weight, const float *bias, int rows,
                                    int cin) {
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
    const int cout = 576;
    const int channel_block = (cout + (int)gridDim.y - 1) / (int)gridDim.y;
    const int oc_start = (int)blockIdx.y * channel_block;
    const int oc_end = min(cout, oc_start + channel_block);
    const long long plane_stride = (long long)rows * 192;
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
                    value = *reinterpret_cast<const uint4 *>(in + (long long)global_m * cin + k8);
                a_shared[ki * 4][mi] = h2_from_bits(value.x);
                a_shared[ki * 4 + 1][mi] = h2_from_bits(value.y);
                a_shared[ki * 4 + 2][mi] = h2_from_bits(value.z);
                a_shared[ki * 4 + 3][mi] = h2_from_bits(value.w);
            }
            for (int v = t; v < tile_n * chunks; v += block_threads) {
                const int ni = v / chunks, ki = v % chunks;
                const int oc = oc_base + ni;
                const int k8 = k0 + ki * 8;
                uint4 value{};
                if (oc < oc_end)
                    value = *reinterpret_cast<const uint4 *>(weight + (long long)oc * cin + k8);
                b_shared[ki * 4][ni] = h2_from_bits(value.x);
                b_shared[ki * 4 + 1][ni] = h2_from_bits(value.y);
                b_shared[ki * 4 + 2][ni] = h2_from_bits(value.z);
                b_shared[ki * 4 + 3][ni] = h2_from_bits(value.w);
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
                const int part = oc / 192;
                const int local_oc = oc - part * 192;
                out[part * plane_stride + (long long)pixel * 192 + local_oc] =
                    __float2half_rn(acc[i][j] + bias[oc]);
            }
        }
    }
}

extern "C" __global__ void dat2_gemm_res(half *out, void *x_out, const void *x_in, const half *in, const half *weight,
                                         const float *bias, int rows, int res_half, int mode) {
    __shared__ __align__(16) half inp[16][192];
    __shared__ __align__(16) half wt[192][32];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int base_token = blockIdx.x * 16;
    for (int idx = tid; idx < 16 * 192; idx += 256) {
        const int tok = idx / 192;
        const int c = idx - tok * 192;
        const int token = base_token + tok;
        inp[tok][c] = token < rows ? in[(long long)token * 192 + c] : __float2half_rn(0.0f);
    }
    __syncthreads();
    float acc[2][6] = {};
    for (int k0 = 0; k0 < 192; k0 += 32) {
        for (int idx = tid; idx < 192 * 32; idx += 256) {
            const int oc = idx >> 5;
            const int kk = idx & 31;
            wt[oc][kk] = weight[(long long)oc * 192 + k0 + kk];
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            const float x0 = __half2float(inp[warp][k0 + kk]);
            const float x1 = __half2float(inp[8 + warp][k0 + kk]);
#pragma unroll
            for (int k = 0; k < 6; ++k) {
                const int oc = k * 32 + lane;
                const float w = __half2float(wt[oc][kk]);
                acc[0][k] += x0 * w;
                acc[1][k] += x1 * w;
            }
        }
        __syncthreads();
    }
    for (int which = 0; which < 2; ++which) {
        const int token = base_token + which * 8 + warp;
        if (token >= rows)
            continue;
        const long long base = (long long)token * 192;
        if (mode != 0) {
#pragma unroll
            for (int k = 0; k < 6; ++k) {
                const int slot = k * 32 + lane;
                const long long at = base + slot;
                const float v = load_res(x_in, at, res_half) + acc[which][k] + bias[slot];
                out[at] = __float2half_rn(v * (1.0f / 64.0f));
            }
            continue;
        }
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int slot = k * 32 + lane;
            const long long at = base + slot;
            const float v = load_res(x_in, at, res_half) + acc[which][k] + bias[slot];
            store_res(x_out, at, v, res_half);
        }
    }
}

extern "C" __global__ void dat2_conv3(half *out, const half *in, const half *weight, int h, int w, int batch,
                                      int in_stride, int cin, int cout, int out_stride) {
    conv3_scalar(out, in, weight, h, w, batch, in_stride, cin, cout, out_stride);
}

extern "C" __global__ void dat2_channel_gram(float *partial, const half *qkv, int n, int area) {
    __shared__ float sq[64 * 32];
    __shared__ float sk[64 * 32];
    const int split = blockIdx.x;
    const int head = blockIdx.y;
    const int batch = blockIdx.z;
    if (batch >= n)
        return;
    const int tid = threadIdx.x;
    const int start = int((long long)split * area / 32);
    const int end = int((long long)(split + 1) * area / 32);
    const int head_slot = head * 32;
    const long long plane = (long long)n * area * 192;
    const half *qbase = qkv + (long long)batch * area * 192 + head_slot;
    const half *kbase = qbase + plane;
    int pi[4], pj[4], pc = 0;
    for (int p = tid; p < 900; p += 256) {
        const int i = p / 30;
        pi[pc] = i;
        pj[pc] = p - i * 30;
        ++pc;
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float qn = 0.0f, kn = 0.0f;
    for (int pos = start; pos < end; pos += 64) {
        const int count = min(64, end - pos);
        for (int idx = tid; idx < count * 32; idx += 256) {
            const int t = idx >> 5, c = idx & 31;
            const long long at = (long long)(pos + t) * 192 + c;
            sq[t * 32 + c] = __half2float(qbase[at]);
            sk[t * 32 + c] = __half2float(kbase[at]);
        }
        __syncthreads();
        for (int m = 0; m < pc; ++m) {
            float a = 0.0f;
            for (int t = 0; t < count; ++t)
                a += sq[t * 32 + pi[m]] * sk[t * 32 + pj[m]];
            acc[m] += a;
        }
        if (tid < 30) {
            for (int t = 0; t < count; ++t) {
                const float q = sq[t * 32 + tid];
                const float k = sk[t * 32 + tid];
                qn += q * q;
                kn += k * k;
            }
        }
        __syncthreads();
    }
    float *dst = partial + (((long long)batch * 6 + head) * 32 + split) * 960;
    if (tid < 30) {
        dst[900 + tid] = qn;
        dst[930 + tid] = kn;
    }
    for (int m = 0; m < pc; ++m) {
        const int p = tid + m * 256;
        if (p < 900)
            dst[p] = acc[m];
    }
}

extern "C" __global__ void dat2_channel_apply(half *out, const half *qkv, const float *attn, float *sums, int n,
                                              int area) {
    __shared__ float vs[128 * 32];
    __shared__ float as[900];
    __shared__ float red[8 * 32];
    const int head = blockIdx.y;
    const int batch = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int base = blockIdx.x * 128;
    const int count = min(128, area - base);
    if (count <= 0)
        return;
    const half *vsrc = qkv + (long long)(2 * n + batch) * area * 192 + head * 32;
    half *dst = out + (long long)batch * area * 192 + head * 32;
    const float *am = attn + ((long long)batch * 6 + head) * 900;
    for (int idx = tid; idx < 900; idx += 256)
        as[idx] = am[idx];
    for (int idx = tid; idx < count * 32; idx += 256) {
        const int t = idx >> 5;
        const int c = idx & 31;
        vs[t * 32 + c] = __half2float(vsrc[(long long)(base + t) * 192 + c]);
    }
    __syncthreads();
    float csum = 0.0f;
    for (int t = warp; t < count; t += 8) {
        float acc = 0.0f;
        if (lane < 30) {
            for (int j = 0; j < 30; ++j)
                acc += as[lane * 30 + j] * vs[t * 32 + j];
            csum += acc;
        }
        dst[(long long)(base + t) * 192 + lane] = __float2half_rn(lane < 30 ? acc : 0.0f);
    }
    red[warp * 32 + lane] = csum;
    __syncthreads();
    if (warp == 0 && lane < 30) {
        float total = 0.0f;
#pragma unroll
        for (int wi = 0; wi < 8; ++wi)
            total += red[wi * 32 + lane];
        atomicAdd(sums + (long long)batch * 192 + head * 32 + lane, total);
    }
}

extern "C" __global__ void dat2_spatial_attn(half *out, const half *qkv, const float *table, int n, int h, int w,
                                             int h_sp, int w_sp, int shift_y, int shift_x, int padded_h,
                                             int padded_w, int head_base) {
    spatial_attn_scalar<false>(out, qkv, table, n, h, w, h_sp, w_sp, shift_y, shift_x, padded_h, padded_w,
                               head_base);
}

extern "C" __global__ void dat2_spatial_attn_shifted(half *out, const half *qkv, const float *table, int n, int h,
                                                     int w, int h_sp, int w_sp, int shift_y, int shift_x,
                                                     int padded_h, int padded_w, int head_base) {
    spatial_attn_scalar<true>(out, qkv, table, n, h, w, h_sp, w_sp, shift_y, shift_x, padded_h, padded_w,
                              head_base);
}

#include "../../tiling/kernels.hip"
#include "fp32.hip"
