#pragma once

#include <hip/hip_runtime.h>

// Shared FP32 convolution and GEMM kernels for the HIP reference path.
// Activations are NHWC FP32, dense convolution weights are OHWI FP32
// (`[cout][kh*kw][cin/groups]`), and dense linear weights are `[cout][cin]`.
namespace pgrt_fp32 {

__device__ __forceinline__ float sigmoid(float value) {
    return 1.0f / (1.0f + __expf(-value));
}

__device__ __forceinline__ float gelu_exact(float value) {
    return 0.5f * value * (1.0f + erff(value * 0.70710678118654752440f));
}

__device__ __forceinline__ float activate(float value, int kind) {
    if (kind == 1)
        return value * sigmoid(value);
    if (kind == 2)
        return gelu_exact(value);
    if (kind == 3)
        return value >= 0.0f ? value : 0.2f * value;
    if (kind == 4) {
        const float e = __expf(value);
        const float n = e * (e + 2.0f);
        return value * __fdividef(n, n + 2.0f);
    }
    return value;
}

// Shared-memory tiled FP32 GEMM: out = in * weight^T + bias, optionally
// accumulated into out and followed by a pointwise activation.
extern "C" __global__ void pgrt_f32_gemm(float *out, const float *in, const float *weight, const float *bias,
                                         int rows, int in_stride, int cin, int cout, int out_stride,
                                         int in_offset, int out_offset, int accumulate, int activation) {
    constexpr int tile_m = 64, tile_n = 32, k_tile = 16;
    __shared__ float as[k_tile][tile_m + 1];
    __shared__ float bs[k_tile][tile_n + 1];
    const int t = threadIdx.x;
    const int m_base = blockIdx.x * tile_m;
    const int n_base = blockIdx.y * tile_n;
    if (m_base >= rows || n_base >= cout)
        return;
    const int tm = t & 15, tn = t >> 4;
    float acc[4][2] = {};

    for (int k0 = 0; k0 < cin; k0 += k_tile) {
        for (int v = t; v < tile_m * k_tile; v += 256) {
            const int ki = v & (k_tile - 1), mi = v >> 4;
            const int row = m_base + mi, col = k0 + ki;
            float value = 0.0f;
            if (row < rows && col < cin)
                value = in[static_cast<long long>(row) * in_stride + in_offset + col];
            as[ki][mi] = value;
        }
        for (int v = t; v < tile_n * k_tile; v += 256) {
            const int ki = v & (k_tile - 1), ni = v >> 4;
            const int oc = n_base + ni, col = k0 + ki;
            float value = 0.0f;
            if (oc < cout && col < cin)
                value = weight[static_cast<long long>(oc) * cin + col];
            bs[ki][ni] = value;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < k_tile; ++kk) {
            float a[4], b[2];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                a[i] = as[kk][tm + i * 16];
#pragma unroll
            for (int j = 0; j < 2; ++j)
                b[j] = bs[kk][tn + j * 16];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = m_base + tm + i * 16;
        if (row >= rows)
            continue;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int oc = n_base + tn + j * 16;
            if (oc >= cout)
                continue;
            const long long at = static_cast<long long>(row) * out_stride + out_offset + oc;
            float value = acc[i][j];
            if (bias)
                value += bias[oc];
            if (accumulate)
                value += out[at];
            out[at] = activate(value, activation);
        }
    }
}

// Direct NHWC FP32 convolution with same padding (`kh/2`, `kw/2`), stride 1.
// Weights are `[cout][kh*kw][cin/groups]`.
extern "C" __global__ void pgrt_f32_conv_nhwc(float *out, const float *in, const float *weight, const float *bias,
                                              int batch, int h, int w, int cin, int cout, int kh, int kw, int groups,
                                              int in_stride, int in_offset, int out_stride, int out_offset,
                                              int activation) {
    constexpr int tile_m = 64, tile_n = 32, k_tile = 16;
    __shared__ float as[k_tile][tile_m + 1];
    __shared__ float bs[k_tile][tile_n + 1];
    __shared__ int coord_base[tile_m], coord_x[tile_m], coord_y[tile_m];
    const int t = threadIdx.x;
    const int sites = batch * h * w;
    const int m_base = blockIdx.x * tile_m;
    if (m_base >= sites)
        return;
    const int cin_g = cin / groups, cout_g = cout / groups;
    const int blocks_per_group = (cout_g + tile_n - 1) / tile_n;
    const int group = blockIdx.y / blocks_per_group;
    const int n_block = blockIdx.y - group * blocks_per_group;
    const int oc_start = group * cout_g + n_block * tile_n;
    const int ci_base = group * cin_g;
    const int oc_end = min(cout, group * cout_g + cout_g);
    if (oc_start >= oc_end)
        return;
    const int taps = kh * kw;
    const int ry = kh / 2, rx = kw / 2;
    if (t < tile_m) {
        const int pixel = m_base + t;
        if (pixel < sites) {
            const int area = h * w;
            const int n = pixel / area, rem = pixel - n * area;
            coord_base[t] = n * area;
            coord_y[t] = rem / w;
            coord_x[t] = rem - coord_y[t] * w;
        } else {
            coord_base[t] = -1;
            coord_y[t] = -1;
            coord_x[t] = -1;
        }
    }
    __syncthreads();
    const int tm = t & 15, tn = t >> 4;
    float acc[4][2] = {};

    for (int tap = 0; tap < taps; ++tap) {
        const int dy = tap / kw - ry, dx = tap % kw - rx;
        for (int k0 = 0; k0 < cin_g; k0 += k_tile) {
            for (int v = t; v < tile_m * k_tile; v += 256) {
                const int ki = v & (k_tile - 1), mi = v >> 4;
                const int ci = k0 + ki;
                float value = 0.0f;
                if (coord_base[mi] >= 0 && ci < cin_g) {
                    const int gy = coord_y[mi] + dy, gx = coord_x[mi] + dx;
                    if (gy >= 0 && gy < h && gx >= 0 && gx < w) {
                        const long long pixel = static_cast<long long>(coord_base[mi]) + gy * w + gx;
                        value = in[pixel * in_stride + in_offset + ci_base + ci];
                    }
                }
                as[ki][mi] = value;
            }
            for (int v = t; v < tile_n * k_tile; v += 256) {
                const int ki = v & (k_tile - 1), ni = v >> 4;
                const int oc = oc_start + ni, ci = k0 + ki;
                float value = 0.0f;
                if (oc < oc_end && ci < cin_g) {
                    const long long at = (static_cast<long long>(oc) * taps + tap) * cin_g + ci;
                    value = weight[at];
                }
                bs[ki][ni] = value;
            }
            __syncthreads();
#pragma unroll
            for (int kk = 0; kk < k_tile; ++kk) {
                float a[4], b[2];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    a[i] = as[kk][tm + i * 16];
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    b[j] = bs[kk][tn + j * 16];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 2; ++j)
                        acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int pixel = m_base + tm + i * 16;
        if (pixel >= sites)
            continue;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int oc = oc_start + tn + j * 16;
            if (oc >= oc_end)
                continue;
            float value = acc[i][j];
            if (bias)
                value += bias[oc];
            value = activate(value, activation);
            out[static_cast<long long>(pixel) * out_stride + out_offset + oc] = value;
        }
    }
}

// Depthwise NHWC FP32 convolution with same padding, stride 1.
// Weights are `[channels][kh*kw]`; each thread handles four channels when
// alignment permits, reducing coordinate work and using float4 I/O.
extern "C" __global__ void __launch_bounds__(256) pgrt_f32_depthwise(
    float *out, const float *in, const float *weight, const float *bias, int batch, int h, int w,
    int channels, int kh, int kw, int in_stride, int in_offset, int out_stride, int out_offset,
    int activation) {
    const int vec_count = (channels + 3) / 4;
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int sites = batch * h * w;
    const long long total = static_cast<long long>(sites) * vec_count;
    if (idx >= total)
        return;
    const int vc = static_cast<int>(idx % vec_count);
    const int pixel = static_cast<int>(idx / vec_count);
    const int c0 = vc * 4;
    const int area = h * w;
    const int n = pixel / area, rem = pixel - n * area;
    const int y = rem / w, x = rem - y * w;
    const int ry = kh / 2, rx = kw / 2;
    const int count = min(4, channels - c0);
    float acc[4] = {};
    if (bias) {
        for (int j = 0; j < count; ++j)
            acc[j] = bias[c0 + j];
    }
    const float *w0 = weight + static_cast<long long>(c0) * kh * kw;
    const bool vec_in = count == 4 && (in_stride & 3) == 0 && (in_offset & 3) == 0;
    const bool vec_out = count == 4 && (out_stride & 3) == 0 && (out_offset & 3) == 0;
    for (int tap = 0; tap < kh * kw; ++tap) {
        const int dy = tap / kw - ry, dx = tap % kw - rx;
        const int gy = y + dy, gx = x + dx;
        if (gy < 0 || gy >= h || gx < 0 || gx >= w)
            continue;
        const long long src_pix = static_cast<long long>(n * area) + gy * w + gx;
        const float *inp = in + src_pix * in_stride + in_offset + c0;
        if (vec_in) {
            const float4 v = *reinterpret_cast<const float4 *>(inp);
            acc[0] = fmaf(v.x, w0[0 * kh * kw + tap], acc[0]);
            acc[1] = fmaf(v.y, w0[1 * kh * kw + tap], acc[1]);
            acc[2] = fmaf(v.z, w0[2 * kh * kw + tap], acc[2]);
            acc[3] = fmaf(v.w, w0[3 * kh * kw + tap], acc[3]);
        } else {
            for (int j = 0; j < count; ++j)
                acc[j] = fmaf(inp[j], w0[j * kh * kw + tap], acc[j]);
        }
    }
    for (int j = 0; j < count; ++j)
        acc[j] = activate(acc[j], activation);
    float *dst = out + static_cast<long long>(pixel) * out_stride + out_offset + c0;
    if (vec_out) {
        *reinterpret_cast<float4 *>(dst) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    } else {
        for (int j = 0; j < count; ++j)
            dst[j] = acc[j];
    }
}

} // namespace pgrt_fp32
