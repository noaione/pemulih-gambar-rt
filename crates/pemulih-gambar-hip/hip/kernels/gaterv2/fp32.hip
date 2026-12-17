// GateRV2 FP32 reference path kernels (NHWC FP32 features, NCHW FP32 RGB I/O).
#include <hip/hip_runtime.h>
#include "../../common/fp32.hpp"

namespace {

__device__ __forceinline__ int gv2_f32_index() { return blockIdx.x * blockDim.x + threadIdx.x; }

__device__ __forceinline__ float gv2_f32_mish(float x) {
    if (x > 15.0f)
        return x;
    const float e = expf(x);
    const float n = e * (e + 2.0f);
    return x * n / (n + 2.0f);
}

__device__ __forceinline__ float gv2_f32_group_sum(float value, int lanes) {
    for (int delta = lanes / 2; delta; delta /= 2)
        value += __shfl_xor(value, delta, 32);
    return value;
}

__device__ __forceinline__ int gv2_f32_reflect(int value, int size, int padded) {
    if (value < size)
        return value;
    return padded - size < size ? 2 * size - 2 - value : size - 1;
}

} // namespace

extern "C" __global__ void gaterv2_f32_input_conv(float *out_x, float *out_norm, const float *in, const float *weight,
                                                  const float *bias, const float *scale, const float *offset,
                                                  int channels, int h, int w, int ph, int pw, float inverse_root,
                                                  int total) {
    __shared__ float kernel[64 * 27];
    for (int i = threadIdx.x; i < channels * 27; i += blockDim.x)
        kernel[i] = weight[i];
    __syncthreads();
    const int index = gv2_f32_index();
    if (index >= total)
        return;
    const int x = index % pw, y = index / pw % ph, n = index / (pw * ph);
    float taps[27];
#pragma unroll
    for (int c = 0; c < 3; ++c)
#pragma unroll
        for (int ky = 0; ky < 3; ++ky)
#pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const int py = y + ky - 1, px = x + kx - 1;
                float value = 0.0f;
                if (py >= 0 && py < ph && px >= 0 && px < pw) {
                    const long long source =
                        (static_cast<long long>(n) * 3 + c) * h * w +
                        static_cast<long long>(gv2_f32_reflect(py, h, ph)) * w + gv2_f32_reflect(px, w, pw);
                    value = in[source];
                }
                taps[(c * 3 + ky) * 3 + kx] = value;
            }
    float values[64];
    float sum = 0.0f;
#pragma unroll
    for (int c = 0; c < 64; ++c) {
        if (c < channels) {
            float acc = 0.0f;
#pragma unroll
            for (int t = 0; t < 27; ++t)
                acc = fmaf(kernel[c * 27 + t], taps[t], acc);
            values[c] = acc + bias[c];
            sum = fmaf(values[c], values[c], sum);
        }
    }
    const float inverse = 1.0f / (sqrtf(sum) * inverse_root + 1e-6f);
    const long long at = static_cast<long long>(index) * channels;
    for (int c = 0; c < channels; ++c) {
        const float value = values[c];
        out_x[at + c] = value;
        if (out_norm)
            out_norm[at + c] = fmaf(scale[c], value * inverse, offset[c]);
    }
}

extern "C" __global__ void gaterv2_f32_output_conv(float *out, const float *features, const float *weight,
                                                   const float *bias, const float *in, int channels, int h, int w,
                                                   int ph, int pw, int total) {
    __shared__ float kernel[3 * 64 * 9];
    for (int i = threadIdx.x; i < 3 * channels * 9; i += blockDim.x)
        kernel[i] = weight[i];
    __syncthreads();
    const int index = gv2_f32_index();
    if (index >= total)
        return;
    const int x = index % w, y = index / w % h, n = index / (w * h);
    float acc[3] = {0.0f, 0.0f, 0.0f};
    for (int ky = 0; ky < 3; ++ky) {
        const int py = y + ky - 1;
        if (py < 0 || py >= ph)
            continue;
        for (int kx = 0; kx < 3; ++kx) {
            const int px = x + kx - 1;
            if (px < 0 || px >= pw)
                continue;
            const float *source =
                features + ((static_cast<long long>(n) * ph + py) * pw + px) * channels;
            for (int c = 0; c < channels; ++c) {
                const float v = source[c];
#pragma unroll
                for (int o = 0; o < 3; ++o)
                    acc[o] = fmaf(kernel[(o * channels + c) * 9 + ky * 3 + kx], v, acc[o]);
            }
        }
    }
#pragma unroll
    for (int o = 0; o < 3; ++o) {
        const long long at = (static_cast<long long>(n) * 3 + o) * h * w + static_cast<long long>(y) * w + x;
        out[at] = acc[o] + bias[o] + in[at];
    }
}

// Mode 0: copy/rescale a (+ vec); Mode 1: PixelUnshuffle(2) of a; Mode 2:
// mish(a), or mish(a) * vec + b; Mode 3: a * vec[image, channel] + b.
extern "C" __global__ void gaterv2_f32_pixel_norm(float *out_x, float *out_norm, const float *a, const float *b,
                                                  const float *vec, const float *scale, const float *offset,
                                                  int channels, int lanes, int pixels, int width, float inverse_root,
                                                  int total, int mode) {
    const int lane = threadIdx.x & (lanes - 1);
    const int pixel = gv2_f32_index() / lanes;
    const bool active = pixel < total;
    const int vectors = channels / (8 * lanes);
    float x[32];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j < vectors && active) {
            const int c = 8 * (lane + j * lanes);
            float *v = x + 8 * j;
            const long long at = static_cast<long long>(pixel) * channels + c;
            if (mode == 0) {
                for (int k = 0; k < 8; ++k)
                    v[k] = a[at + k] + (vec ? vec[c + k] : 0.0f);
            } else if (mode == 1) {
                const int image = pixel / pixels, rest = pixel % pixels;
                const int y = rest / width, xx = rest % width;
                const int source_channels = channels / 4;
                for (int k = 0; k < 8; ++k) {
                    const int s = (c + k) & 3;
                    const int src_c = (c + k) >> 2;
                    const long long hi =
                        (static_cast<long long>(image) * 4 * pixels +
                         static_cast<long long>(2 * y + s / 2) * 2 * width + 2 * xx + s % 2) *
                            source_channels +
                        src_c;
                    v[k] = a[hi];
                }
            } else if (mode == 2) {
                if (vec) {
                    for (int k = 0; k < 8; ++k)
                        v[k] = fmaf(gv2_f32_mish(a[at + k]), vec[c + k], b[at + k]);
                } else {
                    for (int k = 0; k < 8; ++k)
                        v[k] = gv2_f32_mish(a[at + k]);
                }
            } else {
                const float *multiplier =
                    vec + static_cast<long long>(pixel / pixels) * channels + c;
                for (int k = 0; k < 8; ++k)
                    v[k] = fmaf(a[at + k], multiplier[k], b[at + k]);
            }
            if (out_norm)
                for (int k = 0; k < 8; ++k)
                    sum = fmaf(v[k], v[k], sum);
        }
    }
    sum = gv2_f32_group_sum(sum, lanes);
    if (!active)
        return;
    const float inverse = 1.0f / (sqrtf(sum) * inverse_root + 1e-6f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j < vectors) {
            const int c = 8 * (lane + j * lanes);
            const long long at = static_cast<long long>(pixel) * channels + c;
            if (out_x)
                for (int k = 0; k < 8; ++k)
                    out_x[at + k] = x[8 * j + k];
            if (out_norm)
                for (int k = 0; k < 8; ++k)
                    out_norm[at + k] = fmaf(scale[c + k], x[8 * j + k] * inverse, offset[c + k]);
        }
    }
}

// Grouped local gate, matching the packed local weights produced by
// pack_local_weights and the half-precision kernel layout.
extern "C" __global__ void gaterv2_f32_local_gate(float *out, float *partial, const float *in, const float *weight,
                                                  const float *bias, int channels, int height, int width) {
    constexpr int rows = 4;
    __shared__ float2 sums[256];
    const int pairs = channels / 2, columns = 256 / pairs;
    const int p = threadIdx.x % pairs, column = threadIdx.x / pairs;
    const int x = blockIdx.x * columns + column;
    const int y0 = blockIdx.y * rows, n = blockIdx.z;
    const int stride = 2 * channels;
    float w1[2][18], w2[2][18];
#pragma unroll
    for (int t = 0; t < 18; ++t) {
        const float4 pair = reinterpret_cast<const float4 *>(weight)[t * pairs + p];
        w1[0][t] = pair.x;
        w1[1][t] = pair.y;
        w2[0][t] = pair.z;
        w2[1][t] = pair.w;
    }
    float a1[rows][2], a2[rows][2];
#pragma unroll
    for (int r = 0; r < rows; ++r)
        a1[r][0] = a1[r][1] = a2[r][0] = a2[r][1] = 0.0f;
    float total0 = 0.0f, total1 = 0.0f;
    if (column < columns) {
        const float *image = in + static_cast<long long>(n) * height * width * stride;
        if (x < width) {
#pragma unroll
            for (int i = 0; i < rows + 2; ++i) {
                const int yy = y0 + i - 1;
                if (yy < 0 || yy >= height)
                    continue;
#pragma unroll
                for (int kx = 0; kx < 3; ++kx) {
                    const int xx = x + kx - 1;
                    if (xx < 0 || xx >= width)
                        continue;
                    const float *at = image + (static_cast<long long>(yy) * width + xx) * stride;
                    const float2 a = make_float2(at[2 * p], at[2 * p + 1]);
                    const float2 b = make_float2(at[channels + 2 * p], at[channels + 2 * p + 1]);
#pragma unroll
                    for (int ky = 0; ky < 3; ++ky) {
                        const int r = i - ky;
                        if (r < 0 || r >= rows)
                            continue;
                        const int tap = ky * 3 + kx;
#pragma unroll
                        for (int o = 0; o < 2; ++o) {
                            a1[r][o] = fmaf(w1[o][9 + tap], a.y, fmaf(w1[o][tap], a.x, a1[r][o]));
                            a2[r][o] = fmaf(w2[o][9 + tap], b.y, fmaf(w2[o][tap], b.x, a2[r][o]));
                        }
                    }
                }
            }
        }
        const float b10 = bias[2 * p], b11 = bias[2 * p + 1];
        const float b20 = bias[channels + 2 * p], b21 = bias[channels + 2 * p + 1];
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            const int y = y0 + r;
            if (x < width && y < height) {
                const float g0 = (a1[r][0] + b10) * (a2[r][0] + b20);
                const float g1 = (a1[r][1] + b11) * (a2[r][1] + b21);
                const long long at = (static_cast<long long>(n) * height + y) * width * channels + x * channels + 2 * p;
                out[at] = g0;
                out[at + 1] = g1;
                total0 += g0;
                total1 += g1;
            }
        }
    }
    sums[threadIdx.x] = make_float2(total0, total1);
    __syncthreads();
    if (threadIdx.x < pairs) {
        float2 s = make_float2(0.0f, 0.0f);
        for (int c = 0; c < columns; ++c) {
            s.x += sums[c * pairs + threadIdx.x].x;
            s.y += sums[c * pairs + threadIdx.x].y;
        }
        const long long tile = static_cast<long long>(blockIdx.y) * gridDim.x + blockIdx.x;
        const long long tiles = static_cast<long long>(gridDim.x) * gridDim.y;
        float *dst = partial + (static_cast<long long>(n) * tiles + tile) * channels + 2 * threadIdx.x;
        dst[0] = s.x;
        dst[1] = s.y;
    }
}

extern "C" __global__ void gaterv2_f32_inception_gate(float *out, const float *projected, const float *square,
                                                      const float *square_bias, const float *row,
                                                      const float *row_bias, const float *column,
                                                      const float *column_bias, int channels, int height, int width,
                                                      int total) {
    const int index = gv2_f32_index();
    if (index >= total)
        return;
    const int hidden = 3 * channels / 2, stride = 2 * hidden;
    const int vectors = hidden / 8;
    const int ch = 8 * (index % vectors);
    const long long pixel = index / vectors;
    const int branch = channels / 8;
    const int identity = channels - 3 * branch;
    const int mixed_direct = hidden - 3 * branch;
    const float *here = projected + pixel * stride;
    const int pixels = height * width;
    const int rest = static_cast<int>(pixel % pixels);
    const int y = rest / width, x = rest % width;
    float value[8];
    for (int k = 0; k < 8; ++k) {
        const int c_out = ch + k;
        if (c_out < mixed_direct) {
            value[k] = here[hidden + c_out];
            continue;
        }
        const int m = c_out - mixed_direct;
        const int kind = m / branch;
        const int idx = m - kind * branch;
        const int src_ch = hidden + c_out;
        const long long image_start = static_cast<long long>(pixel - rest) * stride;
        float acc = kind == 0 ? square_bias[idx] : kind == 1 ? row_bias[idx] : column_bias[idx];
        if (kind == 0) {
            for (int ky = 0; ky < 3; ++ky) {
                const int yy = y + ky - 1;
                if (yy < 0 || yy >= height)
                    continue;
                for (int kx = 0; kx < 3; ++kx) {
                    const int xx = x + kx - 1;
                    if (xx < 0 || xx >= width)
                        continue;
                    acc = fmaf(square[idx * 9 + ky * 3 + kx],
                               projected[image_start + (static_cast<long long>(yy) * width + xx) * stride + src_ch],
                               acc);
                }
            }
        } else if (kind == 1) {
            for (int s = -5; s <= 5; ++s) {
                const int xx = x + s;
                if (xx < 0 || xx >= width)
                    continue;
                acc = fmaf(row[idx * 11 + s + 5],
                           projected[image_start + (static_cast<long long>(y) * width + xx) * stride + src_ch], acc);
            }
        } else {
            for (int s = -5; s <= 5; ++s) {
                const int yy = y + s;
                if (yy < 0 || yy >= height)
                    continue;
                acc = fmaf(column[idx * 11 + s + 5],
                           projected[image_start + (static_cast<long long>(yy) * width + x) * stride + src_ch], acc);
            }
        }
        value[k] = acc;
    }
    float result[8];
    for (int k = 0; k < 8; ++k)
        result[k] = gv2_f32_mish(here[ch + k]) * value[k];
    float *dst = out + pixel * hidden + ch;
    for (int k = 0; k < 8; ++k)
        dst[k] = result[k];
}

extern "C" __global__ void gaterv2_f32_attention_gate(float *out, const float *projected, const float *qkv,
                                                      const float *key_sum, const float *value_sum,
                                                      const float *matrix, int keys, int values, int tokens,
                                                      int total) {
    const int index = gv2_f32_index();
    if (index >= total)
        return;
    const int hidden = 3 * values / 2, vectors = hidden / 8;
    const int ch = 8 * (index % vectors);
    const long long token = index / vectors;
    const float *here = projected + token * 2 * hidden;
    float g[8], value[8];
    for (int k = 0; k < 8; ++k)
        g[k] = here[ch + k];
    const int identity = hidden - values;
    if (ch < identity) {
        for (int k = 0; k < 8; ++k)
            value[k] = here[hidden + ch + k];
    } else {
        const int c0 = ch - identity;
        const long long n = token / tokens;
        const float *q = qkv + token * (2 * keys + values);
        const float *k = key_sum + n * keys;
        const float *m = matrix + n * keys * values + c0;
        float contraction = 0.0f;
        float product[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = 0; i < keys; ++i) {
            const float query = q[i];
            contraction = fmaf(query, k[i], contraction);
            const float4 lo = *reinterpret_cast<const float4 *>(m + static_cast<long long>(i) * values);
            const float4 hi = *reinterpret_cast<const float4 *>(m + static_cast<long long>(i) * values + 4);
            product[0] = fmaf(query, lo.x, product[0]);
            product[1] = fmaf(query, lo.y, product[1]);
            product[2] = fmaf(query, lo.z, product[2]);
            product[3] = fmaf(query, lo.w, product[3]);
            product[4] = fmaf(query, hi.x, product[4]);
            product[5] = fmaf(query, hi.y, product[5]);
            product[6] = fmaf(query, hi.z, product[6]);
            product[7] = fmaf(query, hi.w, product[7]);
        }
        const float reciprocal = 1.0f / (static_cast<float>(tokens) + contraction);
        const float *sums = value_sum + n * values + c0;
        for (int k8 = 0; k8 < 8; ++k8)
            value[k8] = (sums[k8] + product[k8]) * reciprocal;
    }
    float *dst = out + token * hidden + ch;
    for (int k = 0; k < 8; ++k)
        dst[k] = gv2_f32_mish(g[k]) * value[k];
}

extern "C" __global__ void gaterv2_f32_shuffle_concat(float *out, const float *up, const float *skip,
                                                      int half_channels, int height, int width, int total) {
    const int index = gv2_f32_index();
    if (index >= total)
        return;
    const int vectors = half_channels / 4;
    const int c0 = 8 * (index % vectors);
    const long long pixel = index / vectors;
    const int pixels = height * width;
    const long long n = pixel / pixels;
    const int rest = static_cast<int>(pixel % pixels);
    const int y = rest / width, x = rest % width;
    const float *source;
    if (c0 < half_channels) {
        const int s = (y % 2) * 2 + x % 2;
        source = up + ((n * (height / 2) + y / 2) * (width / 2) + x / 2) * 4 * half_channels + s * half_channels +
                 c0;
    } else {
        source = skip + pixel * half_channels + c0 - half_channels;
    }
    float *dst = out + pixel * 2 * half_channels + c0;
    for (int k = 0; k < 8; ++k)
        dst[k] = source[k];
}
