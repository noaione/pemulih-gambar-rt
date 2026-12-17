// MoESR HIP pointwise, depthwise-branch, norm, and pixel-shuffle kernels.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

namespace {

constexpr int MOESR_FEATURES = 64;

__device__ __forceinline__ float fast_mish(float value) {
    if (value > 20.f)
        return value;
    const float e = __expf(value), n = e * (e + 2.f);
    return value * __fdividef(n, n + 2.f);
}

__device__ __forceinline__ float leaky(float value) { return value > 0.f ? value : value * 0.1f; }

__device__ __forceinline__ float warp_sum(float sum) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
        sum += __shfl_down(sum, offset, 32);
    return __shfl(sum, 0, 32);
}

__device__ __forceinline__ float value_of(float value) { return value; }
__device__ __forceinline__ float value_of(half value) { return __half2float(value); }
__device__ __forceinline__ void write_value(float *out, int index, float value) { out[index] = value; }
__device__ __forceinline__ void write_value(half *out, int index, float value) {
    out[index] = __float2half_rn(value);
}

template <class Rgb>
__device__ void pack_rgb_impl(half *out, const Rgb *in, int h, int w, int ph, int pw, int total) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total)
        return;
    const int pixel = index >> 3, c = index & 7;
    if (c >= 3) {
        out[index] = __float2half_rn(0.f);
        return;
    }
    const int n = pixel / (ph * pw);
    int y = pixel / pw % ph, x = pixel % pw;
    if (y >= h)
        y = h - 2;
    if (x >= w)
        x = w - 2;
    out[index] = __float2half_rn(value_of(in[((size_t(n) * 3 + c) * h + y) * w + x]));
}

__device__ void input_bias_norm_impl(half *state, half *initial, half *normalized, const half *projected,
                                     const float *bias, const float *weight, const float *norm_bias, int pixels) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int pixel = index >> 5, lane = threadIdx.x & 31;
    if (pixel >= pixels)
        return;
    const int c = 2 * lane;
    const size_t at = size_t(pixel) * MOESR_FEATURES + c;
    const float2 p = __half22float2(*reinterpret_cast<const half2 *>(projected + at));
    const half2 updated = __floats2half2_rn(p.x + bias[c], p.y + bias[c + 1]);
    *reinterpret_cast<half2 *>(initial + at) = updated;
    *reinterpret_cast<half2 *>(state + at) = updated;
    const float2 pair = __half22float2(updated);
    const float mean = warp_sum(pair.x + pair.y) / float(MOESR_FEATURES);
    const float lo = pair.x - mean, hi = pair.y - mean;
    const float inverse = rsqrtf(warp_sum(lo * lo + hi * hi) / float(MOESR_FEATURES) + 1e-6f);
    *reinterpret_cast<half2 *>(normalized + at) =
        __floats2half2_rn(fmaf(lo * inverse, weight[c], norm_bias[c]),
                          fmaf(hi * inverse, weight[c + 1], norm_bias[c + 1]));
}

__device__ void residual_norm_impl(half *state, half *normalized, const half *projected, const float *bias,
                                   const float *gamma, const float *weight, const float *norm_bias, int pixels) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int pixel = index >> 5, lane = threadIdx.x & 31;
    if (pixel >= pixels)
        return;
    const int c = 2 * lane;
    const size_t at = size_t(pixel) * MOESR_FEATURES + c;
    const float2 p = __half22float2(*reinterpret_cast<const half2 *>(projected + at));
    const float2 s = __half22float2(*reinterpret_cast<const half2 *>(state + at));
    const half2 updated = __floats2half2_rn(fmaf(fast_mish(p.x + bias[c]), gamma[c], s.x),
                                            fmaf(fast_mish(p.y + bias[c + 1]), gamma[c + 1], s.y));
    *reinterpret_cast<half2 *>(state + at) = updated;
    const float2 pair = __half22float2(updated);
    const float mean = warp_sum(pair.x + pair.y) / float(MOESR_FEATURES);
    const float lo = pair.x - mean, hi = pair.y - mean;
    const float inverse = rsqrtf(warp_sum(lo * lo + hi * hi) / float(MOESR_FEATURES) + 1e-6f);
    *reinterpret_cast<half2 *>(normalized + at) =
        __floats2half2_rn(fmaf(lo * inverse, weight[c], norm_bias[c]),
                          fmaf(hi * inverse, weight[c + 1], norm_bias[c + 1]));
}

__device__ void gated_residual_impl(half *state, const half *projected, const float *bias, const float *gamma,
                                    int pairs) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= pairs)
        return;
    const int c = 2 * (index % (MOESR_FEATURES / 2));
    const float2 p = __half22float2(reinterpret_cast<const half2 *>(projected)[index]);
    const float2 s = __half22float2(reinterpret_cast<const half2 *>(state)[index]);
    reinterpret_cast<half2 *>(state)[index] =
        __floats2half2_rn(fmaf(fast_mish(p.x + bias[c]), gamma[c], s.x),
                          fmaf(fast_mish(p.y + bias[c + 1]), gamma[c + 1], s.y));
}

__device__ void reduce_norm_impl(half *out, half *normalized, const half *in, const float *bias,
                                 const float *weight, const float *norm_bias, int h, int w, int pixels) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int pixel = index >> 5, lane = threadIdx.x & 31;
    if (pixel >= pixels)
        return;
    const int c = 2 * lane;
    const int n = pixel / (h * w), x0 = 2 * (pixel % w), y = 2 * (pixel / w % h) + lane % 2;
    const int channel = c / 4;
    const int source0 = ((n * (2 * h) + y) * (2 * w) + x0) * (MOESR_FEATURES / 4) + channel;
    const int source1 = source0 + (MOESR_FEATURES / 4);
    const half2 updated = __floats2half2_rn(leaky(__half2float(in[source0]) + bias[channel]),
                                            leaky(__half2float(in[source1]) + bias[channel]));
    const int at = pixel * MOESR_FEATURES + c;
    *reinterpret_cast<half2 *>(out + at) = updated;
    const float2 pair = __half22float2(updated);
    const float mean = warp_sum(pair.x + pair.y) / float(MOESR_FEATURES);
    const float lo = pair.x - mean, hi = pair.y - mean;
    const float inverse = rsqrtf(warp_sum(lo * lo + hi * hi) / float(MOESR_FEATURES) + 1e-6f);
    *reinterpret_cast<half2 *>(normalized + at) =
        __floats2half2_rn(fmaf(lo * inverse, weight[c], norm_bias[c]),
                          fmaf(hi * inverse, weight[c + 1], norm_bias[c + 1]));
}

__device__ void expand_residual_norm_impl(half *state, half *normalized, const half *in, const float *bias,
                                          const float *weight, const float *norm_bias, int h, int w, int pixels) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int pixel = index >> 5, lane = threadIdx.x & 31;
    if (pixel >= pixels)
        return;
    const int c = 2 * lane;
    const int n = pixel / (h * w), x = pixel % w, y = pixel / w % h;
    const int sub = 2 * (y % 2) + (x % 2);
    const int base = ((n * (h / 2) + y / 2) * (w / 2) + x / 2) * (4 * MOESR_FEATURES);
    const int ch0 = 4 * c + sub, ch1 = 4 * (c + 1) + sub;
    const int at = pixel * MOESR_FEATURES + c;
    const float2 s = __half22float2(*reinterpret_cast<const half2 *>(state + at));
    const half2 updated = __floats2half2_rn(leaky(__half2float(in[base + ch0]) + bias[ch0]) + s.x,
                                            leaky(__half2float(in[base + ch1]) + bias[ch1]) + s.y);
    *reinterpret_cast<half2 *>(state + at) = updated;
    const float2 pair = __half22float2(updated);
    const float mean = warp_sum(pair.x + pair.y) / float(MOESR_FEATURES);
    const float lo = pair.x - mean, hi = pair.y - mean;
    const float inverse = rsqrtf(warp_sum(lo * lo + hi * hi) / float(MOESR_FEATURES) + 1e-6f);
    *reinterpret_cast<half2 *>(normalized + at) =
        __floats2half2_rn(fmaf(lo * inverse, weight[c], norm_bias[c]),
                          fmaf(hi * inverse, weight[c + 1], norm_bias[c + 1]));
}

__device__ void expand_residual_add_impl(half *state, const half *initial, const half *in, const float *bias,
                                         int h, int w, int total) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total)
        return;
    const int c = index % MOESR_FEATURES, pixel = index / MOESR_FEATURES;
    const int n = pixel / (h * w), x = pixel % w, y = pixel / w % h;
    const int channel = 4 * c + 2 * (y % 2) + (x % 2);
    const int source = ((n * (h / 2) + y / 2) * (w / 2) + x / 2) * (4 * MOESR_FEATURES) + channel;
    const half updated = __float2half_rn(leaky(__half2float(in[source]) + bias[channel]) +
                                         __half2float(state[index]));
    state[index] = __float2half_rn(__half2float(updated) + __half2float(initial[index]));
}

// expansion channels are grouped as [gate x4 | value x4]. Groups 0..5 are the
// depthwise branch (square, row, column) and groups 6.. are plain expanded
// channels. One thread computes one group of four channels for one pixel.
template <int Groups, int OutStride>
__device__ void gate_groups_impl(half *out, const half *in, const float *bias, const float *square,
                                 const float *square_bias, const float *row, const float *row_bias,
                                 const float *column, const float *column_bias, int h, int w, int pixels) {
    constexpr int branch_channels = 8;
    constexpr int branch_groups = 3 * branch_channels / 4;
    constexpr int plain = Groups - branch_groups;
    constexpr int stride = 8 * Groups;
    static_assert(OutStride % 8 == 0 && OutStride >= 4 * Groups && branch_groups == 6);
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    int pixel, g, type = -1;
    if (index < pixels * plain) {
        pixel = index / plain;
        g = branch_groups + index % plain;
    } else {
        const int rest = index - pixels * plain;
        if (rest >= pixels * branch_groups)
            return;
        type = rest / (pixels * 2);
        const int within = rest % (pixels * 2);
        pixel = within / 2;
        g = 2 * type + within % 2;
    }
    const half *here = in + size_t(pixel) * stride + 8 * g;
    const uint4 packed = *reinterpret_cast<const uint4 *>(here);
    const half2 *pairs = reinterpret_cast<const half2 *>(&packed);
    const float *b = bias + 8 * g;
    const float2 gate01 = __half22float2(pairs[0]), gate23 = __half22float2(pairs[1]);
    const float gate[4] = {gate01.x, gate01.y, gate23.x, gate23.y};
    float value[4];
    if (type < 0) {
        const float2 v01 = __half22float2(pairs[2]), v23 = __half22float2(pairs[3]);
        value[0] = v01.x + b[4];
        value[1] = v01.y + b[5];
        value[2] = v23.x + b[6];
        value[3] = v23.y + b[7];
    } else {
        const int channel = 4 * (g - 2 * type);
        const int x = pixel % w, y = pixel / w % h;
        const int radius_x = type == 0 ? 1 : type == 1 ? 5 : 0;
        const int radius_y = type == 0 ? 1 : type == 2 ? 5 : 0;
        const int width = 2 * radius_x + 1, taps = width * (2 * radius_y + 1);
        const float *filter = (type == 0 ? square : type == 1 ? row : column) + channel * taps;
        const float *offset = (type == 0 ? square_bias : type == 1 ? row_bias : column_bias) + channel;
        float accum[4] = {0.f, 0.f, 0.f, 0.f};
        for (int ky = -radius_y; ky <= radius_y; ++ky) {
            if (unsigned(y + ky) >= unsigned(h))
                continue;
            for (int kx = -radius_x; kx <= radius_x; ++kx) {
                if (unsigned(x + kx) >= unsigned(w))
                    continue;
                const uint2 raw = *reinterpret_cast<const uint2 *>(here + (ky * w + kx) * stride + 4);
                const half2 *samples = reinterpret_cast<const half2 *>(&raw);
                const float2 s01 = __half22float2(samples[0]), s23 = __half22float2(samples[1]);
                const int tap = (ky + radius_y) * width + kx + radius_x;
                accum[0] = fmaf(filter[tap], s01.x + b[4], accum[0]);
                accum[1] = fmaf(filter[taps + tap], s01.y + b[5], accum[1]);
                accum[2] = fmaf(filter[2 * taps + tap], s23.x + b[6], accum[2]);
                accum[3] = fmaf(filter[3 * taps + tap], s23.y + b[7], accum[3]);
            }
        }
        for (int j = 0; j < 4; ++j)
            value[j] = accum[j] + offset[j];
    }
    uint2 result;
    half2 *gated = reinterpret_cast<half2 *>(&result);
    gated[0] = __floats2half2_rn(fast_mish(gate[0] + b[0]) * value[0],
                                 fast_mish(gate[1] + b[1]) * value[1]);
    gated[1] = __floats2half2_rn(fast_mish(gate[2] + b[2]) * value[2],
                                 fast_mish(gate[3] + b[3]) * value[3]);
    half *target = out + size_t(pixel) * OutStride + 4 * g;
    *reinterpret_cast<uint2 *>(target) = result;
    if constexpr (OutStride > 4 * Groups) {
        if (g == Groups - 1)
            for (int c = 4; c < OutStride - 4 * g; c += 4) {
                const uint2 zero = {0, 0};
                *reinterpret_cast<uint2 *>(target + c) = zero;
            }
    }
}

template <int OutStride>
__device__ void gate_branch_impl(half *out, const half *in, const float *bias, const float *square,
                                 const float *square_bias, const float *row, const float *row_bias,
                                 const float *column, const float *column_bias, int h, int w, int pixels) {
    constexpr int in_stride = 48;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= pixels * 6)
        return;
    const int type_threads = pixels * 2;
    const int type = index / type_threads;
    const int within = index % type_threads;
    const int pixel = within >> 1;
    const int g = 2 * type + (within & 1);
    const half *here = in + size_t(pixel) * in_stride + 8 * g;
    const uint4 packed = *reinterpret_cast<const uint4 *>(here);
    const half2 *pairs = reinterpret_cast<const half2 *>(&packed);
    const float *b = bias + 8 * g;
    const float2 gate01 = __half22float2(pairs[0]), gate23 = __half22float2(pairs[1]);
    const float gate[4] = {gate01.x, gate01.y, gate23.x, gate23.y};
    const int channel = 4 * (g - 2 * type);
    const int x = pixel % w, y = pixel / w % h;
    const int radius_x = type == 0 ? 1 : type == 1 ? 5 : 0;
    const int radius_y = type == 0 ? 1 : type == 2 ? 5 : 0;
    const int width = 2 * radius_x + 1, taps = width * (2 * radius_y + 1);
    const float *filter = (type == 0 ? square : type == 1 ? row : column) + channel * taps;
    const float *offset = (type == 0 ? square_bias : type == 1 ? row_bias : column_bias) + channel;
    float accum[4] = {0.f, 0.f, 0.f, 0.f};
    for (int ky = -radius_y; ky <= radius_y; ++ky) {
        if (unsigned(y + ky) >= unsigned(h))
            continue;
        for (int kx = -radius_x; kx <= radius_x; ++kx) {
            if (unsigned(x + kx) >= unsigned(w))
                continue;
            const uint2 raw = *reinterpret_cast<const uint2 *>(here + (ky * w + kx) * in_stride + 4);
            const half2 *samples = reinterpret_cast<const half2 *>(&raw);
            const float2 s01 = __half22float2(samples[0]), s23 = __half22float2(samples[1]);
            const int tap = (ky + radius_y) * width + kx + radius_x;
            accum[0] = fmaf(filter[tap], s01.x + b[4], accum[0]);
            accum[1] = fmaf(filter[taps + tap], s01.y + b[5], accum[1]);
            accum[2] = fmaf(filter[2 * taps + tap], s23.x + b[6], accum[2]);
            accum[3] = fmaf(filter[3 * taps + tap], s23.y + b[7], accum[3]);
        }
    }
    uint2 result;
    half2 *gated = reinterpret_cast<half2 *>(&result);
    gated[0] = __floats2half2_rn(fast_mish(gate[0] + b[0]) * (accum[0] + offset[0]),
                                 fast_mish(gate[1] + b[1]) * (accum[1] + offset[1]));
    gated[1] = __floats2half2_rn(fast_mish(gate[2] + b[2]) * (accum[2] + offset[2]),
                                 fast_mish(gate[3] + b[3]) * (accum[3] + offset[3]));
    half *target = out + size_t(pixel) * OutStride + 4 * g;
    *reinterpret_cast<uint2 *>(target) = result;
}

// Fused 16x16-tiled depthwise branch + Mish gate for the WMMA fused-gate layout.
// The branch input has 48 interleaved channels per pixel: for each of the
// square/row/column types, [gate0..3, value0..3, gate4..7, value4..7].
template <int OutStride>
__device__ void gate_branch_tiled_impl(half *gated, const half *branch_out, const float *expand_bias,
                                       const float *square, const float *square_bias, const float *row,
                                       const float *row_bias, const float *column, const float *column_bias,
                                       int h, int w, int pixels) {
    __shared__ __align__(16) float tile_val[26 * 16 * 8];
    const int tid = threadIdx.x, lx = tid & 15, ly = tid >> 4;
    const int tiles_x = (w + 15) >> 4, tiles_y = (h + 15) >> 4;
    const int tile = blockIdx.x;
    const int tx = tile % tiles_x, ty = tile / tiles_x % tiles_y, image = tile / (tiles_x * tiles_y);
    const int x0 = tx * 16, y0 = ty * 16;
    const int y = y0 + ly, x = x0 + lx;
    const bool valid_out = (y < h && x < w);
    const size_t pix = (size_t(image) * h + (valid_out ? y : 0)) * w + (valid_out ? x : 0);

    auto load_plane_float = [&](int type, int rx, int ry) {
        const int sw = 16 + 2 * rx, sh = 16 + 2 * ry, total = sw * sh;
        const int base = 16 * type;
        const float vb0 = expand_bias[base + 4], vb1 = expand_bias[base + 5];
        const float vb2 = expand_bias[base + 6], vb3 = expand_bias[base + 7];
        const float vb4 = expand_bias[base + 12], vb5 = expand_bias[base + 13];
        const float vb6 = expand_bias[base + 14], vb7 = expand_bias[base + 15];
        for (int idx = tid; idx < total; idx += 256) {
            const int sy = idx / sw, sx = idx % sw;
            const int py = y0 - ry + sy, px = x0 - rx + sx;
            float *dst = tile_val + idx * 8;
            if (unsigned(py) < unsigned(h) && unsigned(px) < unsigned(w)) {
                const size_t sp = (size_t(image) * h + py) * w + px;
                const uint4 raw0 = *reinterpret_cast<const uint4 *>(branch_out + sp * 48 + base);
                const uint4 raw1 = *reinterpret_cast<const uint4 *>(branch_out + sp * 48 + base + 8);
                const half2 *p0 = reinterpret_cast<const half2 *>(&raw0);
                const half2 *p1 = reinterpret_cast<const half2 *>(&raw1);
                const float2 f2 = __half22float2(p0[2]), f3 = __half22float2(p0[3]);
                const float2 f6 = __half22float2(p1[2]), f7 = __half22float2(p1[3]);
                *reinterpret_cast<float4 *>(dst) =
                    make_float4(f2.x + vb0, f2.y + vb1, f3.x + vb2, f3.y + vb3);
                *reinterpret_cast<float4 *>(dst + 4) =
                    make_float4(f6.x + vb4, f6.y + vb5, f7.x + vb6, f7.y + vb7);
            } else {
                *reinterpret_cast<float4 *>(dst) = make_float4(0.f, 0.f, 0.f, 0.f);
                *reinterpret_cast<float4 *>(dst + 4) = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        __syncthreads();
    };

    auto finish_type = [&](int type, const float (&accum)[8], const float *dw_bias) -> uint4 {
        const int base = 16 * type;
        const float *eb = expand_bias + base;
        const float gb[8] = {eb[0], eb[1], eb[2], eb[3], eb[8], eb[9], eb[10], eb[11]};
        const uint4 g_raw0 = *reinterpret_cast<const uint4 *>(branch_out + pix * 48 + base);
        const uint4 g_raw1 = *reinterpret_cast<const uint4 *>(branch_out + pix * 48 + base + 8);
        const half2 *gp0 = reinterpret_cast<const half2 *>(&g_raw0);
        const half2 *gp1 = reinterpret_cast<const half2 *>(&g_raw1);
        uint4 res;
        half2 *out_p = reinterpret_cast<half2 *>(&res);
        const float2 gf0 = __half22float2(gp0[0]), gf1 = __half22float2(gp0[1]);
        const float2 gf4 = __half22float2(gp1[0]), gf5 = __half22float2(gp1[1]);
        out_p[0] = __floats2half2_rn(
            fast_mish(gf0.x + gb[0]) * (accum[0] + dw_bias[0]),
            fast_mish(gf0.y + gb[1]) * (accum[1] + dw_bias[1]));
        out_p[1] = __floats2half2_rn(
            fast_mish(gf1.x + gb[2]) * (accum[2] + dw_bias[2]),
            fast_mish(gf1.y + gb[3]) * (accum[3] + dw_bias[3]));
        out_p[2] = __floats2half2_rn(
            fast_mish(gf4.x + gb[4]) * (accum[4] + dw_bias[4]),
            fast_mish(gf4.y + gb[5]) * (accum[5] + dw_bias[5]));
        out_p[3] = __floats2half2_rn(
            fast_mish(gf5.x + gb[6]) * (accum[6] + dw_bias[6]),
            fast_mish(gf5.y + gb[7]) * (accum[7] + dw_bias[7]));
        return res;
    };

    uint4 r0, r1, r2;

    load_plane_float(0, 1, 1);
    if (valid_out) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
#pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const float *sp = tile_val + ((ly + ky) * 18 + (lx + kx)) * 8;
                const float4 v0 = *reinterpret_cast<const float4 *>(sp);
                const float4 v1 = *reinterpret_cast<const float4 *>(sp + 4);
                const int tap = ky * 3 + kx;
                acc[0] = fmaf(square[0 * 9 + tap], v0.x, acc[0]);
                acc[1] = fmaf(square[1 * 9 + tap], v0.y, acc[1]);
                acc[2] = fmaf(square[2 * 9 + tap], v0.z, acc[2]);
                acc[3] = fmaf(square[3 * 9 + tap], v0.w, acc[3]);
                acc[4] = fmaf(square[4 * 9 + tap], v1.x, acc[4]);
                acc[5] = fmaf(square[5 * 9 + tap], v1.y, acc[5]);
                acc[6] = fmaf(square[6 * 9 + tap], v1.z, acc[6]);
                acc[7] = fmaf(square[7 * 9 + tap], v1.w, acc[7]);
            }
        }
        r0 = finish_type(0, acc, square_bias);
    }
    __syncthreads();

    load_plane_float(1, 5, 0);
    if (valid_out) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kx = 0; kx < 11; ++kx) {
            const float *sp = tile_val + (ly * 26 + (lx + kx)) * 8;
            const float4 v0 = *reinterpret_cast<const float4 *>(sp);
            const float4 v1 = *reinterpret_cast<const float4 *>(sp + 4);
            acc[0] = fmaf(row[0 * 11 + kx], v0.x, acc[0]);
            acc[1] = fmaf(row[1 * 11 + kx], v0.y, acc[1]);
            acc[2] = fmaf(row[2 * 11 + kx], v0.z, acc[2]);
            acc[3] = fmaf(row[3 * 11 + kx], v0.w, acc[3]);
            acc[4] = fmaf(row[4 * 11 + kx], v1.x, acc[4]);
            acc[5] = fmaf(row[5 * 11 + kx], v1.y, acc[5]);
            acc[6] = fmaf(row[6 * 11 + kx], v1.z, acc[6]);
            acc[7] = fmaf(row[7 * 11 + kx], v1.w, acc[7]);
        }
        r1 = finish_type(1, acc, row_bias);
    }
    __syncthreads();

    load_plane_float(2, 0, 5);
    if (valid_out) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ky = 0; ky < 11; ++ky) {
            const float *sp = tile_val + ((ly + ky) * 16 + lx) * 8;
            const float4 v0 = *reinterpret_cast<const float4 *>(sp);
            const float4 v1 = *reinterpret_cast<const float4 *>(sp + 4);
            acc[0] = fmaf(column[0 * 11 + ky], v0.x, acc[0]);
            acc[1] = fmaf(column[1 * 11 + ky], v0.y, acc[1]);
            acc[2] = fmaf(column[2 * 11 + ky], v0.z, acc[2]);
            acc[3] = fmaf(column[3 * 11 + ky], v0.w, acc[3]);
            acc[4] = fmaf(column[4 * 11 + ky], v1.x, acc[4]);
            acc[5] = fmaf(column[5 * 11 + ky], v1.y, acc[5]);
            acc[6] = fmaf(column[6 * 11 + ky], v1.z, acc[6]);
            acc[7] = fmaf(column[7 * 11 + ky], v1.w, acc[7]);
        }
        r2 = finish_type(2, acc, column_bias);
        half *dst = gated + pix * OutStride;
        *reinterpret_cast<uint4 *>(dst) = r0;
        *reinterpret_cast<uint4 *>(dst + 8) = r1;
        *reinterpret_cast<uint4 *>(dst + 16) = r2;
    }
}

template <class Rgb>
__device__ void output_nhwc_impl(Rgb *out, const half *in, const float *bias, int h, int w, int ph, int pw,
                                 int total) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total)
        return;
    const int plane = index / (h * w), y = index / w % h, x = index % w;
    const int c = 16 * (plane % 3) + 4 * (y % 4) + x % 4;
    const int source = (((plane / 3) * ph + y / 4) * pw + x / 4) * 48 + c;
    write_value(out, index, __half2float(in[source]) + bias[c]);
}

} // namespace

extern "C" __global__ void pack_rgb_f32(half *out, const float *in, int h, int w, int ph, int pw, int total) {
    pack_rgb_impl(out, in, h, w, ph, pw, total);
}
extern "C" __global__ void pack_rgb_f16(half *out, const half *in, int h, int w, int ph, int pw, int total) {
    pack_rgb_impl(out, in, h, w, ph, pw, total);
}
extern "C" __global__ void input_bias_norm(half *state, half *initial, half *normalized, const half *projected,
                                           const float *bias, const float *weight, const float *norm_bias,
                                           int pixels) {
    input_bias_norm_impl(state, initial, normalized, projected, bias, weight, norm_bias, pixels);
}
extern "C" __global__ void residual_norm_nhwc(half *state, half *normalized, const half *projected,
                                              const float *bias, const float *gamma, const float *weight,
                                              const float *norm_bias, int pixels) {
    residual_norm_impl(state, normalized, projected, bias, gamma, weight, norm_bias, pixels);
}
extern "C" __global__ void gated_residual_nhwc(half *state, const half *projected, const float *bias,
                                               const float *gamma, int pairs) {
    gated_residual_impl(state, projected, bias, gamma, pairs);
}
extern "C" __global__ void reduce_norm_nhwc(half *out, half *normalized, const half *in, const float *bias,
                                            const float *weight, const float *norm_bias, int h, int w,
                                            int pixels) {
    reduce_norm_impl(out, normalized, in, bias, weight, norm_bias, h, w, pixels);
}
extern "C" __global__ void expand_residual_norm_nhwc(half *state, half *normalized, const half *in,
                                                     const float *bias, const float *weight,
                                                     const float *norm_bias, int h, int w, int pixels) {
    expand_residual_norm_impl(state, normalized, in, bias, weight, norm_bias, h, w, pixels);
}
extern "C" __global__ void expand_residual_add_nhwc(half *state, const half *initial, const half *in,
                                                    const float *bias, int h, int w, int total) {
    expand_residual_add_impl(state, initial, in, bias, h, w, total);
}
extern "C" __global__ void gate_full_nhwc(half *out, const half *in, const float *bias, const float *square,
                                          const float *square_bias, const float *row, const float *row_bias,
                                          const float *column, const float *column_bias, int h, int w,
                                          int pixels) {
    gate_groups_impl<43, 176>(out, in, bias, square, square_bias, row, row_bias, column, column_bias, h, w,
                              pixels);
}
extern "C" __global__ void gate_reduced_nhwc(half *out, const half *in, const float *bias, const float *square,
                                             const float *square_bias, const float *row,
                                             const float *row_bias, const float *column,
                                             const float *column_bias, int h, int w, int pixels) {
    gate_groups_impl<24, 96>(out, in, bias, square, square_bias, row, row_bias, column, column_bias, h, w,
                             pixels);
}
extern "C" __global__ void gate_branch_full_nhwc(half *out, const half *in, const float *bias,
                                                  const float *square, const float *square_bias,
                                                  const float *row, const float *row_bias,
                                                  const float *column, const float *column_bias, int h,
                                                  int w, int pixels) {
    gate_branch_impl<176>(out, in, bias, square, square_bias, row, row_bias, column, column_bias, h, w,
                          pixels);
}
extern "C" __global__ void gate_branch_reduced_nhwc(half *out, const half *in, const float *bias,
                                                    const float *square, const float *square_bias,
                                                    const float *row, const float *row_bias,
                                                    const float *column, const float *column_bias, int h,
                                                    int w, int pixels) {
    gate_branch_impl<96>(out, in, bias, square, square_bias, row, row_bias, column, column_bias, h, w,
                         pixels);
}
extern "C" __global__ void gate_branch_tiled_full(half *out, const half *in, const float *bias,
                                                    const float *square, const float *square_bias,
                                                    const float *row, const float *row_bias,
                                                    const float *column, const float *column_bias, int h,
                                                    int w, int pixels) {
    gate_branch_tiled_impl<176>(out, in, bias, square, square_bias, row, row_bias, column, column_bias, h,
                                w, pixels);
}
extern "C" __global__ void gate_branch_tiled_reduced(half *out, const half *in, const float *bias,
                                                      const float *square, const float *square_bias,
                                                      const float *row, const float *row_bias,
                                                      const float *column, const float *column_bias, int h,
                                                      int w, int pixels) {
    gate_branch_tiled_impl<96>(out, in, bias, square, square_bias, row, row_bias, column, column_bias, h,
                               w, pixels);
}
extern "C" __global__ void output_nhwc_f32(float *out, const half *in, const float *bias, int h, int w, int ph,
                                            int pw, int total) {
    output_nhwc_impl(out, in, bias, h, w, ph, pw, total);
}
extern "C" __global__ void output_nhwc_f16(half *out, const half *in, const float *bias, int h, int w, int ph,
                                            int pw, int total) {
    output_nhwc_impl(out, in, bias, h, w, ph, pw, total);
}
