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
extern "C" __global__ void output_nhwc_f32(float *out, const half *in, const float *bias, int h, int w, int ph,
                                            int pw, int total) {
    output_nhwc_impl(out, in, bias, h, w, ph, pw, total);
}
extern "C" __global__ void output_nhwc_f16(half *out, const half *in, const float *bias, int h, int w, int ph,
                                            int pw, int total) {
    output_nhwc_impl(out, in, bias, h, w, ph, pw, total);
}
