#include <cuda_fp16.h>
#include "../../common/tensor_core.cuh"

namespace {
constexpr int border = 4, scale = 2, fourier = 8, hidden = 80, expansion = 2 * hidden;
constexpr int compact_base = hidden - 4 * fourier, compact_expansion = 7 * fourier;

__device__ float round_half(float value, bool fp16) {
    return fp16 ? __half2float(__float2half_rn(value)) : value;
}

__device__ float read_scalar(const void* source, int index, bool fp32) {
    return fp32 ? static_cast<const float*>(source)[index] : __half2float(static_cast<const half*>(source)[index]);
}

__device__ void write_scalar(void* dst, int index, float value, bool fp32) {
    if (fp32) static_cast<float*>(dst)[index] = value;
    else static_cast<half*>(dst)[index] = __float2half_rn(value);
}

__device__ int reflected(int coordinate, int extent) {
    if (coordinate < 0) return -coordinate;
    return coordinate < extent ? coordinate : 2 * extent - coordinate - 2;
}

template<int channels>
__device__ float normalize(float x, const float* parameters, bool fp16) {
    const int lane = threadIdx.x % channels;
    float squared = x * x;
    const unsigned active = __activemask();
    for (int offset = channels / 2; offset; offset /= 2)
        squared += __shfl_xor_sync(active, squared, offset, channels);
    const float norm = round_half(sqrtf(squared), fp16);
    const float denominator = round_half(fmaf(norm, round_half(parameters[2 * channels + 1], fp16),
                                               round_half(parameters[2 * channels], fp16)), fp16);
    const float divided = round_half(x / denominator, fp16);
    return fmaf(divided, round_half(parameters[lane], fp16), round_half(parameters[channels + lane], fp16));
}

__device__ float biased_value(const void* ptr, int i, float bias, bool fp16, bool fp32) {
    return round_half(read_scalar(ptr, i, fp32) + round_half(bias, fp16), !fp32);
}

__device__ int planar_index(int pixel, int channel, int channels, int area) {
    return (pixel / area * channels + channel) * area + pixel % area;
}

__device__ int expanded_index(int pixel, int lane, bool compact) {
    if (!compact) return pixel * expansion + lane;
    return pixel * compact_expansion + (lane < hidden ? lane - compact_base : lane - hidden - compact_base + 3 * fourier);
}

__device__ float gate_value(const void* expanded, const float* bias, int pixel, int lane, bool fp16, bool fp32,
                            bool compact = false) {
    const float g = biased_value(expanded, expanded_index(pixel, lane, compact), bias[lane], fp16, fp32);
    return round_half(g / (1.f + expf(-g)), fp16);
}

__device__ float gate_planar(const float* expanded, const float* bias, int pixel, int lane, int area) {
    const float g = expanded[planar_index(pixel, lane, expansion, area)] + bias[lane];
    return g / (1.f + expf(-g));
}

constexpr int expand_tile_h = 4, expand_tile_w = 16, expand_input = 32, expand_taps = 9;
constexpr int expand_halo_w = expand_tile_w + 2;
constexpr int expand_halo_elements = (expand_tile_h + 2) * expand_halo_w * expand_input;

__device__ float expansion_bias(float value, float bias, bool half_pointwise) {
    return round_half(round_half(value, true) + round_half(bias, half_pointwise), true);
}

template<bool HalfAccumulation>
__device__ void expand_gate(half* expanded, half* values, float* fft, const half* source, const half* weight,
                            const float* bias, int h, int w, int tiles_x, int tiles_y, bool half_pointwise,
                            half* activations, half (*filters)[expansion * expand_input]) {
    constexpr int chunks = expand_input / 8;
    const int tile = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int x0 = tile % tiles_x * expand_tile_w, y0 = tile / tiles_x % tiles_y * expand_tile_h;
    const int image = tile / (tiles_x * tiles_y);
    for (int i = threadIdx.x; i < expand_halo_elements / 8; i += blockDim.x) {
        const int pixel = i / chunks, chunk = i % chunks;
        const int x = x0 - 1 + pixel % expand_halo_w, y = y0 - 1 + pixel / expand_halo_w;
        const bool valid = unsigned(x) < unsigned(w) && unsigned(y) < unsigned(h);
        const half* input = valid ? source + (((image * h + y) * w + x) * expand_input + chunk * 8) : source;
        copy_async(activations + swizzle32(pixel, chunk), input, valid);
    }
    const auto load_filter = [&](int tap) {
        for (int i = threadIdx.x; i < expansion * chunks; i += blockDim.x) {
            const int channel = i / chunks, chunk = i % chunks;
            copy_async_always(filters[tap % 2] + swizzle32(channel, chunk),
                              weight + (channel * expand_taps + tap) * expand_input + chunk * 8);
        }
        cp_async_commit();
    };
    load_filter(0);

    constexpr int groups = hidden / 16;
    Accumulator<HalfAccumulation> accumulators[2][groups];
    // Each warp takes one output row and owns both halves of its gate/value pairs.
    const int row = warp % expand_tile_h, half_channels = warp / expand_tile_h * (hidden / 2);
    for (int tap = 0; tap < expand_taps; ++tap) {
        cp_async_wait<0>();
        __syncthreads();
        if (tap + 1 < expand_taps) load_filter(tap + 1);
        const int pixel = (row + tap / 3) * expand_halo_w + tap % 3 + lane % 16;
        #pragma unroll
        for (int k = 0; k < expand_input / 16; ++k) {
            unsigned a[4];
            load_matrix_x4(a, activations + swizzle32(pixel, 2 * k + lane / 16));
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                #pragma unroll
                for (int group = 0; group < groups; ++group) {
                    const int channel = part * hidden + half_channels + group * 8 + lane % 8;
                    unsigned b[2];
                    load_matrix_x2(b, filters[tap % 2] + swizzle32(channel, 2 * k + (lane / 8) % 2));
                    accumulators[part][group].mma(a, b[0], b[1]);
                }
            }
        }
    }

    const int y = y0 + row;
    if (y >= h) return;
    #pragma unroll
    for (int half_row = 0; half_row < 2; ++half_row) {
        const int x = x0 + lane / 4 + 8 * half_row;
        if (x >= w) continue;
        const int pixel = (image * h + y) * w + x;
        #pragma unroll
        for (int group = 0; group < groups; ++group) {
            const int c = half_channels + group * 8 + lane % 4 * 2;
            const float2 g = accumulators[0][group].pair(half_row);
            const float2 v = accumulators[1][group].pair(half_row);
            if (c < hidden - 4 * fourier) {
                const auto apply_gate = [&](int channel, float gate, float value) {
                    const float biased_gate = expansion_bias(gate, bias[channel], half_pointwise);
                    const float biased_value = expansion_bias(value, bias[hidden + channel], half_pointwise);
                    return biased_value * round_half(biased_gate / (1.f + expf(-biased_gate)), half_pointwise);
                };
                *reinterpret_cast<half2*>(values + pixel * hidden + c) =
                    __floats2half2_rn(apply_gate(c, g.x, v.x), apply_gate(c + 1, g.y, v.y));
            } else {
                constexpr int first = compact_base;
                auto* out = reinterpret_cast<half2*>(expanded + pixel * compact_expansion + (c - first));
                out[0] = __floats2half2_rn(g.x, g.y);
                if (c < first + fourier) {
                    const int area = h * w;
                    float* plane = fft + (image * fourier + c - first) * area + y * w + x;
                    plane[0] = expansion_bias(v.x, bias[hidden + c], half_pointwise);
                    plane[area] = expansion_bias(v.y, bias[hidden + c + 1], half_pointwise);
                } else {
                    out[(3 * fourier) / 2] = __floats2half2_rn(v.x, v.y);
                }
            }
        }
    }
}
}

extern "C" __global__ void pack_rgb(void* dst, const void* source, const float* statistics,
                                     int h, int w, int ph, int pw, int count, bool fp16, bool fp32) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int c = i % 8, pixel = i / 8;
    float normalized = 0.f;
    if (c < 3) {
        const int x = reflected(pixel % pw - border, w);
        const int y = reflected(pixel / pw % ph - border, h);
        const int n = pixel / (ph * pw);
        const int j = ((n * 3 + c) * h + y) * w + x;
        const float value = read_scalar(source, j, !fp16);
        const float shifted = round_half(value - round_half(statistics[c], fp16), fp16);
        normalized = shifted / round_half(statistics[c + 3], fp16);
    }
    write_scalar(dst, i, normalized, fp32);
}

// One entry point per accumulation type, so the FP16 one is not sized for FP32 accumulators.
#define FIGSR_EXPAND_GATE(name, half_acc, bounds)                                                          \
    extern "C" __global__ void bounds name(half* expanded, half* values, float* fft, const half* source,   \
                                           const half* weight, const float* bias, int h, int w,           \
                                           int tiles_x, int tiles_y, bool half_pointwise) {                \
        __shared__ __align__(16) half activations[expand_halo_elements];                                   \
        __shared__ __align__(16) half filters[2][expansion * expand_input];                                \
        expand_gate<half_acc>(expanded, values, fft, source, weight, bias, h, w, tiles_x, tiles_y,         \
                              half_pointwise, activations, filters);                                       \
    }
// Unbounded, FP16 takes 64 registers (3 blocks/SM by shared memory); a 256-thread bound raises it to 78-87.
// FP32 takes 92 unbounded (2 blocks/SM) and fits 80 without spills for a third.
FIGSR_EXPAND_GATE(expand_gate_f16, true, )
FIGSR_EXPAND_GATE(expand_gate_f32, false, __launch_bounds__(256, 3))

extern "C" __global__ void bias_residual(void* dst, const void* convolution, const float* bias,
                                         const void* residual, int channels, int count, bool fp16, bool fp32) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float value = read_scalar(convolution, i, fp32) + round_half(bias[i % channels], fp16);
    if (residual) value = round_half(value, fp16) + read_scalar(residual, i, fp32);
    write_scalar(dst, i, value, fp32);
}

extern "C" __global__ void rms_norm(void* dst, const void* source, const float* parameters,
                                   int pixels, bool fp16, bool fp32) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i / 32 >= pixels) return;
    write_scalar(dst, i, normalize<32>(read_scalar(source, i, fp32), parameters, fp16), fp32);
}

extern "C" __global__ void residual_norm(void* state, void* projected, const float* bias,
                                         const float* parameters, int pixels, bool fp16, bool fp32) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i / 32 >= pixels) return;
    const float projection = round_half(read_scalar(projected, i, fp32) + round_half(bias[i % 32], fp16), fp16);
    const float value = round_half(projection + read_scalar(state, i, fp32), !fp32);
    write_scalar(state, i, value, fp32);
    write_scalar(projected, i, normalize<32>(value, parameters, fp16), fp32);
}

extern "C" __global__ void copy_channels(void* dst, const void* source, int dst_stride, int source_stride,
                                        int dst_offset, int source_offset, int width, int count, bool fp32) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int pixel = i / width, channel = i % width;
    const int from = pixel * source_stride + source_offset + channel;
    const int to = pixel * dst_stride + dst_offset + channel;
    if (fp32) static_cast<float*>(dst)[to] = static_cast<const float*>(source)[from];
    else static_cast<half*>(dst)[to] = static_cast<const half*>(source)[from];
}

extern "C" __global__ void extract_fourier(float* dst, const void* expanded, const float* bias,
                                           int area, int count, bool fp16, bool fp32) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int c = i / area % fourier, p = i / (area * fourier) * area + i % area;
    const int lane = expansion - 4 * fourier + c;
    dst[i] = biased_value(expanded, p * expansion + lane, bias[lane], fp16, fp32);
}

extern "C" __global__ void extract_fourier_half(float* dst, const uint4* expanded, const float* bias,
                                                 int area, int pixels, bool fp16) {
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= pixels) return;
    constexpr int first = expansion - 4 * fourier;
    static_assert(fourier == 8 && expansion % 8 == 0 && first % 8 == 0);
    const uint4 packed = expanded[(pixel * expansion + first) / 8];
    const unsigned int pairs[] = {packed.x, packed.y, packed.z, packed.w};
    const int base = pixel / area * fourier * area + pixel % area;
    #pragma unroll
    for (int lane = 0; lane < fourier; ++lane) {
        const auto value = __ushort_as_half(static_cast<unsigned short>(pairs[lane / 2] >> (16 * (lane % 2))));
        dst[base + lane * area] = round_half(__half2float(value) + round_half(bias[first + lane], fp16), true);
    }
}

extern "C" __global__ void split_spatial(void* dst, const void* expanded, const float* bias,
                                         int offset, int count, bool fp16, bool fp32, bool compact) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int lane = hidden + offset + i % fourier;
    write_scalar(dst, i, biased_value(expanded, expanded_index(i / fourier, lane, compact), bias[lane], fp16, fp32), fp32);
}

extern "C" __global__ void gate_spatial(void* dst, const void* source, const float* bias,
                                        const void* expanded, const float* expanded_bias,
                                        int offset, int count, bool fp16, bool fp32, bool compact) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int p = i / fourier, lane = offset + i % fourier;
    const float value = biased_value(source, i, bias[i % fourier], fp16, fp32);
    write_scalar(dst, p * hidden + lane, value * gate_value(expanded, expanded_bias, p, lane, fp16, fp32, compact), fp32);
}

extern "C" __global__ void row_conv_gate(half* dst, const uint4* source, const unsigned* weight,
                                         const float* bias, const half* expanded, const float* expanded_bias,
                                         int width, int rows, int offset, bool compact) {
    constexpr int tile = 16, taps = 17, window = tile + taps - 1;
    __shared__ __align__(16) uint4 staging[8][window + 1];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    auto* pixels = staging[warp];
    const int stripes = (width + tile - 1) / tile;
    const int stripe = blockIdx.x * 8 + warp;
    const int y = stripe / stripes, x = stripe % stripes * tile;
    if (y >= rows) return;
    const int source_x = x + lane - taps / 2;
    pixels[lane] = source_x >= 0 && source_x < width ? source[y * width + source_x] : uint4{};
    if (lane == 0) pixels[window] = uint4{};
    __syncwarp();

    const auto* weights = weight + (lane / 4) * taps * (fourier / 2) + lane % 4;
    Accumulator<false> acc;
    // Each MMA consumes two taps of eight channels. Pad the last tap with zeros.
    #pragma unroll
    for (int tap = 0; tap < taps; tap += 2) {
        const int src = tap == taps - 1 && lane >= 16 ? window : tap + lane % 16 + lane / 16;
        unsigned values[4];
        load_matrix_x4(values, reinterpret_cast<const half*>(&pixels[src]));
        acc.mma(values, weights[tap * 4], tap + 1 < taps ? weights[(tap + 1) * 4] : 0u);
    }

    const int channel = lane % 4 * 2;
    #pragma unroll
    for (int group = 0; group < 2; ++group) {
        const int output_x = x + lane / 4 + group * 8;
        if (output_x >= width) continue;
        const int p = y * width + output_x;
        const float2 result = acc.pair(group);
        const float left = round_half(round_half(result.x, true) + bias[channel], true);
        const float right = round_half(round_half(result.y, true) + bias[channel + 1], true);
        const int gate = offset + channel;
        dst[p * hidden + gate] = __float2half_rn(left * gate_value(expanded, expanded_bias, p, gate, false, false, compact));
        dst[p * hidden + gate + 1] = __float2half_rn(right * gate_value(expanded, expanded_bias, p, gate + 1, false, false, compact));
    }
}

// Fused spatial branch: split + 13x13/1x17/17x1 convolution + gate, in one launch.
// The 8-channel output of each spatial filter is computed from the compact or
// full expansion buffer with two taps per m16n8k16 MMA (K=16), then biased and
// gated into the 80-channel values buffer. Output activations use the same
// half rounding steps as the scalar split/gate path.
extern "C" __global__ void __launch_bounds__(512) spatial_branch(
    half* out, const half* expanded, const half* weight, const float* filter_bias,
    const float* expand_bias, int offset, int h, int w, int kh, int kw, int compact, int fp16) {
    constexpr int tile_w = 16, tile_h = 32, max_halo_pixels = 1232;
    __shared__ __align__(16) half halo[max_halo_pixels * 8 + 8];

    const int radius_x = kw >> 1, radius_y = kh >> 1;
    const int halo_w = tile_w + 2 * radius_x;
    const int halo_h = tile_h + 2 * radius_y;
    const int x0 = int(blockIdx.x) * tile_w;
    const int y0 = int(blockIdx.y) * tile_h;
    const int image = int(blockIdx.z);
    const int tid = threadIdx.x;
    const int value_bias_base = hidden + offset;
    const int compact_value = offset - 3 * fourier;
    const int compact_gate = offset - compact_base;

    for (int i = tid; i < halo_h * halo_w; i += 512) {
        const int hy = i / halo_w, hx = i - hy * halo_w;
        const int gy = y0 + hy - radius_y, gx = x0 + hx - radius_x;
        uint4 packed = make_uint4(0u, 0u, 0u, 0u);
        if (unsigned(gy) < unsigned(h) && unsigned(gx) < unsigned(w)) {
            const size_t pixel = (size_t(image) * h + gy) * w + gx;
            const half* src = compact ? expanded + pixel * compact_expansion + compact_value
                                      : expanded + pixel * expansion + value_bias_base;
            const uint4 raw = *reinterpret_cast<const uint4*>(src);
            const half* hv = reinterpret_cast<const half*>(&raw);
            half* dst = reinterpret_cast<half*>(&packed);
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float v = __half2float(hv[c]) +
                                round_half(expand_bias[value_bias_base + c], fp16 != 0);
                dst[c] = __float2half_rn(v);
            }
        }
        *reinterpret_cast<uint4*>(halo + i * 8) = packed;
    }
    if (tid == 0) *reinterpret_cast<uint4*>(halo + max_halo_pixels * 8) = make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int taps = kh * kw;
    Accumulator<false> acc[2];
    const int out_channel = lane >> 2;
    const int k_pair = (lane & 3) * 2;
    const int row_in_16 = lane & 15;
    const int second_tap = lane >> 4;
    const half* zero_slot = halo + max_halo_pixels * 8;

    for (int tap0 = 0; tap0 < taps; tap0 += 2) {
        const int tap1 = tap0 + 1;
        const bool has_second = tap1 < taps;
        const int ky0 = tap0 / kw, kx0 = tap0 - ky0 * kw;
        const int ky1 = has_second ? tap1 / kw : ky0;
        const int kx1 = has_second ? tap1 - ky1 * kw : kx0;
        unsigned b0 = *reinterpret_cast<const unsigned*>(
            weight + (size_t(out_channel) * taps + tap0) * 8 + k_pair);
        unsigned b1 = 0u;
        if (has_second)
            b1 = *reinterpret_cast<const unsigned*>(
                weight + (size_t(out_channel) * taps + tap1) * 8 + k_pair);
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int row = warp * 2 + rr;
            const int ky = second_tap ? ky1 : ky0;
            const int kx = second_tap ? kx1 : kx0;
            const half* ptr = (second_tap && !has_second)
                                  ? zero_slot
                                  : halo + ((row + ky) * halo_w + row_in_16 + kx) * 8;
            unsigned a[4];
            load_matrix_x4(a, ptr);
            acc[rr].mma(a, b0, b1);
        }
    }

    const int branch_c0 = (lane & 3) * 2;
    const float fb0 = filter_bias[branch_c0], fb1 = filter_bias[branch_c0 + 1];
    const float gb0 = expand_bias[offset + branch_c0], gb1 = expand_bias[offset + branch_c0 + 1];
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int y = y0 + warp * 2 + rr;
        if (y >= h) continue;
#pragma unroll
        for (int half_row = 0; half_row < 2; ++half_row) {
            const int x = x0 + (lane >> 2) + half_row * 8;
            if (x >= w) continue;
            const size_t pixel = (size_t(image) * h + y) * w + x;
            const half* gate_src = compact ? expanded + pixel * compact_expansion + compact_gate
                                           : expanded + pixel * expansion + offset;
            const float2 conv = acc[rr].pair(half_row);
            const float values[2] = {conv.x, conv.y};
            const float filter_b[2] = {fb0, fb1};
            const float gate_b[2] = {gb0, gb1};
            const half2 gate_raw = *reinterpret_cast<const half2*>(gate_src + branch_c0);
            const float gate_in[2] = {__low2float(gate_raw), __high2float(gate_raw)};
            half result[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const half conv_h = __float2half_rn(values[j]);
                const float value = round_half(__half2float(conv_h) + round_half(filter_b[j], fp16 != 0), true);
                const float g = round_half(gate_in[j] + round_half(gate_b[j], fp16 != 0), true);
                const float activated = g / (1.f + expf(-g));
                const float gate = fp16 ? round_half(activated, true) : activated;
                result[j] = __float2half_rn(value * gate);
            }
            *reinterpret_cast<half2*>(out + pixel * hidden + offset + branch_c0) =
                __halves2half2(result[0], result[1]);
        }
    }
}

extern "C" __global__ void spectrum_norm(void* dst, const float2* source, const float* parameters,
                                         int bins, int pixels, float ortho, bool fp16, bool fp32) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int p = i / (2 * fourier), lane = i % (2 * fourier);
    if (p >= pixels) return;
    // Resselt packs all real channels before all imaginary channels.
    const float2 bin = source[(p / bins * fourier + lane % fourier) * bins + p % bins];
    const float value = round_half((lane < fourier ? bin.x : bin.y) * ortho, fp16);
    write_scalar(dst, i, normalize<2 * fourier>(value, parameters, fp16), fp32);
}

extern "C" __global__ void spectrum_gelu(float2* dst, const void* source, const float* bias,
                                         int bins, int count, bool fp16, bool fp32) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int c = i / bins % fourier, p = i / (bins * fourier) * bins + i % bins;
    const int real = 2 * c, offset = p * 2 * fourier + real;
    const auto gelu = [&](int index) {
        const float x = round_half(read_scalar(source, offset + index, fp32) + round_half(bias[real + index], fp16), fp16);
        return round_half(x * 0.5f * (1.f + erff(x * 0.7071067811865475f)), fp16);
    };
    // The inverse uses adjacent real/imaginary pairs from the learned projection.
    dst[i] = make_float2(gelu(0), gelu(1));
}

extern "C" __global__ void inverse_norm(void* dst, const float* source, const float* parameters,
                                        const void* expanded, const float* expanded_bias,
                                        int area, int pixels, float ortho, bool fp16, bool fp32, bool compact) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int p = i / fourier, lane = i % fourier;
    if (p >= pixels) return;
    const float value = round_half(source[(p / area * fourier + lane) * area + p % area] * ortho, fp16);
    const float normalized = round_half(normalize<fourier>(value, parameters, fp16), !fp32);
    const int channel = hidden - 4 * fourier + lane;
    write_scalar(dst, p * hidden + channel,
                 normalized * gate_value(expanded, expanded_bias, p, channel, fp16, fp32, compact), fp32);
}

extern "C" __global__ void gate_identity(void* dst, const void* expanded, const float* bias,
                                         int count, bool fp16, bool fp32) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    constexpr int channels = hidden - 4 * fourier;
    const int p = i / channels, lane = i % channels;
    const float value = biased_value(expanded, p * expansion + hidden + lane, bias[hidden + lane], fp16, fp32);
    write_scalar(dst, p * hidden + lane, value * gate_value(expanded, bias, p, lane, fp16, fp32), fp32);
}

extern "C" __global__ void shuffle_rgb(void* dst, const void* source, const float* bias, const float* statistics,
                                        int h, int w, int ph, int pw, int count, bool fp16, bool fp32) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int x = i % (w * scale), row = i / (w * scale);
    const int y = row % (h * scale), c = row / (h * scale) % 3, n = row / (3 * h * scale);
    const int lane = c * scale * scale + y % scale * scale + x % scale;
    const int p = (n * ph + y / scale + border) * pw + x / scale + border;
    const float value = round_half(read_scalar(source, p * 16 + lane, fp32) + round_half(bias[lane], fp16), fp16);
    const float scaled = round_half(__fmul_rn(value, round_half(statistics[c + 3], fp16)), fp16);
    const float shifted = scaled + round_half(statistics[c], fp16);
    write_scalar(dst, i, shifted, !fp16);
}

extern "C" __global__ void rms_norm_nchw(float* dst, const float* source, const float* parameters, int pixels, int area) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i / 32 >= pixels) return;
    dst[planar_index(i / 32, i % 32, 32, area)] = normalize<32>(source[i], parameters, false);
}

extern "C" __global__ void residual_norm_nchw(float* state, float* projected, const float* bias,
                                              const float* parameters, int pixels, int area) {
    // Transpose 32 pixels at a time for coalesced planar I/O and warp-per-pixel reduction.
    __shared__ float tile[32][33];
    const int base = blockIdx.x * 32, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int pixel = base + lane;
    for (int channel = warp; channel < 32; channel += 8) {
        if (pixel < pixels) tile[channel][lane] = projected[planar_index(pixel, channel, 32, area)];
    }
    __syncthreads();
    for (int column = warp; column < 32; column += 8) {
        const int p = base + column;
        if (p < pixels) {
            const float value = (tile[lane][column] + bias[lane]) + state[p * 32 + lane];
            state[p * 32 + lane] = value;
            if (parameters) tile[lane][column] = normalize<32>(value, parameters, false);
        }
    }
    if (!parameters) return;
    __syncthreads();
    for (int channel = warp; channel < 32; channel += 8) {
        if (pixel < pixels) projected[planar_index(pixel, channel, 32, area)] = tile[channel][lane];
    }
}

extern "C" __global__ void extract_fourier_nchw(float* dst, const float* expanded, const float* bias,
                                                int area, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int lane = expansion - 4 * fourier + i / area % fourier;
    const int batch = i / (area * fourier);
    dst[i] = expanded[(batch * expansion + lane) * area + i % area] + bias[lane];
}

extern "C" __global__ void split_spatial_nchw(float* dst, const float* expanded, const float* bias,
                                              int offset, int count, int area) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int lane = hidden + offset + i % fourier;
    dst[i] = expanded[planar_index(i / fourier, lane, expansion, area)] + bias[lane];
}

extern "C" __global__ void gate_spatial_nchw(float* dst, const float* source, const float* bias,
                                             const float* expanded, const float* expanded_bias,
                                             int offset, int count, int area) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int p = i / fourier, lane = offset + i % fourier;
    dst[planar_index(p, lane, hidden, area)] = (source[i] + bias[i % fourier]) *
        gate_planar(expanded, expanded_bias, p, lane, area);
}

extern "C" __global__ void inverse_norm_nchw(float* dst, const float* source, const float* parameters,
                                             const float* expanded, const float* expanded_bias,
                                             int area, int pixels, float ortho) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int p = i / fourier, lane = i % fourier;
    if (p >= pixels) return;
    const float value = source[planar_index(p, lane, fourier, area)] * ortho;
    const int channel = hidden - 4 * fourier + lane;
    dst[planar_index(p, channel, hidden, area)] = normalize<fourier>(value, parameters, false) *
        gate_planar(expanded, expanded_bias, p, channel, area);
}

extern "C" __global__ void gate_identity_nchw(float* dst, const float* expanded, const float* bias, int count, int area) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    constexpr int channels = hidden - 4 * fourier;
    const int p = i / (channels * area) * area + i % area, lane = i / area % channels;
    const float value = expanded[planar_index(p, hidden + lane, expansion, area)] + bias[hidden + lane];
    dst[planar_index(p, lane, hidden, area)] = value * gate_planar(expanded, bias, p, lane, area);
}
