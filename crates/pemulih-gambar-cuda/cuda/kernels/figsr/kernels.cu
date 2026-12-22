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

namespace {
// Each warp takes 16 pixels of two rows. The 1x17 and 17x1 kernels set the staged box.
constexpr int spatial_tile_w = 16, spatial_tile_h = 16, spatial_threads = spatial_tile_h * 16, spatial_radius = 8;

template<int KH, int KW>
struct SpatialHalo {
    static constexpr int w = spatial_tile_w + KW - 1, h = spatial_tile_h + KH - 1, steps = (KH * KW + 1) / 2;
    __align__(16) half values[w * h * fourier];

    __device__ __forceinline__ void store(int box_y, int box_x, uint4 value) {
        const int y = box_y - spatial_radius + KH / 2, x = box_x - spatial_radius + KW / 2;
        if (unsigned(y) < unsigned(h) && unsigned(x) < unsigned(w))
            *reinterpret_cast<uint4*>(values + (y * w + x) * fourier) = value;
    }

    // Two taps of eight channels per MMA. `weights` holds one uint2 per lane and MMA, zero-padded after the last tap.
    __device__ __forceinline__ void convolve(Accumulator<false> (&acc)[2], const uint2* weights) const {
        const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
        #pragma unroll
        for (int step = 0; step < steps; ++step) {
            constexpr int last = KH * KW - 1;
            const int second = 2 * step < last ? 2 * step + 1 : last;
            const int tap = lane < 16 ? 2 * step / KW * w + 2 * step % KW : second / KW * w + second % KW;
            const uint2 b = weights[step * 32 + lane];
            #pragma unroll
            for (int row = 0; row < 2; ++row) {
                unsigned a[4];
                load_matrix_x4(a, values + ((warp * 2 + row) * w + lane % 16 + tap) * fourier);
                acc[row].mma(a, b.x, b.y);
            }
        }
    }
};

__device__ __forceinline__ uint4 biased_input(const half* source, const float* bias, bool fp16) {
    const uint4 raw = *reinterpret_cast<const uint4*>(source);
    uint4 out;
    #pragma unroll
    for (int c = 0; c < fourier; ++c)
        reinterpret_cast<half*>(&out)[c] =
            __float2half_rn(__half2float(reinterpret_cast<const half*>(&raw)[c]) + round_half(bias[c], fp16));
    return out;
}
}

// The 13x13, 1x17 and 17x1 branches (split, 8->8 convolution, gate) and the Fourier branch's
// RMSNorm and gate in one launch, so the expansion buffer is read once. The spatial branches
// round to half where the scalar split/gate path does.
extern "C" __global__ void __launch_bounds__(spatial_threads, 3) spatial_branches(
    half* out, const half* expanded, const uint2* weights, const float* square_bias, const float* row_bias,
    const float* column_bias, const float* expand_bias, const float* inverse, const float* inverse_norm,
    float ortho, int h, int w, bool compact, bool fp16) {
    __shared__ SpatialHalo<13, 13> square;
    __shared__ SpatialHalo<1, 17> row;
    __shared__ SpatialHalo<17, 1> column;
    constexpr int first = hidden - 4 * fourier, box_w = spatial_tile_w + 2 * spatial_radius;
    const int x0 = blockIdx.x * spatial_tile_w, y0 = blockIdx.y * spatial_tile_h, image = blockIdx.z;
    const int stride = compact ? compact_expansion : expansion;
    const half* value_source = expanded + expanded_index(0, hidden + first + fourier, compact);
    const half* gate_source = expanded + expanded_index(0, first, compact);

    for (int i = threadIdx.x; i < box_w * (spatial_tile_h + 2 * spatial_radius); i += spatial_threads) {
        const int box_y = i / box_w, box_x = i % box_w;
        const int y = y0 + box_y - spatial_radius, x = x0 + box_x - spatial_radius;
        uint4 pixel[3] = {};
        if (unsigned(y) < unsigned(h) && unsigned(x) < unsigned(w)) {
            const half* source = value_source + ((size_t(image) * h + y) * w + x) * stride;
            #pragma unroll
            for (int branch = 0; branch < 3; ++branch)
                pixel[branch] = biased_input(source + branch * fourier,
                                             expand_bias + hidden + first + (branch + 1) * fourier, fp16);
        }
        square.store(box_y, box_x, pixel[0]);
        row.store(box_y, box_x, pixel[1]);
        column.store(box_y, box_x, pixel[2]);
    }
    __syncthreads();

    // The square halo is free after its convolution and then holds all three results, 24 channels per pixel.
    constexpr int spatial = 3 * fourier;
    static_assert(sizeof(square.values) >= spatial_threads * spatial * sizeof(half));
    half* results = square.values;
    const auto store = [&](const Accumulator<false> (&acc)[2], int offset) {
        const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            #pragma unroll
            for (int half_row = 0; half_row < 2; ++half_row) {
                const int pixel = (warp * 2 + r) * spatial_tile_w + lane / 4 + half_row * 8;
                *reinterpret_cast<unsigned*>(results + pixel * spatial + offset + lane % 4 * 2) =
                    acc[r].packed_half2(half_row);
            }
    };
    constexpr int row_weights = SpatialHalo<13, 13>::steps * 32;
    constexpr int column_weights = row_weights + SpatialHalo<1, 17>::steps * 32;
    {
        Accumulator<false> acc[2];
        square.convolve(acc, weights);
        __syncthreads();
        store(acc, 0);
    }
    {
        Accumulator<false> acc[2];
        row.convolve(acc, weights + row_weights);
        store(acc, fourier);
    }
    {
        Accumulator<false> acc[2];
        column.convolve(acc, weights + column_weights);
        store(acc, 2 * fourier);
    }
    __syncthreads();

    // One pixel per thread: the gates and the outputs of the four branches are 64 contiguous bytes each.
    const int thread = threadIdx.x, y = y0 + thread / spatial_tile_w, x = x0 + thread % spatial_tile_w;
    if (y >= h || x >= w) return;
    const size_t area = size_t(h) * w, offset = size_t(y) * w + x, pixel = image * area + offset;
    const uint4* gates = reinterpret_cast<const uint4*>(gate_source + pixel * stride);
    uint4* gated = reinterpret_cast<uint4*>(out + pixel * hidden + first);
    const auto silu = [](float g) { return g / (1.f + expf(-g)); };

    float values[fourier], squared = 0.f;
    #pragma unroll
    for (int c = 0; c < fourier; ++c) {
        values[c] = inverse[(size_t(image) * fourier + c) * area + offset] * ortho;
        squared = fmaf(values[c], values[c], squared);
    }
    const float scale = 1.f / fmaf(sqrtf(squared), inverse_norm[2 * fourier + 1], inverse_norm[2 * fourier]);
    uint4 packed = gates[0];
    half* channels = reinterpret_cast<half*>(&packed);
    #pragma unroll
    for (int c = 0; c < fourier; ++c)
        channels[c] = __float2half_rn(fmaf(values[c] * scale, inverse_norm[c], inverse_norm[fourier + c]) *
                                      silu(__half2float(channels[c]) + expand_bias[first + c]));
    gated[0] = packed;

    const float* branch_bias[3] = {square_bias, row_bias, column_bias};
    #pragma unroll
    for (int branch = 0; branch < 3; ++branch) {
        const int base = (branch + 1) * fourier;
        const uint4 convolved = *reinterpret_cast<const uint4*>(results + thread * spatial + branch * fourier);
        packed = gates[branch + 1];
        #pragma unroll
        for (int c = 0; c < fourier; ++c) {
            const float value = round_half(__half2float(reinterpret_cast<const half*>(&convolved)[c]) +
                                               round_half(branch_bias[branch][c], fp16), true);
            const float g = round_half(__half2float(channels[c]) + round_half(expand_bias[first + base + c], fp16), true);
            channels[c] = __float2half_rn(value * round_half(silu(g), fp16));
        }
        gated[branch + 1] = packed;
    }
}

namespace {
constexpr int project_tile = 16, project_output = 32, project_threads = 128, project_halo = project_tile + 2;
constexpr int project_slices = hidden / 16;

// 3x3 80->32 projection, bias, residual and the next block's RMSNorm. Four warps take four rows of
// 16 pixels each. `weights` is ordered slice of 16 inputs, tap, output, input.
template<bool HalfAccumulation>
__device__ void project_residual(half* state, half* normalized, const half* source, const half* weights,
                                 const float* bias, const float* parameters, int h, int w,
                                 half (*activations)[project_halo * project_halo * 16],
                                 half (*filters)[3 * project_output * 16]) {
    constexpr int rows = project_tile / (project_threads / 32), groups = project_output / 8;
    constexpr int row_steps = project_slices * 3;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int x0 = blockIdx.x * project_tile, y0 = blockIdx.y * project_tile, image = blockIdx.z;
    const auto load_slice = [&](int slice) {
        for (int i = threadIdx.x; i < project_halo * project_halo * 2; i += project_threads) {
            const int pixel = i / 2, chunk = i % 2;
            const int y = y0 - 1 + pixel / project_halo, x = x0 - 1 + pixel % project_halo;
            const bool valid = unsigned(y) < unsigned(h) && unsigned(x) < unsigned(w);
            const half* input =
                valid ? source + ((size_t(image) * h + y) * w + x) * hidden + slice * 16 + chunk * 8 : source;
            copy_async(activations[slice % 2] + swizzle16(pixel, chunk), input, valid);
        }
    };
    const auto load_filters = [&](int step) {
        #pragma unroll
        for (int i = threadIdx.x; i < 3 * project_output * 2; i += project_threads)
            copy_async_always(filters[step % 2] + swizzle16(i / 2, i % 2),
                              weights + (step * 3 * project_output * 2 + i) * 8);
    };
    load_slice(0);
    load_filters(0);
    cp_async_commit();

    Accumulator<HalfAccumulation> acc[rows][groups];
    for (int step = 0; step < row_steps; ++step) {
        cp_async_wait<0>();
        __syncthreads();
        const int slice = step / 3, dy = step % 3;
        if (step + 1 < row_steps) {
            load_filters(step + 1);
            if (dy == 0 && slice + 1 < project_slices) load_slice(slice + 1);
            cp_async_commit();
        }
        #pragma unroll
        for (int dx = 0; dx < 3; ++dx) {
            unsigned a[rows][4], b[groups / 2][4];
            #pragma unroll
            for (int r = 0; r < rows; ++r)
                load_matrix_x4(a[r], activations[slice % 2] +
                                         swizzle16((warp * rows + r + dy) * project_halo + lane % 16 + dx, lane / 16));
            #pragma unroll
            for (int g = 0; g < groups / 2; ++g)
                load_matrix_x4(b[g], filters[step % 2] + swizzle16(dx * project_output + 16 * g + lane / 16 * 8 + lane % 8,
                                                                   lane / 8 % 2));
            #pragma unroll
            for (int r = 0; r < rows; ++r)
                #pragma unroll
                for (int g = 0; g < groups; ++g)
                    acc[r][g].mma(a[r], b[g / 2][g % 2 * 2], b[g / 2][g % 2 * 2 + 1]);
        }
    }

    // Lanes hold channel pairs of eight pixels. Transpose each row through shared memory so the state
    // and norm move in 16-byte vectors; updating the state 4 bytes at a time doubled the kernel time. The last
    // slice reads activations[0], so activations[1] is free.
    static_assert(project_slices % 2 == 1);
    half* row_values = activations[1] + warp * project_tile * project_output;
    #pragma unroll
    for (int r = 0; r < rows; ++r) {
        const int y = y0 + warp * rows + r;
        if (y >= h) continue;
        __syncwarp();
        #pragma unroll
        for (int half_row = 0; half_row < 2; ++half_row)
            #pragma unroll
            for (int g = 0; g < groups; ++g)
                *reinterpret_cast<unsigned*>(row_values + (lane / 4 + 8 * half_row) * project_output + 8 * g +
                                             lane % 4 * 2) = acc[r][g].packed_half2(half_row);
        __syncwarp();
        #pragma unroll
        for (int half_row = 0; half_row < 2; ++half_row) {
            // Lanes past the right edge still take part in the shuffles, so they reread the last pixel.
            const int x = x0 + lane / 4 + 8 * half_row, c = lane % 4 * 8;
            const size_t base = ((size_t(image) * h + y) * w + min(x, w - 1)) * project_output + c;
            const uint4 projected =
                *reinterpret_cast<const uint4*>(row_values + (lane / 4 + 8 * half_row) * project_output + c);
            uint4 value = *reinterpret_cast<const uint4*>(state + base);
            half* values = reinterpret_cast<half*>(&value);
            float squared = 0.f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                values[i] = __float2half_rn(__half2float(reinterpret_cast<const half*>(&projected)[i]) + bias[c + i] +
                                            __half2float(values[i]));
                squared = fmaf(__half2float(values[i]), __half2float(values[i]), squared);
            }
            const float inverse = 1.f / fmaf(sqrtf(quad_sum(squared)), parameters[2 * project_output + 1],
                                             parameters[2 * project_output]);
            if (x >= w) continue;
            *reinterpret_cast<uint4*>(state + base) = value;
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                values[i] = __float2half_rn(fmaf(__half2float(values[i]) * inverse, parameters[c + i],
                                                 parameters[project_output + c + i]));
            *reinterpret_cast<uint4*>(normalized + base) = value;
        }
    }
}
}

#define FIGSR_PROJECT_RESIDUAL(name, half_acc)                                                               \
    extern "C" __global__ void __launch_bounds__(project_threads, 3) name(                                   \
        half* state, half* normalized, const half* source, const half* weights, const float* bias,           \
        const float* parameters, int h, int w) {                                                             \
        __shared__ __align__(16) half activations[2][project_halo * project_halo * 16];                      \
        __shared__ __align__(16) half filters[2][3 * project_output * 16];                                   \
        project_residual<half_acc>(state, normalized, source, weights, bias, parameters, h, w, activations,  \
                                   filters);                                                                 \
    }
FIGSR_PROJECT_RESIDUAL(project_residual_f16, true)
FIGSR_PROJECT_RESIDUAL(project_residual_f32, false)

// The learned filter between the FFTs: RMSNorm, depthwise 3x3 with residual, 1x1 and GELU, all in FP32.
// Each thread takes one bin of a 16x16 tile. Channels are the eight real parts, then the eight imaginary
// parts; the output pairs adjacent channels.
extern "C" __global__ void __launch_bounds__(256) spectral_mix(
    float2* out, const float2* source, const float* norm, const half* depth_weight, const float* depth_bias,
    const half* point_weight, const float* point_bias, int h, int bins, float ortho) {
    constexpr int tile = 16, halo = tile + 2, channels = 2 * fourier, taps = 9;
    __shared__ __align__(16) float values[halo * halo][channels];
    __shared__ __align__(16) float depth[taps][channels];
    __shared__ __align__(16) float point[channels][channels];
    const int thread = threadIdx.x, x0 = blockIdx.x * tile, y0 = blockIdx.y * tile;
    const size_t area = size_t(h) * bins, image = size_t(blockIdx.z) * fourier * area;

    point[thread / channels][thread % channels] = __half2float(point_weight[thread]);
    if (thread < taps * channels) depth[thread % taps][thread / taps] = __half2float(depth_weight[thread]);
    for (int i = thread; i < halo * halo; i += 256) {
        const int y = y0 - 1 + i / halo, x = x0 - 1 + i % halo;
        const bool valid = unsigned(y) < unsigned(h) && unsigned(x) < unsigned(bins);
        float v[channels] = {}, squared = 0.f;
        if (valid) {
            #pragma unroll
            for (int c = 0; c < fourier; ++c) {
                const float2 bin = source[image + c * area + size_t(y) * bins + x];
                v[c] = bin.x * ortho;
                v[fourier + c] = bin.y * ortho;
                squared = fmaf(v[c], v[c], fmaf(v[fourier + c], v[fourier + c], squared));
            }
            const float inverse = 1.f / fmaf(sqrtf(squared), norm[2 * channels + 1], norm[2 * channels]);
            #pragma unroll
            for (int c = 0; c < channels; ++c) v[c] = fmaf(v[c] * inverse, norm[c], norm[channels + c]);
        }
        #pragma unroll
        for (int c = 0; c < channels; c += 4)
            *reinterpret_cast<float4*>(&values[i][c]) = make_float4(v[c], v[c + 1], v[c + 2], v[c + 3]);
    }
    __syncthreads();

    const int row = thread / tile, column = thread % tile, y = y0 + row, x = x0 + column;
    if (y >= h || x >= bins) return;
    float mixed[channels];
    #pragma unroll
    for (int c = 0; c < channels; ++c)
        mixed[c] = depth_bias[c] + values[(row + 1) * halo + column + 1][c];
    #pragma unroll
    for (int tap = 0; tap < taps; ++tap) {
        const float* pixel = values[(row + tap / 3) * halo + column + tap % 3];
        #pragma unroll
        for (int c = 0; c < channels; c += 4) {
            const float4 a = *reinterpret_cast<const float4*>(pixel + c);
            const float4 b = *reinterpret_cast<const float4*>(&depth[tap][c]);
            mixed[c] = fmaf(a.x, b.x, mixed[c]);
            mixed[c + 1] = fmaf(a.y, b.y, mixed[c + 1]);
            mixed[c + 2] = fmaf(a.z, b.z, mixed[c + 2]);
            mixed[c + 3] = fmaf(a.w, b.w, mixed[c + 3]);
        }
    }
    const auto project = [&](int channel) {
        float sum = point_bias[channel];
        #pragma unroll
        for (int c = 0; c < channels; c += 4) {
            const float4 b = *reinterpret_cast<const float4*>(&point[channel][c]);
            sum = fmaf(mixed[c], b.x, fmaf(mixed[c + 1], b.y, fmaf(mixed[c + 2], b.z, fmaf(mixed[c + 3], b.w, sum))));
        }
        return sum * 0.5f * (1.f + erff(sum * 0.7071067811865475f));
    };
    for (int c = 0; c < fourier; ++c)
        out[image + c * area + size_t(y) * bins + x] = make_float2(project(2 * c), project(2 * c + 1));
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
