#include "common.h"

// Channel attention mean + projection (two passes using FP32 scratch buffer(3)).

template <typename T>
static void gaterv3_mean_partial_impl(
    device const T* data,
    device float* scratch,
    constant Push& op,
    uint group,
    uint lane,
    threadgroup float partial[64]
) {
    constexpr int CHUNK = 256;
    int channels = op.output_channels;
    int pixels = op.input_h * op.input_w;
    int chunks = (pixels + CHUNK - 1) / CHUNK;
    int blocks = channels / 8;
    int image = int(group) / (blocks * chunks);
    if (image >= op.batch) return;
    int chunk = (int(group) / blocks) % chunks;
    int c = (int(group) % blocks) * 8 + int(lane) % 8;
    int end = min(chunk * CHUNK + CHUNK, pixels);
    float sum = 0.0f;
    for (int p = chunk * CHUNK + int(lane) / 8; p < end; p += 8) {
        sum += load_act(data, op.offsets.x + (image * pixels + p) * channels + c);
    }
    partial[lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 8) {
        for (int j = 1; j < 8; ++j) sum += partial[lane + j * 8];
        scratch[(image * chunks + chunk) * channels + c] = sum;
    }
}

template <typename T, bool FloatWeights>
static void gaterv3_mean_project_impl(
    device T* data,
    device const uint* packed,
    device const float* scratch,
    constant Push& op,
    uint group,
    uint lane,
    threadgroup float partial[64],
    threadgroup float average[256]
) {
    int channels = op.output_channels;
    int outputs = channels / 4;
    int image = int(group) / outputs;
    if (image >= op.batch) return;
    int chunks = op.scratch;
    int source = image * chunks * channels;
    for (int c = int(lane); c < channels; c += 64) {
        float sum = 0.0f;
        for (int j = 0; j < chunks; ++j) sum += scratch[source + j * channels + c];
        float avg = sum / float(op.input_h * op.input_w);
        if constexpr (is_same_v<T, half>) {
            average[c] = float(half(avg));
        } else {
            average[c] = rounded_if_mixed(avg, op.mixed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int c = (int(group) % outputs) * 4 + int(lane) / 16;
    float sum = 0.0f;
    for (int k = int(lane) % 16; k < channels; k += 16) {
        sum = fma(average[k], param<FloatWeights>(packed, op.weights.x, c * channels + k), sum);
    }
    partial[lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane % 16 != 0) return;
    for (int j = 1; j < 16; ++j) sum += partial[lane + j];
    store_act(data, op.output_offset + image * channels + c, sum + param<FloatWeights>(packed, op.weights.y, c), op.mixed);
}

kernel void gaterv3_mean_partial_f32(
    device const float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* scratch [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)packed; (void)rgb_in;
    threadgroup float partial[64];
    gaterv3_mean_partial_impl<float>(data, scratch, op, tg.x, lane, partial);
}

kernel void gaterv3_mean_partial_f16(
    device const half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* scratch [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)packed; (void)rgb_in;
    threadgroup float partial[64];
    gaterv3_mean_partial_impl<half>(data, scratch, op, tg.x, lane, partial);
}

kernel void gaterv3_mean_project_f32(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* scratch [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in;
    threadgroup float partial[64];
    threadgroup float average[256];
    gaterv3_mean_project_impl<float, true>(data, packed, scratch, op, tg.x, lane, partial, average);
}

kernel void gaterv3_mean_project_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* scratch [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in;
    threadgroup float partial[64];
    threadgroup float average[256];
    gaterv3_mean_project_impl<half, false>(data, packed, scratch, op, tg.x, lane, partial, average);
}
