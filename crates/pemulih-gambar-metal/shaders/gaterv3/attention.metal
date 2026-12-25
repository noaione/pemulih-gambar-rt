#include "common.h"

// Spatial attention (32-wide heads, 64-token chunks, online softmax).

template <typename T>
static void gaterv3_attention_impl(
    device T* data,
    constant Push& op,
    uint group,
    uint lane,
    threadgroup float keys[64][32],
    threadgroup float values[64][32]
) {
    constexpr int CHUNK = 64;
    constexpr int HEAD_DIM = 32;
    int tokens = op.h * op.w;
    int heads = op.output_channels / HEAD_DIM;
    int query_blocks = (tokens + CHUNK - 1) / CHUNK;
    int g = int(group);
    int n = g / (query_blocks * heads);
    if (n >= op.batch) return;
    int head = (g / query_blocks) % heads;
    int query = (g % query_blocks) * CHUNK + int(lane);
    bool in_range = query < tokens;
    int stride = op.channels.x;
    int dim = op.output_channels;
    int base = op.offsets.x + n * tokens * stride + head * HEAD_DIM;

    float q[HEAD_DIM];
    float acc[HEAD_DIM];
    for (int k = 0; k < HEAD_DIM; ++k) {
        q[k] = in_range ? load_act(data, base + query * stride + k) * 0.1767766952966369f : 0.0f;
        acc[k] = 0.0f;
    }
    float running_max = as_type<float>(0xff800000u);
    float denominator = 0.0f;
    for (int start = 0; start < tokens; start += CHUNK) {
        int count = min(tokens - start, CHUNK);
        for (int i = int(lane); i < count * HEAD_DIM; i += CHUNK) {
            int token = base + (start + i / HEAD_DIM) * stride + (i % HEAD_DIM);
            keys[i / HEAD_DIM][i % HEAD_DIM] = load_act(data, token + dim);
            values[i / HEAD_DIM][i % HEAD_DIM] = load_act(data, token + 2 * dim);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = 0; j < count; ++j) {
            float score = 0.0f;
            for (int k = 0; k < HEAD_DIM; ++k) score = fma(q[k], keys[j][k], score);
            float next_max = max(running_max, score);
            float factor = precise::exp(running_max - next_max);
            float p = precise::exp(score - next_max);
            denominator = denominator * factor + p;
            for (int k = 0; k < HEAD_DIM; ++k) acc[k] = fma(p, values[j][k], acc[k] * factor);
            running_max = next_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!in_range) return;
    float inverse = 1.0f / denominator;
    for (int k = 0; k < HEAD_DIM; ++k) {
        store_act(
            data,
            op.output_offset + (n * tokens + query) * dim + head * HEAD_DIM + k,
            acc[k] * inverse,
            op.mixed
        );
    }
}

kernel void gaterv3_attention_f32(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)packed; (void)rgb_in; (void)rgb_out;
    threadgroup float keys[64][32];
    threadgroup float values[64][32];
    gaterv3_attention_impl<float>(data, op, tg.x, lane, keys, values);
}

kernel void gaterv3_attention_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)packed; (void)rgb_in; (void)rgb_out;
    threadgroup float keys[64][32];
    threadgroup float values[64][32];
    gaterv3_attention_impl<half>(data, op, tg.x, lane, keys, values);
}
