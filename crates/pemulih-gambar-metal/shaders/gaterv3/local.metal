#include "common.h"

// Local gate: two grouped 3x3 convolutions over channel pairs, multiplied.

template <typename T, bool FloatWeights>
static void gaterv3_local_impl(
    device T* data,
    device const uint* packed,
    constant Push& op,
    uint gid
) {
    int i = 4 * int(gid);
    int channels = op.output_channels;
    int p = i / channels;
    if (p >= op.batch * op.h * op.w) return;
    int c = i % channels;
    int x = p % op.w;
    int y = (p / op.w) % op.h;
    int stride = 2 * channels;
    float4 left = param4<FloatWeights>(packed, op.weights.y, c);
    float4 right = param4<FloatWeights>(packed, op.weights.y, c + channels);
    if (op.weights.x < 0) {
        store4(data, op.output_offset + i, left * right, op.mixed);
        return;
    }
    for (int dy = -1; dy <= 1; ++dy) {
        if (y + dy < 0 || y + dy >= op.h) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            if (x + dx < 0 || x + dx >= op.w) continue;
            int pos = op.offsets.x + (p + dy * op.w + dx) * stride + c;
            int tap = ((dy + 1) * 3 + dx + 1) * 2 * stride + c;
            float4 a = load4(data, pos);
            float4 b = load4(data, pos + channels);
            left = fma(a.xxzz, param4<FloatWeights>(packed, op.weights.x, tap), left);
            left = fma(a.yyww, param4<FloatWeights>(packed, op.weights.x, tap + stride), left);
            right = fma(b.xxzz, param4<FloatWeights>(packed, op.weights.x, tap + channels), right);
            right = fma(b.yyww, param4<FloatWeights>(packed, op.weights.x, tap + stride + channels), right);
        }
    }
    store4(data, op.output_offset + i, left * right, op.mixed);
}

kernel void gaterv3_local_f32(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    (void)rgb_in; (void)rgb_out;
    gaterv3_local_impl<float, true>(data, packed, op, gid);
}

kernel void gaterv3_local_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    (void)rgb_in; (void)rgb_out;
    gaterv3_local_impl<half, false>(data, packed, op, gid);
}
