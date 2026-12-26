#include "../common/math.h"

template <typename T>
static void figsr_norm_impl(
    device T* data,
    device const uint* packed,
    constant Push& op,
    uint group,
    uint lane,
    threadgroup float s_sum[64]
) {
    int pixels = op.batch * op.h * op.w;
    int q = int(lane) & 7;
    int row = int(lane) >> 3;
    int p = int(group) * 8 + row;
    bool valid = p < pixels;
    int ch = q * 4;
    int idx = p * 32 + ch;

    if (op.kind == 2) { // ResidualAddOnly
        if (!valid) return;
        float4 s = load4(data, op.offsets.x + idx) + load4(data, op.offsets.y + idx);
        store4(data, op.output_offset + idx, s, op.mixed);
        return;
    }

    float4 v = float4(0.0f);
    if (valid) {
        if (op.kind == 0) { // RmsNormOnly
            v = load4(data, op.offsets.x + idx);
        } else { // ResidualNormPair: primary norm_out, extra state_out in offsets.w
            v = load4(data, op.offsets.x + idx) + load4(data, op.offsets.y + idx);
            store4(data, op.offsets.w + idx, v, op.mixed);
        }
    }

    s_sum[lane] = valid ? dot(v, v) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid) {
        int base = row * 8;
        float sum = s_sum[base] + s_sum[base + 1] + s_sum[base + 2] + s_sum[base + 3] +
                    s_sum[base + 4] + s_sum[base + 5] + s_sum[base + 6] + s_sum[base + 7];
        float den = sqrt(sum) * param_f32(packed, op.weights.x, 65) + param_f32(packed, op.weights.x, 64);
        float4 scale = param4<true>(packed, op.weights.x, ch);
        float4 offset = param4<true>(packed, op.weights.x, 32 + ch);
        store4(data, op.output_offset + idx, fma(v / den, scale, offset), op.mixed);
    }
}

kernel void figsr_norm_f32(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float s_sum[64];
    figsr_norm_impl<float>(data, packed, op, tg.x, lane, s_sum);
}

kernel void figsr_norm_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float s_sum[64];
    figsr_norm_impl<half>(data, packed, op, tg.x, lane, s_sum);
}
