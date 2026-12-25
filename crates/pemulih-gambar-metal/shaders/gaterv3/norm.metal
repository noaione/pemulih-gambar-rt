#include "common.h"

// RMSNorm (kind 2), optionally fused with LocalSkip (5) / GlobalSkip (7).

template <typename T, bool FloatWeights>
static void gaterv3_norm_impl(
    device T* data,
    device const uint* packed,
    constant Push& op,
    uint group,
    uint lane,
    threadgroup float partial[64]
) {
    constexpr int MAX_QUARTETS = 8;
    int quartets_per_pixel = op.output_channels / 4;
    int threads = 64;
    while (threads > quartets_per_pixel || quartets_per_pixel % threads != 0) threads >>= 1;
    int count = quartets_per_pixel / threads;
    int slot = int(lane) / threads;
    int pixel = int(group) * (64 / threads) + slot;
    bool inside = pixel < op.batch * op.h * op.w;
    bool fused = op.kind != 2;

    float4 values[MAX_QUARTETS];
    float sum = 0.0f;
    if (inside) {
        int base = pixel * op.output_channels;
        for (int i = 0; i < count; ++i) {
            int c = 4 * (int(lane) % threads + i * threads);
            int index = base + c;
            float4 value = load4(data, op.offsets.x + index);
            if (op.kind == 5) {
                int image = pixel / (op.h * op.w);
                float4 scale = load4(data, op.offsets.y + image * op.output_channels + c);
                value = stored4<T>(
                    fma(value * scale, param4<FloatWeights>(packed, op.weights.x, c), load4(data, op.offsets.z + index)),
                    op.mixed
                );
            } else if (op.kind == 7) {
                value = mish4(value);
                if (op.offsets.y >= 0) {
                    value = fma(value, param4<FloatWeights>(packed, op.weights.x, c), load4(data, op.offsets.y + index));
                }
                value = stored4<T>(value, op.mixed);
            }
            if (fused) store4(data, op.offsets.w + base + c, value, op.mixed);
            values[i] = value;
            sum += dot(value, value);
        }
    }
    float total;
    if (threads <= 32) {
        total = sum;
        for (int mask = threads >> 1; mask > 0; mask >>= 1) {
            total += simd_shuffle_xor(total, ushort(mask));
        }
    } else {
        // threads == 64 (2 simdgroups): reduce each simdgroup with simd_sum, then add.
        float sg_sum = simd_sum(sum);
        if ((lane & 31u) == 0u) {
            partial[lane >> 5u] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        total = partial[0] + partial[1];
    }
    if (!inside) return;
    float inverse = 1.0f / (sqrt(total / float(op.output_channels)) + 1e-6f);
    int scale_off = fused ? op.weights.y : op.weights.x;
    int shift_off = fused ? op.weights.z : op.weights.y;
    int base = pixel * op.output_channels;
    for (int i = 0; i < count; ++i) {
        int c = 4 * (int(lane) % threads + i * threads);
        store4(
            data,
            op.output_offset + base + c,
            fma(values[i] * inverse, param4<FloatWeights>(packed, scale_off, c), param4<FloatWeights>(packed, shift_off, c)),
            op.mixed
        );
    }
}

kernel void gaterv3_norm_f32(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float partial[64];
    gaterv3_norm_impl<float, true>(data, packed, op, tg.x, lane, partial);
}

kernel void gaterv3_norm_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float partial[64];
    gaterv3_norm_impl<half, false>(data, packed, op, tg.x, lane, partial);
}
