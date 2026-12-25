#include "math.h"

// Shared-memory tiled NHWC convolution (32 pixels x 32 output channels).
// 8x8 = 64 threads per threadgroup, 4x4 per thread, FP32 accumulation.
// op.scratch != 0 fuses SiLU.

template <typename T, bool FloatWeights, bool FloatBias>
static void conv_impl(
    device T* data,
    device const uint* packed,
    constant Push& op,
    uint group,
    uint2 lid,
    uint tid,
    threadgroup float inputs[32][16],
    threadgroup float filters[16][32]
) {
    constexpr int TILE = 32;
    constexpr int DEPTH = 16;
    int output_blocks = (op.output_channels + TILE - 1) / TILE;
    int base_pixel = int(group) / output_blocks * TILE;
    int base_channel = int(group) % output_blocks * TILE;
    int total_pixels = op.batch * op.h * op.w;
    if (base_pixel >= total_pixels) return;

    int lx = int(lid.x);
    int ly = int(lid.y);
    int cin = op.channels.x - op.channel_offset;
    int ksize = op.kernel_size;
    int half_k = ksize / 2;
    int length = cin * ksize * ksize;
    bool apply_silu = op.scratch != 0;

    float4 sum[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
    for (int start = 0; start < length; start += DEPTH) {
        for (int i = 0; i < 8; ++i) {
            int linear = int(tid) + 64 * i;
            int spatial = linear / DEPTH;
            int k = linear % DEPTH;
            int coord = start + k;
            int pixel = base_pixel + spatial;
            int channel = base_channel + spatial;

            float in_val = 0.0f;
            if (pixel < total_pixels && coord < length) {
                int kc = coord / cin;
                int x = (pixel % op.w) + (kc % ksize) - half_k;
                int y = ((pixel / op.w) % op.h) + (kc / ksize) - half_k;
                if (x >= 0 && x < op.w && y >= 0 && y < op.h) {
                    int image = pixel / (op.h * op.w);
                    int index = ((image * op.h + y) * op.w + x) * op.channels.x +
                                op.channel_offset + (coord % cin);
                    in_val = load_act(data, op.offsets.x + index);
                }
            }
            inputs[spatial][k] = in_val;

            float w_val = 0.0f;
            if (channel < op.output_channels && coord < length) {
                w_val = param<FloatWeights>(packed, op.weights.x, channel * length + coord);
            }
            filters[k][spatial] = w_val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k = 0; k < DEPTH; ++k) {
            float4 b = float4(
                filters[k][lx],
                filters[k][lx + 8],
                filters[k][lx + 16],
                filters[k][lx + 24]
            );
            for (int r = 0; r < 4; ++r) {
                sum[r] = fma(float4(inputs[ly + 8 * r][k]), b, sum[r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int r = 0; r < 4; ++r) {
        int pixel = base_pixel + ly + 8 * r;
        if (pixel >= total_pixels) break;
        for (int j = 0; j < 4; ++j) {
            int channel = base_channel + lx + 8 * j;
            if (channel < op.output_channels) {
                float bias = 0.0f;
                if (op.weights.y >= 0) {
                    bias = param<FloatBias>(packed, op.weights.y, channel);
                }
                float value = sum[r][j] + bias;
                if (apply_silu) {
                    value = rounded_if_mixed(value, op.mixed);
                    value *= sigmoid_f(value);
                }
                store_act(data, op.output_offset + pixel * op.output_channels + channel, value, op.mixed);
            }
        }
    }
}

kernel void gaterv3_conv_f32(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float inputs[32][16];
    threadgroup float filters[16][32];
    conv_impl<float, true, true>(data, packed, op, tg.x, lid.xy, tid, inputs, filters);
}

kernel void gaterv3_conv_mixed(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float inputs[32][16];
    threadgroup float filters[16][32];
    conv_impl<half, false, true>(data, packed, op, tg.x, lid.xy, tid, inputs, filters);
}

kernel void gaterv3_conv_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    threadgroup float inputs[32][16];
    threadgroup float filters[16][32];
    conv_impl<half, false, false>(data, packed, op, tg.x, lid.xy, tid, inputs, filters);
}
