#include "common.h"

// GateRV3 per-element schedule ops (GateRV3Op ids).

template <typename T, bool FloatWeights>
static void gaterv3_ops_impl(
    device T* data,
    device const uint* packed,
    device const float* rgb_in,
    device float* rgb_out,
    constant Push& op,
    uint item_u
) {
    int item = int(item_u);
    if (op.kind == 16) { // Rgb: crop padded 8-ch output and add gamma * input.
        int plane = op.h * op.w;
        if (item >= op.batch * 3 * plane) return;
        int nc = item / plane;
        int pixel = item % plane;
        int n = nc / 3;
        int c = nc % 3;
        int src = ((n * op.input_h + pixel / op.w) * op.input_w + pixel % op.w) * op.channels.x + c;
        rgb_out[op.output_offset + item] = fma(
            param_f32(packed, op.weights.x, c),
            rgb_in[op.offsets.y + item],
            load_act(data, op.offsets.x + src)
        );
        return;
    }

    if (op.kind == 10 && !is_same_v<T, half>) { // Unfused Silu for FP32, one element per thread.
        if (item >= op.batch * op.h * op.w * op.output_channels) return;
        float x = load_act(data, op.offsets.x + item);
        store_act(data, op.output_offset + item, x * sigmoid_f(x), op.mixed);
        return;
    }

    int per_pixel = op.output_channels / 4;
    int p = item / per_pixel;
    if (p >= op.batch * op.h * op.w) return;
    int c = 4 * (item % per_pixel);
    int a = op.offsets.x + p * op.channels.x + c;
    int b = op.offsets.y + p * op.channels.y + c;
    float4 value = float4(0.0f);

    switch (op.kind) {
        case 0: { // Pack: reflection-padded planar RGB into 8 channels.
            if (c == 0) {
                int x = p % op.w;
                int y = (p / op.w) % op.h;
                int n = p / (op.h * op.w);
                int plane = op.input_h * op.input_w;
                int src = op.offsets.x + n * 3 * plane +
                          pad_index(y, op.input_h, op.h) * op.input_w +
                          pad_index(x, op.input_w, op.w);
                value = float4(rgb_in[src], rgb_in[src + plane], rgb_in[src + 2 * plane], 0.0f);
            }
            break;
        }
        case 5: { // LocalSkip
            int n = p / (op.h * op.w);
            value = fma(
                load4(data, a) * load4(data, op.offsets.y + n * op.channels.y + c),
                param4<FloatWeights>(packed, op.weights.x, c),
                load4(data, op.offsets.z + p * op.channels.z + c)
            );
            break;
        }
        case 7: { // GlobalSkip (optionally fused with Add when op.scratch == 1)
            value = mish4(load4(data, a));
            if (op.offsets.y >= 0) {
                value = fma(value, param4<FloatWeights>(packed, op.weights.x, c), load4(data, b));
            }
            if (op.scratch == 1) {
                value = stored4<T>(value, op.mixed) + load4(data, op.more[0].x + p * op.output_channels + c);
            }
            break;
        }
        case 8: { // Space to depth (Shuffle)
            int index = op.offsets.x + ((p / op.w) * 2 * op.input_w + (p % op.w) * 2) * op.channels.x + (c / 4);
            int stride = op.input_w * op.channels.x;
            value = float4(
                load_act(data, index),
                load_act(data, index + op.channels.x),
                load_act(data, index + stride),
                load_act(data, index + stride + op.channels.x)
            );
            break;
        }
        case 9: { // Concat
            int channel = c;
            for (int j = 0; j < 4 && op.offsets[j] >= 0; ++j) {
                if (channel < op.channels[j]) {
                    value = load4(data, op.offsets[j] + p * op.channels[j] + channel);
                    break;
                }
                channel -= op.channels[j];
            }
            break;
        }
        case 10: { // Silu (half path)
            float4 x = load4(data, a);
            value = x * sigmoid4(x);
            break;
        }
        case 11: { // Span
            float4 x = load4(data, a);
            value = (x + load4(data, b)) * (sigmoid4(x) - 0.5f);
            break;
        }
        case 12: { // Depthwise 3x3 on the last output_channels input channels
            int x = p % op.w;
            int y = (p / op.w) % op.h;
            int channel = op.channels.x - op.output_channels + c;
            value = param4<FloatWeights>(packed, op.weights.y, c);
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (x + dx < 0 || x + dx >= op.w || y + dy < 0 || y + dy >= op.h) continue;
                    int tap = (dy + 1) * 3 + dx + 1;
                    value = fma(
                        load4(data, op.offsets.x + (p + dy * op.w + dx) * op.channels.x + channel),
                        param4<FloatWeights>(packed, op.weights.x, c + tap * op.output_channels),
                        value
                    );
                }
            }
            break;
        }
        case 14: { // Gate: mish(g) * [identity | attention]
            int identity = op.output_channels - op.channels.y;
            float4 v = c < identity
                ? load4(data, a + op.output_channels)
                : load4(data, op.offsets.y + p * op.channels.y + c - identity);
            value = mish4(load4(data, a)) * v;
            break;
        }
        case 15: // Add
            value = load4(data, a) + load4(data, b);
            break;
        case 17: { // ShuffleConcat: depth-to-space followed by a skip
            int skip = op.channels.y;
            int half_c = op.output_channels - skip;
            if (c >= half_c) {
                value = load4(data, op.offsets.y + p * skip + c - half_c);
            } else {
                int row = p / op.w;
                int src = ((row / 2) * op.input_w + (p % op.w) / 2) * op.channels.x;
                int index = op.offsets.x + src + 4 * c + 2 * (row % 2) + (p % 2);
                value = float4(
                    load_act(data, index),
                    load_act(data, index + 4),
                    load_act(data, index + 8),
                    load_act(data, index + 12)
                );
            }
            break;
        }
    }
    store4(data, op.output_offset + p * op.output_channels + c, value, op.mixed);
}

kernel void gaterv3_ops_f32(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    gaterv3_ops_impl<float, true>(data, packed, rgb_in, rgb_out, op, gid);
}

kernel void gaterv3_ops_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    gaterv3_ops_impl<half, false>(data, packed, rgb_in, rgb_out, op, gid);
}
