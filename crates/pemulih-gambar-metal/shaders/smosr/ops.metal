#include "../common/math.h"

// SMoSR non-convolution operations in NHWC layout (FP16 quartet or FP32 scalar).
// Direct MSL port of crates/pemulih-gambar-vulkan/shaders/smosr/ops.comp.

static inline int reflect_coord(int coord, int extent) {
    if (coord < 0) return -coord;
    return coord < extent ? coord : 2 * extent - coord - 2;
}

template <typename T>
static void smosr_ops_impl(
    device T* data,
    device const float* rgb_in,
    device float* rgb_out,
    constant Push& op,
    uint gid
) {
    int i = int(gid);
    switch (op.kind) {
        case 1: { // PackReflect: planar FP32 RGB -> NHWC 8ch reflected
            int pixels = op.batch * op.h * op.w;
            if (i >= pixels) return;
            int px = i % op.w;
            int py = (i / op.w) % op.h;
            int n = i / (op.h * op.w);
            int x = reflect_coord(px - op.kernel_size, op.input_w);
            int y = reflect_coord(py - op.kernel_size, op.input_h);
            int plane = op.input_h * op.input_w;
            int base = op.offsets.x + n * 3 * plane + y * op.input_w + x;
            float r = rgb_in[base];
            float g = rgb_in[base + plane];
            float b = rgb_in[base + 2 * plane];
            int dst = op.output_offset + i * 8;
            store4(data, dst, float4(r, g, b, 0.0f), op.mixed);
            store4(data, dst + 4, float4(0.0f), op.mixed);
            return;
        }
        case 2: { // Silu
            if constexpr (is_same_v<T, half>) {
                int total = op.batch * op.h * op.w * (op.output_channels / 4);
                if (i >= total) return;
                int idx = i * 4;
                float4 x = load4(data, op.offsets.x + idx);
                store4(data, op.output_offset + idx, x * sigmoid4(x), op.mixed);
            } else {
                int total = op.batch * op.h * op.w * op.output_channels;
                if (i >= total) return;
                float x = load_act(data, op.offsets.x + i);
                store_act(data, op.output_offset + i, x * sigmoid_f(x), op.mixed);
            }
            return;
        }
        case 3: { // TanhGate (+ optional middle skip in offsets.z)
            if constexpr (is_same_v<T, half>) {
                int per_pixel = op.output_channels / 4;
                int total = op.batch * op.h * op.w * per_pixel;
                if (i >= total) return;
                int p = i / per_pixel;
                int c = 4 * (i % per_pixel);
                int proj = op.offsets.x + p * op.channels.x + c;
                int skip = op.offsets.y + p * op.channels.y + c;
                float4 val = load4(data, proj);
                float4 gate = load4(data, proj + op.output_channels);
                float4 sc = load4(data, skip);
                float4 res = (val + sc) * tanh(gate);
                if (op.offsets.z >= 0) {
                    res += load4(data, op.offsets.z + p * op.channels.z + c);
                }
                store4(data, op.output_offset + p * op.output_channels + c, res, op.mixed);
            } else {
                int total = op.batch * op.h * op.w * op.output_channels;
                if (i >= total) return;
                int p = i / op.output_channels;
                int c = i % op.output_channels;
                int proj = op.offsets.x + p * op.channels.x + c;
                int skip = op.offsets.y + p * op.channels.y + c;
                float val = load_act(data, proj);
                float gate = load_act(data, proj + op.output_channels);
                float sc = load_act(data, skip);
                float res = (val + sc) * tanh(gate);
                if (op.offsets.z >= 0) {
                    res += load_act(data, op.offsets.z + p * op.channels.z + c);
                }
                store_act(data, op.output_offset + p * op.output_channels + c, res, op.mixed);
            }
            return;
        }
        case 4: { // Join: rgb[0..12] + body[0..48] + 0[0..4] -> 64ch
            if constexpr (is_same_v<T, half>) {
                int per_pixel = op.output_channels / 4;
                int total = op.batch * op.h * op.w * per_pixel;
                if (i >= total) return;
                int p = i / per_pixel;
                int c = 4 * (i % per_pixel);
                float4 v = float4(0.0f);
                if (c < 12) {
                    v = load4(data, op.offsets.x + p * op.channels.x + c);
                } else if (c < 60) {
                    v = load4(data, op.offsets.y + p * op.channels.y + c - 12);
                }
                store4(data, op.output_offset + p * op.output_channels + c, v, op.mixed);
            } else {
                int total = op.batch * op.h * op.w * op.output_channels;
                if (i >= total) return;
                int p = i / op.output_channels;
                int c = i % op.output_channels;
                float v = 0.0f;
                if (c < 12) {
                    v = load_act(data, op.offsets.x + p * op.channels.x + c);
                } else if (c < 60) {
                    v = load_act(data, op.offsets.y + p * op.channels.y + c - 12);
                }
                store_act(data, op.output_offset + p * op.output_channels + c, v, op.mixed);
            }
            return;
        }
        case 5: { // ShuffleCrop: NHWC 16ch -> planar FP32 RGB 2x cropped
            int total = op.batch * 3 * op.h * op.w;
            if (i >= total) return;
            int x = i % op.w;
            int row = i / op.w;
            int y = row % op.h;
            int c = (row / op.h) % 3;
            int n = row / (3 * op.h);
            int lane = c * 4 + (y % 2) * 2 + (x % 2);
            int pad = op.kernel_size;
            int pixel = (n * op.input_h + y / 2 + pad) * op.input_w + x / 2 + pad;
            rgb_out[op.output_offset + i] = load_act(data, op.offsets.x + pixel * op.channels.x + lane);
            return;
        }
    }
}

kernel void smosr_ops_f32(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    (void)packed;
    smosr_ops_impl<float>(data, rgb_in, rgb_out, op, gid);
}

kernel void smosr_ops_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    (void)packed;
    smosr_ops_impl<half>(data, rgb_in, rgb_out, op, gid);
}
