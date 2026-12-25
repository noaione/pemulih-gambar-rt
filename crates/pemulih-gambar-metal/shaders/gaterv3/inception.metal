#include "common.h"

// Inception gate: mish(g) * [identity | 3x3 | 1x11 | 11x1 depthwise bands].

template <typename T, bool FloatWeights>
static float4 inception_band_conv(
    device const T* data,
    device const uint* packed,
    constant Push& op,
    int pixel,
    int x,
    int y,
    int c,
    int band,
    int part,
    int kw,
    int kh,
    int offset
) {
    float4 result = param4<FloatWeights>(packed, op.weights.y, part * band + c % band);
    int base = op.offsets.x + pixel * op.channels.x + op.output_channels + c;
    int tap_base = offset * band + c % band;
    int dy_start = max(-kh / 2, -y);
    int dy_end = min(kh / 2, op.h - 1 - y);
    int dx_start = max(-kw / 2, -x);
    int dx_end = min(kw / 2, op.w - 1 - x);
    for (int dy = dy_start; dy <= dy_end; ++dy) {
        int row_off = base + dy * op.w * op.channels.x;
        int tap_row = tap_base + (dy + kh / 2) * kw * band;
        for (int dx = dx_start; dx <= dx_end; ++dx) {
            result = fma(
                load4(data, row_off + dx * op.channels.x),
                param4<FloatWeights>(packed, op.weights.x, tap_row + (dx + kw / 2) * band),
                result
            );
        }
    }
    return result;
}

template <typename T, bool FloatWeights>
static void gaterv3_inception_impl(
    device T* data,
    device const uint* packed,
    constant Push& op,
    uint group,
    uint lane
) {
    int pixels = op.batch * op.h * op.w;
    int hidden = op.output_channels;
    int band = hidden / 12;
    int identity = (hidden - 3 * band) / 4;
    int identity_groups = (pixels * identity + 63) / 64;
    int g = int(group);

    if (g < identity_groups) {
        int i = g * 64 + int(lane);
        if (i >= pixels * identity) return;
        int p = i / identity;
        int c = 4 * (i % identity);
        int base = op.offsets.x + p * op.channels.x + c;
        store4(data, op.output_offset + p * hidden + c, mish4(load4(data, base)) * load4(data, base + hidden), op.mixed);
        return;
    }
    g -= identity_groups;
    int band_quartets = band / 4;
    int part_groups = (pixels * band_quartets + 63) / 64;
    int part = g / part_groups;
    int item = (g % part_groups) * 64 + int(lane);
    int p = item / band_quartets;
    if (p >= pixels) return;
    int c = hidden - 3 * band + part * band + 4 * (item % band_quartets);
    int x = p % op.w;
    int y = (p / op.w) % op.h;
    float4 value;
    if (part == 0) {
        value = inception_band_conv<T, FloatWeights>(data, packed, op, p, x, y, c, band, 0, 3, 3, 0);
    } else if (part == 1) {
        value = inception_band_conv<T, FloatWeights>(data, packed, op, p, x, y, c, band, 1, 11, 1, 9);
    } else {
        value = inception_band_conv<T, FloatWeights>(data, packed, op, p, x, y, c, band, 2, 1, 11, 20);
    }
    store4(
        data,
        op.output_offset + p * hidden + c,
        mish4(load4(data, op.offsets.x + p * op.channels.x + c)) * value,
        op.mixed
    );
}

kernel void gaterv3_inception_f32(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    gaterv3_inception_impl<float, true>(data, packed, op, tg.x, lane);
}

kernel void gaterv3_inception_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)rgb_in; (void)rgb_out;
    gaterv3_inception_impl<half, false>(data, packed, op, tg.x, lane);
}
