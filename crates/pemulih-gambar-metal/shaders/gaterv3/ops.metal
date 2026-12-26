#include "common.h"
#include "../common/tiling_helpers.h"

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

// Fused tiling_extract + GateRV3 Pack: reads 8-bit RGB directly from the tiler arena
// into NHWC 8-ch activations, eliminating the planar FP32 input intermediate.
// buffer(0)=arena, buffer(1)=tiler args, buffer(2)=tiler arena (uchar*), buffer(3)=unused.
template <typename T>
static void gaterv3_pack_tiled_impl(
    device T* data,
    device const uint* args_raw,
    device const uchar* page_bytes,
    constant Push& op,
    uint3 tg,
    uint lane,
    threadgroup float lut[256]
) {
    device const ArgsHeader* hdr = reinterpret_cast<device const ArgsHeader*>(args_raw);
    for (uint i = lane; i < 256u; i += 64u) lut[i] = hdr->table[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const Record rec = get_record(args_raw, op.more[0].x);
    const TileGrid grid = rec.grid;
    int first_column = rec.a[0], first_row = rec.a[1], real = rec.a[2];
    bool edge_padding = grid.overlap != 0 || grid.context != 0 || grid.replicate != 0;
    int plane = op.h * op.w;
    int total = op.batch * plane;
    int p = int(tg.x) * 64 + int(lane);
    if (p >= total) return;

    int slot = p / plane;
    int rem = p - slot * plane;
    int py = rem / op.w;
    int px = rem - py * op.w;
    uint tile = uint(first_column) + uint(min(slot, real - 1));
    int left = tile_origin(grid.column + int(tile % uint(grid.columns)), grid.page_columns, grid.width,
                           grid.tile_w - 2 * grid.context, grid.step_x, grid.flush_edges != 0, grid.even) -
               grid.context;
    int top = tile_origin(grid.row + first_row + int(tile / uint(grid.columns)), grid.page_rows, grid.height,
                          grid.tile_h - 2 * grid.context, grid.step_y, grid.flush_edges != 0, grid.even) -
              grid.context;
    int x = left + pad_index(px, grid.tile_w, op.w);
    int y = top + pad_index(py, grid.tile_h, op.h);
    int sx = page_coordinate(x, grid.width, grid.flush_edges != 0);
    int sy = page_coordinate(y, grid.height, grid.flush_edges != 0);
    bool read_page = edge_padding || (sx == x && sy == y);

    float4 v0 = float4(0.0f);
    if (read_page) {
        uint source = uint(hdr->header[0]) + (uint(sy) * uint(grid.width) + uint(sx)) * 3u;
        v0 = float4(lut[uint(page_bytes[source])], lut[uint(page_bytes[source + 1u])], lut[uint(page_bytes[source + 2u])], 0.0f);
    } else {
        float bg = lut[uint(grid.background)];
        v0 = float4(bg, bg, bg, 0.0f);
    }
    int dst = op.output_offset + p * 8;
    store4(data, dst, v0, op.mixed);
    store4(data, dst + 4, float4(0.0f), op.mixed);
}

kernel void gaterv3_pack_tiled_f16(
    device half* data [[buffer(0)]],
    device const uint* args_raw [[buffer(1)]],
    device const uchar* page_bytes [[buffer(2)]],
    device float* unused [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)unused;
    threadgroup float lut[256];
    gaterv3_pack_tiled_impl<half>(data, args_raw, page_bytes, op, tg, lane, lut);
}

kernel void gaterv3_pack_tiled_f32(
    device float* data [[buffer(0)]],
    device const uint* args_raw [[buffer(1)]],
    device const uchar* page_bytes [[buffer(2)]],
    device float* unused [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)unused;
    threadgroup float lut[256];
    gaterv3_pack_tiled_impl<float>(data, args_raw, page_bytes, op, tg, lane, lut);
}

// Fused GateRV3 Rgb (+ tiling_copy when op.scratch == 0):
// reads NHWC 8-ch activations + 8-bit input RGB directly from the tiler arena.
// op.scratch == 0: writes 8-bit RGB directly to tiler arena (ov=0, zero planar float output).
// op.scratch != 0: writes planar FP32 RGB to model_io buffer (ov>0, consumed by tiling_blend).
// buffer(0)=arena, buffer(1)=weights, buffer(2)=tiler arena (uchar*), buffer(3)=tiler args, buffer(4)=Push.
// Note: packed model_io output offset is in op.more[1].x, tiler copy/extract record in op.more[0].x.
template <typename T>
static void gaterv3_rgb_tiled_impl(
    device const T* data,
    device const uint* packed,
    device uchar* page_bytes,
    device const uint* args_raw,
    device float* planar_out,
    constant Push& op,
    uint3 tg,
    uint lane,
    threadgroup float lut[256]
) {
    device const ArgsHeader* hdr = reinterpret_cast<device const ArgsHeader*>(args_raw);
    for (uint i = lane; i < 256u; i += 64u) lut[i] = hdr->table[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const Record rec = get_record(args_raw, op.more[0].x);
    const TileGrid grid = rec.grid;
    int first_column = rec.a[0], first_row = rec.a[1], real = rec.a[2];
    int plane = op.h * op.w;
    int total = min(op.batch, real) * plane;
    int p = int(tg.x) * 64 + int(lane);
    if (p >= total) return;

    int slot = p / plane;
    int rem = p - slot * plane;
    int y = rem / op.w;
    int x = rem - y * op.w;

    int width = grid.width;
    int height = grid.height;
    uint tile = uint(first_column) + uint(slot);
    int left = tile_origin(grid.column + int(tile % uint(grid.columns)), grid.page_columns, width,
                           grid.tile_w - 2 * grid.context, grid.step_x, grid.flush_edges != 0, grid.even);
    int top = tile_origin(grid.row + first_row + int(tile / uint(grid.columns)), grid.page_rows, height,
                          grid.tile_h - 2 * grid.context, grid.step_y, grid.flush_edges != 0, grid.even);
    if (op.scratch == 0 && (left + x >= width || top + y >= height)) return;

    bool edge_padding = grid.overlap != 0 || grid.context != 0 || grid.replicate != 0;
    int px_in = left - grid.context + pad_index(x, grid.tile_w, op.input_w);
    int py_in = top - grid.context + pad_index(y, grid.tile_h, op.input_h);
    int sx = page_coordinate(px_in, width, grid.flush_edges != 0);
    int sy = page_coordinate(py_in, height, grid.flush_edges != 0);
    bool read_page = edge_padding || (sx == px_in && sy == py_in);
    uint src_in = uint(hdr->header[0]) + (uint(sy) * uint(width) + uint(sx)) * 3u;
    float bg = lut[uint(grid.background)];
    int act_base = op.offsets.x + ((slot * op.input_h + y) * op.input_w + x) * op.channels.x;

    if (op.scratch == 0) {
        uint out_base = uint(hdr->header[3]) + (uint(top + y) * uint(width) + uint(left + x)) * 3u;
        for (uint c = 0; c < 3u; ++c) {
            float in_val = read_page ? lut[uint(page_bytes[src_in + c])] : bg;
            float val = fma(param_f32(packed, op.weights.x, int(c)), in_val, load_act(data, act_base + int(c)));
            float scaled = clamp(val, 0.0f, 1.0f) * 255.0f;
            page_bytes[out_base + c] = uchar(uint(rint(scaled)));
        }
    } else {
        int dst_base = op.output_offset + slot * 3 * plane + y * op.w + x;
        for (uint c = 0; c < 3u; ++c) {
            float in_val = read_page ? lut[uint(page_bytes[src_in + c])] : bg;
            planar_out[dst_base + int(c) * plane] =
                fma(param_f32(packed, op.weights.x, int(c)), in_val, load_act(data, act_base + int(c)));
        }
    }
}

kernel void gaterv3_rgb_copy_tiled_f16(
    device const half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]],
    device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float lut[256];
    gaterv3_rgb_tiled_impl<half>(data, packed, page_bytes, args_raw, nullptr, op, tg, lane, lut);
}

kernel void gaterv3_rgb_copy_tiled_f32(
    device const float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]],
    device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float lut[256];
    gaterv3_rgb_tiled_impl<float>(data, packed, page_bytes, args_raw, nullptr, op, tg, lane, lut);
}

// Note: for ov > 0 planar output, dispatch with separate args_raw bound via buffer(5).
kernel void gaterv3_rgb_planar_tiled_f16(
    device const half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]],
    device float* planar_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    device const uint* args_raw [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float lut[256];
    gaterv3_rgb_tiled_impl<half>(data, packed, page_bytes, args_raw, planar_out, op, tg, lane, lut);
}

kernel void gaterv3_rgb_planar_tiled_f32(
    device const float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]],
    device float* planar_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    device const uint* args_raw [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float lut[256];
    gaterv3_rgb_tiled_impl<float>(data, packed, page_bytes, args_raw, planar_out, op, tg, lane, lut);
}
