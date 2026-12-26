#include "../common/math.h"
#include "../common/tiling_helpers.h"

// SMoSR non-convolution operations in NHWC layout (FP16 quartet or FP32 scalar).
// Direct MSL port of crates/pemulih-gambar-vulkan/shaders/smosr/ops.comp.
// Also includes fused tiled PackReflect / ShuffleCrop kernels matching GateRV3.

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

// Fused tiling_extract + PackReflect: reads uint8 page directly into NHWC 8ch reflected buffer.
template <typename T>
static void smosr_pack_reflect_tiled_impl(
    device T* data,
    device const uchar* page_bytes,
    device const uint* args_raw,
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
    int total = op.batch * plane;
    int p = int(tg.x) * 64 + int(lane);
    if (p >= total) return;

    int slot = p / plane;
    int rem = p - slot * plane;
    int py = rem / op.w;
    int px = rem - py * op.w;

    int dst = op.output_offset + p * 8;
    if (slot >= real) {
        store4(data, dst, float4(0.0f), op.mixed);
        store4(data, dst + 4, float4(0.0f), op.mixed);
        return;
    }

    int rx = reflect_coord(px - op.kernel_size, op.input_w);
    int ry = reflect_coord(py - op.kernel_size, op.input_h);

    int width = grid.width;
    int height = grid.height;
    uint tile = uint(first_column) + uint(slot);
    int left = tile_origin(grid.column + int(tile % uint(grid.columns)), grid.page_columns, width,
                           grid.tile_w - 2 * grid.context, grid.step_x, grid.flush_edges != 0, grid.even);
    int top = tile_origin(grid.row + first_row + int(tile / uint(grid.columns)), grid.page_rows, height,
                          grid.tile_h - 2 * grid.context, grid.step_y, grid.flush_edges != 0, grid.even);
    int px_in = left - grid.context + rx;
    int py_in = top - grid.context + ry;
    bool edge_padding = grid.overlap != 0 || grid.context != 0 || grid.replicate != 0;
    int sx = page_coordinate(px_in, width, grid.flush_edges != 0);
    int sy = page_coordinate(py_in, height, grid.flush_edges != 0);
    bool read_page = edge_padding || (sx == px_in && sy == py_in);
    float r, g, b;
    if (read_page) {
        uint src = uint(hdr->header[0]) + (uint(sy) * uint(width) + uint(sx)) * 3u;
        r = lut[uint(page_bytes[src])];
        g = lut[uint(page_bytes[src + 1u])];
        b = lut[uint(page_bytes[src + 2u])];
    } else {
        float bg = lut[uint(grid.background)];
        r = bg; g = bg; b = bg;
    }
    store4(data, dst, float4(r, g, b, 0.0f), op.mixed);
    store4(data, dst + 4, float4(0.0f), op.mixed);
}

kernel void smosr_pack_reflect_tiled_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const uchar* page_bytes [[buffer(2)]],
    device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)packed;
    threadgroup float lut[256];
    smosr_pack_reflect_tiled_impl<half>(data, page_bytes, args_raw, op, tg, lane, lut);
}

kernel void smosr_pack_reflect_tiled_f32(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const uchar* page_bytes [[buffer(2)]],
    device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)packed;
    threadgroup float lut[256];
    smosr_pack_reflect_tiled_impl<float>(data, page_bytes, args_raw, op, tg, lane, lut);
}

// Fused ShuffleCrop + tiling_copy (ov == 0, uint8 page output) or planar float output (ov > 0).
template <typename T>
static void smosr_shuffle_crop_tiled_impl(
    device const T* data,
    device uchar* page_bytes,
    device const uint* args_raw,
    device float* planar_out,
    constant Push& op,
    uint3 tg,
    uint lane
) {
    device const ArgsHeader* hdr = reinterpret_cast<device const ArgsHeader*>(args_raw);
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

    int pad = op.kernel_size;
    int pixel = (slot * op.input_h + y / 2 + pad) * op.input_w + x / 2 + pad;
    int base = op.offsets.x + pixel * op.channels.x;
    int sub = (y % 2) * 2 + (x % 2);
    float r = load_act(data, base + sub);
    float g = load_act(data, base + 4 + sub);
    float b = load_act(data, base + 8 + sub);

    if (op.scratch == 0) {
        int scale = grid.scale;
        int out_w = grid.width * scale;
        int out_h = grid.height * scale;
        uint tile = uint(first_column) + uint(slot);
        int left = tile_origin(grid.column + int(tile % uint(grid.columns)), grid.page_columns, grid.width,
                               grid.tile_w - 2 * grid.context, grid.step_x, grid.flush_edges != 0, grid.even) * scale;
        int top = tile_origin(grid.row + first_row + int(tile / uint(grid.columns)), grid.page_rows, grid.height,
                              grid.tile_h - 2 * grid.context, grid.step_y, grid.flush_edges != 0, grid.even) * scale;
        if (left + x >= out_w || top + y >= out_h) return;
        uint out_base = uint(hdr->header[3]) + (uint(top + y) * uint(out_w) + uint(left + x)) * 3u;
        page_bytes[out_base + 0u] = uchar(uint(rint(clamp(r, 0.0f, 1.0f) * 255.0f)));
        page_bytes[out_base + 1u] = uchar(uint(rint(clamp(g, 0.0f, 1.0f) * 255.0f)));
        page_bytes[out_base + 2u] = uchar(uint(rint(clamp(b, 0.0f, 1.0f) * 255.0f)));
    } else {
        int dst = op.output_offset + slot * 3 * plane + y * op.w + x;
        planar_out[dst] = r;
        planar_out[dst + plane] = g;
        planar_out[dst + 2 * plane] = b;
    }
}

kernel void smosr_shuffle_crop_copy_tiled_f16(
    device const half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]],
    device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)packed;
    smosr_shuffle_crop_tiled_impl<half>(data, page_bytes, args_raw, nullptr, op, tg, lane);
}

kernel void smosr_shuffle_crop_copy_tiled_f32(
    device const float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]],
    device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)packed;
    smosr_shuffle_crop_tiled_impl<float>(data, page_bytes, args_raw, nullptr, op, tg, lane);
}

kernel void smosr_shuffle_crop_planar_tiled_f16(
    device const half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]],
    device float* planar_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    device const uint* args_raw [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)packed;
    smosr_shuffle_crop_tiled_impl<half>(data, page_bytes, args_raw, planar_out, op, tg, lane);
}

kernel void smosr_shuffle_crop_planar_tiled_f32(
    device const float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]],
    device float* planar_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    device const uint* args_raw [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)packed;
    smosr_shuffle_crop_tiled_impl<float>(data, page_bytes, args_raw, planar_out, op, tg, lane);
}
