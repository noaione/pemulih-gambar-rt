#include "../common/math.h"
#include "../common/tiling_helpers.h"

// ESRGAN non-Winograd ops:
// - Pack / fused PackTiled (supports pixel_unshuffle sf = 1, 2, 4 with reflect edge pad)
// - Nearest2x (2x nearest-neighbor upsample)
// - UnpackRgb / fused UnpackCopyTiled / UnpackPlanarTiled (NHWC 8ch -> RGB)

static inline int esrgan_reflect(int i, int extent) {
    if (i < extent || extent == 1) return min(i, extent - 1);
    int period = 2 * (extent - 1);
    i %= period;
    return i < extent ? i : period - i;
}

template <typename T>
static void esrgan_pack_impl(
    device T* data,
    device const float* rgb_in,
    constant Push& op,
    uint gid
) {
    int quads = op.output_channels / 4;
    int i = int(gid);
    if (i >= op.batch * op.h * op.w * quads) return;
    int pixel = i / quads;
    int first = (i % quads) * 4;
    int sf = op.kernel_size;
    int cell = sf * sf;
    int n = pixel / (op.h * op.w);
    int y = (pixel / op.w) % op.h;
    int x = pixel % op.w;
    float4 v = float4(0.0f);
    for (int k = 0; k < 4; ++k) {
        int c = (first + k) / cell;
        int part = (first + k) % cell;
        if (c >= 3) break;
        int sy = esrgan_reflect(y * sf + part / sf, op.input_h);
        int sx = esrgan_reflect(x * sf + part % sf, op.input_w);
        v[k] = rgb_in[op.offsets.x + ((n * 3 + c) * op.input_h + sy) * op.input_w + sx];
    }
    store4(data, op.output_offset + i * 4, v, op.mixed);
}

kernel void esrgan_pack_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    (void)packed; (void)rgb_out;
    esrgan_pack_impl<half>(data, rgb_in, op, gid);
}

kernel void esrgan_pack_f32(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    (void)packed; (void)rgb_out;
    esrgan_pack_impl<float>(data, rgb_in, op, gid);
}

template <typename T>
static void esrgan_pack_tiled_impl(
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
    int quads = op.output_channels / 4;
    int total = op.batch * op.h * op.w * quads;
    int i = int(tg.x) * 64 + int(lane);
    if (i >= total) return;

    int pixel = i / quads;
    int first = (i % quads) * 4;
    int plane = op.h * op.w;
    int slot = pixel / plane;
    if (slot >= real) {
        store4(data, op.output_offset + i * 4, float4(0.0f), op.mixed);
        return;
    }
    int rem = pixel - slot * plane;
    int y = rem / op.w;
    int x = rem - y * op.w;
    int sf = op.kernel_size;
    int cell = sf * sf;
    int width = grid.width;
    int height = grid.height;
    uint tile = uint(first_column) + uint(slot);
    int left = tile_origin(grid.column + int(tile % uint(grid.columns)), grid.page_columns, width,
                           grid.tile_w - 2 * grid.context, grid.step_x, grid.flush_edges != 0, grid.even);
    int top = tile_origin(grid.row + first_row + int(tile / uint(grid.columns)), grid.page_rows, height,
                          grid.tile_h - 2 * grid.context, grid.step_y, grid.flush_edges != 0, grid.even);
    bool edge_padding = grid.overlap != 0 || grid.context != 0 || grid.replicate != 0;

    float4 v = float4(0.0f);
    for (int k = 0; k < 4; ++k) {
        int c = (first + k) / cell;
        int part = (first + k) % cell;
        if (c >= 3) break;
        int ry = esrgan_reflect(y * sf + part / sf, op.input_h);
        int rx = esrgan_reflect(x * sf + part % sf, op.input_w);
        int px_in = left - grid.context + rx;
        int py_in = top - grid.context + ry;
        int sx = page_coordinate(px_in, width, grid.flush_edges != 0);
        int sy = page_coordinate(py_in, height, grid.flush_edges != 0);
        if (edge_padding || (sx == px_in && sy == py_in)) {
            uint src = uint(hdr->header[0]) + (uint(sy) * uint(width) + uint(sx)) * 3u;
            v[k] = lut[uint(page_bytes[src + uint(c)])];
        } else {
            v[k] = lut[uint(grid.background)];
        }
    }
    store4(data, op.output_offset + i * 4, v, op.mixed);
}

kernel void esrgan_pack_tiled_f16(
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
    esrgan_pack_tiled_impl<half>(data, page_bytes, args_raw, op, tg, lane, lut);
}

kernel void esrgan_pack_tiled_f32(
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
    esrgan_pack_tiled_impl<float>(data, page_bytes, args_raw, op, tg, lane, lut);
}

template <typename T>
static void esrgan_nearest2x_impl(
    device T* data,
    constant Push& op,
    uint gid
) {
    int quads = op.output_channels / 4;
    int i = int(gid);
    if (i >= op.batch * op.h * op.w * quads) return;
    int pixel = i / quads;
    int c = (i % quads) * 4;
    int n = pixel / (op.h * op.w);
    int y = (pixel / op.w) % op.h;
    int x = pixel % op.w;
    int src = op.offsets.x + ((n * op.input_h + (y >> 1)) * op.input_w + (x >> 1)) * op.channels.x + c;
    store4(data, op.output_offset + i * 4, load4(data, src), op.mixed);
}

kernel void esrgan_nearest2x_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    (void)packed; (void)rgb_in; (void)rgb_out;
    esrgan_nearest2x_impl<half>(data, op, gid);
}

kernel void esrgan_nearest2x_f32(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    (void)packed; (void)rgb_in; (void)rgb_out;
    esrgan_nearest2x_impl<float>(data, op, gid);
}

template <typename T>
static void esrgan_unpack_rgb_impl(
    device const T* data,
    device float* rgb_out,
    constant Push& op,
    uint gid
) {
    int plane = op.h * op.w;
    int i = int(gid);
    if (i >= op.batch * 3 * plane) return;
    int x = i % op.w;
    int y = (i / op.w) % op.h;
    int c = (i / plane) % 3;
    int n = i / (3 * plane);
    int src = op.offsets.x + ((n * op.input_h + y) * op.input_w + x) * op.channels.x + c;
    rgb_out[op.output_offset + i] = load_act(data, src);
}

kernel void esrgan_unpack_rgb_f16(
    device const half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    (void)packed; (void)rgb_in;
    esrgan_unpack_rgb_impl<half>(data, rgb_out, op, gid);
}

kernel void esrgan_unpack_rgb_f32(
    device const float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    (void)packed; (void)rgb_in;
    esrgan_unpack_rgb_impl<float>(data, rgb_out, op, gid);
}

template <typename T>
static void esrgan_unpack_tiled_impl(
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
    int p = int(tg.x) * 64 + int(lane);
    if (p >= min(op.batch, real) * plane) return;
    int slot = p / plane;
    int rem = p - slot * plane;
    int y = rem / op.w;
    int x = rem - y * op.w;
    int base = op.offsets.x + ((slot * op.input_h + y) * op.input_w + x) * op.channels.x;
    float r = load_act(data, base + 0);
    float g = load_act(data, base + 1);
    float b = load_act(data, base + 2);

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

kernel void esrgan_unpack_copy_tiled_f16(
    device const half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]],
    device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)packed;
    esrgan_unpack_tiled_impl<half>(data, page_bytes, args_raw, nullptr, op, tg, lane);
}

kernel void esrgan_unpack_copy_tiled_f32(
    device const float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]],
    device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    (void)packed;
    esrgan_unpack_tiled_impl<float>(data, page_bytes, args_raw, nullptr, op, tg, lane);
}

kernel void esrgan_unpack_planar_tiled_f16(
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
    esrgan_unpack_tiled_impl<half>(data, page_bytes, args_raw, planar_out, op, tg, lane);
}

kernel void esrgan_unpack_planar_tiled_f32(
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
    esrgan_unpack_tiled_impl<float>(data, page_bytes, args_raw, planar_out, op, tg, lane);
}
