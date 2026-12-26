#include "../common/math.h"
#include "../common/tiling_helpers.h"

static inline int reflect_at(int v, int size) {
    return v < 0 ? -v : (v >= size ? max(0, 2 * size - 2 - v) : v);
}

template <typename T>
static void figsr_ops_impl(
    device T* data,
    device const uint* packed,
    device const float* rgb_in,
    device float* rgb_out,
    constant Push& op,
    uint group,
    uint lane
) {
    int pixels = op.batch * op.h * op.w;
    if (op.kind == 0) { // PackRgb: planar [N, 3, h0, w0] -> padded NHWC [N, ph, pw, 8]
        int p = int(group) * 64 + int(lane);
        if (p >= pixels) return;
        int x = p % op.w;
        int y = (p / op.w) % op.h;
        int n = p / (op.h * op.w);
        int h0 = op.input_h;
        int w0 = op.input_w;
        int ry = reflect_at(y - 4, h0);
        int rx = reflect_at(x - 4, w0);
        int plane = h0 * w0;
        int src = op.offsets.x + n * 3 * plane + ry * w0 + rx;
        float r = (rgb_in[src] - param_f32(packed, op.weights.x, 0)) / param_f32(packed, op.weights.x, 3);
        float gr = (rgb_in[src + plane] - param_f32(packed, op.weights.x, 1)) / param_f32(packed, op.weights.x, 4);
        float b = (rgb_in[src + 2 * plane] - param_f32(packed, op.weights.x, 2)) / param_f32(packed, op.weights.x, 5);
        int dst = op.output_offset + p * 8;
        store4(data, dst, float4(r, gr, b, 0.0f), op.mixed);
        store4(data, dst + 4, float4(0.0f), op.mixed);
        return;
    }

    if (op.kind == 1) { // PackBranches: 4x 8ch -> 32ch
        int pair = int(lane) & 1;
        int p = int(group) * 32 + (int(lane) >> 1);
        if (p >= pixels) return;
        int ch = pair * 4;
        int dst = op.output_offset + p * 32 + ch;
        store4(data, dst, load4(data, op.offsets.x + p * 8 + ch), op.mixed);
        store4(data, dst + 8, load4(data, op.offsets.y + p * 8 + ch), op.mixed);
        store4(data, dst + 16, load4(data, op.offsets.z + p * 8 + ch), op.mixed);
        store4(data, dst + 24, load4(data, op.offsets.w + p * 8 + ch), op.mixed);
        return;
    }

    if (op.kind == 2) { // SiluGate: &[exp(160), branches(32)] -> gate(80)
        int q4 = int(lane) & 3;
        int p = int(group) * 16 + (int(lane) >> 2);
        if (p >= pixels) return;
        int exp_base = op.offsets.x + p * 160;
        int br_base = op.offsets.y + p * 32;
        int dst_base = op.output_offset + p * 80;
        for (int k = 0; k < 5; ++k) {
            int q = q4 + k * 4;
            int c4 = q * 4;
            float4 g_val = load4(data, exp_base + c4);
            float4 v_val = (q < 12) ? load4(data, exp_base + 80 + c4) : load4(data, br_base + c4 - 48);
            store4(data, dst_base + c4, g_val * sigmoid4(g_val) * v_val, op.mixed);
        }
        return;
    }

    if (op.kind == 3) { // Concat3: 3x 32ch -> 96ch
        int q = int(lane) & 7;
        int p = int(group) * 8 + (int(lane) >> 3);
        if (p >= pixels) return;
        int ch = q * 4;
        int dst = op.output_offset + p * 96 + ch;
        store4(data, dst, load4(data, op.offsets.x + p * 32 + ch), op.mixed);
        store4(data, dst + 32, load4(data, op.offsets.y + p * 32 + ch), op.mixed);
        store4(data, dst + 64, load4(data, op.offsets.z + p * 32 + ch), op.mixed);
        return;
    }

    if (op.kind == 5) { // MulBranchesInPlace: g_buf[80] *= [v_buf(48), inv_norm(8), sq(8), row(8), col(8)]
        int q4 = int(lane) & 3;
        int p = int(group) * 16 + (int(lane) >> 2);
        if (p >= pixels) return;
        int g_base = op.output_offset + p * 80;
        int v_base = op.offsets.x + p * 48;
        int p8 = p * 8;
        bool pre_silu = (op.scratch != 0);
        for (int k = 0; k < 5; ++k) {
            int q = q4 + k * 4;
            int c4 = q * 4;
            float4 g_val = load4(data, g_base + c4);
            if (!pre_silu) g_val *= sigmoid4(g_val);
            float4 v_val;
            if (q < 12) {
                v_val = load4(data, v_base + c4);
            } else if (q < 14) {
                v_val = load4(data, op.offsets.y + p8 + (q - 12) * 4);
            } else if (q < 16) {
                v_val = load4(data, op.offsets.z + p8 + (q - 14) * 4);
            } else if (q < 18) {
                v_val = load4(data, op.offsets.w + p8 + (q - 16) * 4);
            } else {
                v_val = load4(data, op.more[0].x + p8 + (q - 18) * 4);
            }
            store4(data, g_base + c4, g_val * v_val, op.mixed);
        }
        return;
    }

    if (op.kind == 4) { // ShuffleRestoreRgb: [N, ph, pw, 16] -> planar [N, 3, 2*h0, 2*w0]
        int plane = op.h * op.w;
        int i = int(group) * 64 + int(lane);
        if (i >= op.batch * 3 * plane) return;
        int x = i % op.w;
        int y = (i / op.w) % op.h;
        int c = (i / plane) % 3;
        int n = i / (3 * plane);
        int px = (x >> 1) + 4;
        int py = (y >> 1) + 4;
        int lane_ch = c * 4 + (y & 1) * 2 + (x & 1);
        float v = load_act(data, op.offsets.x + ((n * op.input_h + py) * op.input_w + px) * 16 + lane_ch);
        float mean = param_f32(packed, op.weights.x, c);
        float std_v = param_f32(packed, op.weights.x, c + 3);
        rgb_out[op.output_offset + i] = fma(v, std_v, mean);
    }
}

kernel void figsr_ops_f32(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    figsr_ops_impl<float>(data, packed, rgb_in, rgb_out, op, tg.x, lane);
}

kernel void figsr_ops_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const float* rgb_in [[buffer(2)]],
    device float* rgb_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    figsr_ops_impl<half>(data, packed, rgb_in, rgb_out, op, tg.x, lane);
}

// Fused tiling_extract + PackRgb (reads uint8 page directly).
template <typename T>
static void figsr_pack_tiled_impl(
    device T* data,
    device const uint* packed,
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
    int p = int(tg.x) * 64 + int(lane);
    if (p >= op.batch * plane) return;
    int slot = p / plane;
    int rem = p - slot * plane;
    int y = rem / op.w;
    int x = rem - y * op.w;
    int dst = op.output_offset + p * 8;
    if (slot >= real) {
        store4(data, dst, float4(0.0f), op.mixed);
        store4(data, dst + 4, float4(0.0f), op.mixed);
        return;
    }

    int ry = reflect_at(y - 4, op.input_h);
    int rx = reflect_at(x - 4, op.input_w);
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
    float r, gr, b;
    if (read_page) {
        uint src = uint(hdr->header[0]) + (uint(sy) * uint(width) + uint(sx)) * 3u;
        r = lut[uint(page_bytes[src])];
        gr = lut[uint(page_bytes[src + 1u])];
        b = lut[uint(page_bytes[src + 2u])];
    } else {
        float bg = lut[uint(grid.background)];
        r = bg; gr = bg; b = bg;
    }
    r = (r - param_f32(packed, op.weights.x, 0)) / param_f32(packed, op.weights.x, 3);
    gr = (gr - param_f32(packed, op.weights.x, 1)) / param_f32(packed, op.weights.x, 4);
    b = (b - param_f32(packed, op.weights.x, 2)) / param_f32(packed, op.weights.x, 5);
    store4(data, dst, float4(r, gr, b, 0.0f), op.mixed);
    store4(data, dst + 4, float4(0.0f), op.mixed);
}

kernel void figsr_pack_tiled_f32(
    device float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const uchar* page_bytes [[buffer(2)]],
    device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float lut[256];
    figsr_pack_tiled_impl<float>(data, packed, page_bytes, args_raw, op, tg, lane, lut);
}

kernel void figsr_pack_tiled_f16(
    device half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const uchar* page_bytes [[buffer(2)]],
    device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float lut[256];
    figsr_pack_tiled_impl<half>(data, packed, page_bytes, args_raw, op, tg, lane, lut);
}

// Fused ShuffleRestoreRgb + tiling_copy (ov == 0) or planar float output (ov > 0).
template <typename T>
static void figsr_shuffle_tiled_impl(
    device const T* data,
    device const uint* packed,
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
    int px = (x >> 1) + 4;
    int py = (y >> 1) + 4;
    int base = op.offsets.x + ((slot * op.input_h + py) * op.input_w + px) * 16;
    int sub = (y & 1) * 2 + (x & 1);
    float r = fma(load_act(data, base + sub), param_f32(packed, op.weights.x, 3), param_f32(packed, op.weights.x, 0));
    float g = fma(load_act(data, base + 4 + sub), param_f32(packed, op.weights.x, 4), param_f32(packed, op.weights.x, 1));
    float b = fma(load_act(data, base + 8 + sub), param_f32(packed, op.weights.x, 5), param_f32(packed, op.weights.x, 2));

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

kernel void figsr_shuffle_copy_tiled_f32(
    device const float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]],
    device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    figsr_shuffle_tiled_impl<float>(data, packed, page_bytes, args_raw, nullptr, op, tg, lane);
}

kernel void figsr_shuffle_copy_tiled_f16(
    device const half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]],
    device const uint* args_raw [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    figsr_shuffle_tiled_impl<half>(data, packed, page_bytes, args_raw, nullptr, op, tg, lane);
}

kernel void figsr_shuffle_planar_tiled_f32(
    device const float* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]],
    device float* planar_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    device const uint* args_raw [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    figsr_shuffle_tiled_impl<float>(data, packed, page_bytes, args_raw, planar_out, op, tg, lane);
}

kernel void figsr_shuffle_planar_tiled_f16(
    device const half* data [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device uchar* page_bytes [[buffer(2)]],
    device float* planar_out [[buffer(3)]],
    constant Push& op [[buffer(4)]],
    device const uint* args_raw [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    figsr_shuffle_tiled_impl<half>(data, packed, page_bytes, args_raw, planar_out, op, tg, lane);
}
